"""Photo-elevation pitch of the module chosen to ship (pipeline.fitted_last): no model calls, renders and arithmetic only.

When the prompt photo shows a low object from above, the whole object is pitched toward the camera by a small angle:
one statement, `root.rotation.set(<deg> * Math.PI / 180, 0, 0);`, inserted in the wrapper's generate() before its bake
and unit-box fit, so the bake folds the turn into the geometry and the fit then centres the object, scales it uniformly
and fills the unit box exactly as before.

Steps (pitch):
1. Photo mask: the photo at 256 px; a quadratic background per channel, fitted on a 12-px edge band (robust refits);
   pixels close to that background and without a strong edge are background when they connect to the border; the rest,
   opened by one pixel, its small parts dropped and its holes filled, is the object. The mask is used only if it passes
   the quality gate: at least 2% of the image, at most 5% of the image border, and at least 90% of its pixels off the
   background model by a quarter of the background threshold or more (a mask that takes in background-coloured areas,
   as a white object on a white ground gives, is not trusted).
2. Two renders of the chosen module (white and black background; azimuth 0, elevations 0, 10, 20, 30 and 40 degrees
   above): exact coverage from the pair; the module's mask at each elevation.
3. Fit: each mask and the photo mask, cropped to their boxes, scaled to a 120-px long side and centred in 128 x 128;
   score = IoU of the silhouettes + 1/2 IoU of the dark interiors (darker than the median inside the mask). The pitch
   fires when the best elevation is 10 or more, its score at least 1/2 and at least 3/100 above elevation 0 (ties go to
   the lower elevation); pitch = min(22, round(3/4 of that elevation)): 8, 15, 22, 22 degrees.
4. Size: two renders with a far camera (near orthographic), front and side: the pitch is kept only for a low module,
   height <= 0.65 x max(width, depth).
5. The pitched module, rendered once with the shipped-module check's own options (pipeline.FRONT_JUDGE): kept only if it
   renders and the mean silhouette area of those four views grows at most x1.20 over the module before the pitch.

At most 5 renders, never a model call. Every number that decides is an exact integer or fraction (numpy integer arrays,
Python ints, fractions.Fraction), so every machine reaches the same decision from the same photo and render bytes and a
replay repeats it. A rejected render (pipeline.PatientRenderer's verdicts: renderer rejection, render timeout, render cap)
or any failure of this module's own code returns the module as it was; transport failures that a replay would not see
(RenderUnavailable, WitnessError, ExchangePending) propagate exactly as from every other render of the pipeline.

The photo-fit helpers at the end of this file (fallback_mask, fallback_frame, probe_low and their constants) take no
part in pitch(): quarterfit.py (the three-quarter-view fit of the module to ship) and the low-object probe of the
ship-time tilt (pipeline.draft_low_tilt) use them.
"""
from __future__ import annotations

import io
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

WORK = 256  # photo working size, and the fit renders' tile size
BAND = 12  # edge band (px at WORK) the background is fitted on
FRAME = 128  # normalised frame
FIT_SIDE = 120  # long side of the mask box in the frame
# The rule: every constant that decides whether and how far the module is pitched is in this block, so another rule is a
# change of these values only (for example a fixed pitch for every module lower than 1:2, with no photo fit and no area
# cap: PHOTO_FIT = False, FIXED_PITCH = 15, LOW = Fraction(1, 2), LOW_STRICT = True, AREA_CAP = None).
PHOTO_FIT = True  # fit the module to the photo at ELEVATIONS; False: no photo and no fit renders, the pitch is FIXED_PITCH
FIXED_PITCH = 15  # degrees; used only when PHOTO_FIT is False
ELEVATIONS = (0, 10, 20, 30, 40)  # camera elevations above the object, degrees (renderer phi = -elevation); 0 first
PITCH = {10: 8, 20: 15, 30: 22, 40: 22}  # best elevation -> pitch in degrees: min(22, round(3/4 x elevation))
MIN_ELEVATION = 10  # the best elevation must be at least this, and listed in PITCH
FIT_MIN = Fraction(1, 2)  # best score (None: no fit gate)
GAIN_MIN = Fraction(3, 100)  # best score over the score at elevation 0 (None: no gain gate)
LOW = Fraction(65, 100)  # low module: height <= LOW x max(width, depth) (None: no size renders, no size check)
LOW_STRICT = False  # True: low is height < LOW x max(width, depth)
AREA_CAP = Fraction(6, 5)  # mean silhouette area of the four FRONT_JUDGE views, pitched over unpitched (None: no cap)
# photo-mask quality gate (on top of the segmentation's own drops: border share > 15%, area < 0.5% or > 95%)
MASK_MIN_AREA = Fraction(2, 100)  # share of the image
MASK_MAX_BORDER = Fraction(5, 100)  # share of the image border
MASK_MIN_CONTRAST = Fraction(9, 10)  # share of the mask whose colour is off the background model by t_r / 4 or more
OBJECT_LEVEL = 250  # FRONT_JUDGE views (white background): a pixel with a channel below this is the object (images.zoomed_views)
MAX_PHOTO_PIXELS = 4096 * 4096  # larger photos are left alone (memory)

FIT_WHITE = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="ffffff", lighting="neutral")
FIT_BLACK = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="000000", lighting="neutral")
# front (+Z) and side (+X) at radius 80 with a 0.93-degree field: about 1.30 units across, scale varies by under 0.7%
SIZE_WHITE = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="ffffff", lighting="neutral")
SIZE_BLACK = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="000000", lighting="neutral")
ANCHOR = "  __bake404(THREE, root);\n"
GENERATE = "\nexport default function generate(THREE) {\n"
PASS_THROUGH = (RenderUnavailable, WitnessError, ExchangePending)  # never turned into "keep the module": see the docstring


def pitch_statement(degrees: int) -> str:
    return f"  root.rotation.set({degrees} * Math.PI / 180, 0, 0);\n"


def pitched_source(source: str, degrees: int) -> str | None:
    """The module with the pitch statement before the bake of its wrapper's generate() (the last generate in the text),
    or None when that generate() has no single bake line."""
    head = source.rfind(GENERATE)
    if head < 0:
        return None
    tail = source[head:]
    if tail.count(ANCHOR) != 1:
        return None
    at = head + tail.index(ANCHOR)
    return source[:at] + pitch_statement(degrees) + source[at:]


# ---------------------------------------------------------------- integer helpers
def _median2(values: np.ndarray) -> int:
    """Twice the median of integer values (the sum of the two middle values; twice the middle one for an odd count)."""
    v = np.sort(values.astype(np.int64), kind="stable")
    n = int(v.size)
    return int(v[(n - 1) // 2]) + int(v[n // 2])


def _dilate(m: np.ndarray) -> np.ndarray:
    d = m.copy()
    d[1:, :] |= m[:-1, :]
    d[:-1, :] |= m[1:, :]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d


def _erode(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    return e


def _ring(shape: tuple[int, int]) -> np.ndarray:
    r = np.zeros(shape, bool)
    r[0, :] = r[-1, :] = True
    r[:, 0] = r[:, -1] = True
    return r


def _from_border(passable: np.ndarray) -> np.ndarray:
    """Pixels of `passable` 4-connected to the image border through passable pixels."""
    reach = passable & _ring(passable.shape)
    for _ in range(passable.size + 1):
        grown = _dilate(reach) & passable
        if np.array_equal(grown, reach):
            return reach
        reach = grown
    raise RuntimeError("flood fill did not settle")


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    return mask | ~_from_border(~mask)


def _component_sizes(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected labels (0 = background) and each label's size (index 0 unused), in raster order of first pixel."""
    h, w = mask.shape
    flat = mask.ravel().tolist()
    labels = [0] * (h * w)
    sizes = [0]
    for start in range(h * w):
        if not flat[start] or labels[start]:
            continue
        current = len(sizes)
        labels[start] = current
        stack = [start]
        count = 0
        while stack:
            at = stack.pop()
            count += 1
            y, x = divmod(at, w)
            for nb, ok in ((at - w, y > 0), (at + w, y < h - 1), (at - 1, x > 0), (at + 1, x < w - 1)):
                if ok and flat[nb] and not labels[nb]:
                    labels[nb] = current
                    stack.append(nb)
        sizes.append(count)
    return np.asarray(labels, np.int64).reshape(h, w), sizes


def _area_axis(values: np.ndarray, out: int, axis: int) -> np.ndarray:
    """Area (box) resampling of an integer array along one axis to `out` samples, exact: the result is the weighted sum
    with total weight `size` per output sample (size = the input length along the axis)."""
    v = np.moveaxis(values.astype(np.int64), axis, 0)
    size = v.shape[0]
    if size % out == 0:
        res = v.reshape(out, size // out, *v.shape[1:]).sum(axis=1) * out
    else:
        # input sample s spans [s*out, (s+1)*out) and output sample o spans [o*size, (o+1)*size), in units of 1/out
        csum = np.concatenate([np.zeros((1, *v.shape[1:]), np.int64), np.cumsum(v, axis=0)], axis=0)
        padded = np.concatenate([v, np.zeros((1, *v.shape[1:]), np.int64)], axis=0)
        edges = np.arange(out + 1, dtype=np.int64) * size
        whole, part = edges // out, edges % out
        prefix = csum[whole] * out + part.reshape(-1, *([1] * (v.ndim - 1))) * padded[whole]
        res = prefix[1:] - prefix[:-1]
    return np.moveaxis(res, 0, axis)


def _resize_rgb(rgb: np.ndarray, side: int) -> np.ndarray:
    """Exact area resampling of an 8-bit RGB image to side x side, rounded half up to integers 0-255 (one channel at a
    time, to keep the integer copies small)."""
    h, w = rgb.shape[:2]
    out = np.empty((side, side, 3), np.int64)
    for c in range(3):
        summed = _area_axis(_area_axis(rgb[..., c], side, 0), side, 1)  # total weight h * w per output pixel
        out[..., c] = (2 * summed + h * w) // (2 * h * w)
    return out


def _resize_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Area resampling of a boolean mask; an output pixel is set when at least half of its area is covered."""
    h, w = mask.shape
    covered = _area_axis(_area_axis(mask.astype(np.int64), out_h, 0), out_w, 1)  # total weight h * w per output pixel
    return 2 * covered >= h * w


def _lum1000(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int64)
    return 299 * rgb[..., 0] + 587 * rgb[..., 1] + 114 * rgb[..., 2]


# ---------------------------------------------------------------- photo mask
@dataclass
class PhotoMask:
    ok: bool
    reason: str
    mask: np.ndarray | None = None
    lum: np.ndarray | None = None
    diag: dict = field(default_factory=dict)


def _design(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Quadratic background terms on integer coordinates u = 2x - 255, v = 2y - 255 (the same span as [-1, 1]^2)."""
    u = 2 * xs.astype(np.int64) - (WORK - 1)
    v = 2 * ys.astype(np.int64) - (WORK - 1)
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)


def _solve(normal: list[list[int]], rights: list[list[int]]) -> list[list[Fraction]] | None:
    """Exact solution of normal x = right for each right-hand side (Gauss-Jordan on fractions); None when singular."""
    n = len(normal)
    rows = [[Fraction(x) for x in normal[i]] + [Fraction(r[i]) for r in rights] for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        p = rows[col][col]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col] / p
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col], strict=True)]
    return [[rows[i][n + k] / rows[i][i] for i in range(n)] for k in range(len(rights))]


FP = 32  # background model in units of 2^-32
DESIGN_MAX = (1, WORK - 1, WORK - 1, (WORK - 1) ** 2, (WORK - 1) ** 2, (WORK - 1) ** 2)


def _background(design: np.ndarray, values: np.ndarray) -> list[np.ndarray] | None:
    """Least-squares quadratic per channel, solved exactly and rounded to 2^-32: integer coefficient columns."""
    normal = [[int(x) for x in row] for row in (design.T @ design)]
    rights = [[int(x) for x in design.T @ values[:, c]] for c in range(values.shape[1])]
    solved = _solve(normal, rights)
    if solved is None:
        return None
    out = []
    for coefs in solved:
        fixed = [math.floor(c * (1 << FP) + Fraction(1, 2)) for c in coefs]
        if any(abs(f) * m > (1 << 59) for f, m in zip(fixed, DESIGN_MAX, strict=True)):
            return None  # no real background is this steep; keeps every product inside int64
        out.append(np.asarray(fixed, np.int64))
    return out


def _residual16(design: np.ndarray, values: np.ndarray, coefs: list[np.ndarray]) -> np.ndarray:
    """max over channels of |value - background|, in units of 2^-16 (floor)."""
    worst = None
    for c, coef in enumerate(coefs):
        diff = np.abs((values[:, c].astype(np.int64) << FP) - design @ coef) >> (FP - 16)
        worst = diff if worst is None else np.maximum(worst, diff)
    return worst


def photo_mask(image: bytes) -> PhotoMask:
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > MAX_PHOTO_PIXELS or min(opened.size) < WORK // 4:
            return PhotoMask(False, "photo size")
        full = np.asarray(opened.convert("RGB"))
    rgb = _resize_rgb(full, WORK)  # int64, 0-255
    h, w = rgb.shape[:2]
    band = np.zeros((h, w), bool)
    band[:BAND, :] = band[-BAND:, :] = True
    band[:, :BAND] = band[:, -BAND:] = True
    ys, xs = np.nonzero(band)
    design = _design(ys, xs)
    values = rgb[ys, xs, :]
    keep = np.ones(len(ys), bool)
    coefs = None
    for _ in range(4):  # robust refit: band pixels that do not look like the background are dropped
        coefs = _background(design[keep], values[keep])
        if coefs is None:
            return PhotoMask(False, "background fit failed")
        res = _residual16(design, values, coefs)
        med2 = _median2(res[keep])
        # res <= max(3 x 1.4826 x median, 6), with the median = med2 / 2, in units of 2^-16
        new_keep = 10000 * res <= max(22239 * med2, 60000 << 16)
        if 10 * int(new_keep.sum()) < 3 * len(keep) or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    yy, xx = np.mgrid[0:h, 0:w]
    full_design = _design(yy.ravel(), xx.ravel())
    resid = _residual16(full_design, rgb.reshape(-1, 3), coefs).reshape(h, w)
    lum = _lum1000(rgb)  # luminance x 1000
    # gradient: Sobel on the 3x3 box sum of the luminance; grad = sqrt(g2) / 72000 in luminance units
    p = np.pad(lum, 1, mode="edge")
    box = sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3))
    q = np.pad(box, 1, mode="edge")
    gx = (q[0:h, 2:] + 2 * q[1:h + 1, 2:] + q[2:, 2:]) - (q[0:h, :w] + 2 * q[1:h + 1, :w] + q[2:, :w])
    gy = (q[2:, 0:w] + 2 * q[2:, 1:w + 1] + q[2:, 2:]) - (q[:h, 0:w] + 2 * q[:h, 1:w + 1] + q[:h, 2:])
    g2 = gx * gx + gy * gy
    band_resid = resid[band][keep]
    # thresholds as twice their value: t_r = clip(4 x median + 8, 14, 50) (units 2^-16), t_g = clip(5 x median + 10, 16, 60)
    tr2 = min(max(4 * _median2(band_resid) + (16 << 16), 28 << 16), 100 << 16)
    root = np.asarray([math.isqrt(int(v)) for v in g2[band].tolist()], np.int64)  # floor sqrt, exact
    tg2 = min(max(5 * _median2(root) + 20 * 72000, 32 * 72000), 120 * 72000)
    passable = (2 * resid < tr2) & (4 * g2 < tg2 * tg2)
    foreground = ~_from_border(passable)
    foreground = _dilate(_erode(foreground))  # 1-px opening: speckle and 1-px leaks go
    labels, sizes = _component_sizes(foreground)
    diag = {"t_resid": Fraction(tr2, 2 << 16), "t_grad": Fraction(tg2, 2 * 72000), "band_inliers": Fraction(int(keep.sum()), len(keep))}
    if len(sizes) <= 1:
        return PhotoMask(False, "empty mask", diag=diag)
    big = max(sizes[1:])
    kept = [i for i in range(1, len(sizes)) if 5 * sizes[i] >= big]  # parts of at least 1/5 of the largest
    mask = _fill_holes(np.isin(labels, kept))
    count = int(mask.sum())
    ring = _ring(mask.shape)
    on_border = int(mask[ring].sum())
    strong = int((mask & (8 * resid >= tr2)).sum())  # mask pixels off the background model by t_r / 4 or more
    area = Fraction(count, mask.size)
    border = Fraction(on_border, int(ring.sum()))
    contrast = Fraction(strong, count) if count else Fraction(0)
    diag.update(area=area, border=border, contrast=contrast, parts=len(kept))
    if border > Fraction(15, 100):
        return PhotoMask(False, "mask touches the border", mask, lum, diag)
    if area < Fraction(5, 1000) or area > Fraction(95, 100):
        return PhotoMask(False, "mask size", mask, lum, diag)
    if area < MASK_MIN_AREA:
        return PhotoMask(False, "gate: small mask", mask, lum, diag)
    if border > MASK_MAX_BORDER:
        return PhotoMask(False, "gate: border contact", mask, lum, diag)
    if contrast < MASK_MIN_CONTRAST:
        return PhotoMask(False, "gate: low contrast", mask, lum, diag)
    return PhotoMask(True, "ok", mask, lum, diag)


# ---------------------------------------------------------------- renders
def tiles(png: bytes, count: int, size: int, gap: int) -> list[np.ndarray]:
    """The views of a grid render (render-service layout: ceil(sqrt(n)) columns, row by row), as RGB arrays."""
    with Image.open(io.BytesIO(png)) as opened:
        sheet = np.asarray(opened.convert("RGB"))
    cols = math.isqrt(count - 1) + 1 if count > 1 else 1  # ceil(sqrt(count))
    rows = -(-count // cols)
    if sheet.shape[:2] != (rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap):
        raise ValueError("unexpected grid size")
    return [sheet[(i // cols) * (size + gap):(i // cols) * (size + gap) + size,
                  (i % cols) * (size + gap):(i % cols) * (size + gap) + size] for i in range(count)]


def coverage(white: np.ndarray, black: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask (coverage at least 1/2, holes filled) and luminance of a view from its white- and black-background renders:
    white = a F + (1 - a) 255 and black = a F per channel, so 765 a = 765 - sum(white - black)."""
    wv, bv = white.astype(np.int64), black.astype(np.int64)
    a765 = np.clip(765 - (wv - bv).sum(axis=2), 0, 765)
    mask = _fill_holes(2 * a765 >= 765)
    safe = np.maximum(a765, 1)
    colour = np.minimum((bv * (765 << 8)) // safe[..., None], 255 << 8)  # the object's own colour, x 256
    lum = np.where(a765 > 0, _lum1000(colour), 0)
    return mask, lum


def normalise(mask: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop to the mask box, scale the long side to FIT_SIDE (aspect kept, area resampling), centre in FRAME x FRAME.
    Returns (silhouette, dark interior); dark = darker than the median luminance inside the mask."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    med2 = _median2(lum[mask])
    dark = crop & (2 * lum[y0:y1, x0:x1] < med2)
    hh, ww = crop.shape
    long = max(hh, ww)
    nh = max(1, (2 * hh * FIT_SIDE + long) // (2 * long))  # round half up of hh x FIT_SIDE / long
    nw = max(1, (2 * ww * FIT_SIDE + long) // (2 * long))
    sil_small = _resize_mask(crop, nh, nw)
    dark_small = _resize_mask(dark, nh, nw) & sil_small
    sil = np.zeros((FRAME, FRAME), bool)
    drk = np.zeros((FRAME, FRAME), bool)
    oy, ox = (FRAME - nh) // 2, (FRAME - nw) // 2
    sil[oy:oy + nh, ox:ox + nw] = sil_small
    drk[oy:oy + nh, ox:ox + nw] = dark_small
    return sil, drk


def _iou(a: np.ndarray, b: np.ndarray) -> Fraction:
    union = int(np.logical_or(a, b).sum())
    return Fraction(int(np.logical_and(a, b).sum()), union) if union else Fraction(0)


def score(photo: tuple[np.ndarray, np.ndarray], view: tuple[np.ndarray, np.ndarray]) -> Fraction:
    return _iou(photo[0], view[0]) + _iou(photo[1], view[1]) / 2


def best_elevation(scores: dict[int, Fraction]) -> tuple[int, Fraction, Fraction, bool]:
    """(best elevation, its score, gain over elevation 0, fires) from the scores by elevation (0 must be among them)."""
    best = max(scores, key=lambda e: (scores[e], -e))  # ties go to the lower elevation
    fit, gain = scores[best], scores[best] - scores[0]
    fires = (best >= MIN_ELEVATION and best in PITCH and (FIT_MIN is None or fit >= FIT_MIN)
             and (GAIN_MIN is None or gain >= GAIN_MIN))
    return best, fit, gain, bool(fires)


def size_ratio(front: np.ndarray, side: np.ndarray) -> Fraction | None:
    """height / max(width, depth) from the far-camera front (x, y) and side (z, y) masks, in pixels."""
    extents = []
    for m in (front, side):
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None
        extents.append((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1))
    height = max(extents[0][0], extents[1][0])
    return Fraction(height, max(extents[0][1], extents[1][1]))


def front_areas(png: bytes, count: int, size: int, gap: int) -> list[int]:
    """Object pixels (a channel below OBJECT_LEVEL on the white background) of each view of a white-background grid."""
    return [int((view < OBJECT_LEVEL).any(axis=2).sum()) for view in tiles(png, count, size, gap)]


# ---------------------------------------------------------------- the pass
Render = Callable[[str, RenderOptions], bytes]


def pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
          info: dict | None = None) -> str:
    """The module to ship: `source` pitched toward the camera when the rule above holds, else `source` unchanged.
    `front` is `source` rendered with `front_options` (the shipped-module check's render). Never raises, except the
    transport failures in PASS_THROUGH. `info` (optional) receives what was read and why."""
    info = {} if info is None else info
    try:
        return _pitch(render, image, source, front, front_options, info)
    except PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        info["outcome"] = "kept: render rejected"
        info["rejection"] = str(rejection)[:300]
        return source
    except Exception as error:  # noqa: BLE001  the pass only ever turns the module; it must never cost one
        info["outcome"] = f"kept: {type(error).__name__}"
        info["error"] = str(error)[:300]
        return source


def _pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    info["renders"] = 0
    if pitched_source(source, 8) is None:
        info["outcome"] = "kept: no bake line"
        return source
    if PHOTO_FIT:
        photo = photo_mask(image)
        info["photo"] = {"ok": photo.ok, "reason": photo.reason, **photo.diag}
        if not photo.ok:
            info["outcome"] = "kept: photo mask " + photo.reason
            return source
        target = normalise(photo.mask, photo.lum)
        white = render(source, FIT_WHITE)
        black = render(source, FIT_BLACK)
        info["renders"] = 2
        views = zip(tiles(white, len(ELEVATIONS), WORK, 0), tiles(black, len(ELEVATIONS), WORK, 0), strict=True)
        scores = {}
        for elevation, (w, b) in zip(ELEVATIONS, views, strict=True):
            frame = normalise(*coverage(w, b))
            if frame is not None:
                scores[elevation] = score(target, frame)
        info["scores"] = scores
        if 0 not in scores:
            info["outcome"] = "kept: no module mask at elevation 0"
            return source
        best, fit, gain, fires = best_elevation(scores)
        info.update(best=best, fit=fit, gain=gain, fires=fires)
        if not fires:
            info["outcome"] = "kept: rule does not fire"
            return source
        degrees = PITCH[best]
    else:
        degrees = FIXED_PITCH
    info["pitch"] = degrees
    if LOW is not None:
        size_white = render(source, SIZE_WHITE)
        size_black = render(source, SIZE_BLACK)
        info["renders"] += 2
        masks = [coverage(w, b)[0] for w, b in zip(tiles(size_white, 2, WORK, 0), tiles(size_black, 2, WORK, 0), strict=True)]
        ratio = size_ratio(*masks)
        info["height_ratio"] = ratio
        if ratio is None or (ratio >= LOW if LOW_STRICT else ratio > LOW):
            info["outcome"] = "kept: not low"
            return source
    turned = pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = front_areas(front, count, front_options.img_size, front_options.gap)
    after_png = render(turned, front_options)
    info["renders"] += 1
    after = front_areas(after_png, count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    info["area_ratio"] = area
    if AREA_CAP is not None and area > AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    info["outcome"] = "pitched"
    return turned


# ---------------------------------------------------------------- photo-fit helpers (quarterfit.py, the low-object probe)
FB_SIDE = 512  # long side (px) of the photo for the fallback's mask
FB_MIN_SIDE = 64  # each side at least this
FB_BAND = 12  # edge band (px at FB_SIDE) the background is fitted on
FB_ROUNDS = 4  # robust background rounds
FB_KEEP_FLOOR = 4.0  # a band pixel stays while its worst-channel error is <= max(FB_KEEP_FLOOR, FB_KEEP_TIMES x median)
FB_KEEP_TIMES = 3.0
FB_NEAR_FLOOR = 5.0  # ground-like: worst-channel distance <= max(FB_NEAR_FLOOR, FB_NEAR_TIMES x noise)
FB_NEAR_TIMES = 5.0
FB_SHADE_FLOOR = 0.35  # soft shadow: darker than the background but above FB_SHADE_FLOOR of it ...
FB_SHADE_TINT = 8.0  # ... with its colour offsets within FB_SHADE_TINT of the background's
FB_BLUR = 0.8  # Gaussian radius (px) before the edge read
FB_EDGE_FLOOR = 3.0  # edge = max(FB_EDGE_FLOOR, FB_EDGE_TIMES x max(noise, 1))
FB_EDGE_TIMES = 4.0
FB_WALL = 2.5  # walls: edge read >= FB_WALL x edge (then grown by one pixel)
FB_PART = 25  # object parts of at least 1/FB_PART of the largest are kept
FB_RIM = 6  # rim (px) of the mask check
FB_MAX_RIM = 0.15  # no mask when it covers more than this share of the rim
FB_MIN_PIXELS = 400  # no mask below this many pixels
FB_SHARE = 0.18  # the mask fills this share of the FRAME x FRAME frame
FB_FRAME_MIN = 30  # a smaller silhouette has no frame (score 0)
FB_DARK = 0.5  # weight of the dark IoU in the score
FB_DIGITS = 4  # scores and the gain are rounded to this many decimals
FB_FIT_MIN = 0.5  # silhouette IoU at the best elevation
FB_GAIN_MIN = 0.03  # best score over the score at elevation 0
FB_PROBE = RenderOptions(thetas=(0.0,), phis=(0.0,), img_size=WORK, gap=0, bg_color="ffffff", lighting="neutral")


def _fb_ring(h: int, w: int, width: int) -> np.ndarray:
    ring = np.zeros((h, w), bool)
    ring[:width, :] = ring[h - width:, :] = True
    ring[:, :width] = ring[:, w - width:] = True
    return ring


def _fb_rank(mask: np.ndarray, grow: bool) -> np.ndarray:
    """3 x 3 maximum (grow) or minimum (shrink) of a boolean mask: Pillow's rank filters on a 0/255 image."""
    picture = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.MaxFilter(3) if grow else ImageFilter.MinFilter(3))) > 127


def _fb_parts(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected parts of a boolean mask: (labels, 0 = off; sizes, index 0 unused). Row runs of set pixels, joined to
    the runs of the row above that share a column with them (disjoint sets)."""
    h, w = mask.shape
    parent: list[int] = []
    run_row: list[int] = []
    run_from: list[int] = []
    run_to: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[int] = []
    for y in range(h):
        line = mask[y]
        if not line.any():
            above = []
            continue
        cuts = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
        here: list[int] = []
        first = 0
        for start, end in zip(cuts[0::2].tolist(), cuts[1::2].tolist(), strict=True):
            run = len(parent)
            parent.append(run)
            run_row.append(y)
            run_from.append(start)
            run_to.append(end)
            while first < len(above) and run_to[above[first]] <= start:
                first += 1
            k = first
            while k < len(above) and run_from[above[k]] < end:
                a, b = root(run), root(above[k])
                if a != b:
                    parent[max(a, b)] = min(a, b)
                k += 1
            here.append(run)
        above = here
    labels = np.zeros((h, w), np.int64)
    sizes = [0]
    number: dict[int, int] = {}
    for run in range(len(parent)):
        top = root(run)
        if top not in number:
            number[top] = len(sizes)
            sizes.append(0)
        part = number[top]
        labels[run_row[run], run_from[run]:run_to[run]] = part
        sizes[part] += run_to[run] - run_from[run]
    return labels, sizes


def _fb_background(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """(background h x w x 3 as doubles, noise): the robust quadratic background on the edge band; each round's weights
    are the exact least-squares solution (_solve), then doubles."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    u, v = 2 * xx - w, 2 * yy - h
    terms = (np.ones_like(u), u, v, u * u, v * v, u * v)
    band = _fb_ring(h, w, FB_BAND)
    columns = [term[band] for term in terms]
    values = rgb[band].astype(np.int64)
    keep = np.ones(len(values), bool)
    err = np.zeros(len(values))
    plane = np.zeros(rgb.shape, float)
    for _ in range(FB_ROUNDS):
        kept = [column[keep] for column in columns]
        normal = [[int((p * q).sum()) for q in kept] for p in kept]
        solved = _solve(normal, [[int((p * values[keep, c]).sum()) for p in kept] for c in range(3)])
        for c in range(3):
            weights = [0.0] * len(terms) if solved is None else [float(x) for x in solved[c]]
            surface = np.zeros((h, w))
            for weight, term in zip(weights, terms, strict=True):
                surface = surface + weight * term
            plane[..., c] = surface
        err = np.abs(plane[band] - values).max(axis=1)
        keep = err <= max(FB_KEEP_FLOOR, FB_KEEP_TIMES * float(np.median(err[keep])))
    return plane, float(np.median(err[keep]))


def fallback_mask(image: bytes) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """The photo-fit mask: (mask or None, the 512-px photo as int64 RGB, diagnostics with the reason)."""
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > MAX_PHOTO_PIXELS:
            return None, None, {"reason": "photo size"}
        photo = opened.convert("RGB")
    scale = FB_SIDE / max(photo.size)
    size = (max(FB_MIN_SIDE, round(photo.width * scale)), max(FB_MIN_SIDE, round(photo.height * scale)))
    rgb = np.asarray(photo.resize(size, Image.Resampling.BOX)).astype(np.int64)
    h, w = rgb.shape[:2]
    plane, noise = _fb_background(rgb)
    diff = np.abs(rgb - plane).max(axis=-1)
    light = rgb.sum(axis=-1) / 3
    base = plane.sum(axis=-1) / 3
    tint = np.abs((rgb - light[..., None]) - (plane - base[..., None])).max(axis=-1)
    soft = np.asarray(Image.fromarray(rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(FB_BLUR))).astype(np.int32)
    across = np.zeros((h, w), np.int32)
    down = np.zeros((h, w), np.int32)
    across[:, 1:-1] = np.abs(soft[:, 2:] - soft[:, :-2]).max(axis=-1)
    down[1:-1, :] = np.abs(soft[2:, :] - soft[:-2, :]).max(axis=-1)
    change = np.maximum(across, down) / 2
    edge = max(FB_EDGE_FLOOR, FB_EDGE_TIMES * max(noise, 1.0))
    near = diff <= max(FB_NEAR_FLOOR, FB_NEAR_TIMES * noise)
    shade = (light < base) & (light > FB_SHADE_FLOOR * base) & (tint <= FB_SHADE_TINT)
    groundlike = near | shade
    walls = _fb_rank(change >= FB_WALL * edge, True)
    labels, _ = _fb_parts((change < edge) & groundlike & ~walls)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, touching[touching > 0])
    ground = (_fb_rank(ground, True) & groundlike & (change < FB_WALL * edge)) | ground
    labels, sizes = _fb_parts(_fb_rank(_fb_rank(~ground, True), False))
    diag = {"size": [w, h], "noise": round(noise, 4), "edge": round(edge, 4)}
    if len(sizes) <= 1:
        diag["reason"] = "no object part"
        return None, rgb, diag
    big = max(sizes[1:])
    kept = [i for i in range(1, len(sizes)) if FB_PART * sizes[i] >= big]
    mask = np.isin(labels, kept)
    rim = float(mask[_fb_ring(h, w, FB_RIM)].mean())
    count = int(mask.sum())
    diag.update(parts=len(kept), area=round(count / mask.size, 5), rim=round(rim, 5))
    if count < FB_MIN_PIXELS or rim > FB_MAX_RIM:
        diag["reason"] = "small mask" if count < FB_MIN_PIXELS else "mask on the rim"
        return None, rgb, diag
    diag["reason"] = "ok"
    return mask, rgb, diag


def fallback_frame(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The photo-fit frame of a mask on its int64 RGB image: (silhouette, dark samples) or None under FB_FRAME_MIN pixels."""
    n = int(mask.sum())
    if n < FB_FRAME_MIN:
        return None
    ys, xs = np.nonzero(mask)
    cx, cy = int(xs.sum()) / n, int(ys.sum()) / n
    step = float(np.sqrt(n / (FB_SHARE * FRAME * FRAME)))
    offsets = (np.arange(FRAME) + 0.5 - FRAME / 2) * step
    cols = np.floor(cx + 0.5 + offsets).astype(int)
    rows = np.floor(cy + 0.5 + offsets).astype(int)
    inside = ((cols >= 0) & (cols < mask.shape[1]))[None, :] & ((rows >= 0) & (rows < mask.shape[0]))[:, None]
    at_row = np.clip(rows, 0, mask.shape[0] - 1)[:, None]
    at_col = np.clip(cols, 0, mask.shape[1] - 1)[None, :]
    sil = mask[at_row, at_col] & inside
    sums = rgb[at_row, at_col].sum(axis=-1)
    dark = sil & (sums < np.median(sums[sil])) if sil.any() else sil
    return sil, dark


def _fb_iou(a: np.ndarray, b: np.ndarray) -> float:
    either = int((a | b).sum())
    return int((a & b).sum()) / either if either else 0.0


def probe_low(png: bytes) -> bool | None:
    """The probe render read: True for the cube (low), False for the slab, None when it shows nothing."""
    ys, xs = np.nonzero((tiles(png, 1, WORK, 0)[0] < OBJECT_LEVEL).any(axis=2))
    if ys.size == 0:
        return None
    return 2 * (int(ys.max() - ys.min()) + 1) > int(xs.max() - xs.min()) + 1
