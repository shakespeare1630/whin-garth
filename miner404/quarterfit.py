"""Pitch of the module chosen to ship, fitted at the front-left and front-right cameras: no model calls, renders and
arithmetic only. Pipeline.ship_pitch runs it only where tilt.pitch keeps the module unpitched.

tilt.pitch fits the module to the photo through a camera straight in front of it. The shipped module is also seen from the
front-left and the front-right (the FRONT_JUDGE azimuths 30 and 330), and a photo taken from a raised three-quarter position
matches the module best from there. This pass reads the photo fit at azimuths 0, 30 and 330 and, when one of the two side
azimuths fits best from a raised camera, pitches the whole object toward the cameras with tilt's own pitch statement
(tilt.pitched_source: one statement before the bake of the wrapper's generate(), so the bake folds the turn into the geometry
and the fit then centres the object, scales it uniformly and fills the unit box exactly as before).

Steps (pitch):
1. Photo mask: the photo box-resized as for tilt.fallback_mask (512-px long side, each side at least 64 px). Edges: the edge
   read of tilt.fallback_mask (0.8-px Gaussian blur; the largest channel change between the two neighbours across and down,
   halved); the edge level is max(EDGE_FLOOR, EDGE_TIMES x max(1, the median edge read on the 12-px border band)); pixels at
   that level or more, grown by one pixel (3 x 3), are walls. Ground = the 4-connected parts of the other pixels that reach
   the border, grown twice by one pixel into pixels under the edge level. The object is the rest, closed (3 x 3 grow, then
   shrink), keeping its 4-connected parts of at least 1/25 of the largest, united with tilt.fallback_mask's own mask when it
   has one. No mask below 400 pixels or on more than 15% of the 6-px rim. This mask also keeps a white or clear object whose
   colour the background model of tilt.fallback_mask takes for the ground.
2. Goal: tilt.fallback_frame of the photo on that mask (a frame centred on the mask's centroid that the mask fills to 18%,
   and its dark samples).
3. One white-background render of the module: 15 views at 256 px, azimuths 0, 30 and 330 x elevations 0, 10, 20, 30 and 40
   degrees above (renderer phi = -elevation), gap 0, neutral light.
4. Per azimuth, the score of each elevation: the view's object (a pixel with a channel under tilt.OBJECT_LEVEL) framed by
   tilt.fallback_frame, silhouette IoU + 1/2 dark IoU with the goal, rounded to 4 decimals; the best elevation (ties to the
   lower) fires when it is 10 or more and listed in tilt.PITCH, its silhouette IoU is at least 1/2 and its score is at least
   3/100 above elevation 0 of the same azimuth.
5. Among the firing azimuths, the one with the highest best score (ties: 0, then 30, then 330). The module is pitched only
   when that azimuth is 30 or 330 (azimuth 0 is the camera of tilt.pitch); pitch = tilt.PITCH of its best elevation (8, 15
   or 22 degrees).
6. Low: the far-camera front and side renders of tilt.pitch (tilt.SIZE_WHITE, tilt.SIZE_BLACK): the pitch is kept only for a
   low module, height <= tilt.LOW x max(width, depth).
7. Area: the pitched module rendered with the shipped-module check's own options (pipeline.FRONT_JUDGE): kept only if it
   renders and the mean silhouette area of those four views grows at most tilt.AREA_CAP (x1.20) over the module before.

At most 4 renders, never a model call. The photo mask and the fit use IEEE double arithmetic in a fixed order and Pillow's
box resize, Gaussian blur and 3 x 3 rank filters (numpy and Pillow are pinned in requirements.txt); the low and area checks
are exact. So every machine reaches the same decision from the same photo and render bytes and a replay repeats it. A
rejected render (pipeline.PatientRenderer's verdicts) or any failure of this module's own code returns the module as it was;
transport failures that a replay would not see (tilt.PASS_THROUGH) propagate exactly as from every other render of the
pipeline.
"""
from __future__ import annotations

import io
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter
from witness_client import RenderOptions, RenderRejected

from . import tilt

AZIMUTHS = (0.0, 30.0, 330.0)  # renderer theta: the judge's front, front-left and front-right cameras
SIDES = (30, 330)  # a best fit at one of these azimuths pitches the module
ELEVATIONS = (0, 10, 20, 30, 40)  # camera elevations above the object, degrees (renderer phi = -elevation); 0 first
EDGE_TIMES = 4  # edge level = max(EDGE_FLOOR, EDGE_TIMES x max(1, the median edge read on the border band))
EDGE_FLOOR = 3.0
VIEWS = RenderOptions(thetas=tuple(a for a in AZIMUTHS for _ in ELEVATIONS),
                      phis=tuple(-float(e) for _ in AZIMUTHS for e in ELEVATIONS), img_size=tilt.WORK, gap=0,
                      bg_color="ffffff", lighting="neutral")


def photo_mask(image: bytes) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Step 1: (mask or None, the 512-px photo as int64 RGB, diagnostics with the reason)."""
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > tilt.MAX_PHOTO_PIXELS:
            return None, None, {"reason": "photo size"}
        photo = opened.convert("RGB")
    scale = tilt.FB_SIDE / max(photo.size)
    size = (max(tilt.FB_MIN_SIDE, round(photo.width * scale)), max(tilt.FB_MIN_SIDE, round(photo.height * scale)))
    rgb = np.asarray(photo.resize(size, Image.Resampling.BOX)).astype(np.int64)
    h, w = rgb.shape[:2]
    soft = np.asarray(Image.fromarray(rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(tilt.FB_BLUR))).astype(np.int32)
    across = np.zeros((h, w), np.int32)
    down = np.zeros((h, w), np.int32)
    across[:, 1:-1] = np.abs(soft[:, 2:] - soft[:, :-2]).max(axis=-1)
    down[1:-1, :] = np.abs(soft[2:, :] - soft[:-2, :]).max(axis=-1)
    change = np.maximum(across, down) / 2
    border = float(np.median(change[tilt._fb_ring(h, w, tilt.FB_BAND)]))
    edge = max(EDGE_FLOOR, EDGE_TIMES * max(1.0, border))
    walls = tilt._fb_rank(change >= edge, True)
    labels, _ = tilt._fb_parts(~walls)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, touching[touching > 0])
    for _ in range(2):
        ground = (tilt._fb_rank(ground, True) & (change < edge)) | ground
    labels, sizes = tilt._fb_parts(tilt._fb_rank(tilt._fb_rank(~ground, True), False))
    diag = {"border": round(border, 3), "edge": round(edge, 3)}
    if len(sizes) <= 1:
        return None, rgb, {**diag, "reason": "no object part"}
    big = max(sizes[1:])
    mask = np.isin(labels, [i for i in range(1, len(sizes)) if tilt.FB_PART * sizes[i] >= big])
    own, _, _ = tilt.fallback_mask(image)
    if own is not None:
        mask = mask | own
    rim = float(mask[tilt._fb_ring(h, w, tilt.FB_RIM)].mean())
    count = int(mask.sum())
    diag.update(area=round(count / mask.size, 5), rim=round(rim, 5))
    if count < tilt.FB_MIN_PIXELS or rim > tilt.FB_MAX_RIM:
        return None, rgb, {**diag, "reason": "small mask" if count < tilt.FB_MIN_PIXELS else "mask on the rim"}
    return mask, rgb, {**diag, "reason": "ok"}


def side_fit(goal: tuple[np.ndarray, np.ndarray], png: bytes) -> dict[int, dict]:
    """Step 4 on the 15-view render of step 3: per azimuth (0, 30, 330) the scores by elevation, the best elevation, its
    silhouette IoU, the gain over elevation 0 of that azimuth and whether it fires."""
    views = tilt.tiles(png, len(AZIMUTHS) * len(ELEVATIONS), tilt.WORK, 0)
    out = {}
    for i, azimuth in enumerate(AZIMUTHS):
        scores, fits = {}, {}
        for j, elevation in enumerate(ELEVATIONS):
            view = views[i * len(ELEVATIONS) + j].astype(np.int64)
            framed = tilt.fallback_frame(view, (view < tilt.OBJECT_LEVEL).any(axis=-1))
            fit = tilt._fb_iou(framed[0], goal[0]) if framed is not None else 0.0
            inner = tilt._fb_iou(framed[1], goal[1]) if framed is not None else 0.0
            scores[elevation] = round(fit + tilt.FB_DARK * inner, tilt.FB_DIGITS)
            fits[elevation] = fit
        best = max(ELEVATIONS, key=lambda e: (scores[e], -e))  # ties go to the lower elevation
        gain = round(scores[best] - scores[0], tilt.FB_DIGITS)
        fires = (best >= tilt.MIN_ELEVATION and best in tilt.PITCH and fits[best] >= tilt.FB_FIT_MIN
                 and gain >= tilt.FB_GAIN_MIN)
        out[int(azimuth)] = {"scores": scores, "best": best, "fit": fits[best], "gain": gain, "fires": bool(fires)}
    return out


def pitch(render: tilt.Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
          info: dict | None = None) -> str:
    """The module to ship: `source` pitched toward the cameras when the rule above holds, else `source` unchanged. `front`
    is `source` rendered with `front_options` (the shipped-module check's render). Never raises, except the transport
    failures in tilt.PASS_THROUGH. `info` (optional) receives what was read and why."""
    info = {} if info is None else info
    try:
        return _pitch(render, image, source, front, front_options, info)
    except tilt.PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        info["outcome"] = "kept: render rejected"
        info["rejection"] = str(rejection)[:300]
        return source
    except Exception as error:  # noqa: BLE001  the pass only ever turns the module; it must never cost one
        info["outcome"] = f"kept: {type(error).__name__}"
        info["error"] = str(error)[:300]
        return source


def _pitch(render: tilt.Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    if tilt.pitched_source(source, 8) is None:
        info["outcome"] = "kept: no bake line"
        return source
    mask, rgb, diag = photo_mask(image)
    info["photo"] = diag
    if mask is None:
        info["outcome"] = "kept: no photo mask (" + diag["reason"] + ")"
        return source
    goal = tilt.fallback_frame(rgb, mask)
    if goal is None:
        info["outcome"] = "kept: no photo frame"
        return source
    fits = info["fits"] = side_fit(goal, render(source, VIEWS))
    firing = [azimuth for azimuth in (0, 30, 330) if fits[azimuth]["fires"]]
    if not firing:
        info["outcome"] = "kept: no azimuth fires"
        return source
    azimuth = info["azimuth"] = max(firing, key=lambda a: (fits[a]["scores"][fits[a]["best"]], -(0, 30, 330).index(a)))
    if azimuth not in SIDES:
        info["outcome"] = "kept: front fit"
        return source
    degrees = info["pitch"] = tilt.PITCH[fits[azimuth]["best"]]
    size_white = render(source, tilt.SIZE_WHITE)
    size_black = render(source, tilt.SIZE_BLACK)
    masks = [tilt.coverage(w, b)[0] for w, b in zip(tilt.tiles(size_white, 2, tilt.WORK, 0),
                                                     tilt.tiles(size_black, 2, tilt.WORK, 0), strict=True)]
    ratio = info["height_ratio"] = tilt.size_ratio(*masks)
    if ratio is None or ratio > tilt.LOW:
        info["outcome"] = "kept: not low"
        return source
    turned = tilt.pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = tilt.front_areas(front, count, front_options.img_size, front_options.gap)
    after = tilt.front_areas(render(turned, front_options), count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = info["area_ratio"] = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    if area > tilt.AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    info["outcome"] = "pitched"
    return turned
