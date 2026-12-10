"""Mechanical fixes of a model-written module before its first render: three rule breaks the static checks reject and that
need no model call to mend.

1. Edit marker lines. A line holding only a SEARCH/REPLACE marker (`<<<<<<< SEARCH`, `=======`, `>>>>>>> REPLACE`, 5 to 9
   marks) that an edit left in the code is removed. The result is kept only if it still scans and its brackets still
   balance; the renderer's own checks then decide, as for any module.
2. A forbidden identifier that the module declares itself (`const window = ...`, a parameter, a function name) is
   renamed to `<name>_` (or the first free `<name>_<n>`) wherever it is a name. Property names (`x.window`) and object
   keys (`{ window: 1 }`) are left alone. Nothing is renamed when an occurrence is ambiguous (a shorthand property, a
   destructured key, a getter or setter, a method name) or when the module only reads the global.
3. `THREE.<X>` where X is not an allowed THREE member, when every use of it in the module is a truth test (an `if` or
   `while` condition made of `!`, `&&` and `||`, the test of `?:`, the operand of `!`, a statement `THREE.X && ...`),
   becomes `false`: the guarded code is skipped, as THREE offers no such member. Any other use leaves it as it is.

The work is token-level (powfix's scanner): strings, template literals, comments and regular expressions are never
changed, and a module none of the three applies to comes back byte-identical. Any failure returns the module unchanged.
"""
from __future__ import annotations

import re

from .powfix import _tokens

# render-service validator: identifiers.js FORBIDDEN_IDENTIFIERS and threeAllowlist.js THREE_ALLOWED
FORBIDDEN = frozenset((
    "Atomics", "Date", "FinalizationRegistry", "Function", "HTMLCanvasElement", "OffscreenCanvas", "Proxy", "Reflect",
    "SharedArrayBuffer", "WeakRef", "WebSocket", "Worker", "XMLHttpRequest", "crypto", "document", "eval", "fetch",
    "global", "globalThis", "indexedDB", "localStorage", "module", "navigator", "performance", "process",
    "queueMicrotask", "require", "self", "sessionStorage", "setImmediate", "setInterval", "setTimeout", "window"))
THREE_ALLOWED = frozenset((
    "AdditiveBlending", "ArcCurve", "BackSide", "Box2", "Box3", "BoxGeometry", "BufferAttribute", "BufferGeometry",
    "CapsuleGeometry", "CatmullRomCurve3", "CircleGeometry", "ClampToEdgeWrapping", "Color", "ConeGeometry",
    "CubicBezierCurve", "CubicBezierCurve3", "Curve", "CurvePath", "CylinderGeometry", "Cylindrical", "DataTexture",
    "DodecahedronGeometry", "DoubleSide", "DynamicDrawUsage", "EdgesGeometry", "EllipseCurve", "Euler", "ExtrudeGeometry",
    "Float32BufferAttribute", "FloatType", "FrontSide", "Group", "HalfFloatType", "IcosahedronGeometry", "InstancedMesh",
    "Int16BufferAttribute", "Int32BufferAttribute", "Int8BufferAttribute", "InterleavedBuffer",
    "InterleavedBufferAttribute", "LatheGeometry", "Line", "Line3", "LineBasicMaterial", "LineCurve", "LineCurve3",
    "LineDashedMaterial", "LineSegments", "LinearFilter", "LinearMipmapLinearFilter", "LinearMipmapNearestFilter",
    "LinearSRGBColorSpace", "LuminanceFormat", "MathUtils", "Matrix3", "Matrix4", "Mesh", "MeshBasicMaterial",
    "MeshPhysicalMaterial", "MeshStandardMaterial", "MirroredRepeatWrapping", "MultiplyBlending", "NearestFilter",
    "NearestMipmapLinearFilter", "NearestMipmapNearestFilter", "NoBlending", "NoColorSpace", "NormalBlending", "Object3D",
    "OctahedronGeometry", "Path", "Plane", "PlaneGeometry", "Points", "PointsMaterial", "PolyhedronGeometry",
    "QuadraticBezierCurve", "QuadraticBezierCurve3", "Quaternion", "RGBAFormat", "RGBFormat", "RGFormat", "Ray",
    "RedFormat", "RepeatWrapping", "RingGeometry", "SRGBColorSpace", "Shape", "ShapeGeometry", "Sphere", "SphereGeometry",
    "Spherical", "SplineCurve", "StaticDrawUsage", "StreamDrawUsage", "SubtractiveBlending", "TetrahedronGeometry",
    "TorusGeometry", "TorusKnotGeometry", "Triangle", "TubeGeometry", "Uint16BufferAttribute", "Uint32BufferAttribute",
    "Uint8BufferAttribute", "UnsignedByteType", "Vector2", "Vector3", "Vector4", "WireframeGeometry"))

_MARKER_LINE = re.compile(r"^[ \t]*(?:<{5,9}(?:[ \t]*SEARCH)?|={5,9}|>{5,9}(?:[ \t]*REPLACE)?)[ \t]*\r?$", re.M)
_FORBIDDEN_WORD = re.compile(r"(?<![\w$])(?:" + "|".join(sorted(FORBIDDEN)) + r")(?![\w$])")
_THREE_MEMBER = re.compile(r"(?<![\w$.])THREE\s*\.\s*([A-Za-z_$][\w$]*)")
_OPEN = {"(": ")", "[": "]", "{": "}", "?.(": ")", "?.[": "]"}
_CLOSE = {")", "]", "}"}
_DECLARE = {"const", "let", "var", "function", "class"}
_ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "**=", "<<=", ">>=", ">>>=", "&=", "|=", "^=", "&&=", "||=", "??="}


def fix_module(source: str) -> str:
    """The module with the three fixes above applied where they apply; the module unchanged on any doubt or failure."""
    try:
        out = _strip_markers(source)
        out = _rename_forbidden(out)
        out = _false_guards(out)
        return out if out == source or _tokens(out) is not None else source
    except Exception:  # noqa: BLE001  a fix must never cost a module
        return source


# ---------------------------------------------------------------- scanning helpers
def _text(src: str, tok: tuple[str, int, int]) -> str:
    return src[tok[1]:tok[2]]


def _partners(src: str, toks: list) -> dict[int, int] | None:
    """Matching bracket index for every bracket token (both directions); None when the brackets do not balance."""
    stack: list[int] = []
    match: dict[int, int] = {}
    for k, tok in enumerate(toks):
        if tok[0] != "p":
            continue
        t = _text(src, tok)
        if t in _OPEN:
            stack.append(k)
        elif t in _CLOSE:
            if not stack or _OPEN[_text(src, toks[stack[-1]])] != t:
                return None
            o = stack.pop()
            match[o], match[k] = k, o
    return match if not stack else None


def _enclosing(src: str, toks: list, k: int, match: dict[int, int]) -> int | None:
    """Index of the bracket that encloses token k, or None at the top level."""
    j = k - 1
    while j >= 0:
        t = _text(src, toks[j])
        if toks[j][0] == "p" and t in _CLOSE:
            j = match[j] - 1
            continue
        if toks[j][0] == "p" and t in _OPEN:
            return j
        j -= 1
    return None


# ---------------------------------------------------------------- 1. marker lines
def _strip_markers(src: str) -> str:
    lines = list(_MARKER_LINE.finditer(src))
    if not lines:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    starts = {}
    for k, tok in enumerate(toks):
        starts[tok[1]] = k
    drop = []
    for m in lines:
        a, b = m.start(), m.end()
        body_start = a + len(m.group(0)) - len(m.group(0).lstrip(" \t"))
        k = starts.get(body_start)
        if k is None:  # inside a string, template literal, comment or regular expression
            continue
        covered = body_start
        while k < len(toks) and toks[k][1] < b:
            if toks[k][0] not in ("p", "word") or toks[k][1] != covered:
                break
            covered = toks[k][2]
            while covered < b and src[covered] in " \t\r":
                covered += 1
            k += 1
        if covered >= b:
            drop.append((a, b + 1 if b < len(src) and src[b] == "\n" else b))
    if not drop:
        return src
    out, last = [], 0
    for a, b in drop:
        out += [src[last:a]]
        last = b
    stripped = "".join(out) + src[last:]
    toks = _tokens(stripped)
    return stripped if toks is not None and _partners(stripped, toks) is not None else src


# ---------------------------------------------------------------- 2. forbidden names the module declares
def _rename_forbidden(src: str) -> str:
    names = sorted({m.group(0) for m in _FORBIDDEN_WORD.finditer(src)})
    if not names:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    match = _partners(src, toks)
    if match is None:
        return src
    words = {_text(src, t) for t in toks if t[0] == "word"}
    has_class = "class" in words
    edits: list[tuple[int, int, str]] = []
    for name in names:
        spots = [k for k, t in enumerate(toks) if t[0] == "word" and _text(src, t) == name]
        renamed, declared, ambiguous = [], False, False
        for k in spots:
            prev = _text(src, toks[k - 1]) if k else ""
            nxt = _text(src, toks[k + 1]) if k + 1 < len(toks) else ""
            encl = _enclosing(src, toks, k, match)
            in_braces = encl is not None and _text(src, toks[encl]) == "{"
            if prev in (".", "?."):
                continue  # a property name
            if nxt == ":" and prev in ("{", ",") and in_braces:
                continue  # an object key (or a destructured key followed by its new name)
            prev2 = _text(src, toks[k - 2]) if k > 1 else ""
            if (prev in ("{", ",") and nxt in (",", "}") and in_braces) \
                    or (nxt == "(" and (prev in ("get", "set", "static", "async") or (prev == "*" and prev2 in ("{", "}", ";", ",")))) \
                    or (has_class and prev in ("{", "}", ";") and nxt == "("):
                ambiguous = True
                break
            renamed.append(k)
            declared = declared or _binds(src, toks, k, match, encl)
        if ambiguous or not declared or not renamed:
            continue
        new = name + "_"
        n = 2
        while new in words:
            new, n = f"{name}_{n}", n + 1
        words.add(new)
        edits += [(toks[k][1], toks[k][2], new) for k in renamed]
    if not edits:
        return src
    out, last = [], 0
    for a, b, new in sorted(edits):
        out += [src[last:a], new]
        last = b
    return "".join(out) + src[last:]


def _binds(src: str, toks: list, k: int, match: dict[int, int], encl: int | None) -> bool:
    """Whether the name token k declares a binding: after const/let/var/function/class, an arrow parameter, a parameter of
    a function or catch clause, or a later name in a const/let/var list."""
    prev = _text(src, toks[k - 1]) if k else ""
    nxt = _text(src, toks[k + 1]) if k + 1 < len(toks) else ""
    if prev in _DECLARE or nxt == "=>":
        return True
    if encl is not None and _text(src, toks[encl]) == "(":
        close = match[encl]
        after = _text(src, toks[close + 1]) if close + 1 < len(toks) else ""
        before = _text(src, toks[encl - 1]) if encl else ""
        before2 = _text(src, toks[encl - 2]) if encl > 1 else ""
        if after == "=>" or before in ("function", "catch") or (toks[encl - 1][0] == "word" and before2 == "function"):
            return True
    if prev == ",":  # const a = 1, window = 2: back to the statement start at this depth
        j = k - 1
        while j >= 0:
            t = _text(src, toks[j])
            if toks[j][0] == "p" and t in _CLOSE:
                j = match[j] - 1
                continue
            if toks[j][0] == "p" and (t in _OPEN or t == ";"):
                break
            if toks[j][0] == "word" and t in ("const", "let", "var"):
                return True
            j -= 1
    return False


# ---------------------------------------------------------------- 3. guards on members THREE does not offer
def _false_guards(src: str) -> str:
    members = {m.group(1) for m in _THREE_MEMBER.finditer(src)} - THREE_ALLOWED
    if not members:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    match = _partners(src, toks)
    if match is None:
        return src
    by_member: dict[str, list[int]] = {}
    for k in range(len(toks) - 2):
        if toks[k][0] == "word" and _text(src, toks[k]) == "THREE" and _text(src, toks[k + 1]) == "." \
                and toks[k + 2][0] == "word" and _text(src, toks[k + 2]) in members:
            if k and _text(src, toks[k - 1]) in (".", "?."):
                continue
            by_member.setdefault(_text(src, toks[k + 2]), []).append(k)
    edits = []
    for spots in by_member.values():
        if spots and all(_is_guard(src, toks, k, match) for k in spots):
            edits += [(toks[k][1], toks[k + 2][2]) for k in spots]
    if not edits:
        return src
    out, last = [], 0
    for a, b in sorted(edits):
        out += [src[last:a], "false"]
        last = b
    return "".join(out) + src[last:]


def _is_guard(src: str, toks: list, k: int, match: dict[int, int]) -> bool:
    """Whether THREE.X at tokens k..k+2 is only checked for truth."""
    prev = _text(src, toks[k - 1]) if k else ";"
    nxt = _text(src, toks[k + 3]) if k + 3 < len(toks) else ";"
    if nxt in (".", "?.", "(", "[", "?.(", "?.[", "++", "--", "`") or nxt in _ASSIGN or toks[k + 3:k + 4] and toks[k + 3][0] in ("tmpl", "tmplh"):
        return False
    if prev == "!":
        return True  # !THREE.X: a boolean either way
    if nxt == "?" and prev in ("(", "=", "return", ",", ":", "?", "[", "{", ";", "}", "=>", "&&", "||"):
        return True  # the test of ?:
    if prev in (";", "{", "}") and nxt in ("&&", "||"):
        return True  # THREE.X && ...; as a statement: its value is dropped
    if prev not in ("(", "&&", "||") or nxt not in (")", "&&", "||"):
        return False
    encl = _enclosing(src, toks, k, match)
    if encl is None or _text(src, toks[encl]) != "(" or not encl or _text(src, toks[encl - 1]) not in ("if", "while"):
        return False
    j = encl + 1  # the condition, at its own depth: no assignment, ?? or comma that could pass the value on
    while j < match[encl]:
        t = _text(src, toks[j])
        if toks[j][0] == "p" and t in _OPEN:
            j = match[j] + 1
            continue
        if toks[j][0] == "p" and (t in _ASSIGN or t in ("??", ",")):
            return False
        j += 1
    return True
