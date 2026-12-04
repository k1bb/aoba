#!/usr/bin/env python3
"""Generate pure flat-vector SCVT Voronoi AOBA icon (SVG + 512px PNG) with 'A' tile selection.

Constructs a level-2 Spherical Centroidal Voronoi Tessellation (SCVT) oriented so one
equilateral icosahedral triangular face faces directly forward with its vertex up.
Voronoi cells use continuous upper-left Lambertian spherical shading: deep ocean sapphire
to cerulean for ocean cells, and 11 bilaterally symmetric central cells forming a crisp
capital 'A' that alternates between vegetated emerald-green and bare-land ochre-sand
in animated SVG and AOBA Studio Canvas views.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import zlib

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Continuous directional shading stops (RGB 0..255) — Plan 1 refined palette
_OCEAN_STOPS = ((11, 29, 58), (22, 65, 118), (38, 112, 174), (72, 162, 214))
_GREEN_STOPS = ((14, 96, 76), (22, 152, 112), (46, 200, 144), (112, 234, 180))
_BARE_STOPS = ((114, 78, 44), (168, 122, 72), (212, 166, 108), (238, 206, 156))

_LIGHT_RAW = (-0.42, 0.52, 0.74)
_LIGHT_LEN = math.sqrt(sum(c * c for c in _LIGHT_RAW))
_LIGHT_DIR = tuple(c / _LIGHT_LEN for c in _LIGHT_RAW)


def _norm3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l)


def _sub3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _lerp_rgb(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _multi_lerp_rgb(
    stops: tuple[tuple[int, int, int], ...], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    n = len(stops) - 1
    u = t * n
    i = min(int(u), n - 1)
    return _lerp_rgb(stops[i], stops[i + 1], u - i)


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _upright_icosahedral_basis() -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return orthonormal basis `(ex, ey, ez)` centering upright face `[v2, v3, v4]`."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    v2 = _norm3((-1.0, -phi, 0.0))
    v3 = _norm3((1.0, -phi, 0.0))
    v4 = _norm3((0.0, -1.0, phi))

    ez = _norm3(_add3(_add3(v2, v3), v4))
    d4 = _dot3(v4, ez)
    ey = _norm3((v4[0] - d4 * ez[0], v4[1] - d4 * ez[1], v4[2] - d4 * ez[2]))
    ex = _norm3(_cross3(ey, ez))
    return ex, ey, ez


def is_a_letter_cell(x: float, y: float, z: float, glevel: int = 2) -> bool:
    """Return True iff cell center `(x, y, z)` in upright-face frame belongs to letter 'A'."""
    if glevel == 2:
        if z < 0.70:
            return False
        ax = abs(x)
        return (
            (ax < 0.05 and 0.52 < y < 0.70)
            or (0.08 < ax < 0.22 and 0.34 < y < 0.50)
            or (0.24 < ax < 0.38 and 0.10 < y < 0.26)
            or (ax < 0.50 and -0.16 < y < 0.00)
            or (0.46 < ax < 0.60 and -0.38 < y < -0.22)
        )
    if z <= 0.30 or y > 0.64 or y < -0.45:
        return False
    gx = abs(x) / z
    gy = y / z
    t = (0.78 - gy) / (0.78 - (-0.68))
    outer_hw = 0.13 + 0.76 * t
    inner_hw = max(0.0, outer_hw - 0.34)
    if gy >= 0.44:
        return gx <= outer_hw
    if -0.27 <= gy <= -0.04 and gx <= outer_hw:
        return True
    return inner_hw <= gx <= outer_hw


def _build_icosa_voronoi_pure(
    glevel: int = 2, lloyd_iters: int = 10
) -> list[tuple[float, float, float, list[tuple[float, float]]]]:
    """Pure-Python exact Lloyd-relaxed icosahedral SCVT Voronoi mesh in upright basis."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = [
        _norm3(v)
        for v in (
            (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
            (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
            (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
        )
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(glevel):
        mid_cache: dict[tuple[int, int], int] = {}
        new_faces: list[tuple[int, int, int]] = []

        def _mid(i: int, j: int) -> int:
            k = (i, j) if i < j else (j, i)
            if k not in mid_cache:
                mid_cache[k] = len(verts)
                verts.append(_norm3(_add3(verts[i], verts[j])))
            return mid_cache[k]

        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    v2f: list[list[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(faces):
        v2f[a].append(fi)
        v2f[b].append(fi)
        v2f[c].append(fi)

    for _ in range(lloyd_iters):
        cc: list[tuple[float, float, float]] = []
        for a, b, c in faces:
            va, vb, vc = verts[a], verts[b], verts[c]
            n = _cross3(_sub3(vb, va), _sub3(vc, va))
            if _dot3(n, va) < 0.0:
                n = (-n[0], -n[1], -n[2])
            cc.append(_norm3(n))
        verts = [
            _norm3((
                sum(cc[fi][0] for fi in v2f[vi]),
                sum(cc[fi][1] for fi in v2f[vi]),
                sum(cc[fi][2] for fi in v2f[vi]),
            ))
            for vi in range(len(verts))
        ]

    cc = []
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        n = _cross3(_sub3(vb, va), _sub3(vc, va))
        if _dot3(n, va) < 0.0:
            n = (-n[0], -n[1], -n[2])
        cc.append(_norm3(n))

    ex, ey, ez = _upright_icosahedral_basis()
    raw_cells: list[tuple[float, float, float, list[tuple[float, float]]]] = []
    for vi, vc in enumerate(verts):
        cx, cy, cz = _dot3(vc, ex), _dot3(vc, ey), _dot3(vc, ez)
        if cz < -0.06:
            continue
        ref = (0.0, 0.0, 1.0) if abs(vc[2]) < 0.9 else (1.0, 0.0, 0.0)
        t1 = _norm3(_cross3(ref, vc))
        t2 = _cross3(vc, t1)
        poly = sorted(
            ((math.atan2(_dot3(cc[fi], t2), _dot3(cc[fi], t1)), cc[fi]) for fi in v2f[vi]),
            key=lambda item: item[0],
        )
        pts = [(_dot3(p, ex), _dot3(p, ey)) for _, p in poly]
        raw_cells.append((cx, cy, cz, pts))
    raw_cells.sort(key=lambda item: item[2])
    return raw_cells


def build_voronoi_a_geometry(glevel: int = 2) -> list[dict]:
    """Return sorted visible Voronoi cell descriptors with continuous directional colors."""
    raw_cells: list[tuple[float, float, float, list[tuple[float, float]]]] = []
    try:
        import numpy as np  # type: ignore
        from build_scvt_preview_cache import _extract_voronoi_preview_level  # noqa: E402

        d = _extract_voronoi_preview_level(glevel)
        xyz_c = d[f"g{glevel}_xyz_cell"].astype(np.float64) / 32767.0
        xyz_v = d[f"g{glevel}_xyz_vert"].astype(np.float64) / 32767.0
        voc = d[f"g{glevel}_verts_on_cell"]
        nvoc = d[f"g{glevel}_n_verts_on_cell"]

        ex_t, ey_t, ez_t = _upright_icosahedral_basis()
        ex = np.array(ex_t, dtype=np.float64)
        ey = np.array(ey_t, dtype=np.float64)
        ez = np.array(ez_t, dtype=np.float64)
        cx_a = xyz_c @ ex
        cy_a = xyz_c @ ey
        cz_a = xyz_c @ ez
        vx_a = xyz_v @ ex
        vy_a = xyz_v @ ey
        for i in np.argsort(cz_a):
            if float(cz_a[i]) < -0.06:
                continue
            nv = int(nvoc[i])
            vids = voc[i, :nv]
            pts = [(float(vx_a[vids[k]]), float(vy_a[vids[k]])) for k in range(nv)]
            raw_cells.append((float(cx_a[i]), float(cy_a[i]), float(cz_a[i]), pts))
    except Exception:
        raw_cells = _build_icosa_voronoi_pure(glevel=glevel, lloyd_iters=10)

    gcx, gcy, gr = 256.0, 256.0, 196.0
    cells: list[dict] = []
    a_waves: list[float] = []

    for cx, cy, cz, pts in raw_cells:
        a_flag = is_a_letter_cell(cx, cy, cz, glevel=glevel)
        ndotl = max(0.0, _dot3((cx, cy, cz), _LIGHT_DIR))
        shade_val = 0.15 + 0.85 * (ndotl ** 0.85)
        shade_idx = 0 if cz > 0.72 else (1 if cz > 0.42 else 2)
        if a_flag:
            col_main = _rgb_hex(_multi_lerp_rgb(_GREEN_STOPS, shade_val))
            col_bare = _rgb_hex(_multi_lerp_rgb(_BARE_STOPS, shade_val))
        else:
            col_main = _rgb_hex(_multi_lerp_rgb(_OCEAN_STOPS, shade_val))
            col_bare = col_main
        raw_wave = 0.5 + 0.55 * cx - 0.55 * cy
        if a_flag:
            a_waves.append(raw_wave)
        cells.append({
            "pts": [(round(gcx + gr * x, 2), round(gcy - gr * y, 2)) for x, y in pts],
            "cx": round(gcx + gr * cx, 2),
            "cy": round(gcy - gr * cy, 2),
            "is_a": bool(a_flag),
            "shade": int(shade_idx),
            "wave": raw_wave,
            "col_main": col_main,
            "col_bare": col_bare,
            "math_pts": [(gcx + gr * x, gcy + gr * y) for x, y in pts],
        })

    # Normalize diagonal wave strictly across the 'A' cells to [0, 1] for crisp sweep
    w_min = min(a_waves) if a_waves else 0.0
    w_span = max((max(a_waves) - w_min) if a_waves else 1.0, 1e-6)
    for c in cells:
        c["wave"] = round(max(0.0, min(1.0, (c["wave"] - w_min) / w_span)), 4)
    return cells


def write_svg(cells: list[dict], out_svg: Path) -> None:
    """Write pure-vector SVG where only the 'A' cells flip between green vegetation & bare land."""
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">',
        '  <defs>',
        '    <clipPath id="globeClip"><circle cx="256" cy="256" r="196"/></clipPath>',
        '    <radialGradient id="sqBg" cx="35%" cy="28%" r="78%">',
        '      <stop offset="0%" stop-color="#132238"/>',
        '      <stop offset="100%" stop-color="#070e1a"/>',
        '    </radialGradient>',
        '    <linearGradient id="atmoRim" x1="15%" y1="10%" x2="85%" y2="90%">',
        '      <stop offset="0%" stop-color="#93e5ff" stop-opacity="0.95"/>',
        '      <stop offset="50%" stop-color="#38bdf8" stop-opacity="0.40"/>',
        '      <stop offset="100%" stop-color="#0f294a" stop-opacity="0.15"/>',
        '    </linearGradient>',
        '    <style>',
        '      .othello-tile {',
        '        transform-box: fill-box;',
        '        transform-origin: center;',
        '      }',
    ]
    a_idx = 0
    for c in cells:
        if not c["is_a"]:
            continue
        g_col, b_col = c["col_main"], c["col_bare"]
        lines.extend([
            f'      .ot-a-{a_idx} {{ animation: flip_a_{a_idx} 9.8s ease-in-out infinite; }}',
            f'      @keyframes flip_a_{a_idx} {{',
            f'        0%, 34%   {{ transform: rotate(-32deg) scaleX(1) rotate(32deg); fill: {g_col}; }}',
            f'        38%       {{ transform: rotate(-32deg) scaleX(0.06) rotate(32deg); fill: {g_col}; }}',
            f'        38.1%     {{ transform: rotate(-32deg) scaleX(0.06) rotate(32deg); fill: {b_col}; }}',
            f'        43%, 72%  {{ transform: rotate(-32deg) scaleX(1) rotate(32deg); fill: {b_col}; }}',
            f'        76%       {{ transform: rotate(-32deg) scaleX(0.06) rotate(32deg); fill: {b_col}; }}',
            f'        76.1%     {{ transform: rotate(-32deg) scaleX(0.06) rotate(32deg); fill: {g_col}; }}',
            f'        81%, 100% {{ transform: rotate(-32deg) scaleX(1) rotate(32deg); fill: {g_col}; }}',
            '      }',
        ])
        a_idx += 1

    lines.extend([
        '    </style>',
        '  </defs>',
        '  <rect x="16" y="16" width="480" height="480" rx="112" ry="112" fill="url(#sqBg)" stroke="#1e324d" stroke-width="2.2"/>',
        '  <g clip-path="url(#globeClip)">',
        '    <circle cx="256" cy="256" r="196" fill="#070e1a"/>',
    ])

    a_idx = 0
    for c in cells:
        pts_str = " ".join(f"{x},{y}" for x, y in c["pts"])
        if c["is_a"]:
            delay = round(c["wave"] * 1.15, 3)
            lines.append(
                f'    <polygon class="othello-tile ot-a-{a_idx}" points="{pts_str}" '
                f'fill="{c["col_main"]}" stroke="#070e1a" stroke-width="4.2" '
                f'stroke-linejoin="round" style="animation-delay:{delay}s;"/>'
            )
            a_idx += 1
        else:
            lines.append(
                f'    <polygon points="{pts_str}" fill="{c["col_main"]}" '
                f'stroke="#070e1a" stroke-width="4.2" stroke-linejoin="round"/>'
            )

    lines.extend([
        '  </g>',
        '  <circle cx="256" cy="256" r="196" fill="none" stroke="url(#atmoRim)" stroke-width="2.6"/>',
        '</svg>',
    ])
    out_svg.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))


def _write_png_stdlib(cells: list[dict], out_png: Path, size_px: int = 512) -> None:
    """Zero-dependency 2x2 supersampled anti-aliased RGBA PNG renderer (fallback if matplotlib absent)."""
    w = h = size_px
    scale = size_px / 512.0
    gcx = gcy = 256.0
    gr = 196.0
    half_gap = 2.1  # matches stroke-width="4.2"

    # Precompute convex cell half-planes (inward-offset by half_gap)
    poly_data = []
    for c in cells:
        pts = c["pts"]
        n = len(pts)
        cx, cy = c["cx"], c["cy"]
        edges = []
        minx = min(p[0] for p in pts) - 1.0
        maxx = max(p[0] for p in pts) + 1.0
        miny = min(p[1] for p in pts) - 1.0
        maxy = max(p[1] for p in pts) + 1.0
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            ex, ey = x1 - x0, y1 - y0
            el = math.hypot(ex, ey) or 1.0
            nx, ny = -ey / el, ex / el
            if nx * (cx - x0) + ny * (cy - y0) < 0.0:
                nx, ny = -nx, -ny
            edges.append((x0, y0, nx, ny))
        poly_data.append((minx, maxx, miny, maxy, edges, _hex_to_rgb(c["col_main"])))

    def _sdf_round_rect(x: float, y: float) -> float:
        # Rect [16, 496] x [16, 496], rx=112
        qx = abs(x - 256.0) - (240.0 - 112.0)
        qy = abs(y - 256.0) - (240.0 - 112.0)
        return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - 112.0

    def _sample(x: float, y: float) -> tuple[float, float, float, float]:
        sd = _sdf_round_rect(x, y)
        if sd > 1.1:
            return (0.0, 0.0, 0.0, 0.0)
        # Squircle radial bg (#132238 -> #070e1a)
        bg_d = min(1.0, math.hypot(x - 184.0, y - 150.0) / 374.0)
        br = 19.0 + (7.0 - 19.0) * bg_d
        bg = 34.0 + (14.0 - 34.0) * bg_d
        bb = 56.0 + (26.0 - 56.0) * bg_d
        if -1.2 <= sd <= 1.1:
            # Subtle border #1e324d
            br, bg, bb = 30.0, 50.0, 77.0
        alpha = max(0.0, min(1.0, 0.5 - sd))
        if alpha <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)

        dx, dy = x - gcx, y - gcy
        dist = math.hypot(dx, dy)
        r, g, b = br, bg, bb
        if dist < gr:
            r, g, b = 7.0, 14.0, 26.0
            for minx, maxx, miny, maxy, edges, rgb in poly_data:
                if x < minx or x > maxx or y < miny or y > maxy:
                    continue
                inside = True
                for x0, y0, nx, ny in edges:
                    if (x - x0) * nx + (y - y0) * ny < half_gap:
                        inside = False
                        break
                if inside:
                    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
                    break
        # Directional atmospheric rim stroke (r=196, half-width=1.4)
        rim_d = abs(dist - gr)
        if rim_d < 1.6:
            t_rim = max(0.0, min(1.0, ((x - 76.0) + (y - 51.0)) / 780.0))
            if t_rim < 0.5:
                u = t_rim * 2.0
                rr, rg, rb, ra = (
                    147 + (56 - 147) * u,
                    229 + (189 - 229) * u,
                    255 + (248 - 255) * u,
                    0.95 + (0.40 - 0.95) * u,
                )
            else:
                u = (t_rim - 0.5) * 2.0
                rr, rg, rb, ra = (
                    56 + (15 - 56) * u,
                    189 + (41 - 189) * u,
                    248 + (74 - 248) * u,
                    0.40 + (0.15 - 0.40) * u,
                )
            cov = max(0.0, min(1.0, 1.4 - rim_d)) * ra
            r = r * (1.0 - cov) + rr * cov
            g = g * (1.0 - cov) + rg * cov
            b = b * (1.0 - cov) + rb * cov
        return (r, g, b, alpha)

    offsets = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
    raw_rows = bytearray()
    inv_s = 1.0 / scale
    for py in range(h):
        raw_rows.append(0)
        for px in range(w):
            sr = sg = sb = sa = 0.0
            for ox, oy in offsets:
                r, g, b, a = _sample((px + ox) * inv_s, (py + oy) * inv_s)
                sr += r * a
                sg += g * a
                sb += b * a
                sa += a
            if sa > 1e-6:
                raw_rows.append(int(round(sr / sa)))
                raw_rows.append(int(round(sg / sa)))
                raw_rows.append(int(round(sb / sa)))
                raw_rows.append(int(round(255.0 * sa * 0.25)))
            else:
                raw_rows.extend((0, 0, 0, 0))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + _chunk(b"IEND", b"")
    out_png.write_bytes(png)


def write_png(cells: list[dict], out_png: Path, size_px: int = 512) -> None:
    """Render high-precision anti-aliased 512x512 flat-vector PNG from the exact same Voronoi cells."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, FancyBboxPatch, Polygon as MplPolygon
        from PIL import Image

        fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=200)
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        ax.set_xlim(0, 512)
        ax.set_ylim(0, 512)
        ax.set_aspect("equal")
        ax.axis("off")

        ax.add_patch(
            FancyBboxPatch(
                (16, 16), 480, 480,
                boxstyle="round,pad=0,rounding_size=112",
                facecolor="#0c1829", edgecolor="#1e324d", linewidth=2.2,
            )
        )

        gcx, gcy, gr = 256.0, 256.0, 196.0
        clip = Circle((gcx, gcy), gr, transform=ax.transData)
        ax.add_patch(Circle((gcx, gcy), gr, facecolor="#070e1a", edgecolor="none"))

        for c in cells:
            poly = MplPolygon(
                c["math_pts"],
                closed=True,
                facecolor=c["col_main"],
                edgecolor="#070e1a",
                linewidth=3.4,
                joinstyle="round",
            )
            poly.set_clip_path(clip)
            ax.add_patch(poly)

        ax.add_patch(Circle((gcx, gcy), gr, facecolor="none", edgecolor="#5cc8f8", linewidth=2.4))
        fig.savefig(out_png, transparent=True, bbox_inches="tight", pad_inches=0, dpi=200)
        plt.close(fig)
        Image.open(out_png).resize((size_px, size_px), Image.LANCZOS).save(out_png)
    except Exception:
        _write_png_stdlib(cells, out_png, size_px=size_px)


def export_gui_icon_json(cells: list[dict]) -> str:
    """Return compact JSON payload for real-time green/bare 'A' Othello-flipping Canvas 2D icon."""
    compact = [
        [c["cx"], c["cy"], 1 if c["is_a"] else 0, c["shade"], c["wave"],
         [coord for pt in c["pts"] for coord in pt], c["col_main"], c["col_bare"]]
        for c in cells
    ]
    return json.dumps(compact, separators=(",", ":"))


def main() -> None:
    cells = build_voronoi_a_geometry(glevel=2)
    out_dir = _REPO_ROOT / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_svg = out_dir / "aoba_icon.svg"
    out_png = out_dir / "aoba_icon.png"
    write_svg(cells, out_svg)
    write_png(cells, out_png, size_px=512)
    n_a = sum(1 for c in cells if c["is_a"])
    print(f"Generated {out_svg} and {out_png} ({len(cells)} front cells, {n_a} green/bare 'A' cells)")


if __name__ == "__main__":
    main()
