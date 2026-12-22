#!/usr/bin/env python3
"""Procedural Pillow generator for 'Corgi Astronaut Slurping Ramen in Zero Gravity'.

Renders a richly shaded 1024x1024 PNG at 2x supersampling (2048x2048 -> LANCZOS).
Deterministic (fixed RNG seed), pure Pillow + Python stdlib.
"""

from __future__ import annotations

import math
import os
import random
from typing import Iterable, List, Sequence, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter

FINAL_SIZE = 1024
SCALE = 2
W = FINAL_SIZE * SCALE
H = FINAL_SIZE * SCALE

Color = Tuple[int, int, int]
ColorA = Tuple[int, int, int, int]
Pt = Tuple[float, float]


# ---------------------------------------------------------------------------
# Color & math helpers
# ---------------------------------------------------------------------------


def hex_rgb(h: str) -> Color:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(c: Color, a: int) -> ColorA:
    return (c[0], c[1], c[2], max(0, min(255, int(a))))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Sequence[float], c2: Sequence[float], t: float) -> ColorA:
    t = max(0.0, min(1.0, t))
    if len(c1) == 3:
        c1 = (c1[0], c1[1], c1[2], 255)
    if len(c2) == 3:
        c2 = (c2[0], c2[1], c2[2], 255)
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
        int(round(lerp(c1[3], c2[3], t))),
    )


def S(v: float) -> float:
    return v * SCALE


def SP(pts: Iterable[Pt]) -> List[Pt]:
    return [(x * SCALE, y * SCALE) for x, y in pts]


def rot_pt(pt: Pt, origin: Pt, deg: float) -> Pt:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = pt[0] - origin[0], pt[1] - origin[1]
    return origin[0] + dx * ca - dy * sa, origin[1] + dx * sa + dy * ca


def cubic_bezier(p0: Pt, p1: Pt, p2: Pt, p3: Pt, steps: int = 40) -> List[Pt]:
    out = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        out.append(
            (
                mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
                mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
            )
        )
    return out


def catmull_rom_chain(points: Sequence[Pt], samples_per_seg: int = 16) -> List[Pt]:
    if len(points) < 2:
        return list(points)
    pts = [points[0]] + list(points) + [points[-1]]
    out: List[Pt] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for j in range(samples_per_seg):
            t = j / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(points[-1])
    return out


def sample_polyline_normal(pts: Sequence[Pt], idx: int) -> Pt:
    i0 = max(0, idx - 1)
    i1 = min(len(pts) - 1, idx + 1)
    dx = pts[i1][0] - pts[i0][0]
    dy = pts[i1][1] - pts[i0][1]
    ln = math.hypot(dx, dy) or 1.0
    return (-dy / ln, dx / ln)


def stroke_variable_width(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Pt],
    w_start: float,
    w_end: float,
    fill: ColorA,
    w_mid: float | None = None,
) -> None:
    n = len(pts)
    if n < 2:
        return
    left: List[Pt] = []
    right: List[Pt] = []
    for i, (x, y) in enumerate(pts):
        t = i / (n - 1)
        if w_mid is not None:
            w = (1 - t) ** 2 * w_start + 2 * (1 - t) * t * w_mid + t**2 * w_end
        else:
            w = lerp(w_start, w_end, t)
        nx, ny = sample_polyline_normal(pts, i)
        hw = w * 0.5
        left.append((x + nx * hw, y + ny * hw))
        right.append((x - nx * hw, y - ny * hw))
    draw.polygon(left + list(reversed(right)), fill=fill)
    r0, r1 = w_start * 0.5, w_end * 0.5
    draw.ellipse((pts[0][0] - r0, pts[0][1] - r0, pts[0][0] + r0, pts[0][1] + r0), fill=fill)
    draw.ellipse((pts[-1][0] - r1, pts[-1][1] - r1, pts[-1][0] + r1, pts[-1][1] + r1), fill=fill)


# ---------------------------------------------------------------------------
# Fast LUT gradient generators (bbox-accelerated)
# ---------------------------------------------------------------------------


def _build_lut(stops: Sequence[Tuple[float, ColorA]]) -> List[ColorA]:
    lut: List[ColorA] = []
    for i in range(256):
        t = i / 255.0
        if t <= stops[0][0]:
            lut.append(stops[0][1])
            continue
        if t >= stops[-1][0]:
            lut.append(stops[-1][1])
            continue
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                lut.append(lerp_color(c0, c1, u))
                break
    return lut


def make_radial_gradient(
    size: Tuple[int, int],
    center: Pt,
    radius: float,
    stops: Sequence[Tuple[float, ColorA]],
    step: int = 3,
    clamp_edge: bool = True,
) -> Image.Image:
    """Fast smooth radial gradient RGBA image; computes only over the bounding box when edge alpha is 0."""
    iw, ih = size
    lut = _build_lut(stops)
    edge_col = lut[255]
    if edge_col[3] == 0 and clamp_edge:
        bx0 = max(0, int(math.floor(center[0] - radius - 2)))
        by0 = max(0, int(math.floor(center[1] - radius - 2)))
        bx1 = min(iw, int(math.ceil(center[0] + radius + 2)))
        by1 = min(ih, int(math.ceil(center[1] + radius + 2)))
    else:
        bx0, by0, bx1, by1 = 0, 0, iw, ih

    out = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 0 or bh <= 0:
        return out
    sw = max(1, bw // step)
    sh = max(1, bh // step)
    cx = (center[0] - bx0) / step
    cy = (center[1] - by0) / step
    inv_r = 1.0 / max(1.0, radius / step)
    buf = bytearray(sw * sh * 4)
    idx = 0
    for y in range(sh):
        dy = (y - cy) * inv_r
        dy2 = dy * dy
        for x in range(sw):
            dx = (x - cx) * inv_r
            li = int(math.sqrt(dx * dx + dy2) * 255.0)
            if li > 255:
                li = 255
            r, g, b, a = lut[li]
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = a
            idx += 4
    small = Image.frombytes("RGBA", (sw, sh), bytes(buf))
    patch = small.resize((bw, bh), Image.Resampling.BILINEAR) if (sw, sh) != (bw, bh) else small
    out.paste(patch, (bx0, by0))
    return out


def make_linear_gradient(
    size: Tuple[int, int],
    p0: Pt,
    p1: Pt,
    stops: Sequence[Tuple[float, ColorA]],
    step: int = 4,
    bbox: Tuple[int, int, int, int] | None = None,
) -> Image.Image:
    iw, ih = size
    if bbox is None:
        bx0, by0, bx1, by1 = 0, 0, iw, ih
    else:
        bx0 = max(0, int(bbox[0]))
        by0 = max(0, int(bbox[1]))
        bx1 = min(iw, int(bbox[2]))
        by1 = min(ih, int(bbox[3]))
    out = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 0 or bh <= 0:
        return out
    sw = max(1, bw // step)
    sh = max(1, bh // step)
    x0, y0 = (p0[0] - bx0) / step, (p0[1] - by0) / step
    vx = (p1[0] - p0[0]) / step
    vy = (p1[1] - p0[1]) / step
    denom = vx * vx + vy * vy or 1.0
    lut = _build_lut(stops)
    buf = bytearray(sw * sh * 4)
    idx = 0
    for y in range(sh):
        y_term = (y - y0) * vy
        for x in range(sw):
            t = ((x - x0) * vx + y_term) / denom
            li = 0 if t <= 0.0 else 255 if t >= 1.0 else int(t * 255.0)
            r, g, b, a = lut[li]
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = a
            idx += 4
    small = Image.frombytes("RGBA", (sw, sh), bytes(buf))
    patch = small.resize((bw, bh), Image.Resampling.BILINEAR) if (sw, sh) != (bw, bh) else small
    out.paste(patch, (bx0, by0))
    return out


def add_glow(canvas: Image.Image, layer: Image.Image, blur_px: float) -> Image.Image:
    return Image.alpha_composite(canvas, layer.filter(ImageFilter.GaussianBlur(radius=blur_px)))


def soft_drop_shadow(
    canvas: Image.Image,
    draw_mask_fn,
    offset: Pt = (0, 12),
    blur: float = 18.0,
    color: ColorA = (10, 16, 36, 110),
) -> Image.Image:
    mask = Image.new("L", (W, H), 0)
    draw_mask_fn(ImageDraw.Draw(mask))
    shifted = ImageChops.offset(mask, int(S(offset[0])), int(S(offset[1])))
    blurred = shifted.filter(ImageFilter.GaussianBlur(radius=S(blur)))
    sh = Image.new("RGBA", (W, H), (color[0], color[1], color[2], 0))
    sh.putalpha(blurred.point(lambda p: (p * color[3]) // 255))
    return Image.alpha_composite(canvas, sh)


def composite_shaded_shape(
    canvas: Image.Image,
    mask: Image.Image,
    fill_img: Image.Image,
    outline_color: ColorA | None = None,
    outline_width: float = 0.0,
) -> Image.Image:
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.paste(fill_img, (0, 0), mask)
    out = Image.alpha_composite(canvas, layer)
    if outline_color and outline_width > 0:
        r = max(1, int(round(S(outline_width) * 2 + 1)) | 1)
        dil = mask.filter(ImageFilter.MaxFilter(r))
        ring = ImageChops.subtract(dil, mask)
        ol = Image.new("RGBA", (W, H), (outline_color[0], outline_color[1], outline_color[2], 0))
        ol.putalpha(ring.point(lambda p: (p * outline_color[3]) // 255))
        out = Image.alpha_composite(out, ol)
    return out


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

C_INK_WARM = hex_rgb("#3A221E")
C_INK_COOL = hex_rgb("#1E2842")
C_INK_SUIT = hex_rgb("#35415E")

C_FUR_HI = hex_rgb("#FFB258")
C_FUR_MID = hex_rgb("#EE7F28")
C_FUR_LO = hex_rgb("#BD4E14")
C_CREAM_HI = hex_rgb("#FFFCF5")
C_CREAM_MID = hex_rgb("#F4E3C9")
C_CREAM_SH = hex_rgb("#D9BE9E")
C_EAR_PINK = hex_rgb("#F49DA2")
C_CHEEK = hex_rgb("#FF888A")
C_NOSE = hex_rgb("#261B22")
C_EYE = hex_rgb("#1B141E")
C_TONGUE = hex_rgb("#F26478")

C_SUIT_HI = hex_rgb("#FFFFFF")
C_SUIT_MID = hex_rgb("#E2EAF6")
C_SUIT_SH = hex_rgb("#9EB0CE")
C_SUIT_RIM = hex_rgb("#7AE0FF")
C_ORANGE_HI = hex_rgb("#FF8C3E")
C_ORANGE_MID = hex_rgb("#EE601D")
C_ORANGE_LO = hex_rgb("#B53D0D")

C_CUP_RED_HI = hex_rgb("#F45044")
C_CUP_RED = hex_rgb("#D6302A")
C_CUP_RED_LO = hex_rgb("#8C1C1C")
C_CUP_CREAM = hex_rgb("#FFF5E5")

C_NOODLE_HI = hex_rgb("#FFF7C4")
C_NOODLE_MID = hex_rgb("#FFD55E")
C_NOODLE_SH = hex_rgb("#CC7C18")
C_BROTH_HI = hex_rgb("#FFE488")
C_BROTH_MID = hex_rgb("#EA9424")
C_BROTH_LO = hex_rgb("#A6540E")

# Window anchor (design space 1024x1024)
WIN_CX, WIN_CY = 412.0, 408.0
WIN_R = 326.0
BEZEL_OUT = 384.0

# Floating corgi rig rotation around center (tilts whole dog playfully toward the ramen!)
CORGI_PIVOT: Pt = (668.0, 560.0)
CORGI_TILT = -8.0


def C_PT(pt: Pt) -> Pt:
    """Transform a point from upright corgi local space to scene space."""
    return rot_pt(pt, CORGI_PIVOT, CORGI_TILT)


# ---------------------------------------------------------------------------
# Scene Layers
# ---------------------------------------------------------------------------


def build_cabin_background() -> Image.Image:
    """Spacecraft cabin curved bulkhead walls with warm/cool atmospheric lighting."""
    base = make_linear_gradient(
        (W, H),
        (S(120), S(0)),
        (S(960), S(1024)),
        [
            (0.0, rgba(hex_rgb("#263457"), 255)),
            (0.45, rgba(hex_rgb("#1B2540"), 255)),
            (1.0, rgba(hex_rgb("#0E1528"), 255)),
        ],
        step=6,
    )
    # Warm cabin ceiling bounce light upper-right
    warm = make_radial_gradient(
        (W, H),
        (S(920), S(80)),
        S(620),
        [
            (0.0, rgba(hex_rgb("#FFC07C"), 92)),
            (0.45, rgba(hex_rgb("#885B8E"), 32)),
            (1.0, (0, 0, 0, 0)),
        ],
        step=6,
    )
    base = Image.alpha_composite(base, warm)

    # Strong cool cerulean Earthshine spilling from window onto surrounding cabin walls!
    earth_spill = make_radial_gradient(
        (W, H),
        (S(WIN_CX - 10), S(WIN_CY + 70)),
        S(620),
        [
            (0.0, rgba(hex_rgb("#48C0FF"), 140)),
            (0.50, rgba(hex_rgb("#2660B8"), 60)),
            (1.0, (0, 0, 0, 0)),
        ],
        step=6,
    )
    base = Image.alpha_composite(base, earth_spill)

    # Clean structural bulkhead panel seams spanning from bezel edge cleanly off canvas
    d = ImageDraw.Draw(base)
    seam_angles = [202, 150, 114, 62, 18, 336, 302, 250]
    for deg in seam_angles:
        rad = math.radians(deg)
        p0 = (WIN_CX + math.cos(rad) * (BEZEL_OUT - 6), WIN_CY + math.sin(rad) * (BEZEL_OUT - 6))
        p1 = (WIN_CX + math.cos(rad) * 920, WIN_CY + math.sin(rad) * 920)
        d.line(SP([p0, p1]), fill=rgba(hex_rgb("#0A0F1D"), 145), width=int(S(8.5)))
        nx, ny = -math.sin(rad) * 2.8, math.cos(rad) * 2.8
        d.line(
            SP([(p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny)]),
            fill=rgba(hex_rgb("#5A709D"), 82),
            width=int(S(2.4)),
        )

    # Subtle recessed cabin wall trim strip upper-right (clean, soft, not boxy!)
    trim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(trim)
    td.line(SP([(812, 0), (1024, 155)]), fill=rgba(hex_rgb("#0E1526"), 160), width=int(S(14)))
    td.line(SP([(812, 0), (1024, 155)]), fill=rgba(hex_rgb("#3C4C70"), 150), width=int(S(6)))
    # Subtle warm overhead sconce glow dots along the upper trim
    for t in [0.28, 0.44, 0.60]:
        lx = lerp(812, 1024, t)
        ly = lerp(0, 155, t)
        td.ellipse((S(lx - 4.5), S(ly - 4.5), S(lx + 4.5), S(ly + 4.5)), fill=rgba(hex_rgb("#FFE1A6"), 235))
        sg = make_radial_gradient(
            (W, H),
            (S(lx), S(ly)),
            S(36),
            [(0.0, rgba(hex_rgb("#FFC870"), 120)), (1.0, (0, 0, 0, 0))],
            step=4,
        )
        base = Image.alpha_composite(base, sg)
    base = Image.alpha_composite(base, trim)

    # Cabin wall orange grab-handle bar lower-right (anchors coiled safety tether!)
    h_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hd = ImageDraw.Draw(h_layer)
    hd.rounded_rectangle(
        (S(942), S(696), S(982), S(832)),
        radius=S(12),
        fill=rgba(hex_rgb("#2C3857"), 255),
        outline=rgba(hex_rgb("#11172A"), 230),
        width=int(S(3)),
    )
    hd.rounded_rectangle(
        (S(952), S(710), S(972), S(818)),
        radius=S(7),
        fill=rgba(hex_rgb("#EB7F36"), 255),
        outline=rgba(hex_rgb("#9E4212"), 200),
        width=int(S(2)),
    )
    hd.line(SP([(957, 718), (957, 810)]), fill=rgba(hex_rgb("#FFC488"), 195), width=int(S(3.2)))
    base = Image.alpha_composite(base, h_layer)

    # Drop shadow of circular window frame cast onto cabin bulkhead (BEHIND window glass!)
    base = soft_drop_shadow(
        base,
        lambda dd: dd.ellipse(
            (
                S(WIN_CX - BEZEL_OUT),
                S(WIN_CY - BEZEL_OUT),
                S(WIN_CX + BEZEL_OUT),
                S(WIN_CY + BEZEL_OUT),
            ),
            fill=255,
        ),
        offset=(0, 10),
        blur=22,
        color=(4, 7, 18, 175),
    )
    return base


def build_window_space_and_earth(rng: random.Random) -> Image.Image:
    """Deep starry space + bright luminous curved blue Earth with swirling snow-white clouds."""
    win_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # Deep space backdrop (rich midnight blue-black for sparkling contrast)
    space = make_linear_gradient(
        (W, H),
        (S(WIN_CX - WIN_R), S(WIN_CY - WIN_R)),
        (S(WIN_CX + WIN_R), S(WIN_CY + WIN_R)),
        [
            (0.0, rgba(hex_rgb("#040814"), 255)),
            (0.45, rgba(hex_rgb("#091532"), 255)),
            (1.0, rgba(hex_rgb("#0E224C"), 255)),
        ],
        step=5,
        bbox=(S(WIN_CX - WIN_R), S(WIN_CY - WIN_R), S(WIN_CX + WIN_R), S(WIN_CY + WIN_R)),
    )
    # Soft cobalt-violet nebula glow in upper-right dark quadrant
    neb = make_radial_gradient(
        (W, H),
        (S(515), S(230)),
        S(285),
        [
            (0.0, rgba(hex_rgb("#3C6BC4"), 95)),
            (0.5, rgba(hex_rgb("#323A8C"), 38)),
            (1.0, (0, 0, 0, 0)),
        ],
        step=5,
    )
    space = Image.alpha_composite(space, neb)

    # Crisp varied starfield
    sd = ImageDraw.Draw(space)
    star_colors = [
        hex_rgb("#FFFFFF"),
        hex_rgb("#DCF0FF"),
        hex_rgb("#FFE8BD"),
        hex_rgb("#BCE4FF"),
    ]
    for _ in range(155):
        ang = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.uniform(0, 1)) * (WIN_R - 8)
        sx = WIN_CX + math.cos(ang) * rr
        sy = WIN_CY + math.sin(ang) * rr
        rad = rng.choice([0.9, 1.2, 1.5, 1.9, 2.4, 3.0])
        sd.ellipse(
            (S(sx - rad), S(sy - rad), S(sx + rad), S(sy + rad)),
            fill=rgba(rng.choice(star_colors), rng.randint(155, 255)),
        )
    # Twinkling hero 4-point sparkles
    spark_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    spd = ImageDraw.Draw(spark_layer)
    for sx, sy, sr in [
        (268, 174, 12.0),
        (486, 158, 10.5),
        (166, 278, 8.5),
        (562, 214, 7.5),
        (368, 198, 7.0),
        (648, 286, 6.2),
        (210, 218, 5.5),
    ]:
        pts = [
            (sx, sy - sr),
            (sx + sr * 0.22, sy - sr * 0.22),
            (sx + sr, sy),
            (sx + sr * 0.22, sy + sr * 0.22),
            (sx, sy + sr),
            (sx - sr * 0.22, sy + sr * 0.22),
            (sx - sr, sy),
            (sx - sr * 0.22, sy - sr * 0.22),
        ]
        spd.polygon(SP(pts), fill=(255, 253, 245, 255))
        spd.ellipse(
            (S(sx - sr * 0.26), S(sy - sr * 0.26), S(sx + sr * 0.26), S(sy + sr * 0.26)),
            fill=(255, 255, 255, 255),
        )
    space = add_glow(space, spark_layer, S(5.5))
    space = Image.alpha_composite(space, spark_layer)

    # Luminous curved Earth!
    ecx, ecy, er = 252.0, 646.0, 412.0

    # Electric cyan atmospheric outer halo
    atmo_halo = make_radial_gradient(
        (W, H),
        (S(ecx), S(ecy)),
        S(er + 64),
        [
            (0.0, (0, 0, 0, 0)),
            (0.78, rgba(hex_rgb("#1E9CFF"), 40)),
            (0.86, rgba(hex_rgb("#5AE6FF"), 225)),
            (0.92, rgba(hex_rgb("#A6F7FF"), 120)),
            (1.0, (0, 0, 0, 0)),
        ],
        step=3,
    )
    space = Image.alpha_composite(space, atmo_halo)

    earth_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(earth_mask).ellipse((S(ecx - er), S(ecy - er), S(ecx + er), S(ecy + er)), fill=255)

    # Vibrant sunlit cerulean/turquoise Earth ocean
    ocean = make_radial_gradient(
        (W, H),
        (S(ecx + 165), S(ecy - 220)),
        S(er * 1.45),
        [
            (0.0, rgba(hex_rgb("#88F0FF"), 255)),
            (0.18, rgba(hex_rgb("#32B8FF"), 255)),
            (0.50, rgba(hex_rgb("#1675DA"), 255)),
            (0.82, rgba(hex_rgb("#0B4394"), 255)),
            (1.0, rgba(hex_rgb("#062357"), 255)),
        ],
        step=3,
    )

    # Lush emerald & sunlit green continents
    land = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(land)
    continents = [
        (
            [
                (118, 392),
                (176, 355),
                (238, 370),
                (292, 412),
                (315, 458),
                (285, 512),
                (220, 526),
                (178, 492),
                (136, 468),
                (108, 428),
            ],
            hex_rgb("#3EBB76"),
            hex_rgb("#8CE68D"),
        ),
        (
            [
                (348, 520),
                (408, 490),
                (466, 516),
                (498, 568),
                (476, 626),
                (412, 654),
                (352, 616),
                (322, 568),
            ],
            hex_rgb("#35A86F"),
            hex_rgb("#7EDB8E"),
        ),
        (
            [(264, 315), (300, 298), (336, 315), (318, 342), (274, 338)],
            hex_rgb("#48C780"),
            hex_rgb("#A6EB96"),
        ),
        (
            [(366, 370), (394, 360), (414, 380), (392, 398), (362, 388)],
            hex_rgb("#48C780"),
            hex_rgb("#A6EB96"),
        ),
    ]
    for poly_pts, base_c, hi_c in continents:
        smooth = catmull_rom_chain(poly_pts + [poly_pts[0]], samples_per_seg=10)
        ld.polygon(SP(smooth), fill=rgba(base_c, 235))
        cx_p = sum(p[0] for p in poly_pts) / len(poly_pts)
        cy_p = sum(p[1] for p in poly_pts) / len(poly_pts)
        inner = [(lerp(cx_p + 10, p[0], 0.62), lerp(cy_p - 12, p[1], 0.62)) for p in poly_pts]
        smooth_in = catmull_rom_chain(inner + [inner[0]], samples_per_seg=8)
        ld.polygon(SP(smooth_in), fill=rgba(hi_c, 195))
    land = land.filter(ImageFilter.GaussianBlur(radius=S(2.0)))
    ocean = Image.alpha_composite(ocean, land)

    # Crisp swirling dreamy white clouds across Earth (soft feathered atmospheric look, distinct from noodles!)
    clouds = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cd = ImageDraw.Draw(clouds)
    cloud_ribbons = [
        ([(85, 362), (175, 344), (265, 376), (345, 346), (430, 366)], 28, 10, 215),
        ([(108, 492), (205, 452), (315, 480), (435, 434), (538, 466)], 36, 14, 210),
        ([(165, 594), (265, 548), (365, 570), (465, 520), (578, 546)], 32, 12, 195),
        ([(280, 294), (345, 280), (418, 308), (484, 342)], 24, 9, 215),
        ([(420, 628), (495, 598), (585, 622), (655, 594)], 26, 10, 190),
    ]
    for cpts, w0, w1, al in cloud_ribbons:
        sm = catmull_rom_chain(cpts, samples_per_seg=14)
        stroke_variable_width(
            cd, SP([(x, y + 6) for x, y in sm]), S(w0 * 0.9), S(w1 * 0.9), rgba(hex_rgb("#2A74BF"), al // 4), w_mid=S(w0 * 1.1)
        )
        stroke_variable_width(cd, SP(sm), S(w0 * 0.85), S(w1 * 0.85), rgba(hex_rgb("#FFFFFF"), al), w_mid=S(w0 * 1.25))
    # Fluffy atmospheric cloud puffs breaking up ribbon edges organically
    for cx_b, cy_b, rx, ry, al in [
        (162, 342, 34, 18, 225),
        (228, 392, 44, 22, 220),
        (312, 362, 30, 16, 200),
        (376, 418, 48, 22, 225),
        (265, 468, 40, 20, 215),
        (468, 492, 52, 24, 210),
        (320, 626, 44, 19, 200),
        (170, 520, 38, 17, 215),
        (380, 304, 32, 14, 215),
        (444, 540, 36, 16, 195),
    ]:
        cd.ellipse(
            (S(cx_b - rx), S(cy_b - ry), S(cx_b + rx), S(cy_b + ry)),
            fill=rgba(hex_rgb("#FFFFFF"), al),
        )
    # Soft outer feather + crisp wispy inner core
    clouds_soft = clouds.filter(ImageFilter.GaussianBlur(radius=S(8.5)))
    clouds_core = clouds.filter(ImageFilter.GaussianBlur(radius=S(3.2)))
    ocean = Image.alpha_composite(ocean, clouds_soft)
    ocean = Image.alpha_composite(ocean, clouds_core)

    # Luminous sunlit limb crescent inside planet rim
    limb_glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(limb_glow).arc(
        (S(ecx - er + 4), S(ecy - er + 4), S(ecx + er - 4), S(ecy + er - 4)),
        start=242,
        end=358,
        fill=rgba(hex_rgb("#D8FDFF"), 245),
        width=int(S(16)),
    )
    ocean = Image.alpha_composite(ocean, limb_glow.filter(ImageFilter.GaussianBlur(radius=S(6.0))))

    # Subtle gentle twilight shadow only on far lower-left edge
    term = make_radial_gradient(
        (W, H),
        (S(ecx - 245), S(ecy + 255)),
        S(er * 0.72),
        [
            (0.0, rgba(hex_rgb("#040D29"), 135)),
            (0.65, rgba(hex_rgb("#081E52"), 48)),
            (1.0, (0, 0, 0, 0)),
        ],
        step=4,
    )
    ocean = Image.alpha_composite(ocean, term)

    space.paste(ocean, (0, 0), earth_mask)

    # Sharp glowing electric horizon line right on Earth's curve
    horizon = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(horizon).arc(
        (S(ecx - er), S(ecy - er), S(ecx + er), S(ecy + er)),
        start=245,
        end=355,
        fill=rgba(hex_rgb("#FFFFFF"), 235),
        width=int(S(4.5)),
    )
    space = Image.alpha_composite(space, horizon.filter(ImageFilter.GaussianBlur(radius=S(1.3))))

    # Clip strictly to round window glass opening
    win_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(win_mask).ellipse(
        (S(WIN_CX - WIN_R), S(WIN_CY - WIN_R), S(WIN_CX + WIN_R), S(WIN_CY + WIN_R)),
        fill=255,
    )
    win_img.paste(space, (0, 0), win_mask)
    return win_img


def draw_window_bezel(canvas: Image.Image) -> Image.Image:
    """Heavy beveled metallic spacecraft porthole ring (zero shadow over Earth!)."""
    ring_mask = Image.new("L", (W, H), 0)
    rmd = ImageDraw.Draw(ring_mask)
    rmd.ellipse(
        (S(WIN_CX - BEZEL_OUT), S(WIN_CY - BEZEL_OUT), S(WIN_CX + BEZEL_OUT), S(WIN_CY + BEZEL_OUT)),
        fill=255,
    )
    rmd.ellipse(
        (S(WIN_CX - WIN_R), S(WIN_CY - WIN_R), S(WIN_CX + WIN_R), S(WIN_CY + WIN_R)),
        fill=0,
    )

    metal = make_linear_gradient(
        (W, H),
        (S(WIN_CX - BEZEL_OUT), S(WIN_CY - BEZEL_OUT)),
        (S(WIN_CX + BEZEL_OUT), S(WIN_CY + BEZEL_OUT)),
        [
            (0.0, rgba(hex_rgb("#96ABD0"), 255)),
            (0.28, rgba(hex_rgb("#64789E"), 255)),
            (0.62, rgba(hex_rgb("#3F4D6E"), 255)),
            (1.0, rgba(hex_rgb("#27324C"), 255)),
        ],
        step=5,
        bbox=(S(WIN_CX - BEZEL_OUT), S(WIN_CY - BEZEL_OUT), S(WIN_CX + BEZEL_OUT), S(WIN_CY + BEZEL_OUT)),
    )
    warm_rim = make_radial_gradient(
        (W, H),
        (S(WIN_CX + 260), S(WIN_CY - 260)),
        S(280),
        [(0.0, rgba(hex_rgb("#FFE3B8"), 135)), (1.0, (0, 0, 0, 0))],
        step=5,
    )
    metal = Image.alpha_composite(metal, warm_rim)
    cool_rim = make_radial_gradient(
        (W, H),
        (S(WIN_CX - 220), S(WIN_CY + 240)),
        S(300),
        [(0.0, rgba(hex_rgb("#68E0FF"), 145)), (1.0, (0, 0, 0, 0))],
        step=5,
    )
    metal = Image.alpha_composite(metal, cool_rim)

    canvas = composite_shaded_shape(
        canvas, ring_mask, metal, outline_color=rgba(hex_rgb("#131A2C"), 235), outline_width=2.6
    )

    detail = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dd = ImageDraw.Draw(detail)
    for rr, col, w in [
        (WIN_R + 4, rgba(hex_rgb("#0D1528"), 235), 8.0),
        (WIN_R + 12, rgba(hex_rgb("#7BE0FF"), 185), 3.2),
        (WIN_R + 21, rgba(hex_rgb("#1C263E"), 175), 3.6),
        (WIN_R + 48, rgba(hex_rgb("#1F2942"), 155), 2.8),
        (BEZEL_OUT - 3, rgba(hex_rgb("#ABC0E6"), 140), 2.4),
    ]:
        dd.ellipse(
            (S(WIN_CX - rr), S(WIN_CY - rr), S(WIN_CX + rr), S(WIN_CY + rr)),
            outline=col,
            width=int(S(w)),
        )
    riv_r = (WIN_R + BEZEL_OUT) * 0.5 + 4
    for i in range(16):
        ang = math.radians(i * 22.5 + 11.25)
        rx = WIN_CX + math.cos(ang) * riv_r
        ry = WIN_CY + math.sin(ang) * riv_r
        rr = 7.4
        dd.ellipse((S(rx - rr - 1.5), S(ry - rr - 1.0), S(rx + rr + 1.5), S(ry + rr + 2.0)), fill=rgba(hex_rgb("#141B2D"), 200))
        dd.ellipse((S(rx - rr), S(ry - rr), S(rx + rr), S(ry + rr)), fill=rgba(hex_rgb("#6B7EA3"), 255))
        dd.ellipse((S(rx - rr * 0.55), S(ry - rr * 0.55), S(rx + rr * 0.25), S(ry + rr * 0.25)), fill=rgba(hex_rgb("#C4D6F5"), 230))

    # Subtle glass glare inside upper-left porthole
    glass_arc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glass_arc).arc(
        (S(WIN_CX - WIN_R + 18), S(WIN_CY - WIN_R + 18), S(WIN_CX + WIN_R - 18), S(WIN_CY + WIN_R - 18)),
        start=196,
        end=248,
        fill=(225, 246, 255, 62),
        width=int(S(14)),
    )
    canvas = Image.alpha_composite(canvas, glass_arc.filter(ImageFilter.GaussianBlur(radius=S(3.2))))
    canvas = Image.alpha_composite(canvas, detail)
    return canvas


def draw_steam_wisps(canvas: Image.Image, alpha_scale: float = 1.0) -> Image.Image:
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    wisps = [
        ([(242, 624), (206, 560), (242, 495), (218, 430), (244, 368)], 13, 2.5, int(88 * alpha_scale)),
        ([(298, 610), (324, 540), (290, 472), (326, 405), (308, 344)], 11, 2.5, int(74 * alpha_scale)),
        ([(342, 628), (372, 562), (354, 498), (382, 444)], 9.5, 2, int(58 * alpha_scale)),
    ]
    for pts, w0, w1, al in wisps:
        sm = catmull_rom_chain(pts, samples_per_seg=14)
        stroke_variable_width(d, SP(sm), S(w0), S(w1), (255, 252, 245, al), w_mid=S(w0 * 0.88))
    return Image.alpha_composite(canvas, layer.filter(ImageFilter.GaussianBlur(radius=S(4.2))))


def draw_broth_droplet(canvas: Image.Image, cx: float, cy: float, r: float, stretch: float = 1.0, angle: float = 0.0) -> Image.Image:
    if r >= 7:
        glow = make_radial_gradient(
            (W, H),
            (S(cx), S(cy)),
            S(r * 2.2),
            [(0.0, rgba(hex_rgb("#FFC052"), 105)), (1.0, (0, 0, 0, 0))],
            step=3,
        )
        canvas = Image.alpha_composite(canvas, glow)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mask = Image.new("L", (W, H), 0)
    rx, ry = r * stretch, r / max(0.85, math.sqrt(stretch))
    pts = [rot_pt((cx + math.cos(2 * math.pi * i / 28) * rx, cy + math.sin(2 * math.pi * i / 28) * ry), (cx, cy), angle) for i in range(28)]
    ImageDraw.Draw(mask).polygon(SP(pts), fill=255)
    fill = make_radial_gradient(
        (W, H),
        (S(cx - r * 0.32), S(cy - r * 0.32)),
        S(r * 1.4),
        [
            (0.0, rgba(hex_rgb("#FFF6C4"), 248)),
            (0.32, rgba(hex_rgb("#FFC247"), 242)),
            (0.76, rgba(hex_rgb("#DE7D1A"), 244)),
            (1.0, rgba(hex_rgb("#8C3E0B"), 250)),
        ],
        step=2,
        clamp_edge=False,
    )
    layer.paste(fill, (0, 0), mask)
    ld = ImageDraw.Draw(layer)
    ld.polygon(SP(pts), outline=rgba(hex_rgb("#6E2D08"), 185), width=max(1, int(S(1.4))))
    ld.arc(
        (S(cx - r * 0.65), S(cy - r * 0.65), S(cx + r * 0.65), S(cy + r * 0.65)),
        start=20,
        end=110,
        fill=(255, 236, 175, 210),
        width=max(1, int(S(max(1.2, r * 0.16)))),
    )
    sr = max(1.6, r * 0.28)
    sx, sy = cx - r * 0.30, cy - r * 0.34
    ld.ellipse((S(sx - sr), S(sy - sr * 0.8), S(sx + sr), S(sy + sr * 0.8)), fill=(255, 255, 255, 255))
    return Image.alpha_composite(canvas, layer)


def draw_narutomaki(canvas: Image.Image, cx: float, cy: float, r: float, angle: float = -20.0) -> Image.Image:
    canvas = soft_drop_shadow(
        canvas,
        lambda d: d.ellipse((S(cx - r), S(cy - r * 0.85), S(cx + r), S(cy + r * 0.85)), fill=255),
        offset=(3, 7),
        blur=9,
        color=(8, 12, 28, 125),
    )
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rim_pts, face_pts = [], []
    scallops = 10
    for i in range(scallops * 6):
        ang = 2 * math.pi * i / (scallops * 6)
        sr = r * (0.94 + 0.08 * abs(math.sin(scallops * ang * 0.5)))
        px = cx + math.cos(ang) * sr
        py = cy + math.sin(ang) * sr * 0.86
        face_pts.append(rot_pt((px, py), (cx, cy), angle))
        rim_pts.append(rot_pt((px, py + 7.5), (cx, cy), angle))
    d.polygon(SP(rim_pts), fill=rgba(hex_rgb("#E5C8CE"), 255), outline=rgba(C_INK_WARM, 205), width=int(S(2.0)))
    d.polygon(SP(face_pts), fill=rgba(hex_rgb("#FFFCFA"), 255), outline=rgba(C_INK_WARM, 215), width=int(S(2.0)))
    sp_pts = []
    for i in range(60):
        t = i / 59.0
        a = t * 2.15 * 2 * math.pi + 0.5
        sr = r * 0.58 * t
        sp_pts.append(rot_pt((cx + math.cos(a) * sr, cy + math.sin(a) * sr * 0.85), (cx, cy), angle))
    stroke_variable_width(d, SP(sp_pts), S(r * 0.14), S(r * 0.16), rgba(hex_rgb("#F25E8C"), 255), w_mid=S(r * 0.18))
    hx, hy = rot_pt((cx - r * 0.28, cy - r * 0.30), (cx, cy), angle)
    d.ellipse((S(hx - 4.5), S(hy - 3.0), S(hx + 4.5), S(hy + 3.0)), fill=(255, 255, 255, 225))
    return Image.alpha_composite(canvas, layer)


def draw_soft_boiled_egg(canvas: Image.Image, cx: float, cy: float, rx: float, ry: float, angle: float = 24.0) -> Image.Image:
    pts_back = [rot_pt((cx + math.cos(2 * math.pi * i / 36) * rx, cy + math.sin(2 * math.pi * i / 36) * ry + 9), (cx, cy), angle) for i in range(36)]
    pts_top = [rot_pt((cx + math.cos(2 * math.pi * i / 36) * rx, cy + math.sin(2 * math.pi * i / 36) * ry), (cx, cy), angle) for i in range(36)]
    canvas = soft_drop_shadow(
        canvas,
        lambda d: d.polygon(SP(pts_top), fill=255),
        offset=(3, 7),
        blur=10,
        color=(8, 12, 26, 125),
    )
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(SP(pts_back), fill=rgba(hex_rgb("#DFBE9A"), 255), outline=rgba(C_INK_WARM, 205), width=int(S(2.0)))
    d.polygon(SP(pts_top), fill=rgba(hex_rgb("#FFFDF8"), 255), outline=rgba(C_INK_WARM, 210), width=int(S(2.0)))
    ycx, ycy = rot_pt((cx + 2, cy + ry * 0.14), (cx, cy), angle)
    yr = min(rx, ry) * 0.56
    ymask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(ymask).ellipse((S(ycx - yr), S(ycy - yr * 0.92), S(ycx + yr), S(ycy + yr * 0.92)), fill=255)
    yfill = make_radial_gradient(
        (W, H),
        (S(ycx - yr * 0.25), S(ycy - yr * 0.25)),
        S(yr * 1.25),
        [
            (0.0, rgba(hex_rgb("#FFE16B"), 255)),
            (0.55, rgba(hex_rgb("#F79E25"), 255)),
            (1.0, rgba(hex_rgb("#D46012"), 255)),
        ],
        step=2,
        clamp_edge=False,
    )
    layer.paste(yfill, (0, 0), ymask)
    d.ellipse((S(ycx - yr), S(ycy - yr * 0.92), S(ycx + yr), S(ycy + yr * 0.92)), outline=rgba(hex_rgb("#9E4B14"), 155), width=int(S(1.6)))
    d.ellipse((S(ycx - yr * 0.45), S(ycy - yr * 0.48), S(ycx - yr * 0.05), S(ycy - yr * 0.18)), fill=(255, 252, 232, 240))
    return Image.alpha_composite(canvas, layer)


def draw_scallion(canvas: Image.Image, cx: float, cy: float, r: float, angle: float = 0.0) -> Image.Image:
    outer = [rot_pt((cx + math.cos(2 * math.pi * i / 20) * r, cy + math.sin(2 * math.pi * i / 20) * r * 0.62), (cx, cy), angle) for i in range(20)]
    inner = [rot_pt((cx + math.cos(2 * math.pi * i / 20) * r * 0.56, cy + math.sin(2 * math.pi * i / 20) * r * 0.34), (cx, cy), angle) for i in range(20)]
    hole = [rot_pt((cx + math.cos(2 * math.pi * i / 16) * r * 0.30, cy + math.sin(2 * math.pi * i / 16) * r * 0.17), (cx, cy), angle) for i in range(16)]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(SP(outer), fill=rgba(hex_rgb("#48BE57"), 255), outline=rgba(hex_rgb("#1F5729"), 220), width=int(S(1.6)))
    d.polygon(SP(inner), fill=rgba(hex_rgb("#AEF596"), 255))
    d.polygon(SP(hole), fill=rgba(hex_rgb("#245E2D"), 195))
    return Image.alpha_composite(canvas, layer)


# ---------------------------------------------------------------------------
# Hero Corgi Astronaut (drawn on a dedicated rig layer, then gently tilted!)
# ---------------------------------------------------------------------------


def build_corgi_rig() -> Image.Image:
    """Build the entire floating corgi astronaut on a transparent canvas in upright local space."""
    rig = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # --- Backpack / PLSS peeking behind shoulders ---
    bp_mask = Image.new("L", (W, H), 0)
    bp_poly = [
        rot_pt((728, 526), (775, 625), 14),
        rot_pt((826, 528), (775, 625), 14),
        rot_pt((842, 696), (775, 625), 14),
        rot_pt((732, 696), (775, 625), 14),
    ]
    ImageDraw.Draw(bp_mask).polygon(SP(catmull_rom_chain(bp_poly + [bp_poly[0]], 8)), fill=255)
    bp_fill = make_linear_gradient(
        (W, H),
        (S(730), S(525)),
        (S(845), S(700)),
        [
            (0.0, rgba(hex_rgb("#F0F4FA"), 255)),
            (0.55, rgba(hex_rgb("#CBD6EA"), 255)),
            (1.0, rgba(hex_rgb("#889BBE"), 255)),
        ],
        step=4,
        bbox=(S(710), S(510), S(865), S(725)),
    )
    rig = composite_shaded_shape(rig, bp_mask, bp_fill, rgba(C_INK_SUIT, 235), 2.8)
    ant = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ad = ImageDraw.Draw(ant)
    ad.line(SP([(826, 538), (858, 466)]), fill=rgba(C_INK_SUIT, 230), width=int(S(7.5)))
    ad.line(SP([(826, 538), (858, 466)]), fill=rgba(hex_rgb("#DCE6F5"), 255), width=int(S(3.5)))
    ad.ellipse((S(850), S(458), S(867), S(475)), fill=rgba(C_ORANGE_HI, 255), outline=rgba(C_INK_WARM, 220), width=int(S(2.2)))
    ad.ellipse((S(853), S(461), S(859), S(467)), fill=(255, 244, 220, 240))
    rig = Image.alpha_composite(rig, ant)

    # --- Cute fluffy corgi tail wagging happily out lower-right ---
    tail_mask = Image.new("L", (W, H), 0)
    tail_pts = [(780, 706), (838, 686), (882, 706), (868, 742), (818, 748), (776, 732)]
    ImageDraw.Draw(tail_mask).polygon(SP(catmull_rom_chain(tail_pts + [tail_pts[0]], 10)), fill=255)
    tail_fill = make_linear_gradient(
        (W, H),
        (S(778), S(685)),
        (S(882), S(750)),
        [
            (0.0, rgba(C_FUR_HI, 255)),
            (0.58, rgba(C_FUR_MID, 255)),
            (1.0, rgba(C_FUR_LO, 255)),
        ],
        step=3,
        bbox=(S(765), S(675), S(895), S(760)),
    )
    rig = composite_shaded_shape(rig, tail_mask, tail_fill, rgba(C_INK_WARM, 235), 2.6)
    ttip = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(ttip).ellipse((S(842), S(696), S(884), S(736)), fill=rgba(C_CREAM_HI, 255))
    ttip_m = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ttip_m.paste(ttip, (0, 0), tail_mask)
    rig = Image.alpha_composite(rig, ttip_m)

    def draw_suit_pill(pts: Sequence[Pt], w_start: float, w_end: float, w_mid: float | None = None) -> Image.Image:
        sm = catmull_rom_chain(pts, samples_per_seg=12)
        m = Image.new("L", (W, H), 0)
        stroke_variable_width(ImageDraw.Draw(m), SP(sm), S(w_start), S(w_end), 255, w_mid=S(w_mid) if w_mid else None)
        xs = [p[0] for p in sm]
        ys = [p[1] for p in sm]
        bbox = (S(min(xs) - w_start), S(min(ys) - w_start), S(max(xs) + w_start), S(max(ys) + w_start))
        fill = make_linear_gradient(
            (W, H),
            (S(min(xs) - 10), S(min(ys) - 15)),
            (S(max(xs) + 15), S(max(ys) + 15)),
            [
                (0.0, rgba(C_SUIT_HI, 255)),
                (0.45, rgba(C_SUIT_MID, 255)),
                (1.0, rgba(C_SUIT_SH, 255)),
            ],
            step=4,
            bbox=bbox,
        )
        rim = make_radial_gradient(
            (W, H),
            (S(min(xs) - 16), S((min(ys) + max(ys)) * 0.5)),
            S(100),
            [(0.0, rgba(C_SUIT_RIM, 108)), (1.0, (0, 0, 0, 0))],
            step=4,
        )
        fill = Image.alpha_composite(fill, rim)
        return composite_shaded_shape(rig, m, fill, rgba(C_INK_SUIT, 235), 2.8)

    def draw_boot(cx: float, cy: float, angle: float, scale_b: float = 1.0, show_sole: bool = False) -> Image.Image:
        rx, ry = 43 * scale_b, 30 * scale_b
        m = Image.new("L", (W, H), 0)
        boot_pts = [rot_pt((cx + math.cos(2 * math.pi * i / 30) * rx, cy + math.sin(2 * math.pi * i / 30) * ry), (cx, cy), angle) for i in range(30)]
        ImageDraw.Draw(m).polygon(SP(boot_pts), fill=255)
        bfill = make_linear_gradient(
            (W, H),
            (S(cx - rx), S(cy - ry)),
            (S(cx + rx), S(cy + ry)),
            [
                (0.0, rgba(C_ORANGE_HI, 255)),
                (0.55, rgba(C_ORANGE_MID, 255)),
                (1.0, rgba(C_ORANGE_LO, 255)),
            ],
            step=3,
            bbox=(S(cx - rx - 14), S(cy - ry - 14), S(cx + rx + 14), S(cy + ry + 14)),
        )
        out = composite_shaded_shape(rig, m, bfill, rgba(C_INK_WARM, 235), 2.6)
        bd = ImageDraw.Draw(out)
        if show_sole:
            sx, sy = rot_pt((cx + 2 * scale_b, cy + 4 * scale_b), (cx, cy), angle)
            sole_pts = [rot_pt((sx + math.cos(2 * math.pi * i / 28) * rx * 0.72, sy + math.sin(2 * math.pi * i / 28) * ry * 0.78), (sx, sy), angle) for i in range(28)]
            bd.polygon(SP(sole_pts), fill=rgba(hex_rgb("#485570"), 255), outline=rgba(hex_rgb("#232C40"), 215), width=int(S(1.8)))
            # Adorable paw-print stamp on sole!
            px0, py0 = rot_pt((sx, sy + 5 * scale_b), (sx, sy), angle)
            pr = 9.2 * scale_b
            bd.ellipse((S(px0 - pr), S(py0 - pr * 0.75), S(px0 + pr), S(py0 + pr * 0.75)), fill=rgba(hex_rgb("#FFCAA3"), 225))
            for ox, oy in [(-10, -8), (0, -11), (10, -8)]:
                tx, ty = rot_pt((sx + ox * scale_b, sy + oy * scale_b), (sx, sy), angle)
                tr = 4.6 * scale_b
                bd.ellipse((S(tx - tr), S(ty - tr), S(tx + tr), S(ty + tr)), fill=rgba(hex_rgb("#FFCAA3"), 225))
        else:
            hx, hy = rot_pt((cx - 12 * scale_b, cy - 10 * scale_b), (cx, cy), angle)
            bd.ellipse((S(hx - 14 * scale_b), S(hy - 7 * scale_b), S(hx + 14 * scale_b), S(hy + 7 * scale_b)), fill=(255, 228, 192, 145))
        return out

    # --- Stubby short corgi legs (left tucked up, right kicking joyfully!) ---
    rig = draw_suit_pill([(625, 735), (602, 795), (586, 836)], 64, 52, 62)
    rig = draw_suit_pill([(735, 722), (776, 780), (814, 816)], 66, 54, 64)
    kl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    kld = ImageDraw.Draw(kl)
    kld.arc((S(582), S(780), S(638), S(812)), start=15, end=195, fill=rgba(C_ORANGE_MID, 235), width=int(S(11)))
    kld.arc((S(750), S(764), S(808), S(796)), start=340, end=150, fill=rgba(C_ORANGE_MID, 235), width=int(S(11)))
    rig = Image.alpha_composite(rig, kl)

    rig = draw_boot(576, 852, angle=20, scale_b=1.05, show_sole=False)
    rig = draw_boot(832, 836, angle=-32, scale_b=1.06, show_sole=True)

    # --- Right arm (viewer's right, waving happily for balance!) ---
    rig = draw_suit_pill([(755, 588), (822, 574), (880, 528)], 62, 46, 56)
    cuff_r = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    crd = ImageDraw.Draw(cuff_r)
    crd.line(SP([(847, 524), (880, 558)]), fill=rgba(C_INK_WARM, 230), width=int(S(20)))
    crd.line(SP([(847, 524), (880, 558)]), fill=rgba(C_ORANGE_MID, 255), width=int(S(14)))
    rig = Image.alpha_composite(rig, cuff_r)
    glv_r = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    grd = ImageDraw.Draw(glv_r)
    grd.ellipse((S(866), S(490), S(920), S(540)), fill=rgba(C_SUIT_HI, 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.6)))
    for fx, fy, fr in [(877, 490, 10), (895, 484, 10.5), (914, 493, 9.5), (864, 514, 9)]:
        grd.ellipse((S(fx - fr), S(fy - fr), S(fx + fr), S(fy + fr)), fill=rgba(C_SUIT_HI, 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.4)))
    grd.ellipse((S(870), S(494), S(916), S(536)), fill=rgba(C_SUIT_HI, 255))
    grd.ellipse((S(884), S(508), S(902), S(523)), fill=rgba(hex_rgb("#FFAA7A"), 205))
    rig = Image.alpha_composite(rig, glv_r)

    # --- Puffy pear-shaped astronaut suit torso ---
    torso_mask = Image.new("L", (W, H), 0)
    t_pts = [
        (586, 540),
        (728, 535),
        (778, 608),
        (788, 695),
        (752, 765),
        (668, 782),
        (590, 756),
        (552, 692),
        (554, 605),
    ]
    ImageDraw.Draw(torso_mask).polygon(SP(catmull_rom_chain(t_pts + [t_pts[0]], 12)), fill=255)
    t_fill = make_radial_gradient(
        (W, H),
        (S(645), S(605)),
        S(215),
        [
            (0.0, rgba(C_SUIT_HI, 255)),
            (0.55, rgba(C_SUIT_MID, 255)),
            (1.0, rgba(C_SUIT_SH, 255)),
        ],
        step=3,
        clamp_edge=False,
    )
    t_rim = make_radial_gradient(
        (W, H),
        (S(520), S(645)),
        S(145),
        [(0.0, rgba(C_SUIT_RIM, 145)), (1.0, (0, 0, 0, 0))],
        step=4,
    )
    t_fill = Image.alpha_composite(t_fill, t_rim)
    rig = composite_shaded_shape(rig, torso_mask, t_fill, rgba(C_INK_SUIT, 240), 3.0)

    sd_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sd_layer)
    sd.line(SP([(582, 558), (612, 650)]), fill=rgba(C_ORANGE_MID, 245), width=int(S(14)))
    sd.line(SP([(742, 552), (722, 646)]), fill=rgba(C_ORANGE_MID, 245), width=int(S(14)))
    belt_pts = cubic_bezier((548, 704), (620, 738), (710, 738), (786, 698), 28)
    stroke_variable_width(sd, SP(belt_pts), S(20), S(20), rgba(C_ORANGE_MID, 255))
    stroke_variable_width(sd, SP([(x, y - 5) for x, y in belt_pts]), S(5), S(5), rgba(C_ORANGE_HI, 200))
    # Belt buckle
    sd.rounded_rectangle((S(646), S(714), S(696), S(746)), radius=S(7), fill=rgba(hex_rgb("#8C9EBE"), 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.2)))
    sd.rounded_rectangle((S(655), S(721), S(687), S(739)), radius=S(4), fill=rgba(hex_rgb("#D8E2F2"), 255))

    # PLSS chest control box
    bx0, by0, bx1, by1 = 620, 594, 718, 678
    sd.rounded_rectangle((S(bx0 - 3), S(by0 + 4), S(bx1 + 3), S(by1 + 6)), radius=S(14), fill=rgba(hex_rgb("#7D91B5"), 115))
    sd.rounded_rectangle((S(bx0), S(by0), S(bx1), S(by1)), radius=S(13), fill=rgba(hex_rgb("#F7FAFF"), 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.6)))
    sd.rounded_rectangle((S(bx0 + 13), S(by0 + 13), S(bx1 - 13), S(by0 + 38)), radius=S(6), fill=rgba(hex_rgb("#182540"), 255))
    wave = [(bx0 + 21 + i * 7, by0 + 26 + math.sin(i * 1.1) * 4.5) for i in range(9)]
    sd.line(SP(wave), fill=rgba(hex_rgb("#54F5D8"), 255), width=int(S(2.8)))
    for bxx, byy, br, bc in [
        (bx0 + 25, by0 + 58, 9, hex_rgb("#FF6F59")),
        (bx0 + 50, by0 + 58, 9, hex_rgb("#FFD44D")),
        (bx0 + 75, by0 + 58, 9, hex_rgb("#4AE0D2")),
    ]:
        sd.ellipse((S(bxx - br), S(byy - br), S(bxx + br), S(byy + br)), fill=rgba(bc, 255), outline=rgba(C_INK_SUIT, 210), width=int(S(1.8)))
        sd.ellipse((S(bxx - br * 0.45), S(byy - br * 0.45), S(bxx + br * 0.15), S(byy + br * 0.1)), fill=(255, 255, 255, 225))
    # Tiny round Earth mission patch
    sd.ellipse((S(728), S(600), S(764), S(636)), fill=rgba(hex_rgb("#1E3E78"), 255), outline=rgba(hex_rgb("#FFC952"), 255), width=int(S(3.2)))
    sd.ellipse((S(738), S(610), S(754), S(626)), fill=rgba(hex_rgb("#4EA8FF"), 255))
    sd.line(SP([(739, 618), (753, 618)]), fill=(255, 255, 255, 220), width=int(S(2)))

    sd_m = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd_m.paste(sd_layer, (0, 0), torso_mask)
    rig = Image.alpha_composite(rig, sd_m)

    # Metallic hip D-ring on waist belt right side (clean tether anchor!)
    dring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(dring).ellipse((S(766), S(694), S(788), S(716)), fill=rgba(hex_rgb("#D2DEF0"), 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.5)))
    ImageDraw.Draw(dring).ellipse((S(772), S(700), S(782), S(710)), fill=rgba(hex_rgb("#435273"), 255))
    rig = Image.alpha_composite(rig, dring)

    # --- Left arm (viewer's left, reaching to hold chopsticks!) ---
    rig = draw_suit_pill([(568, 592), (512, 608), (470, 582)], 60, 44, 54)
    cuff_l = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cld = ImageDraw.Draw(cuff_l)
    cld.line(SP([(472, 560), (496, 596)]), fill=rgba(C_INK_WARM, 230), width=int(S(20)))
    cld.line(SP([(472, 560), (496, 596)]), fill=rgba(C_ORANGE_MID, 255), width=int(S(14)))
    rig = Image.alpha_composite(rig, cuff_l)

    # --- Back bubble helmet dome (drawn around head!) ---
    hcx, hcy, hr = 656.0, 392.0, 196.0
    back_glass = make_radial_gradient(
        (W, H),
        (S(hcx - 50), S(hcy - 55)),
        S(hr * 1.15),
        [
            (0.0, rgba(hex_rgb("#E0F8FF"), 55)),
            (0.66, rgba(hex_rgb("#8CD8FF"), 46)),
            (0.91, rgba(hex_rgb("#54C4FF"), 118)),
            (1.0, rgba(hex_rgb("#D4F6FF"), 170)),
        ],
        step=3,
    )
    hmask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hmask).ellipse((S(hcx - hr), S(hcy - hr), S(hcx + hr), S(hcy + hr)), fill=255)
    bg_clipped = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bg_clipped.paste(back_glass, (0, 0), hmask)
    rig = Image.alpha_composite(rig, bg_clipped)

    # --- Curved 3D Padded Neck Collar Ring (snug right under the chin!) ---
    col_back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cbd = ImageDraw.Draw(col_back)
    cbd.ellipse((S(536), S(504), S(776), S(576)), fill=rgba(hex_rgb("#3F4E6E"), 255), outline=rgba(C_INK_SUIT, 240), width=int(S(2.8)))
    # Deep interior collar shadow where head sits snugly
    cbd.ellipse((S(556), S(510), S(756), S(556)), fill=rgba(hex_rgb("#222C42"), 255))
    rig = Image.alpha_composite(rig, col_back)

    # --- Super charming Corgi Head! ---
    def draw_ear(pts_outer: Sequence[Pt], pts_inner: Sequence[Pt]) -> None:
        nonlocal rig
        om = Image.new("L", (W, H), 0)
        ImageDraw.Draw(om).polygon(SP(catmull_rom_chain(list(pts_outer) + [pts_outer[0]], 12)), fill=255)
        xs = [p[0] for p in pts_outer]
        ys = [p[1] for p in pts_outer]
        ofill = make_linear_gradient(
            (W, H),
            (S(min(xs)), S(min(ys))),
            (S(max(xs)), S(max(ys))),
            [
                (0.0, rgba(C_FUR_HI, 255)),
                (0.56, rgba(C_FUR_MID, 255)),
                (1.0, rgba(C_FUR_LO, 255)),
            ],
            step=3,
            bbox=(S(min(xs) - 10), S(min(ys) - 10), S(max(xs) + 10), S(max(ys) + 10)),
        )
        rig = composite_shaded_shape(rig, om, ofill, rgba(C_INK_WARM, 240), 2.8)
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).polygon(SP(catmull_rom_chain(list(pts_inner) + [pts_inner[0]], 10)), fill=255)
        ifill = make_linear_gradient(
            (W, H),
            (S(min(xs)), S(min(ys))),
            (S(max(xs)), S(max(ys))),
            [
                (0.0, rgba(hex_rgb("#FCE0E2"), 255)),
                (0.55, rgba(C_EAR_PINK, 255)),
                (1.0, rgba(hex_rgb("#DE7684"), 255)),
            ],
            step=3,
            bbox=(S(min(xs) - 8), S(min(ys) - 8), S(max(xs) + 8), S(max(ys) + 8)),
        )
        in_l = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        in_l.paste(ifill, (0, 0), im)
        rig = Image.alpha_composite(rig, in_l)
        fluff = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bx, by = pts_inner[-1]
        ImageDraw.Draw(fluff).ellipse((S(bx - 18), S(by - 12), S(bx + 18), S(by + 18)), fill=rgba(C_CREAM_HI, 242))
        fc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        fc.paste(fluff, (0, 0), om)
        rig = Image.alpha_composite(rig, fc)

    # Wider, alert, unmistakable corgi ears tilted charmingly outward!
    draw_ear(
        pts_outer=[(558, 368), (506, 294), (512, 244), (576, 266), (620, 336)],
        pts_inner=[(564, 354), (526, 298), (532, 268), (578, 286), (602, 338)],
    )
    draw_ear(
        pts_outer=[(694, 336), (736, 266), (798, 246), (804, 298), (754, 370)],
        pts_inner=[(712, 340), (738, 286), (780, 270), (782, 304), (746, 354)],
    )

    # Fluffy wide corgi head + adorable cheek puffs nestled snugly down into the collar!
    head_mask = Image.new("L", (W, H), 0)
    head_pts = [
        (652, 324),
        (718, 334),
        (756, 374),
        (778, 428),  # extra fluffy corgi cheek puff
        (746, 486),
        (696, 518),
        (652, 524),  # snug chin seated inside collar
        (602, 516),
        (554, 484),
        (526, 428),  # extra fluffy corgi cheek puff
        (552, 374),
        (592, 334),
    ]
    ImageDraw.Draw(head_mask).polygon(SP(catmull_rom_chain(head_pts + [head_pts[0]], 12)), fill=255)
    head_fill = make_radial_gradient(
        (W, H),
        (S(640), S(368)),
        S(170),
        [
            (0.0, rgba(C_FUR_HI, 255)),
            (0.55, rgba(C_FUR_MID, 255)),
            (1.0, rgba(C_FUR_LO, 255)),
        ],
        step=3,
        clamp_edge=False,
    )
    fur_rim = make_radial_gradient(
        (W, H),
        (S(518), S(425)),
        S(98),
        [(0.0, rgba(hex_rgb("#8CE2FF"), 96)), (1.0, (0, 0, 0, 0))],
        step=4,
    )
    head_fill = Image.alpha_composite(head_fill, fur_rim)
    rig = composite_shaded_shape(rig, head_mask, head_fill, rgba(C_INK_WARM, 240), 2.8)

    # Classic white corgi blaze + fluffy cheeks + muzzle
    blaze_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    blaze_pts = [
        (652, 326),
        (666, 354),
        (676, 404),
        (754, 416),
        (778, 456),
        (718, 526),
        (584, 526),
        (524, 456),
        (550, 418),
        (626, 404),
        (638, 354),
    ]
    ImageDraw.Draw(blaze_layer).polygon(SP(catmull_rom_chain(blaze_pts + [blaze_pts[0]], 12)), fill=rgba(C_CREAM_HI, 255))
    cheek_sh = make_radial_gradient(
        (W, H),
        (S(655), S(528)),
        S(102),
        [(0.0, rgba(C_CREAM_SH, 138)), (1.0, (0, 0, 0, 0))],
        step=3,
    )
    blaze_layer = Image.alpha_composite(blaze_layer, cheek_sh)
    bc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bc.paste(blaze_layer, (0, 0), head_mask)
    rig = Image.alpha_composite(rig, bc)

    # Rosy peach cheek blushes!
    for bx, by, br in [(576, 448, 26), (722, 446, 26)]:
        blush = make_radial_gradient(
            (W, H),
            (S(bx), S(by)),
            S(br),
            [(0.0, rgba(C_CHEEK, 178)), (0.6, rgba(C_CHEEK, 85)), (1.0, (0, 0, 0, 0))],
            step=2,
        )
        rig = Image.alpha_composite(rig, blush)

    face = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(face)
    # Fluffy white brow dots (classic corgi charm!)
    for bx, by, rx, ry, ang in [(600, 368, 12.5, 8.0, -18), (698, 366, 12.5, 8.0, 18)]:
        pts = [rot_pt((bx + math.cos(2 * math.pi * i / 20) * rx, by + math.sin(2 * math.pi * i / 20) * ry), (bx, by), ang) for i in range(20)]
        fd.polygon(SP(pts), fill=rgba(C_CREAM_HI, 245))

    # Big glossy expressive eyes — glancing eagerly down-left toward the slurping ramen!
    for ex, ey, er in [(601, 405, 22.8), (696, 403, 22.8)]:
        fd.ellipse((S(ex - er - 2), S(ey - er - 1), S(ex + er + 2), S(ey + er + 2)), fill=rgba(C_INK_WARM, 65))
        fd.ellipse((S(ex - er), S(ey - er * 1.05), S(ex + er), S(ey + er * 1.05)), fill=rgba(C_EYE, 255))
        # Warm golden-hazel lower iris glint
        fd.arc(
            (S(ex - er + 4), S(ey - er + 5), S(ex + er - 4), S(ey + er - 3)),
            start=25,
            end=150,
            fill=rgba(hex_rgb("#9E6234"), 210),
            width=int(S(4.4)),
        )
        # Tiny blue Earth reflection inside eye
        fd.ellipse((S(ex - er * 0.62), S(ey + er * 0.14), S(ex - er * 0.18), S(ey + er * 0.56)), fill=rgba(hex_rgb("#64D2FF"), 185))
        # Sparkling primary catchlight angled slightly left toward the ramen
        fd.ellipse((S(ex - er * 0.52), S(ey - er * 0.56), S(ex + er * 0.04), S(ey - er * 0.02)), fill=(255, 255, 255, 255))
        fd.ellipse((S(ex + er * 0.14), S(ey + er * 0.08), S(ex + er * 0.40), S(ey + er * 0.34)), fill=(255, 255, 255, 240))

    # Joyful open slurping mouth + rosy tongue!
    fd.ellipse((S(620), S(454), S(674), S(498)), fill=rgba(hex_rgb("#8C2A3B"), 255), outline=rgba(C_INK_WARM, 235), width=int(S(2.6)))
    fd.ellipse((S(628), S(474), S(666), S(498)), fill=rgba(C_TONGUE, 255))
    fd.ellipse((S(635), S(477), S(652), S(486)), fill=rgba(hex_rgb("#FFA5B0"), 195))
    # Fluffy w-muzzle upper lip
    fd.line(SP(cubic_bezier((602, 452), (618, 466), (636, 462), (646, 448), 16)), fill=rgba(C_INK_WARM, 240), width=int(S(3.2)))
    fd.line(SP(cubic_bezier((646, 448), (656, 462), (674, 466), (690, 452), 16)), fill=rgba(C_INK_WARM, 240), width=int(S(3.2)))
    # Cute glossy heart-button nose
    nx, ny = 646.0, 436.0
    nose_pts = [(nx, ny + 12), (nx - 14, ny + 2), (nx - 15, ny - 9), (nx, ny - 11), (nx + 15, ny - 9), (nx + 14, ny + 2)]
    fd.polygon(SP(catmull_rom_chain(nose_pts + [nose_pts[0]], 8)), fill=rgba(C_NOSE, 255))
    fd.ellipse((S(nx - 8), S(ny - 8), S(nx - 1), S(ny - 2)), fill=(255, 255, 255, 225))
    # Delicate happy whiskers
    for wp0, wp1 in [((586, 450), (546, 440)), ((584, 460), (542, 462)), ((708, 448), (748, 438)), ((710, 458), (752, 460))]:
        fd.line(SP([wp0, wp1]), fill=rgba(C_INK_WARM, 130), width=int(S(1.8)))
    rig = Image.alpha_composite(rig, face)

    # --- Front curved metallic + orange neck collar lip (wraps cleanly across chin base!) ---
    col_front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cfd = ImageDraw.Draw(col_front)
    cfd.arc((S(536), S(502), S(776), S(576)), start=6, end=174, fill=rgba(C_INK_SUIT, 240), width=int(S(26)))
    cfd.arc((S(538), S(504), S(774), S(574)), start=8, end=172, fill=rgba(hex_rgb("#DFE7F4"), 255), width=int(S(20)))
    cfd.arc((S(542), S(510), S(770), S(574)), start=10, end=170, fill=rgba(C_ORANGE_MID, 255), width=int(S(10)))
    cfd.arc((S(546), S(504), S(766), S(566)), start=16, end=164, fill=rgba(hex_rgb("#FFFFFF"), 185), width=int(S(3.2)))
    for lx, ly in [(570, 558), (742, 558)]:
        cfd.rounded_rectangle((S(lx - 11), S(ly - 8), S(lx + 11), S(ly + 8)), radius=S(4), fill=rgba(hex_rgb("#BDCBE3"), 255), outline=rgba(C_INK_SUIT, 225), width=int(S(2)))
    rig = Image.alpha_composite(rig, col_front)

    # --- Front clear bubble helmet glass rim + crisp reflections + flipped-up snack visor! ---
    front_h = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fhd = ImageDraw.Draw(front_h)
    # Draw crisp bubble dome arc cleanly ending at the neck collar (no awkward bottom overlap!)
    fhd.arc((S(hcx - hr), S(hcy - hr), S(hcx + hr), S(hcy + hr)), start=128, end=52, fill=rgba(hex_rgb("#C4F0FF"), 238), width=int(S(5.6)))
    fhd.arc((S(hcx - hr - 3), S(hcy - hr - 3), S(hcx + hr + 3), S(hcy + hr + 3)), start=128, end=52, fill=rgba(hex_rgb("#263D5E"), 175), width=int(S(2.0)))

    # Signature glossy bubble specular crescent (placed outside ear tip so face stays 100% clear!)
    spec1 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    s1d = ImageDraw.Draw(spec1)
    s1d.arc((S(hcx - hr + 16), S(hcy - hr + 16), S(hcx + hr - 16), S(hcy + hr - 16)), start=204, end=246, fill=(255, 255, 255, 215), width=int(S(13)))
    s1d.ellipse((S(536), S(226), S(556), S(242)), fill=(255, 255, 255, 220))
    front_h = Image.alpha_composite(front_h, spec1.filter(ImageFilter.GaussianBlur(radius=S(1.8))))

    # Subtle warm bounce arc lower-right
    spec2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(spec2).arc((S(hcx - hr + 16), S(hcy - hr + 16), S(hcx + hr - 16), S(hcy + hr - 16)), start=12, end=54, fill=(255, 238, 210, 130), width=int(S(8)))
    front_h = Image.alpha_composite(front_h, spec2.filter(ImageFilter.GaussianBlur(radius=S(2.0))))

    # Fresh draw handle on composited front_h so raised visor & hinges render on top!
    fhd = ImageDraw.Draw(front_h)

    # Clearly legible FLIPPED-UP curved clear visor shield perched above the helmet crown!
    # Explains hilariously why he can slurp noodles in space!
    visor_band = cubic_bezier((492, 266), (576, 178), (736, 178), (820, 266), 34)
    v_fill = cubic_bezier((492, 266), (584, 218), (728, 218), (820, 266), 34)
    v_poly = visor_band + list(reversed(v_fill))
    fhd.polygon(SP(v_poly), fill=rgba(hex_rgb("#88DFFF"), 66))
    stroke_variable_width(fhd, SP(visor_band), S(7.5), S(7.5), rgba(hex_rgb("#73D0F2"), 195))
    stroke_variable_width(fhd, SP([(x, y - 2) for x, y in visor_band]), S(3.0), S(3.0), (245, 252, 255, 240))
    # Metallic hinge arms anchoring the raised visor cleanly to the outer helmet pods
    fhd.line(SP([(464, 386), (492, 266)]), fill=rgba(C_INK_SUIT, 230), width=int(S(7.5)))
    fhd.line(SP([(464, 386), (492, 266)]), fill=rgba(hex_rgb("#DCE5F2"), 255), width=int(S(3.8)))
    fhd.line(SP([(848, 386), (820, 266)]), fill=rgba(C_INK_SUIT, 230), width=int(S(7.5)))
    fhd.line(SP([(848, 386), (820, 266)]), fill=rgba(hex_rgb("#DCE5F2"), 255), width=int(S(3.8)))
    for hx, hy in [(462, 388), (850, 388)]:
        fhd.ellipse((S(hx - 14), S(hy - 20), S(hx + 14), S(hy + 20)), fill=rgba(hex_rgb("#E1EAF6"), 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.5)))
        fhd.ellipse((S(hx - 7), S(hy - 7), S(hx + 7), S(hy + 7)), fill=rgba(C_ORANGE_MID, 255))
    # Glowing green "snack hatch open" indicator dot!
    fhd.ellipse((S(456), S(360), S(468), S(372)), fill=rgba(hex_rgb("#54F5A4"), 255), outline=rgba(C_INK_SUIT, 210), width=int(S(1.4)))

    # Cyan Earthshine rim glow along left dome edge
    eglow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(eglow).arc((S(hcx - hr + 5), S(hcy - hr + 5), S(hcx + hr - 5), S(hcy + hr - 5)), start=142, end=222, fill=rgba(hex_rgb("#68E6FF"), 165), width=int(S(11)))
    front_h = Image.alpha_composite(front_h, eglow.filter(ImageFilter.GaussianBlur(radius=S(5.0))))
    rig = Image.alpha_composite(rig, front_h)
    return rig


def composite_tilted_corgi(canvas: Image.Image) -> Image.Image:
    """Place safety tether behind rig, cast soft shadow, and tilt corgi into weightless zero-G pose."""
    # Exact hip D-ring anchor after rotation — loop tether gracefully RIGHT above the tail & kicking boot!
    hip_pt = C_PT((777, 705))
    tether_pts = cubic_bezier(hip_pt, (868, 668), (924, 650), (956, 728), steps=44)
    tether_coiled = []
    for i, (x, y) in enumerate(tether_pts):
        t = i / (len(tether_pts) - 1)
        nx, ny = sample_polyline_normal(tether_pts, i)
        w = math.sin(t * math.pi * 10.0) * 6.5 * math.sin(t * math.pi)
        tether_coiled.append((x + nx * w, y + ny * w))
    t_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(t_layer)
    stroke_variable_width(td, SP(tether_coiled), S(9.0), S(9.0), rgba(hex_rgb("#131B2E"), 225))
    stroke_variable_width(td, SP(tether_coiled), S(5.6), S(5.6), rgba(hex_rgb("#EB8038"), 255))
    stroke_variable_width(td, SP([(x - 1, y - 1.5) for x, y in tether_coiled]), S(1.8), S(1.8), rgba(hex_rgb("#FFD2A6"), 205))
    canvas = Image.alpha_composite(canvas, t_layer)

    rig = build_corgi_rig()
    # PIL rotates counter-clockwise for positive angle, so negate CORGI_TILT (which uses screen-down y clockwise).
    tilted = rig.rotate(-CORGI_TILT, resample=Image.Resampling.BICUBIC, center=S(CORGI_PIVOT[0]), expand=False) if False else rig.rotate(
        -CORGI_TILT, resample=Image.Resampling.BICUBIC, center=(S(CORGI_PIVOT[0]), S(CORGI_PIVOT[1])), expand=False
    )

    # Soft floating drop shadow derived directly from the tilted rig alpha silhouette!
    sil = tilted.split()[3]
    sh_shifted = ImageChops.offset(sil, int(S(-10)), int(S(14)))
    sh_blur = sh_shifted.filter(ImageFilter.GaussianBlur(radius=S(20)))
    sh = Image.new("RGBA", (W, H), (6, 12, 30, 0))
    sh.putalpha(sh_blur.point(lambda p: (p * 125) // 255))
    canvas = Image.alpha_composite(canvas, sh)

    # Composite tilted corgi!
    canvas = Image.alpha_composite(canvas, tilted)
    return canvas


# ---------------------------------------------------------------------------
# Ramen Cup, Chopsticks, Hero Noodle Slurp & Zero-G Gag
# ---------------------------------------------------------------------------


def draw_ramen_cup(canvas: Image.Image) -> Image.Image:
    cx, cy = 244.0, 742.0
    ang = 18.0

    def P(x: float, y: float) -> Pt:
        return rot_pt((cx + x, cy + y), (cx, cy), ang)

    # Peeled foil cup lid hovering playfully beside the cup rim!
    lid_cx, lid_cy = 108.0, 622.0
    lid_pts = [rot_pt((lid_cx + math.cos(2 * math.pi * i / 30) * 56, lid_cy + math.sin(2 * math.pi * i / 30) * 18), (lid_cx, lid_cy), -24) for i in range(30)]
    canvas = soft_drop_shadow(canvas, lambda d: d.polygon(SP(lid_pts), fill=255), offset=(4, 10), blur=12, color=(5, 10, 26, 130))
    lid_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lidd = ImageDraw.Draw(lid_layer)
    lidd.polygon(SP([(x, y + 4.5) for x, y in lid_pts]), fill=rgba(hex_rgb("#BFCBE0"), 255), outline=rgba(C_INK_COOL, 220), width=int(S(2)))
    lidd.polygon(SP(lid_pts), fill=rgba(hex_rgb("#FAF2E6"), 255), outline=rgba(C_INK_WARM, 215), width=int(S(2)))
    lid_stripe = [rot_pt((lid_cx + math.cos(2 * math.pi * i / 28) * 40, lid_cy + math.sin(2 * math.pi * i / 28) * 11), (lid_cx, lid_cy), -24) for i in range(28)]
    lidd.polygon(SP(lid_stripe), fill=rgba(C_CUP_RED, 238))
    lidd.ellipse((S(lid_cx - 10), S(lid_cy - 5), S(lid_cx + 10), S(lid_cy + 5)), fill=rgba(hex_rgb("#FFD86B"), 255))
    canvas = Image.alpha_composite(canvas, lid_layer)

    # Cup drop shadow
    cup_body = [P(-86, -76), P(86, -76), P(58, 92), P(-58, 92)]
    canvas = soft_drop_shadow(canvas, lambda d: d.polygon(SP(cup_body), fill=255), offset=(6, 16), blur=18, color=(5, 9, 24, 155))

    # Tapered cup body
    cup_mask = Image.new("L", (W, H), 0)
    bot_curve = cubic_bezier(P(-58, 86), P(-32, 106), P(32, 106), P(58, 86), 20)
    ImageDraw.Draw(cup_mask).polygon(SP([P(-88, -76), P(88, -76)] + list(reversed(bot_curve))), fill=255)
    cfill = make_linear_gradient(
        (W, H),
        S(P(-92, 0)),
        S(P(92, 0)),
        [
            (0.0, rgba(hex_rgb("#DFCCB4"), 255)),
            (0.28, rgba(C_CUP_CREAM, 255)),
            (0.68, rgba(hex_rgb("#F7E2C6"), 255)),
            (1.0, rgba(hex_rgb("#BF9E82"), 255)),
        ],
        step=3,
        bbox=(S(cx - 125), S(cy - 125), S(cx + 125), S(cy + 135)),
    )
    canvas = composite_shaded_shape(canvas, cup_mask, cfill, rgba(C_INK_WARM, 240), 2.8)

    band_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(band_layer)
    b1 = [P(-90, -52), P(90, -52), P(78, 22), P(-78, 22)]
    bd.polygon(SP(b1), fill=rgba(C_CUP_RED, 255))
    b_grad = make_linear_gradient(
        (W, H),
        S(P(-88, 0)),
        S(P(88, 0)),
        [
            (0.0, rgba(C_CUP_RED_LO, 130)),
            (0.32, rgba(C_CUP_RED_HI, 125)),
            (0.75, rgba(C_CUP_RED, 0)),
            (1.0, rgba(C_CUP_RED_LO, 175)),
        ],
        step=3,
        bbox=(S(cx - 120), S(cy - 90), S(cx + 120), S(cy + 65)),
    )
    b1_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(b1_mask).polygon(SP(b1), fill=255)
    band_layer.paste(Image.alpha_composite(band_layer, b_grad), (0, 0), b1_mask)
    bd.line(SP([P(-86, -54), P(86, -54)]), fill=rgba(hex_rgb("#FFD666"), 255), width=int(S(5.5)))
    bd.line(SP([P(-78, 24), P(78, 24)]), fill=rgba(hex_rgb("#FFD666"), 255), width=int(S(5.5)))
    # Cute wavy decorative stripe lower cup
    wave_pts = [P(-70 + i * 14, 52 + (5.5 if i % 2 else -5.5)) for i in range(11)]
    wave_bot = [P(70 - i * 14, 72) for i in range(11)]
    bd.polygon(SP(catmull_rom_chain(wave_pts, 6) + wave_bot), fill=rgba(hex_rgb("#EC5E4E"), 240))
    # Stylized ramen emblem medallion
    em = P(-4, -15)
    em_pts = [rot_pt((em[0] + math.cos(2 * math.pi * i / 28) * 32, em[1] + math.sin(2 * math.pi * i / 28) * 26), em, ang) for i in range(28)]
    bd.polygon(SP(em_pts), fill=rgba(C_CUP_CREAM, 255), outline=rgba(hex_rgb("#FFD666"), 255), width=int(S(4.0)))
    bd.chord((S(em[0] - 16), S(em[1] - 12), S(em[0] + 16), S(em[1] + 18)), start=0, end=180, fill=rgba(C_CUP_RED, 255))
    bd.line(SP([P(-16, -24), P(8, -19)]), fill=rgba(C_INK_WARM, 230), width=int(S(2.5)))
    bd.line(SP([P(-13, -19), P(10, -15)]), fill=rgba(C_INK_WARM, 230), width=int(S(2.5)))
    band_clipped = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    band_clipped.paste(band_layer, (0, 0), cup_mask)
    canvas = Image.alpha_composite(canvas, band_clipped)

    # Thick rolled rim + rich golden broth pool + lush noodle nest!
    rim_outer = [P(math.cos(2 * math.pi * i / 40) * 90, -76 + math.sin(2 * math.pi * i / 40) * 32) for i in range(40)]
    rim_inner = [P(math.cos(2 * math.pi * i / 40) * 80, -76 + math.sin(2 * math.pi * i / 40) * 25) for i in range(40)]
    top_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(top_layer).polygon(SP(rim_outer), fill=rgba(hex_rgb("#FFFBF2"), 255), outline=rgba(C_INK_WARM, 240), width=int(S(2.8)))

    broth_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(broth_mask).polygon(SP(rim_inner), fill=255)
    bfill = make_radial_gradient(
        (W, H),
        S(P(-15, -80)),
        S(95),
        [
            (0.0, rgba(C_BROTH_HI, 255)),
            (0.55, rgba(C_BROTH_MID, 255)),
            (1.0, rgba(C_BROTH_LO, 255)),
        ],
        step=2,
        clamp_edge=False,
    )
    top_layer.paste(bfill, (0, 0), broth_mask)
    # Lush mound of wavy noodles peeking inside the broth
    nood_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    nd = ImageDraw.Draw(nood_layer)
    for row in [-86, -77, -68, -60]:
        npts = [P(-64 + i * 16, row + math.sin(i * 1.45 + row * 0.5) * 6.5) for i in range(9)]
        sm = catmull_rom_chain(npts, 10)
        stroke_variable_width(nd, SP(sm), S(10.8), S(9.8), rgba(C_NOODLE_SH, 255))
        stroke_variable_width(nd, SP([(x, y - 1.5) for x, y in sm]), S(7.8), S(7.2), rgba(C_NOODLE_MID, 255))
        stroke_variable_width(nd, SP([(x - 0.8, y - 2.6) for x, y in sm]), S(3.2), S(2.8), rgba(C_NOODLE_HI, 225))
    nc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    nc.paste(nood_layer, (0, 0), broth_mask)
    top_layer = Image.alpha_composite(top_layer, nc)

    for ox, oy in [(-40, -70), (26, -80), (-8, -62), (48, -70)]:
        sp = P(ox, oy)
        top_layer = draw_scallion(top_layer, sp[0], sp[1], 7.0, angle=ang)
    ImageDraw.Draw(top_layer).polygon(SP(rim_inner), outline=rgba(hex_rgb("#8C4810"), 200), width=int(S(2.0)))
    return Image.alpha_composite(canvas, top_layer)


def draw_chopsticks_and_noodle_slurp(canvas: Image.Image) -> Image.Image:
    """Crisp pinching chopsticks, fanned wavy lifted noodles, and hero S-curve slurp straight to corgi's mouth!"""
    # Exact transformed mouth & paw coordinates after CORGI_TILT!
    mouth_pt = C_PT((646, 472))
    paw_pt = C_PT((468, 566))

    def draw_stick(p0: Pt, p1: Pt, w0: float, w1: float, dark: bool = False) -> Image.Image:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        stroke_variable_width(d, SP([p0, p1]), S(w0 + 3.8), S(w1 + 3.8), rgba(C_INK_WARM, 240))
        base_c = hex_rgb("#B2753E") if dark else hex_rgb("#D89B5B")
        hi_c = hex_rgb("#E3AE72") if dark else hex_rgb("#F7CB92")
        stroke_variable_width(d, SP([p0, p1]), S(w0), S(w1), rgba(base_c, 255))
        d.line(SP([(p0[0], p0[1] - 2), (p1[0], p1[1] - 1)]), fill=rgba(hi_c, 220), width=int(S(max(2.0, w1 * 0.45))))
        return Image.alpha_composite(canvas, layer)

    def draw_noodle_strand(ctrl_pts: Sequence[Pt], width: float = 11.5) -> Image.Image:
        sm = catmull_rom_chain(ctrl_pts, samples_per_seg=14)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        stroke_variable_width(d, SP(sm), S(width + 4.4), S(width + 3.8), rgba(hex_rgb("#8C4E12"), 240))
        stroke_variable_width(d, SP(sm), S(width), S(width * 0.94), rgba(C_NOODLE_SH, 255))
        stroke_variable_width(d, SP([(x - 0.8, y - 1.7) for x, y in sm]), S(width * 0.78), S(width * 0.72), rgba(C_NOODLE_MID, 255))
        stroke_variable_width(d, SP([(x - 1.3, y - 3.0) for x, y in sm]), S(width * 0.34), S(width * 0.28), rgba(C_NOODLE_HI, 240))
        return Image.alpha_composite(canvas, layer)

    # Back chopstick angled slightly UP from pinch point (creates a realistic V-grip!)
    canvas = draw_stick((paw_pt[0] + 56, paw_pt[1] - 46), (312, 594), 11.8, 5.0, dark=True)

    # Organic fanned wavy noodle strands pulled gracefully out of the cup nest!
    cup_to_stick_1 = [(238, 668), (242, 622), (274, 590), (308, 558), (344, 588), (372, 552)]
    cup_to_stick_2 = [(274, 672), (288, 626), (312, 598), (340, 566), (376, 592)]
    cup_to_stick_3 = [(306, 682), (336, 646), (342, 610), (368, 588)]
    canvas = draw_noodle_strand(cup_to_stick_3, 10.2)
    canvas = draw_noodle_strand(cup_to_stick_2, 10.8)
    canvas = draw_noodle_strand(cup_to_stick_1, 11.4)

    # HERO SLURP RIBBON: joyful silky wavy S-curve sweeping straight into the corgi's open mouth!
    mid_x = lerp(352, mouth_pt[0], 0.5)
    mid_y = lerp(586, mouth_pt[1], 0.5)
    hero_slurp_1 = [
        (348, 588),
        (388, 540),
        (434, 546),
        (mid_x - 20, mid_y - 26),
        (mid_x + 36, mid_y - 8),
        (mouth_pt[0] - 44, mouth_pt[1] - 18),
        mouth_pt,
    ]
    hero_slurp_2 = [
        (356, 584),
        (398, 558),
        (444, 520),
        (mid_x - 4, mid_y - 2),
        (mid_x + 48, mid_y - 28),
        (mouth_pt[0] - 34, mouth_pt[1] + 6),
        (mouth_pt[0] + 4, mouth_pt[1] + 2),
    ]
    canvas = draw_noodle_strand(hero_slurp_2, 10.4)
    canvas = draw_noodle_strand(hero_slurp_1, 12.2)

    # Escaping rogue curly zero-G noodles floating upward across dark starry space!
    canvas = draw_noodle_strand([(216, 556), (250, 518), (234, 476), (278, 448), (268, 408)], 9.8)
    canvas = draw_noodle_strand([(370, 446), (398, 416), (380, 384), (420, 358), (458, 376)], 9.4)

    # Front chopstick angled slightly DOWN from hand (classic chopstick pinch!)
    canvas = draw_stick((paw_pt[0] + 60, paw_pt[1] - 26), (324, 622), 12.0, 5.2, dark=False)

    # Cute chubby white gloved left paw wrapping snugly around the chopsticks!
    paw_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pd = ImageDraw.Draw(paw_layer)
    px, py = paw_pt
    pd.ellipse((S(px - 30), S(py - 26), S(px + 32), S(py + 26)), fill=rgba(C_SUIT_MID, 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.8)))
    for fx, fy, fr in [(px - 12, py - 18, 11), (px + 6, py - 24, 11.5), (px + 24, py - 18, 10.5)]:
        pd.ellipse((S(fx - fr), S(fy - fr), S(fx + fr), S(fy + fr)), fill=rgba(C_SUIT_HI, 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.4)))
    pd.ellipse((S(px - 2), S(py + 2), S(px + 26), S(py + 24)), fill=rgba(C_SUIT_HI, 255), outline=rgba(C_INK_SUIT, 235), width=int(S(2.4)))
    pd.ellipse((S(px - 14), S(py - 28), S(px + 14), S(py - 16)), fill=(255, 255, 255, 220))
    return Image.alpha_composite(canvas, paw_layer)


def draw_zero_g_gag_props(canvas: Image.Image) -> Image.Image:
    """Floating narutomaki, egg half, scallions, and jewel-like amber broth droplets arcing across space."""
    canvas = draw_narutomaki(canvas, 342, 326, 30.0, angle=-18)
    canvas = draw_soft_boiled_egg(canvas, 184, 434, 34.0, 26.0, angle=24)

    for sx, sy, sr, sa in [
        (292, 412, 11.5, -22),
        (422, 306, 10.5, 32),
        (244, 530, 9.5, 18),
        (456, 452, 10.0, -35),
        (366, 488, 9.0, 12),
    ]:
        canvas = draw_scallion(canvas, sx, sy, sr, sa)

    droplets = [
        (312, 514, 13.5, 1.08, -28),
        (274, 466, 8.2, 1.0, 0),
        (226, 376, 10.5, 1.12, -35),
        (386, 384, 7.2, 1.0, 0),
        (444, 348, 12.0, 1.08, 25),
        (476, 414, 6.2, 1.0, 0),
        (410, 266, 9.2, 1.06, -15),
        (314, 258, 5.8, 1.0, 0),
        (166, 516, 8.8, 1.15, -40),
        (194, 582, 11.2, 1.1, -18),
        (392, 594, 7.5, 1.0, 0),
        (518, 462, 5.5, 1.0, 0),
        (554, 492, 4.8, 1.0, 0),
        (268, 324, 6.0, 1.0, 0),
    ]
    for dx, dy, dr, st, ang in droplets:
        canvas = draw_broth_droplet(canvas, dx, dy, dr, st, ang)
    return canvas


def cinematic_finish(canvas: Image.Image) -> Image.Image:
    vig = make_radial_gradient(
        (W, H),
        (S(500), S(490)),
        S(780),
        [
            (0.0, (0, 0, 0, 0)),
            (0.70, (0, 0, 0, 0)),
            (1.0, (4, 8, 22, 105)),
        ],
        step=6,
    )
    return Image.alpha_composite(canvas, vig)


# ---------------------------------------------------------------------------
# Main render pipeline
# ---------------------------------------------------------------------------


def render(output_path: str) -> None:
    rng = random.Random(20261223)

    canvas = build_cabin_background()
    win = build_window_space_and_earth(rng)
    canvas = Image.alpha_composite(canvas, win)
    canvas = draw_window_bezel(canvas)

    canvas = draw_steam_wisps(canvas, alpha_scale=0.85)
    canvas = composite_tilted_corgi(canvas)

    canvas = draw_ramen_cup(canvas)
    canvas = draw_chopsticks_and_noodle_slurp(canvas)
    canvas = draw_zero_g_gag_props(canvas)
    canvas = cinematic_finish(canvas)

    final = canvas.convert("RGB").resize((FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS)
    final.save(output_path, format="PNG", optimize=True, compress_level=9)
    size_bytes = os.path.getsize(output_path)
    print(f"Rendered {output_path}: {final.size[0]}x{final.size[1]}, {size_bytes:,} bytes ({size_bytes / 1024:.1f} KiB)")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    render(os.path.join(here, "entry.png"))
