#!/usr/bin/env python3
"""Astral Age — One Minute of Star Magic.

Procedurally generates a 60-second vertical (720x1280) 80s New Age space
magic fantasy pilot, entirely from original code: nebula skies, chrome
geometry, glowing sigils, crystals, a hooded traveller, and original synth
pad music. No external assets, no network, no borrowed clips/art/music.
Deterministic: fixed seed, so every run produces the same video.

Run:  python3 generate_video.py
Writes: video.mp4, keyframes.jpg (exact make.fun sheet commands), prints path.
Requires: numpy, Pillow, ffmpeg/ffprobe on PATH.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 1987
W, H = 720, 1280
FPS = 24
DURATION = 60.0
SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- palette
def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def palette_map(v):
    """Map 0..1 float array through a nebula palette."""
    stops = [
        (0.00, (8, 4, 26)),
        (0.25, (38, 12, 74)),
        (0.45, (96, 32, 128)),
        (0.62, (198, 52, 164)),
        (0.78, (255, 94, 160)),
        (0.90, (255, 170, 110)),
        (1.00, (255, 232, 190)),
    ]
    out = np.zeros(v.shape + (3,), dtype=np.uint8)
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        m = (v >= t0) & (v <= t1)
        if not np.any(m):
            continue
        t = np.clip((v[m] - t0) / max(t1 - t0, 1e-9), 0, 1)
        for ch in range(3):
            out[m, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    return out


def noise_field(rng, w, h, octaves=((12, 20, 1.0), (24, 40, 0.55), (48, 80, 0.28))):
    """Smooth multi-octave value noise, 0..1."""
    acc = np.zeros((h, w), dtype=np.float64)
    total = 0.0
    for gw, gh, amp in octaves:
        small = rng.random((gh, gw))
        img = Image.fromarray((small * 255).astype(np.uint8)).resize(
            (w, h), Image.BICUBIC)
        acc += np.asarray(img, dtype=np.float64) / 255.0 * amp
        total += amp
    acc /= total
    return (acc - acc.min()) / max(acc.max() - acc.min(), 1e-9)


def nebula_bg(rng, w=W, h=H, warm=0.0):
    v = noise_field(rng, w, h)
    # add a soft radial glow offset from centre
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w * (0.5 + 0.15 * warm), h * 0.38
    d = np.sqrt(((xx - cx) / (w * 0.55)) ** 2 + ((yy - cy) / (h * 0.45)) ** 2)
    glow = np.clip(1 - d, 0, 1) ** 2 * 0.35
    v = np.clip(v * 0.85 + glow, 0, 1)
    img = Image.fromarray(palette_map(v))
    return img


def add_stars(img, rng, n=260, bright=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.choice([1, 1, 1, 2, 2, 3])
        b = int(rng.uniform(120, 255) * bright)
        col = (255, 255, 255, b) if rng.random() < 0.7 else (180, 220, 255, b)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r >= 3 and rng.random() < 0.5:
            d.line([x - 6, y, x + 6, y], fill=(255, 255, 255, 120), width=1)
            d.line([x, y - 6, x, y + 6], fill=(255, 255, 255, 120), width=1)
    return img


def glow_layer(img, draw_fn, blur=18):
    """Draw glowing shapes on a transparent layer, blur it, composite."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer, "RGBA"))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(layer)
    crisp = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(crisp, "RGBA"))
    img.alpha_composite(crisp)
    return img


def chrome_sphere(img, cx, cy, r, rim=(255, 120, 220)):
    """A chrome ball: vertical gradient + offset highlight + coloured rim."""
    yy, xx = np.mgrid[0:2 * r, 0:2 * r]
    d = np.sqrt((xx - r) ** 2 + (yy - r) ** 2) / r
    mask = d <= 1.0
    grad = np.clip(0.25 + 0.75 * (1 - (yy / (2 * r))), 0, 1)
    base = np.zeros((2 * r, 2 * r, 4), dtype=np.uint8)
    for ch, (lo, hi) in enumerate([(40, 235), (45, 240), (60, 250)]):
        base[:, :, ch] = (lo + (hi - lo) * grad).astype(np.uint8)
    # magenta/teal tint bands
    tint = np.zeros((2 * r, 2 * r, 4), dtype=np.uint8)
    band = np.clip(np.sin(yy / (2 * r) * math.pi * 2.2), 0, 1)
    tint[:, :, 0] = (band * 120).astype(np.uint8)
    tint[:, :, 2] = ((1 - band) * 120).astype(np.uint8)
    base[:, :, :3] = np.clip(
        base[:, :, :3].astype(int) * 0.75 + tint[:, :, :3].astype(int) * 0.5,
        0, 255).astype(np.uint8)
    base[:, :, 3] = (mask * 255).astype(np.uint8)
    # highlight
    hy, hx = np.mgrid[0:2 * r, 0:2 * r]
    hd = np.sqrt((hx - r * 0.65) ** 2 + (hy - r * 0.6) ** 2) / (r * 0.45)
    hl = np.clip(1 - hd, 0, 1) ** 2
    base[:, :, :3] = np.clip(
        base[:, :, :3].astype(int) + (hl * 140)[..., None], 0, 255).astype(np.uint8)
    ball = Image.fromarray(base, "RGBA")
    img.alpha_composite(ball, (int(cx - r), int(cy - r)))
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - r, cy - r, cx + r, cy + r],
              outline=rim + (200,), width=3)
    return img


def draw_sigil(d, cx, cy, r, col=(255, 190, 90, 230), width=4):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=width)
    d.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82],
              outline=col, width=2)
    for k in range(12):
        a = k * math.pi / 6
        x1, y1 = cx + math.cos(a) * r * 0.88, cy + math.sin(a) * r * 0.88
        x2, y2 = cx + math.cos(a) * r * 1.0, cy + math.sin(a) * r * 1.0
        d.line([x1, y1, x2, y2], fill=col, width=3)
    # inner triangle + circle
    pts = []
    for k in range(3):
        a = -math.pi / 2 + k * 2 * math.pi / 3
        pts.append((cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r * 0.55))
    d.polygon(pts, outline=col, width=3)
    d.ellipse([cx - r * 0.22, cy - r * 0.22, cx + r * 0.22, cy + r * 0.22],
              outline=col, width=3)


def draw_traveller(d, cx, base_y, scale=1.0, facing="back",
                   robe=(12, 6, 30, 255), rim=(255, 150, 220, 220)):
    """Hooded traveller silhouette. facing: 'back' | 'front' | 'side'."""
    s = scale
    head_r = 52 * s
    head_cy = base_y - 300 * s
    # hood: pointed hood over a round head
    hood = [(cx - head_r * 0.95, head_cy + head_r * 0.55),
            (cx - head_r * 0.75, head_cy - head_r * 0.9),
            (cx, head_cy - head_r * 1.55),
            (cx + head_r * 0.75, head_cy - head_r * 0.9),
            (cx + head_r * 0.95, head_cy + head_r * 0.55),
            (cx + head_r * 0.55, head_cy + head_r * 0.85),
            (cx - head_r * 0.55, head_cy + head_r * 0.85)]
    d.polygon(hood, fill=robe)
    # face shadow
    if facing == "front":
        d.ellipse([cx - head_r * 0.55, head_cy - head_r * 0.55,
                   cx + head_r * 0.55, head_cy + head_r * 0.55],
                  fill=(4, 2, 12, 255))
        # glowing eyes
        for ex in (-0.22, 0.22):
            d.ellipse([cx + ex * head_r - 7, head_cy - 8,
                       cx + ex * head_r + 7, head_cy + 8],
                      fill=(255, 210, 120, 255))
        # small sigil on forehead
        d.ellipse([cx - 6, head_cy - head_r * 0.75, cx + 6,
                   head_cy - head_r * 0.75 + 12], fill=(255, 190, 90, 255))
    else:
        d.ellipse([cx - head_r * 0.55, head_cy - head_r * 0.55,
                   cx + head_r * 0.55, head_cy + head_r * 0.55],
                  fill=(5, 2, 14, 255))
    # shoulders + cloak
    shoulder_y = head_cy + head_r * 0.75
    cloak = [(cx - 78 * s, shoulder_y),
             (cx + 78 * s, shoulder_y),
             (cx + 118 * s, base_y),
             (cx + 88 * s, base_y - 12 * s),
             (cx + 40 * s, base_y + 6 * s),
             (cx - 40 * s, base_y + 6 * s),
             (cx - 88 * s, base_y - 12 * s),
             (cx - 118 * s, base_y)]
    d.polygon(cloak, fill=robe)
    # rim light on one side
    d.line([(cx + 78 * s, shoulder_y), (cx + 118 * s, base_y)],
           fill=rim, width=4)
    d.line([(cx + head_r * 0.75, head_cy - head_r * 0.9),
            (cx, head_cy - head_r * 1.55)], fill=rim, width=3)
    return d


# ---------------------------------------------------------------- scenes
def text_centre(img, text, y, size, fill=(255, 235, 200, 255), font_path=FONT_BOLD,
                tracking=6):
    d = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(font_path, size)
    # letter-spaced draw
    widths = [d.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = (img.width - total) / 2
    for ch, wch in zip(text, widths):
        d.text((x, y), ch, font=font, fill=fill)
        x += wch + tracking
    return img


def scene_1(rng):
    """Opening: traveller from behind, ringed planet, nebula, title."""
    img = nebula_bg(rng, warm=0.3).convert("RGBA")
    add_stars(img, rng, 300)
    # ringed planet, top third
    px, py, pr = W * 0.5, H * 0.27, 190
    glow_layer(img, lambda d: d.ellipse(
        [px - pr, py - pr, px + pr, py + pr], fill=(255, 120, 200, 90)), blur=40)
    chrome_sphere(img, px, py, pr, rim=(255, 150, 220))
    d = ImageDraw.Draw(img, "RGBA")
    # rings
    for k, (off, wd, al) in enumerate([(0, 10, 200), (26, 6, 140)]):
        d.ellipse([px - pr * 1.75, py - pr * 0.34 + off,
                   px + pr * 1.75, py + pr * 0.34 + off],
                  outline=(255, 200, 240, al), width=wd)
    # sigil ring behind traveller
    glow_layer(img, lambda d: draw_sigil(d, W * 0.5, H * 0.62, 210,
                                         col=(255, 190, 90, 120), width=3), blur=12)
    d = ImageDraw.Draw(img, "RGBA")
    draw_traveller(d, W * 0.5, H * 0.98, scale=1.35, facing="back")
    # glowing staff orb in raised hand
    glow_layer(img, lambda d: d.ellipse(
        [W * 0.5 + 138, H * 0.58, W * 0.5 + 178, H * 0.58 + 40],
        fill=(255, 220, 130, 255)), blur=14)
    text_centre(img, "ASTRAL AGE", H * 0.79, 64)
    text_centre(img, "THE HOODED TRAVELLER", H * 0.835, 24,
                fill=(220, 200, 255, 230), font_path=FONT, tracking=2)
    return img.convert("RGB")


def scene_2(rng):
    """Nebula close-up with a chrome tetrahedron."""
    img = nebula_bg(rng, warm=-0.4).convert("RGBA")
    add_stars(img, rng, 200)
    cx, cy = W * 0.5, H * 0.48
    glow_layer(img, lambda d: d.polygon(
        [(cx, cy - 260), (cx + 230, cy + 150), (cx - 230, cy + 150)],
        outline=(255, 120, 220, 220), width=5), blur=10)
    d = ImageDraw.Draw(img, "RGBA")
    # tetrahedron: faces with different shades
    d.polygon([(cx, cy - 260), (cx + 230, cy + 150), (cx, cy + 40)],
              fill=(200, 210, 235, 235))
    d.polygon([(cx, cy - 260), (cx, cy + 40), (cx - 230, cy + 150)],
              fill=(120, 130, 180, 235))
    d.polygon([(cx, cy + 40), (cx + 230, cy + 150), (cx - 230, cy + 150)],
              fill=(70, 75, 130, 235))
    d.polygon([(cx, cy - 260), (cx + 230, cy + 150), (cx - 230, cy + 150)],
              outline=(255, 255, 255, 255), width=4)
    d.line([(cx, cy - 260), (cx, cy + 40)], fill=(255, 255, 255, 255), width=3)
    glow_layer(img, lambda d: d.ellipse(
        [cx - 26, cy - 286, cx + 26, cy - 234], fill=(255, 220, 130, 255)),
        blur=16)
    return img.convert("RGB")


def crystal(img, rng, cx, base, wdt, hgt, hue):
    pts = [(cx, base - hgt), (cx + wdt * 0.55, base - hgt * 0.35),
           (cx + wdt * 0.4, base), (cx - wdt * 0.4, base),
           (cx - wdt * 0.55, base - hgt * 0.35)]
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon(pts, fill=hue + (235,))
    d.polygon([(cx, base - hgt), (cx + wdt * 0.55, base - hgt * 0.35),
               (cx + wdt * 0.4, base), (cx, base)],
              fill=(255, 255, 255, 70))
    d.polygon(pts, outline=(255, 255, 255, 220), width=3)
    glow_layer(img, lambda dd: dd.polygon(
        [(cx, base - hgt), (cx + 14, base - hgt + 14),
         (cx - 14, base - hgt + 14)], fill=(255, 255, 255, 255)), blur=10)
    return img


def scene_3(rng):
    """Floating crystal field under a violet sky."""
    img = nebula_bg(rng, warm=0.1).convert("RGBA")
    add_stars(img, rng, 240)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, H), (0, H * 0.72), (W, H * 0.66), (W, H)],
              fill=(16, 8, 40, 255))
    specs = [(0.18, 0.86, 90, 420, (150, 80, 255)),
             (0.38, 0.88, 120, 560, (255, 90, 200)),
             (0.62, 0.87, 100, 470, (60, 220, 220)),
             (0.82, 0.85, 80, 360, (255, 170, 90)),
             (0.50, 0.90, 60, 260, (200, 120, 255))]
    for fx, fy, wdt, hgt, hue in specs:
        crystal(img, rng, W * fx, H * fy, wdt, hgt, hue)
    # light beams
    glow_layer(img, lambda dd: [
        dd.polygon([(W * 0.38 - 30, 0), (W * 0.38 + 30, 0),
                    (W * 0.62 + 90, H), (W * 0.62 - 90, H)],
                   fill=(255, 150, 220, 40))], blur=20)
    return img.convert("RGB")


def scene_4(rng):
    """The sigil gate: giant glowing portal, traveller walking to it."""
    img = nebula_bg(rng, warm=0.2).convert("RGBA")
    add_stars(img, rng, 220)
    cx, cy = W * 0.5, H * 0.42
    glow_layer(img, lambda d: draw_sigil(d, cx, cy, 300,
                                         col=(255, 190, 90, 200), width=6), blur=18)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, cx, cy, 300, col=(255, 220, 140, 255), width=6)
    # portal glow disc
    glow_layer(img, lambda dd: dd.ellipse(
        [cx - 180, cy - 180, cx + 180, cy + 180], fill=(255, 160, 220, 70)),
        blur=30)
    # narrow beam of light down to the traveller (subtle, not a pillar)
    d.polygon([(cx - 18, cy + 260), (cx + 18, cy + 260),
               (cx + 55, H), (cx - 55, H)], fill=(255, 200, 120, 28))
    draw_traveller(d, W * 0.5, H * 0.99, scale=0.88, facing="back")
    return img.convert("RGB")


def scene_5(rng):
    """Chrome geometry: torus and spheres over a teal nebula."""
    img = nebula_bg(rng, warm=-0.2).convert("RGBA")
    add_stars(img, rng, 260)
    cx, cy = W * 0.5, H * 0.42
    # torus: two offset ellipses forming a ring
    d = ImageDraw.Draw(img, "RGBA")
    for k in range(3):
        d.ellipse([cx - 250, cy - 95 + k * 4, cx + 250, cy + 95 + k * 4],
                  outline=(230, 235, 250, 220 - k * 50), width=16)
    glow_layer(img, lambda dd: dd.ellipse(
        [cx - 250, cy - 95, cx + 250, cy + 95],
        outline=(120, 240, 230, 160), width=8), blur=10)
    chrome_sphere(img, W * 0.30, H * 0.72, 110, rim=(120, 240, 230))
    chrome_sphere(img, W * 0.72, H * 0.74, 85, rim=(255, 120, 220))
    # small orbiting sigil
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, W * 0.5, H * 0.42, 60, col=(255, 220, 140, 230), width=3)
    return img.convert("RGB")


def scene_6(rng):
    """Voyage: traveller on a floating chrome shard, comet overhead."""
    img = nebula_bg(rng, warm=0.0).convert("RGBA")
    add_stars(img, rng, 320)
    # comet
    glow_layer(img, lambda d: d.line(
        [W * 0.12, H * 0.16, W * 0.48, H * 0.30],
        fill=(255, 255, 255, 220), width=5), blur=8)
    glow_layer(img, lambda d: d.ellipse(
        [W * 0.46, H * 0.28, W * 0.52, H * 0.32], fill=(255, 255, 255, 255)),
        blur=12)
    # floating shard
    d = ImageDraw.Draw(img, "RGBA")
    shard = [(W * 0.18, H * 0.78), (W * 0.82, H * 0.74),
             (W * 0.68, H * 0.88), (W * 0.5, H * 0.98), (W * 0.32, H * 0.88)]
    d.polygon(shard, fill=(150, 155, 190, 255))
    d.polygon(shard, outline=(255, 255, 255, 230), width=4)
    d.line([(W * 0.18, H * 0.78), (W * 0.82, H * 0.74)],
           fill=(255, 220, 240, 255), width=5)
    draw_traveller(d, W * 0.5, H * 0.80, scale=0.85, facing="side")
    # staff orb glow
    glow_layer(img, lambda dd: dd.ellipse(
        [W * 0.5 + 78, H * 0.52, W * 0.5 + 108, H * 0.52 + 30],
        fill=(120, 240, 230, 255)), blur=12)
    return img.convert("RGB")


def scene_7(rng):
    """Synthwave horizon: striped sun over a glowing grid, traveller on ridge."""
    img = nebula_bg(rng, warm=0.4).convert("RGBA")
    add_stars(img, rng, 180)
    d = ImageDraw.Draw(img, "RGBA")
    horizon = int(H * 0.58)
    # striped sun
    sx, sy, sr = W * 0.5, horizon - 190, 170
    glow_layer(img, lambda dd: dd.ellipse(
        [sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 120, 90, 200)), blur=30)
    sun = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sun)
    sd.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 190, 80, 255))
    # gradient bands on sun: magenta bottom
    for k in range(6):
        y0 = sy + sr * 0.1 + k * 22
        sd.rectangle([sx - sr, y0, sx + sr, y0 + 9], fill=(255, 80, 160, 255))
    img.alpha_composite(sun)
    d = ImageDraw.Draw(img, "RGBA")
    # ground + perspective grid
    d.rectangle([0, horizon, W, H], fill=(10, 4, 30, 255))
    for k in range(-6, 7):
        x_bottom = W * 0.5 + k * W * 0.22
        d.line([(W * 0.5, horizon), (x_bottom, H)],
               fill=(255, 60, 200, 200), width=3)
    y = horizon
    step = 14
    while y < H:
        d.line([(0, y), (W, y)], fill=(60, 240, 230, 170), width=3)
        y += step
        step = int(step * 1.28) + 2
    # ridge + traveller silhouette, raised into the glow so he reads clearly
    d.polygon([(0, H * 0.94), (W * 0.3, H * 0.84), (W * 0.7, H * 0.86),
               (W, H * 0.92), (W, H), (0, H)], fill=(8, 3, 22, 255))
    draw_traveller(d, W * 0.5, H * 0.89, scale=1.05, facing="back")
    return img.convert("RGB")


def scene_8(rng):
    """Return: traveller faces the viewer, glowing eyes, nebula + planet."""
    img = nebula_bg(rng, warm=0.3).convert("RGBA")
    add_stars(img, rng, 300)
    px, py, pr = W * 0.5, H * 0.24, 150
    glow_layer(img, lambda d: d.ellipse(
        [px - pr, py - pr, px + pr, py + pr], fill=(255, 120, 200, 80)), blur=36)
    chrome_sphere(img, px, py, pr, rim=(255, 150, 220))
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([px - pr * 1.6, py - pr * 0.28, px + pr * 1.6, py + pr * 0.28],
              outline=(255, 200, 240, 180), width=8)
    glow_layer(img, lambda dd: draw_sigil(dd, W * 0.5, H * 0.60, 190,
                                          col=(255, 190, 90, 110), width=3), blur=12)
    d = ImageDraw.Draw(img, "RGBA")
    draw_traveller(d, W * 0.5, H * 0.99, scale=1.3, facing="front")
    # glowing eyes need a second pass after the hood (already drawn in front mode)
    text_centre(img, "ASTRAL AGE", H * 0.055, 52)
    return img.convert("RGB")


SCENES = [scene_1, scene_2, scene_3, scene_4,
          scene_5, scene_6, scene_7, scene_8]


# ---------------------------------------------------------------- audio
def synth_audio(path):
    """Original synth-pad music: 4 chords x 15s, bell arpeggio, low drone."""
    rng = np.random.RandomState(SEED + 7)
    t = np.arange(int(SR * DURATION)) / SR
    # chord roots (Hz) + chord tones, New Age progression Am9 - Fmaj7 - Cmaj7 - G6
    chords = [
        [110.00, 164.81, 196.00, 246.94, 329.63],   # A2 E3 G3 B3 E4
        [87.31, 174.61, 220.00, 261.63, 349.23],    # F2 F3 A3 C4 F4
        [130.81, 196.00, 246.94, 293.66, 392.00],   # C3 G3 B3 D4 G4
        [98.00, 196.00, 246.94, 293.66, 329.63],    # G2 G3 B3 D4 E4
    ]
    out = np.zeros_like(t)
    # pads: each chord 15s, slow attack/release, detuned pairs for shimmer
    for ci, tones in enumerate(chords):
        seg = (t >= ci * 15) & (t < (ci + 1) * 15)
        tt = t[seg] - ci * 15
        env = np.minimum(tt / 4.0, 1.0) * np.minimum((15 - tt) / 4.0, 1.0)
        env = np.clip(env, 0, 1) ** 1.5
        pad = np.zeros_like(tt)
        for f in tones:
            for det in (-1.5, 1.5):
                pad += np.sin(2 * np.pi * (f + det * 0.15) * tt) * 0.5
                pad += 0.35 * np.sin(2 * np.pi * 2 * (f + det * 0.15) * tt)
        pad *= 0.05
        out[seg] += pad * env
    # bell arpeggio: pentatonic A C D E G, one note every 0.5s
    penta = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25]
    for k in range(int(DURATION / 0.5)):
        start = k * 0.5
        f = penta[rng.randint(len(penta))]
        idx = (t >= start) & (t < start + 2.2)
        tt = t[idx] - start
        bell = (np.sin(2 * np.pi * f * tt)
                + 0.4 * np.sin(2 * np.pi * 2 * f * tt)
                + 0.15 * np.sin(2 * np.pi * 3 * f * tt))
        bell *= np.exp(-tt * 2.2) * 0.16
        # pan alternates gently
        out[idx] += bell
    # low drone A1
    out += 0.05 * np.sin(2 * np.pi * 55.0 * t)
    # stereo: duplicate with slight delay shimmer
    stereo = np.stack([out, np.roll(out, 220)], axis=1)
    peak = np.max(np.abs(stereo))
    stereo = (stereo / peak * 0.85).astype(np.float32)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((stereo * 32767).astype(np.int16).tobytes())
    return path


# ---------------------------------------------------------------- assembly
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit(1)
    return r


def main():
    rng = np.random.RandomState(SEED)
    scene_files = []
    for i, fn in enumerate(SCENES):
        img = fn(rng)
        p = os.path.join(HERE, f"scene-{i}.png")
        img.save(p)
        scene_files.append(p)
        print(f"scene {i}: {p}")

    audio = os.path.join(HERE, "audio.wav")
    synth_audio(audio)
    print("audio:", audio)

    # Assemble: slow push-in (zoompan) per shot, 1s crossfades.
    # 8 clips x 200 frames @24fps = 8.33s each; total ~59.7s.
    inputs = []
    filters = []
    for i, p in enumerate(scene_files):
        inputs += ["-loop", "1", "-t", "8.34", "-i", p]
        filters.append(
            f"[{i}:v]zoompan=z='min(1+0.0004*on,1.08)':d=200:s={W}x{H}:fps={FPS},"
            f"format=yuv420p[v{i}]")
    chain = f"[v0][v1]xfade=transition=fade:duration=1:offset=7.33[x1]"
    off = 7.33
    for k in range(2, 8):
        chain += (f";[x{k-1}][v{k}]xfade=transition=fade:duration=1:"
                  f"offset={off + 7.34:.2f}[x{k}]")
        off += 7.34
    filters.append(chain)
    video = os.path.join(HERE, "video.mp4")
    cmd = (["ffmpeg", "-v", "error", "-y"] + inputs +
           ["-i", audio, "-filter_complex", ";".join(filters),
            "-map", "[x7]", "-map", "8:a", "-c:v", "libx264", "-preset", "medium",
            "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-t", "60", "-shortest", video])
    run(cmd)
    print("video:", video)

    # keyframes.jpg with the EXACT make.fun commands.
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", video],
                       capture_output=True, text=True, check=True).stdout.strip()
    dur = float(d)
    print(f"duration: {dur:.3f}s")
    for i in range(8):
        tt = (i + 0.5) * dur / 8
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{tt:.3f}", "-i", video,
             "-frames:v", "1", "-vf",
             "scale=248:441:force_original_aspect_ratio=decrease,"
             "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(HERE, f"still-{i}.png")])
    run(["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(HERE, "still-%d.png"),
         "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1", "-q:v", "3",
         os.path.join(HERE, "keyframes.jpg")])
    for i in range(8):
        os.remove(os.path.join(HERE, f"still-{i}.png"))
    for p in scene_files:
        os.remove(p)
    os.remove(audio)
    kf = os.path.join(HERE, "keyframes.jpg")
    print("keyframes:", kf, os.path.getsize(kf), "bytes")
    print(os.path.join(HERE, "video.mp4"))


if __name__ == "__main__":
    main()
