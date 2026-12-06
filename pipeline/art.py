"""Characters and backgrounds.

YOUR OWN ART (recommended): put transparent PNGs here and they are used automatically
  assets/characters/<id>/neutral.png   - character, mouth closed   (required)
  assets/characters/<id>/talk.png      - same pose, mouth open     (for lip sync)
  assets/characters/<id>/blink.png     - same pose, eyes closed
  assets/characters/<id>/surprised.png - optional, used for surprised/excited lines
  assets/backgrounds/<name>.png        - 16:9 background (e.g. lab.png, park.png)
  assets/fonts/*.ttf                   - optional kids font (e.g. Fredoka from Google Fonts)
Make them with ChatGPT / Gemini (same character, white background), then remove the
background (remove.bg or Photopea). All variants of one character must be the same size.

PLACEHOLDER ART: if no PNGs exist, simple cartoon versions are drawn in code below.
"""
import glob
import math
import random
import subprocess
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .common import ASSETS, SHOW

SS = 2  # supersampling for smooth placeholder drawings


# ------------------------------------------------------------------ fonts
@lru_cache(None)
def font_path():
    for p in sorted(glob.glob(str(ASSETS / "fonts" / "*.[ot]tf"))):
        return p
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/opentype/inter/Inter-Bold.otf"]:
        if glob.os.path.exists(p):
            return p
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans-serif:bold"], capture_output=True,
                             text=True).stdout.strip()
        return out or None
    except FileNotFoundError:
        return None


@lru_cache(None)
def font(size):
    p = font_path()
    if p:
        f = ImageFont.truetype(p, size)
        for name in (b"Bold", "Bold", b"SemiBold"):   # bold weight for variable fonts like Fredoka
            try:
                f.set_variation_by_name(name)
                break
            except Exception:
                continue
        return f
    return ImageFont.load_default(size)


# ------------------------------------------------------------------ helpers
def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _shade(rgb, f):
    return tuple(max(0, min(255, int(v * f))) for v in rgb)


def _canvas(w, h):
    return Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))


def _finish(img):
    w, h = img.size
    return img.resize((w // SS, h // SS), Image.LANCZOS)


def _e(d, box, **kw):
    d.ellipse([v * SS for v in box], **kw)


def _r(d, box, rad, **kw):
    d.rounded_rectangle([v * SS for v in box], radius=rad * SS, **kw)


def _p(d, pts, **kw):
    d.polygon([(x * SS, y * SS) for x, y in pts], **kw)


def _l(d, pts, width, **kw):
    d.line([(x * SS, y * SS) for x, y in pts], width=width * SS, **kw)


OUT = (40, 40, 60, 255)


def _eyes(d, cx, cy, gap, r, state, pupil=(30, 30, 50)):
    for sx in (-1, 1):
        x = cx + sx * gap
        if state == "blink":
            _l(d, [(x - r, cy), (x + r, cy)], 5, fill=OUT)
            continue
        rr = r * (1.25 if state == "surprised" else 1)
        _e(d, (x - rr, cy - rr, x + rr, cy + rr), fill="white", outline=OUT, width=4 * SS)
        pr = rr * 0.48
        _e(d, (x - pr + 3, cy - pr + 2, x + pr + 3, cy + pr + 2), fill=pupil)
        _e(d, (x + 2, cy - pr + 2, x + 2 + pr * 0.6, cy - pr + 2 + pr * 0.6), fill="white")


def _mouth(d, cx, cy, w, state, color=(150, 40, 60)):
    if state in ("talk", "surprised"):
        h = w * (0.75 if state == "talk" else 0.9)
        ww = w * (1 if state == "talk" else 0.6)
        _e(d, (cx - ww / 2, cy - h / 3, cx + ww / 2, cy + h * 2 / 3), fill=color, outline=OUT, width=4 * SS)
        _e(d, (cx - ww / 4, cy + h / 4, cx + ww / 4, cy + h * 0.6), fill=(240, 120, 130))
    else:
        d.arc([(cx - w / 2) * SS, (cy - w / 2) * SS, (cx + w / 2) * SS, (cy + w / 3) * SS],
              20, 160, fill=OUT, width=5 * SS)


# ------------------------------------------------------------------ placeholder characters
def draw_bolt(state, color):
    W, H = 360, 520
    im = _canvas(W, H)
    d = ImageDraw.Draw(im)
    c = _hex(color)
    dark = _shade(c, 0.7)
    # wheels / legs
    _r(d, (95, 440, 165, 510), 20, fill=(70, 75, 95), outline=OUT, width=4 * SS)
    _r(d, (195, 440, 265, 510), 20, fill=(70, 75, 95), outline=OUT, width=4 * SS)
    # arms
    _r(d, (25, 270, 75, 400), 22, fill=dark, outline=OUT, width=4 * SS)
    _r(d, (285, 270, 335, 400), 22, fill=dark, outline=OUT, width=4 * SS)
    # body
    _r(d, (65, 250, 295, 455), 40, fill=c, outline=OUT, width=5 * SS)
    _r(d, (115, 300, 245, 400), 18, fill=(230, 245, 255), outline=OUT, width=4 * SS)
    for i, col in enumerate([(255, 90, 90), (255, 210, 60), (90, 220, 120)]):
        _e(d, (130 + i * 38, 335, 152 + i * 38, 357), fill=col, outline=OUT, width=3 * SS)
    # antenna
    _l(d, [(180, 70), (180, 30)], 6, fill=OUT)
    _e(d, (164, 10, 196, 42), fill=(255, 200, 60), outline=OUT, width=4 * SS)
    # head
    _r(d, (50, 65, 310, 255), 55, fill=c, outline=OUT, width=5 * SS)
    _r(d, (80, 95, 280, 230), 40, fill=(225, 240, 255), outline=OUT, width=4 * SS)
    _eyes(d, 180, 150, 48, 26, state)
    _mouth(d, 180, 200, 44, state)
    # cheeks
    _e(d, (95, 185, 120, 205), fill=(255, 150, 170, 170))
    _e(d, (240, 185, 265, 205), fill=(255, 150, 170, 170))
    return _finish(im)


def draw_mia(state, color):
    W, H = 340, 540
    im = _canvas(W, H)
    d = ImageDraw.Draw(im)
    skin, hair, dress = (247, 205, 170), (95, 55, 35), _hex(color)
    # legs + shoes
    _r(d, (130, 420, 158, 510), 12, fill=skin, outline=OUT, width=3 * SS)
    _r(d, (182, 420, 210, 510), 12, fill=skin, outline=OUT, width=3 * SS)
    _r(d, (118, 495, 165, 525), 14, fill=(90, 90, 200), outline=OUT, width=3 * SS)
    _r(d, (176, 495, 223, 525), 14, fill=(90, 90, 200), outline=OUT, width=3 * SS)
    # arms
    _r(d, (70, 260, 102, 390), 15, fill=skin, outline=OUT, width=3 * SS)
    _r(d, (238, 260, 270, 390), 15, fill=skin, outline=OUT, width=3 * SS)
    # dress
    _p(d, [(125, 245), (215, 245), (265, 440), (75, 440)], fill=dress, outline=OUT, width=4 * SS)
    _r(d, (120, 238, 220, 290), 20, fill=dress, outline=OUT, width=4 * SS)
    # pigtails
    _e(d, (35, 90, 105, 190), fill=hair, outline=OUT, width=4 * SS)
    _e(d, (235, 90, 305, 190), fill=hair, outline=OUT, width=4 * SS)
    # head
    _e(d, (70, 40, 270, 250), fill=skin, outline=OUT, width=5 * SS)
    d.chord([70 * SS, 30 * SS, 270 * SS, 190 * SS], 180, 360, fill=hair, outline=OUT, width=4 * SS)
    _e(d, (150, 25, 190, 60), fill=(255, 220, 80), outline=OUT, width=3 * SS)  # hair clip
    _eyes(d, 170, 150, 40, 21, state)
    _mouth(d, 170, 205, 38, state)
    _e(d, (100, 180, 125, 200), fill=(255, 140, 150, 160))
    _e(d, (215, 180, 240, 200), fill=(255, 140, 150, 160))
    return _finish(im)


def draw_owl(state, color):
    W, H = 360, 500
    im = _canvas(W, H)
    d = ImageDraw.Draw(im)
    c = _hex(color)
    dark = _shade(c, 0.7)
    # feet
    for x in (140, 200):
        _e(d, (x - 25, 455, x + 25, 485), fill=(240, 160, 50), outline=OUT, width=3 * SS)
    # wings
    _e(d, (20, 200, 110, 420), fill=dark, outline=OUT, width=4 * SS)
    _e(d, (250, 200, 340, 420), fill=dark, outline=OUT, width=4 * SS)
    # body
    _e(d, (60, 90, 300, 470), fill=c, outline=OUT, width=5 * SS)
    _e(d, (110, 250, 250, 450), fill=(245, 225, 190), outline=OUT, width=3 * SS)
    for y in (290, 330, 370, 410):
        for x in (150, 180, 210):
            d.arc([(x - 12) * SS, (y - 8) * SS, (x + 12) * SS, (y + 8) * SS], 20, 160,
                  fill=_shade(c, 0.8), width=3 * SS)
    # ear tufts
    _p(d, [(85, 140), (95, 60), (140, 115)], fill=dark, outline=OUT, width=4 * SS)
    _p(d, [(275, 140), (265, 60), (220, 115)], fill=dark, outline=OUT, width=4 * SS)
    # graduation cap
    _p(d, [(180, 45), (290, 75), (180, 105), (70, 75)], fill=(50, 50, 70), outline=OUT, width=3 * SS)
    _l(d, [(250, 80), (262, 135)], 4, fill=(255, 210, 60))
    _eyes(d, 180, 175, 55, 34, state, pupil=(40, 30, 20))
    # glasses
    for sx in (-1, 1):
        x = 180 + sx * 55
        _e(d, (x - 43, 132, x + 43, 218), outline=(60, 60, 60), width=5 * SS)
    _l(d, [(165, 172), (195, 172)], 5, fill=(60, 60, 60))
    # beak
    if state in ("talk", "surprised"):
        _p(d, [(162, 215), (198, 215), (180, 238)], fill=(240, 160, 50), outline=OUT, width=3 * SS)
        _p(d, [(166, 244), (194, 244), (180, 262)], fill=(220, 130, 40), outline=OUT, width=3 * SS)
    else:
        _p(d, [(162, 218), (198, 218), (180, 255)], fill=(240, 160, 50), outline=OUT, width=3 * SS)
    return _finish(im)


DRAWERS = {"bolt": draw_bolt, "mia": draw_mia, "owl": draw_owl}


@lru_cache(None)
def character(cid, state, height):
    """Return RGBA image of character `cid` in `state` (neutral/talk/blink/surprised)."""
    folder = ASSETS / "characters" / cid
    img = None
    if (folder / "neutral.png").exists():
        f = folder / f"{state}.png"
        if not f.exists():
            f = folder / ("talk.png" if state == "surprised" and (folder / "talk.png").exists()
                          else "neutral.png")
        img = Image.open(f).convert("RGBA")
    else:
        drawer = DRAWERS.get(cid, draw_bolt)
        img = drawer(state, SHOW["characters"].get(cid, {}).get("color", "#88AAFF"))
    w, h = img.size
    return img.resize((max(1, int(w * height / h)), height), Image.LANCZOS)


@lru_cache(None)
def character_rot(cid, state, height, angle, sx):
    img = character(cid, state, height)
    if sx != 100:
        w, h = img.size
        img = img.resize((max(2, int(w * sx / 100)), h), Image.BILINEAR)
    if angle:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    return img


# ------------------------------------------------------------------ backgrounds
def _grad(w, h, top, bottom):
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for y in range(h):
        t = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    return im


def _cloud(d, x, y, s):
    for dx, dy, r in [(0, 0, 1), (0.9, -0.3, 1.2), (1.9, 0, 1), (0.9, 0.3, 1)]:
        rr = 45 * s * r
        d.ellipse([x + dx * 50 * s - rr, y + dy * 50 * s - rr, x + dx * 50 * s + rr, y + dy * 50 * s + rr],
                  fill=(255, 255, 255))


def _tree(d, x, ground, s):
    d.rectangle([x - 18 * s, ground - 160 * s, x + 18 * s, ground], fill=(130, 85, 50))
    for dx, dy, r in [(0, -230, 85), (-60, -180, 65), (60, -180, 65)]:
        d.ellipse([x + (dx - r) * s, ground + (dy - r) * s, x + (dx + r) * s, ground + (dy + r) * s],
                  fill=(70, 170, 80))


def _outdoor(w, h, rnd, sky=((120, 200, 255), (200, 235, 255)), ground_col=(120, 205, 100)):
    im = _grad(w, h, *sky)
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.82, h * 0.06, w * 0.82 + 150, h * 0.06 + 150], fill=(255, 225, 80))
    for i in range(4):
        _cloud(d, rnd.uniform(0.05, 0.75) * w, rnd.uniform(0.08, 0.3) * h, rnd.uniform(0.7, 1.2))
    g = int(h * 0.7)
    d.ellipse([-w * 0.2, g - 120, w * 0.6, g + 300], fill=_shade(ground_col, 0.9))
    d.ellipse([w * 0.4, g - 90, w * 1.3, g + 300], fill=ground_col)
    d.rectangle([0, g + 60, w, h], fill=ground_col)
    return im, d, g


def _room(w, h, wall, floor):
    im = _grad(w, h, wall, _shade(wall, 0.9))
    d = ImageDraw.Draw(im)
    g = int(h * 0.74)
    d.rectangle([0, g, w, h], fill=floor)
    d.line([(0, g), (w, g)], fill=_shade(floor, 0.7), width=6)
    return im, d, g


def draw_background(name, w, h):
    rnd = random.Random(name)
    if name == "space":
        im = _grad(w, h, (15, 15, 50), (60, 30, 100))
        d = ImageDraw.Draw(im)
        for _ in range(260):
            x, y, r = rnd.uniform(0, w), rnd.uniform(0, h), rnd.choice([1, 2, 2, 3])
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, rnd.randint(200, 255)))
        d.ellipse([w * 0.7, h * 0.1, w * 0.7 + 260, h * 0.1 + 260], fill=(240, 140, 90))
        d.ellipse([w * 0.66, h * 0.1 + 105, w * 0.7 + 340, h * 0.1 + 160], outline=(255, 220, 150), width=10)
        d.ellipse([-w * 0.1, h * 0.78, w * 1.1, h * 1.6], fill=(170, 170, 190))
        for _ in range(8):
            x, r = rnd.uniform(0, w), rnd.uniform(20, 50)
            d.ellipse([x - r, h * 0.85 - r / 3, x + r, h * 0.85 + r / 3], fill=(140, 140, 160))
        return im
    if name in ("park", "garden"):
        im, d, g = _outdoor(w, h, rnd)
        if name == "park":
            for x in (0.08, 0.92, 0.6):
                _tree(d, w * x, g + 80, 1.1)
        else:
            d.rectangle([0, g - 10, w, g + 20], fill=(250, 240, 220))
            for x in range(0, w, 70):
                d.rectangle([x + 10, g - 90, x + 40, g + 20], fill=(250, 240, 220), outline=(200, 180, 150))
            for _ in range(40):
                x, y = rnd.uniform(0, w), rnd.uniform(g + 90, h)
                col = rnd.choice([(255, 100, 120), (255, 210, 60), (180, 120, 255), (255, 255, 255)])
                for a in range(5):
                    ax, ay = x + 14 * math.cos(a * 1.257), y + 14 * math.sin(a * 1.257)
                    d.ellipse([ax - 10, ay - 10, ax + 10, ay + 10], fill=col)
                d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(255, 200, 40))
        return im
    if name == "beach":
        im = _grad(w, h, (110, 200, 255), (210, 240, 255))
        d = ImageDraw.Draw(im)
        d.ellipse([w * 0.1, h * 0.08, w * 0.1 + 160, h * 0.08 + 160], fill=(255, 225, 80))
        for i in range(3):
            _cloud(d, w * (0.4 + i * 0.2), h * (0.1 + 0.05 * i), 0.9)
        d.rectangle([0, h * 0.5, w, h * 0.68], fill=(40, 150, 220))
        for x in range(0, w, 120):
            d.arc([x, h * 0.66 - 20, x + 120, h * 0.66 + 20], 180, 360, fill=(255, 255, 255), width=6)
        d.rectangle([0, h * 0.68, w, h], fill=(245, 215, 150))
        d.line([(w * 0.85, h * 0.75), (w * 0.85, h * 0.4)], fill=(120, 80, 50), width=10)
        d.pieslice([w * 0.73, h * 0.33, w * 0.97, h * 0.55], 180, 360, fill=(255, 90, 90))
        return im
    if name == "kitchen":
        im, d, g = _room(w, h, (255, 240, 200), (230, 200, 160))
        for x in range(0, w, 60):
            for y in range(int(h * 0.38), int(h * 0.55), 60):
                d.rectangle([x + 2, y + 2, x + 58, y + 58], outline=(230, 215, 180), width=3)
        d.rectangle([0, h * 0.55, w * 0.7, g], fill=(200, 140, 90))
        d.rectangle([0, h * 0.53, w * 0.7, h * 0.57], fill=(240, 240, 240))
        d.rounded_rectangle([w * 0.76, h * 0.2, w * 0.95, g], 20, fill=(235, 245, 250), outline=(170, 180, 190), width=5)
        d.line([(w * 0.78, h * 0.45), (w * 0.93, h * 0.45)], fill=(170, 180, 190), width=5)
        d.rectangle([w * 0.2, h * 0.1, w * 0.45, h * 0.32], fill=(150, 210, 255), outline=(255, 255, 255), width=12)
        return im
    if name == "bedroom":
        im, d, g = _room(w, h, (200, 180, 240), (180, 130, 100))
        d.rectangle([w * 0.62, h * 0.1, w * 0.88, h * 0.4], fill=(40, 50, 110), outline=(255, 255, 255), width=12)
        d.ellipse([w * 0.78, h * 0.15, w * 0.78 + 70, h * 0.15 + 70], fill=(255, 245, 190))
        d.rounded_rectangle([w * 0.05, h * 0.5, w * 0.4, g + 30], 25, fill=(255, 160, 180))
        d.rounded_rectangle([w * 0.05, h * 0.45, w * 0.14, h * 0.55], 15, fill=(255, 255, 255))
        d.ellipse([w * 0.4, g + 40, w * 0.7, h * 0.98], fill=(250, 210, 120))
        return im
    if name == "classroom":
        im, d, g = _room(w, h, (210, 235, 210), (190, 150, 110))
        d.rounded_rectangle([w * 0.2, h * 0.1, w * 0.8, h * 0.5], 15, fill=(50, 110, 80), outline=(150, 100, 60), width=16)
        f = font(60)
        d.text((w * 0.27, h * 0.2), "2 + 2 = 4", font=f, fill=(255, 255, 255))
        d.text((w * 0.27, h * 0.32), "A  B  C", font=f, fill=(255, 255, 200))
        return im
    # lab (default)
    im, d, g = _room(w, h, (200, 225, 245), (170, 180, 200))
    for y in (0.18, 0.36):
        d.rectangle([w * 0.05, h * y, w * 0.4, h * y + 18], fill=(150, 110, 80))
        for i in range(5):
            col = [(255, 100, 120), (90, 200, 255), (120, 230, 120), (255, 210, 60), (200, 130, 255)][i]
            x = w * 0.07 + i * w * 0.065
            d.rounded_rectangle([x, h * y - 80, x + 50, h * y], 12, fill=col, outline=(80, 80, 100), width=3)
    d.rectangle([w * 0.55, h * 0.5, w * 0.98, h * 0.58], fill=(240, 240, 250))
    d.rectangle([w * 0.58, h * 0.58, w * 0.95, g], fill=(140, 150, 175))
    d.ellipse([w * 0.62, h * 0.3, w * 0.72, h * 0.5], fill=(120, 230, 160), outline=(80, 80, 100), width=4)
    d.rectangle([w * 0.655, h * 0.24, w * 0.685, h * 0.32], fill=(120, 230, 160), outline=(80, 80, 100), width=4)
    d.rounded_rectangle([w * 0.78, h * 0.28, w * 0.93, h * 0.5], 10, fill=(60, 70, 90))
    d.rounded_rectangle([w * 0.795, h * 0.3, w * 0.915, h * 0.42], 6, fill=(120, 255, 200))
    return im


@lru_cache(None)
def background(name, w, h):
    """Background a bit larger than the screen so the camera can slowly pan."""
    p = ASSETS / "backgrounds" / f"{name}.png"
    if p.exists():
        img = Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)
    else:
        img = draw_background(name, w, h)
    return img.filter(ImageFilter.GaussianBlur(1.2))   # soft focus keeps characters in front
