"""Joins episodes into the daily video and makes subtitles, chapters and the thumbnail."""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from . import art
from .common import ASSETS, SHOW


def concat(parts, out):
    """Optional assets/intro.mp4 and assets/outro.mp4 are added if present
    (they must be 1920x1080, 24 fps, h264 + aac 48 kHz like the episodes)."""
    files = []
    if (ASSETS / "intro.mp4").exists():
        files.append(ASSETS / "intro.mp4")
    files += [Path(p) for p in parts]
    if (ASSETS / "outro.mp4").exists():
        files.append(ASSETS / "outro.mp4")
    lst = Path(out).with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(f).resolve()}'\n" for f in files))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    return out


def probe_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip() or 0)


def _ts(sec, srt=True):
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"
    return f"{int(h)}:{int(m):02d}:{int(s):02d}" if h else f"{int(m):02d}:{int(s):02d}"


def subtitles(episodes, offsets, out):
    """episodes: list of (ep, timeline). offsets: start time of each episode in the final video."""
    n, rows = 1, []
    names = {k: c["name"] for k, c in SHOW["characters"].items()}
    for (ep, tl), off in zip(episodes, offsets):
        for s in tl["segments"]:
            if s["kind"] != "line":
                continue
            a, b = off + s["start"], off + s["start"] + s["voice_dur"]
            rows.append(f"{n}\n{_ts(a)} --> {_ts(b)}\n{names.get(s['speaker'], '')}: {s['text']}\n")
            n += 1
    Path(out).write_text("\n".join(rows), encoding="utf-8")
    return out


def chapters(episodes, offsets):
    lines = []
    for (ep, _), off in zip(episodes, offsets):
        lines.append(f"{_ts(off if lines else 0, srt=False)} {ep['title']}")
    return "\n".join(lines)


def thumbnail(category, minutes, out):
    W, H = 1280, 720
    bg_name = {"space": "space", "animals": "park", "weather": "park", "plants": "garden",
               "water": "beach", "food_science": "kitchen", "human_body": "bedroom",
               "machines": "lab", "earth": "park", "light_and_sound": "lab"}.get(category, "lab")
    img = art.background(bg_name, W, H).copy()
    for cid, x, h, st in [("bolt", 0.73, 560, "surprised"), ("mia", 0.92, 470, "talk")]:
        if cid in SHOW["characters"]:
            c = art.character(cid, st, h)
            img.paste(c, (int(W * x) - c.width // 2, H - c.height + 10), c)
    d = ImageDraw.Draw(img)
    label = category.replace("_", " ").upper()
    words = label.split() + ["QUESTIONS!"]
    f = art.font(110 if len(label) < 10 else 88)
    y = 90
    for w in words:
        d.text((50, y), w, font=f, fill=(255, 230, 60), stroke_width=10, stroke_fill=(40, 40, 80))
        y += f.size * 1.08
    d.rounded_rectangle([50, H - 140, 330, H - 50], 30, fill=(255, 80, 110))
    d.text((80, H - 130), f"{minutes} MIN", font=art.font(64), fill="white")
    img.save(out, quality=90)
    return out
