"""Turns an episode script into an mp4: voices -> timeline -> animated frames -> ffmpeg."""
import glob
import math
import random
import subprocess
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from . import art, tts
from .common import ASSETS, SETTINGS, SHOW

V = SETTINGS["video"]
W, H, FPS = V["width"], V["height"], V["fps"]
SR = tts.SR
GAP = 0.35          # pause between lines (s)
CHAR_H = int(H * 0.56)
PAN = 1.08          # background is 8% bigger than the screen for camera moves


# =============================================================== audio + timeline
def prepare(ep, idx, workdir):
    """Synthesise voices and build the timeline. Runs in the main process."""
    workdir.mkdir(parents=True, exist_ok=True)
    chars = SHOW["characters"]
    segs, t = [], 0.0

    def seg(kind, dur, scene, **kw):
        nonlocal t
        segs.append(dict(kind=kind, start=t, end=t + dur, scene=scene, **kw))
        t += dur

    def say(scene, speaker, text, emotion="happy", action="none"):
        nonlocal t
        wav = workdir / f"line_{len(segs):04d}.wav"
        dur = tts.synthesize(text, chars[speaker]["voice"], wav)
        seg("line", dur + GAP, scene, speaker=speaker, text=text, emotion=emotion,
            action=action, wav=str(wav), voice_dur=dur)

    seg("title", 3.5, 0)
    for si, s in enumerate(ep["scenes"]):
        s["_start"] = t
        for l in s["lines"]:
            say(si, l["speaker"], l["text"], l["emotion"], l["action"])
        s["_end"] = t
    last = len(ep["scenes"]) - 1
    quizzer = "owl" if "owl" in chars else next(iter(chars))
    answerer = "mia" if "mia" in chars else quizzer
    q_start = t
    say(last, quizzer, "Quiz time! " + ep["quiz"]["question"], "excited", "point")
    seg("countdown", 4.0, last)
    say(last, answerer, ep["quiz"]["answer"], "happy", "jump")
    say(last, "bolt" if "bolt" in chars else answerer, "Beep-boop! See you next time, friends!",
        "excited", "wave")
    seg("end", 1.0, last)
    ep["_quiz"] = (q_start, t)
    return {"segments": segs, "duration": t}


def _load_music(seconds):
    files = sorted(glob.glob(str(ASSETS / "music" / "*.*")))
    if not files:
        return None
    f = random.choice(files)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    m = np.frombuffer(raw, dtype=np.float32)
    if len(m) == 0:
        return None
    reps = int(seconds * SR / len(m)) + 1
    return np.tile(m, reps)[: int(seconds * SR)]


def mix_audio(timeline, out_wav):
    n = int(timeline["duration"] * SR) + SR
    voice = np.zeros(n, np.float32)
    for s in timeline["segments"]:
        if s["kind"] == "line":
            a, _ = tts.read_wav(s["wav"])
            i = int(s["start"] * SR)
            voice[i:i + len(a)] += a[: n - i]
    # per-frame loudness (drives the lip sync)
    hop = SR // FPS
    frames = int(timeline["duration"] * FPS) + 1
    pad = np.pad(voice, (0, frames * hop))
    rms = np.sqrt(np.mean(pad[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    music = _load_music(n / SR)
    out = voice * 0.95
    if music is not None:
        env = np.repeat(np.minimum(rms * 6, 1), hop)[:n]
        env = np.convolve(env, np.ones(SR // 4) / (SR // 4), mode="same")      # smooth ducking
        out = out + music * 0.10 * (1 - 0.65 * env)
    tts._write_wav(out_wav, np.clip(out, -1, 1))
    return rms


# =============================================================== overlays
def _wrap_center(d, box, text, size, fill, max_chars):
    f = art.font(size)
    lines = textwrap.wrap(text, max_chars) or [""]
    lh = size * 1.2
    x0, y0, x1, y1 = box
    y = (y0 + y1) / 2 - lh * len(lines) / 2
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text(((x0 + x1) / 2 - w / 2, y), ln, font=f, fill=fill)
        y += lh


def banner(text, color=(255, 210, 60)):
    img = Image.new("RGBA", (int(W * 0.7), int(H * 0.2)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, img.width - 6, img.height - 6], 40, fill=(255, 255, 255, 240),
                        outline=color, width=12)
    _wrap_center(d, (40, 10, img.width - 40, img.height - 10), text, int(H * 0.055), (40, 40, 70), 34)
    return img


def title_card(ep_title):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([W * 0.15, H * 0.1, W * 0.85, H * 0.42], 50, fill=(255, 255, 255, 235),
                        outline=(79, 163, 255), width=14)
    _wrap_center(d, (W * 0.17, H * 0.12, W * 0.83, H * 0.2), SHOW["title"], int(H * 0.045), (79, 130, 230), 40)
    _wrap_center(d, (W * 0.17, H * 0.2, W * 0.83, H * 0.4), ep_title, int(H * 0.075), (40, 40, 70), 24)
    return img


def countdown_img(n):
    s = int(H * 0.3)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([8, 8, s - 8, s - 8], fill=(255, 90, 120, 240), outline=(255, 255, 255), width=12)
    f = art.font(int(s * 0.55))
    t = str(n)
    w = d.textlength(t, font=f)
    d.text((s / 2 - w / 2, s * 0.17), t, font=f, fill=(255, 255, 255))
    return img


def _paste_scaled(frame, img, cx, cy, scale):
    if scale < 0.999:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.BILINEAR)
    frame.paste(img, (int(cx - img.width / 2), int(cy - img.height / 2)), img)


def _pop(t):
    """0 -> 1 with a little overshoot, over 0.3 s."""
    if t >= 0.3:
        return 1.0
    p = t / 0.3
    return min(1.0, 1.15 * math.sin(p * math.pi / 2) + 0.0)


# =============================================================== frames
def _positions(n):
    return {1: [0.5], 2: [0.3, 0.7], 3: [0.2, 0.5, 0.8]}[max(1, min(3, n))]


def _action_tf(action, p):
    """Return (dy, angle, sx%) for action progress p in [0,1]."""
    if p >= 1 or action == "none":
        return 0, 0, 100
    if action == "jump":
        return -int(H * 0.11 * math.sin(math.pi * p)), 0, 100
    if action == "tilt":
        return 0, int(9 * math.sin(math.pi * p)), 100
    if action == "wave":
        return 0, int(7 * math.sin(p * 4 * math.pi)), 100
    if action == "point":
        return 0, -int(7 * math.sin(math.pi * p)), 100
    if action == "spin":
        return 0, 0, max(10, int(abs(math.cos(p * 2 * math.pi)) * 10) * 10)
    return 0, 0, 100


ACTION_LEN = {"jump": 0.7, "tilt": 1.0, "wave": 1.2, "point": 0.9, "spin": 0.8}


def render_episode(job):
    """Runs in a worker process. job = dict(ep, timeline, rms_path, wav, out)."""
    ep, tl = job["ep"], job["timeline"]
    rms = np.load(job["rms_path"])
    segs = tl["segments"]
    n_frames = int(tl["duration"] * FPS)
    rnd = random.Random(job["out"])
    blink_next = {c: rnd.uniform(1, 4) for c in SHOW["characters"]}
    blink_until = {c: -1 for c in SHOW["characters"]}

    bgw, bgh = int(W * PAN), int(H * PAN)
    title_img = title_card(ep["title"])
    banners = {i: banner(s["fact_card"]) for i, s in enumerate(ep["scenes"]) if s.get("fact_card")}
    quiz_banner = banner(ep["quiz"]["question"], (255, 90, 120))
    counts = {n: countdown_img(n) for n in (1, 2, 3)}
    q0, q1 = ep["_quiz"]

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", job["wav"], "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
           "-shortest", "-movflags", "+faststart", job["out"]]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    si = 0
    prev_key, prev_bytes, prev_scene, last_frame, fade_from = None, None, None, None, None
    mouth_open = False
    for fi in range(n_frames):
        t = fi / FPS
        while si < len(segs) - 1 and t >= segs[si]["end"]:
            si += 1
        seg = segs[si]
        sc_i = seg["scene"]
        scene = ep["scenes"][sc_i]
        if sc_i != prev_scene:
            fade_from = (last_frame, fi) if last_frame is not None else None
            prev_scene = sc_i
            sc_t0 = t

        # camera: slow pan across the bigger background
        sp = min(1.0, (t - sc_t0) / 25.0)
        dirx = 1 if sc_i % 2 == 0 else -1
        cx = int((bgw - W) * (0.5 + dirx * (sp - 0.5) * 0.9))
        cy = int((bgh - H) * (0.3 + 0.4 * sp))

        # lip sync with hysteresis
        level = rms[min(fi, len(rms) - 1)]
        speaking = seg["kind"] == "line" and t < seg["start"] + seg.get("voice_dur", 0)
        if speaking:
            mouth_open = level > (0.035 if mouth_open else 0.06)
        else:
            mouth_open = False

        chars = list(scene["characters"])
        xs = _positions(len(chars))
        parts = []
        for ci, c in enumerate(chars):
            is_spk = seg["kind"] == "line" and seg["speaker"] == c
            if t > blink_next[c] and not (is_spk and mouth_open):
                blink_until[c] = t + 0.13
                blink_next[c] = t + rnd.uniform(2.5, 5.5)
            if is_spk and mouth_open:
                state = "surprised" if seg["emotion"] in ("surprised", "excited") else "talk"
            elif t < blink_until[c]:
                state = "blink"
            else:
                state = "neutral"
            dy = int(5 * math.sin(t * 2.4 + ci * 1.7))
            if is_spk and speaking:
                dy -= int(6 * abs(math.sin(t * 9)))
            ang, sx = 0, 100
            if is_spk and seg["action"] != "none":
                p = (t - seg["start"]) / ACTION_LEN.get(seg["action"], 1)
                ady, ang, sx = _action_tf(seg["action"], p)
                dy += ady
            parts.append((c, state, int(W * xs[ci]), dy, ang, sx))

        overlay = None
        if seg["kind"] == "title":
            overlay = ("title", round(_pop(t - seg["start"]), 2))
        elif seg["kind"] == "countdown":
            n = 3 - int((t - seg["start"]) / (seg["end"] - seg["start"]) * 3)
            overlay = ("count", max(1, n), round(_pop((t - seg["start"]) % 1.333), 2))
        elif q0 <= t < q1:
            overlay = ("quiz",)
        elif sc_i in banners and t > sc_t0 + 1.0:
            overlay = ("fact", sc_i, round(_pop(t - sc_t0 - 1.0), 2))

        fade = None
        if fade_from and fi - fade_from[1] < 8:
            fade = fi - fade_from[1]
        key = (sc_i, cx, cy, tuple(parts), overlay, fade)
        if key == prev_key:
            proc.stdin.write(prev_bytes)
            continue

        bg = art.background(scene["background"], bgw, bgh)
        frame = bg.crop((cx, cy, cx + W, cy + H))
        for c, state, x, dy, ang, sx in parts:
            img = art.character_rot(c, state, CHAR_H, ang, sx)
            frame.paste(img, (x - img.width // 2, int(H * 0.97) - CHAR_H + dy - (img.height - CHAR_H) // 2), img)
        if overlay:
            if overlay[0] == "title":
                _paste_scaled(frame, title_img, W / 2, H / 2, overlay[1])
            elif overlay[0] == "count":
                _paste_scaled(frame, quiz_banner, W / 2, H * 0.14, 1)
                _paste_scaled(frame, counts[overlay[1]], W / 2, H * 0.42, overlay[2])
            elif overlay[0] == "quiz":
                _paste_scaled(frame, quiz_banner, W / 2, H * 0.14, 1)
            elif overlay[0] == "fact":
                _paste_scaled(frame, banners[overlay[1]], W / 2, H * 0.14, overlay[2])
        if fade is not None:
            frame = Image.blend(fade_from[0], frame, (fade + 1) / 9)

        b = frame.tobytes()
        proc.stdin.write(b)
        prev_key, prev_bytes, last_frame = key, b, frame

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {job['out']}")
    return job["out"]
