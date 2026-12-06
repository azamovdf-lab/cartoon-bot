"""Builds the final vertical Short with FFmpeg: chained AI clips + voice + music + big captions."""
import glob
import json
import random
import subprocess
from pathlib import Path

import numpy as np

from . import tts
from .common import ASSETS, SHOW

W, H, FPS = 1080, 1920, 24
GAP = 0.25


def voices(script, workdir):
    """TTS for every line -> one narration track + timings."""
    workdir = Path(workdir)
    sr = tts.SR
    parts, timings, t = [], [], 0.3
    lead = np.zeros(int(sr * 0.3), np.float32)
    parts.append(lead)
    for i, l in enumerate(script["lines"]):
        wav = workdir / f"line_{i:02d}.wav"
        dur = tts.synthesize(l["text"], SHOW["characters"][l["speaker"]]["voice"], wav)
        a, _ = tts.read_wav(wav)
        parts += [a, np.zeros(int(sr * GAP), np.float32)]
        timings.append({"start": t, "end": t + dur, "text": l["text"], "speaker": l["speaker"]})
        t += dur + GAP
    voice = np.concatenate(parts)
    music_files = sorted(glob.glob(str(ASSETS / "music" / "*.*")))
    out = voice * 0.95
    if music_files:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", random.choice(music_files), "-f", "f32le",
                              "-ac", "1", "-ar", str(sr), "-"], capture_output=True).stdout
        m = np.frombuffer(raw, np.float32)
        if len(m):
            m = np.tile(m, len(voice) // len(m) + 1)[: len(voice)]
            env = np.convolve(np.abs(voice) > 0.02, np.ones(sr // 4) / (sr // 4), mode="same")
            out = out + m * 0.12 * (1 - 0.6 * np.clip(env, 0, 1))
    narration = workdir / "narration.wav"
    tts._write_wav(narration, np.clip(out, -1, 1))
    return narration, timings, len(voice) / sr


def _ass_time(s):
    h, rem = divmod(max(s, 0), 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def captions(script, timings, path, font_name):
    """Word-chunk captions (2-3 words at a time), big and bold, Shorts style."""
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font_name},112,&H00FFFFFF,&H000000FF,&H00301E1E,&H64000000,-1,0,0,0,100,100,0,0,1,8,3,8,60,60,520,1
Style: Top,{font_name},84,&H0033DDFF,&H000000FF,&H00301E1E,&H64000000,-1,0,0,0,100,100,0,0,1,7,3,8,60,60,170,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    for tm in timings:
        words = tm["text"].split()
        chunks = [words[i:i + 3] for i in range(0, len(words), 3)] or [[""]]
        total = sum(len(" ".join(c)) for c in chunks) or 1
        t = tm["start"]
        for c in chunks:
            d = (tm["end"] - tm["start"]) * len(" ".join(c)) / total
            txt = " ".join(c).upper().replace("{", "(").replace("}", ")")
            ev.append(f"Dialogue: 0,{_ass_time(t)},{_ass_time(t + d)},Cap,,0,0,0,,{{\\fscx80\\fscy80\\t(0,90,\\fscx100\\fscy100)}}{txt}")
            t += d
    hook = (script.get("on_screen") or [script["title"]])[0].upper()
    ev.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(2.6, timings[0]['end'] + 0.5))},Top,,0,0,0,,{hook}")
    if len(script.get("on_screen", [])) > 1 and len(timings) > 3:
        k = timings[len(timings) * 2 // 3]
        ev.append(f"Dialogue: 1,{_ass_time(k['start'])},{_ass_time(k['end'] + 1.5)},Top,,0,0,0,,{script['on_screen'][1].upper()}")
    Path(path).write_text(hdr + "\n".join(ev) + "\n", encoding="utf-8")
    return path


def assemble(clips_dir, script, workdir, font_path):
    workdir = Path(workdir)
    narration, timings, audio_len = voices(script, workdir)
    manifest = json.loads((Path(clips_dir) / "manifest.json").read_text())
    clips = [Path(clips_dir) / c["file"] for c in manifest["clips"] if (Path(clips_dir) / c["file"]).exists()]
    if not clips:
        raise RuntimeError("no clips from Kaggle")
    font_name = "Fredoka" if font_path and "Fredoka" in font_path else "DejaVu Sans"
    ass = captions(script, timings, workdir / "captions.ass", font_name)
    fontsdir = str(Path(font_path).parent) if font_path else "/usr/share/fonts"

    # chain clips: skip the duplicated first frame of every clip after the first
    inputs, filt = [], []
    fps_in = manifest.get("fps", 24)
    for i, c in enumerate(clips):
        inputs += ["-i", str(c)]
        trim = "trim=start_frame=1," if i else ""
        # stretch each clip (gentle slow motion, max 1.8x) to last as long as its spoken line
        clip_len = max(0.5, manifest["clips"][i].get("frames", 49) / fps_in)
        want = (timings[i]["end"] - timings[i]["start"] + GAP) if i < len(timings) else clip_len
        if i == 0:
            want += timings[0]["start"]
        slow = min(1.8, max(1.0, want / clip_len))
        filt.append(f"[{i}:v]{trim}setpts={slow:.3f}*(PTS-STARTPTS),fps={FPS},scale={W}:{H}:"
                    f"force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1[v{i}]")
    n = len(clips)
    total = audio_len + 0.6
    filt.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[cat]")
    # if the video is shorter than the voice, hold the last frame with a slow zoom-free freeze
    filt.append(f"[cat]tpad=stop_mode=clone:stop_duration={total:.2f},trim=duration={total:.2f},"
                f"eq=saturation=1.08,subtitles='{ass}':fontsdir='{fontsdir}'[vout]")
    out = workdir / "short.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-i", str(narration),
           "-filter_complex", ";".join(filt), "-map", "[vout]", "-map", f"{n}:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr[-800:])
    return out, timings, total
