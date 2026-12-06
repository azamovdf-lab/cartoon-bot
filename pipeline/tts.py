"""Text-to-speech. Kokoro (free, open source, commercial use OK) with fallbacks."""
import shutil
import subprocess
import wave

import numpy as np

from .common import SETTINGS

SR = 24000
_pipes = {}


def _write_wav(path, audio):
    audio = np.clip(audio, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32767
    return a, sr


def _kokoro(text, voice, speed):
    from kokoro import KPipeline   # imported lazily: heavy
    lang = voice[0]                # 'a' = American, 'b' = British voices
    if lang not in _pipes:
        _pipes[lang] = KPipeline(lang_code=lang)
    parts = []
    for _, _, audio in _pipes[lang](text, voice=voice, speed=speed):
        if hasattr(audio, "numpy"):
            audio = audio.numpy()
        parts.append(np.asarray(audio, dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(SR // 2, np.float32)


def _espeak(text, voice, speed, tmp):
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    subprocess.run([exe, "-s", str(int(150 * speed)), "-w", str(tmp), text], check=True,
                   capture_output=True)
    a, sr = read_wav(tmp)
    if sr != SR:  # simple resample
        idx = np.linspace(0, len(a) - 1, int(len(a) * SR / sr))
        a = np.interp(idx, np.arange(len(a)), a).astype(np.float32)
    return a


def _mock(text, voice):
    """Syllable-like soft hum so lip sync and timing can be tested offline."""
    n_syll = max(2, int(len(text.split()) * 1.4))
    dur = n_syll * 0.19
    t = np.arange(int(SR * dur)) / SR
    pitch = 180 + (hash(voice) % 80)
    env = np.clip(np.sin(np.pi * t / 0.19) ** 2, 0, 1) * (0.6 + 0.4 * np.sin(t * 3))
    return (0.15 * env * np.sin(2 * np.pi * pitch * t)).astype(np.float32)


def synthesize(text, voice, out_path):
    engine = SETTINGS["voices"]["engine"]
    speed = SETTINGS["voices"].get("speed", 1.0)
    if engine == "kokoro":
        audio = _kokoro(text, voice, speed)
    elif engine == "espeak":
        audio = _espeak(text, voice, speed, str(out_path) + ".tmp.wav")
    else:
        audio = _mock(text, voice)
    peak = np.max(np.abs(audio)) or 1
    audio = audio / peak * (0.9 if engine != "mock" else 0.25)   # normalise loudness per line
    _write_wav(out_path, audio)
    return len(audio) / SR
