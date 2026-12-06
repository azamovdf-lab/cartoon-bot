"""Sends today's shot list to Kaggle's free GPU, waits, and downloads the clips.

Needs GitHub secrets KAGGLE_USERNAME + KAGGLE_KEY (from kaggle.com -> Settings -> API).
"""
import base64
import json
import os
import re
import shutil
import sys
import subprocess
import time
from pathlib import Path

from .common import ASSETS, ROOT, SETTINGS

KDIR = ROOT / "kaggle"


def _kaggle(*args, check=True):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {r.stderr[-500:]}{r.stdout[-300:]}")
    return r.stdout


def _hero_b64():
    p = ASSETS / "characters" / "hero.png"
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def run_clips(script, workdir, mode="job", log=print):
    cfg = SETTINGS.get("shorts", {})
    user = os.environ.get("KAGGLE_USERNAME") or cfg.get("kaggle_user")
    if not user or not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("KAGGLE_API_TOKEN secret (and shorts.kaggle_user in settings) must be set")
    slug = cfg.get("kaggle_kernel", "cartoon-shorts-gpu")
    job = {"model": cfg.get("video_model", "fastwan22_5b"),
           "character_b64": _hero_b64(),
           "background_prompt": script.get("background_prompt", ""),
           "hero_height": cfg.get("hero_height", 0.55),
           "seed": int(time.time()) % 100000,
           "shots": [{"prompt": s["prompt"], "seed": i} for i, s in enumerate(script.get("shots", []))]}

    push = Path(workdir) / "kaggle_push"
    if push.exists():
        shutil.rmtree(push)
    push.mkdir(parents=True)
    code = (KDIR / "gpu_clips.py").read_text()
    code = re.sub(r'^MODE = ".*?"', f'MODE = "{mode}"', code, count=1, flags=re.M)
    job_line = "JOB = __import__('json').loads(" + repr(json.dumps(job)) + ")"
    code = re.sub(r"^JOB = \{\}.*$", lambda _m: job_line, code, count=1, flags=re.M)
    (push / "gpu_clips.py").write_text(code)
    meta = json.loads((KDIR / "kernel-metadata.json").read_text())
    meta["id"] = f"{user}/{slug}"
    meta["title"] = slug
    (push / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))

    log(_kaggle("kernels", "push", "-p", str(push)).strip())
    t0, deadline = time.time(), time.time() + cfg.get("kaggle_timeout_min", 150) * 60
    time.sleep(60)
    status = ""
    while time.time() < deadline:
        out = _kaggle("kernels", "status", f"{user}/{slug}", check=False).lower()
        status = "complete" if "complete" in out else "error" if ("error" in out or "cancel" in out) else "running"
        if status != "running":
            break
        time.sleep(60)
    log(f"  kaggle finished: {status} after {(time.time() - t0) / 60:.0f} min")

    out_dir = Path(workdir) / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    _kaggle("kernels", "output", f"{user}/{slug}", "-p", str(out_dir), check=False)
    if status != "complete":
        tail = (out_dir / "log.txt").read_text()[-1500:] if (out_dir / "log.txt").exists() else ""
        raise RuntimeError(f"Kaggle run {status}. Log tail:\n{tail}")
    return out_dir, (time.time() - t0) / 60
