"""Shared helpers: paths, config loading, JSON state, run log."""
import json
import os
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
ASSETS = ROOT / "assets"
DATA = ROOT / "docs" / "data"          # served by GitHub Pages -> dashboard reads it
WORK = ROOT / "work"                   # temporary files for today's run (not committed)

DATA.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)


def load_yaml(name):
    with open(CONFIG / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


SETTINGS = load_yaml("settings.yaml")
SHOW = load_yaml("show.yaml")


def read_json(name, default):
    p = DATA / name
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(name, obj):
    p = DATA / name
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


class RunLog:
    """Records each stage of today's run so the dashboard can show it."""

    def __init__(self, run_id):
        self.run = {"id": run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "status": "running", "stages": [], "episodes": [], "video": None, "error": None}
        self._t = time.time()
        self.save()

    def stage(self, name, status="ok", detail=""):
        now = time.time()
        self.run["stages"].append({"name": name, "status": status, "detail": detail,
                                   "seconds": round(now - self._t, 1)})
        self._t = now
        print(f"[{status.upper():5}] {name} {detail}", flush=True)
        self.save()

    def finish(self, status, error=None):
        self.run["status"] = status
        self.run["error"] = error
        self.run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.save()

    def save(self):
        runs = read_json("runs.json", [])
        runs = [r for r in runs if r["id"] != self.run["id"]]
        runs.append(self.run)
        write_json("runs.json", runs[-120:])   # keep last ~4 months
