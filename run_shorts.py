"""Daily YouTube Shorts pipeline (all free tools):

  stats -> pick topic (learning algorithm) -> 5 AI script drafts + AI judge -> Kaggle free GPU makes
  chained AI clips (Wan 2.2) -> Kokoro voices -> FFmpeg 9:16 render with captions -> YouTube upload

  python run_shorts.py            # full run
  python run_shorts.py --mock     # offline test: fake script, placeholder clips, no upload
  python run_shorts.py --count 2  # make 2 Shorts in this run
"""
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import traceback

from PIL import Image

from pipeline import art, planner, shorts_assemble, shorts_writer
from pipeline.common import DATA, ROOT, SETTINGS, WORK, RunLog, read_json, write_json


def mock_clips(script, out_dir):
    """Placeholder clips (no GPU): the hero on a background with a gentle zoom."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bg = art.background("kitchen", 1080, 1920).copy()
    hero = art.character("bolt", "neutral", 1000)
    bg.paste(hero, (540 - hero.width // 2, 1780 - hero.height), hero)
    still = out_dir / "still.png"
    bg.resize((480, 832)).save(still)
    clips = []
    for i, _ in enumerate(script["shots"]):
        f = out_dir / f"clip_{i:02d}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(still), "-vf",
                        f"zoompan=z='1+0.0015*on':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=81:s=480x832:fps=24",
                        "-frames:v", "81", "-pix_fmt", "yuv420p", str(f)], check=True)
        clips.append({"file": f.name, "frames": 81})
    (out_dir / "manifest.json").write_text(json.dumps({"fps": 24, "clips": clips}))
    return out_dir


def make_one(log, args, idx):
    cat = planner.pick_category()
    questions = planner.remaining_topics(cat)
    if not questions and not args.mock:
        from pipeline import scriptwriter
        planner.add_extra_topics(cat, scriptwriter.new_questions(cat, read_json("used_topics.json", [])))
        questions = planner.remaining_topics(cat)
    script = None
    for q in questions[:3]:
        script = shorts_writer.mock_short(q) if args.mock else shorts_writer.write_short(q, log=print)
        if script:
            break
        log.stage("script", "warn", f"no good draft for: {q}")
    if not script:
        raise RuntimeError("no script passed the judge")
    judge = script["review"].get("judge", {})
    log.stage("script", "ok", f"[{cat}] {script['title']} (judge total {judge.get('total', '-')})")

    wd = WORK / f"short{idx}"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (DATA / "scripts").mkdir(exist_ok=True)
    rid = f"{log.run['id']}-{idx}"
    with open(DATA / "scripts" / f"{rid}.json", "w", encoding="utf-8") as f:
        json.dump(script, f, ensure_ascii=False, indent=1)

    if args.mock:
        clips_dir, gpu_min = mock_clips(script, wd / "clips"), 0
    else:
        from pipeline import kaggle_runner
        clips_dir, gpu_min = kaggle_runner.run_clips(script, wd, log=print)
    log.stage("clips", "ok", f"{len(script['shots'])} AI clips, {gpu_min:.0f} min on Kaggle GPU")

    video, timings, secs = shorts_assemble.assemble(clips_dir, script, wd, art.font_path())
    first = wd / "thumb.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.0", "-i", str(video), "-frames:v", "1",
                    "-vf", "scale=270:480", str(first)], check=False)
    (DATA / "thumbs").mkdir(exist_ok=True)
    if first.exists():
        shutil.copy(first, DATA / "thumbs" / f"{rid}.jpg")
    log.stage("render", "ok", f"{secs:.0f}s Short, {video.stat().st_size / 1e6:.1f} MB")

    entry = {"run_id": rid, "format": "short", "title": script["title"], "category": cat,
             "question": script["question"], "seconds": round(secs), "gpu_minutes": round(gpu_min, 1),
             "judge": judge, "thumb": f"data/thumbs/{rid}.jpg", "youtube_id": None,
             "published_at": None, "stats": {}, "history": []}
    if SETTINGS["youtube"]["upload"] and not args.mock and not args.no_upload:
        from pipeline import youtube
        meta = {"title": script["title"][:90],
                "description": f"{script['key_fact']}\n\n{script['question']} Bolt finds out!\n\n#Shorts #kids #science",
                "tags": ["kids science", "shorts", cat.replace("_", " ")]}
        yt_cfg = dict(SETTINGS["youtube"])
        res = youtube.upload(video, meta, yt_cfg, thumb=None, srt=None, log=print)
        entry.update(youtube_id=res["id"], published_at=res["publish_at"])
        log.stage("upload", "ok", f"https://youtube.com/shorts/{res['id']}")
    else:
        out = ROOT / "output"
        out.mkdir(exist_ok=True)
        shutil.copy(video, out / f"{rid}.mp4")
        log.stage("upload", "skip", f"saved output/{rid}.mp4")
    if not args.mock:
        videos = read_json("videos.json", [])
        videos.append(entry)
        write_json("videos.json", videos)
        planner.mark_used([script["question"]])
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--count", type=int, default=SETTINGS.get("shorts", {}).get("per_run", 1))
    args = ap.parse_args()
    if args.mock:
        SETTINGS["voices"]["engine"] = "mock"
    rid = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d-%H%M") + ("-mock" if args.mock else "")
    log = RunLog(rid)
    try:
        if not args.mock:
            from run_daily import update_analytics
            try:
                update_analytics(log)
            except Exception as e:
                log.stage("analytics", "warn", str(e)[:200])
        made = [make_one(log, args, i) for i in range(args.count)]
        log.run["video"] = made[-1]
        log.finish("ok")
    except Exception as e:
        traceback.print_exc()
        log.stage("error", "fail", str(e)[:300])
        log.finish("failed", str(e)[:500])
        sys.exit(1)


if __name__ == "__main__":
    main()
