"""Daily pipeline: stats -> pick theme -> write + review scripts -> voices -> animate ->
assemble -> upload -> update dashboard data.

  python run_daily.py                 # full run (needs API keys)
  python run_daily.py --mock          # offline test: fake scripts + test voices, no upload
  python run_daily.py --analytics-only
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import shutil
import sys
import traceback

import numpy as np

from pipeline import assemble, planner, render, scriptwriter
from pipeline.common import DATA, SETTINGS, SHOW, WORK, RunLog, read_json, write_json


def update_analytics(log):
    from pipeline import youtube
    videos = read_json("videos.json", [])
    ids = [v["youtube_id"] for v in videos if v.get("youtube_id")]
    if not ids:
        log.stage("analytics", "skip", "no videos yet")
        return
    stats, channel = youtube.fetch_stats(ids)
    today = dt.date.today().isoformat()
    for v in videos:
        s = stats.get(v.get("youtube_id"))
        if not s:
            continue
        v["stats"] = s
        if s.get("published_at") and s.get("privacy") == "public":
            v["published_at"] = s["published_at"]
        hist = [h for h in v.get("history", []) if h["date"] != today]
        hist.append({"date": today, "views": s["views"], "likes": s["likes"]})
        v["history"] = hist[-90:]
    write_json("videos.json", videos)
    ch = read_json("channel.json", {"history": []})
    ch["info"] = channel
    ch["history"] = [h for h in ch["history"] if h["date"] != today] + [
        {"date": today, "subscribers": channel.get("subscriberCount", 0),
         "views": channel.get("viewCount", 0), "videos": channel.get("videoCount", 0)}]
    write_json("channel.json", ch)
    log.stage("analytics", "ok", f"{len(stats)} videos updated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--analytics-only", action="store_true")
    ap.add_argument("--minutes", type=float, default=None)
    args = ap.parse_args()
    if args.mock:
        SETTINGS["voices"]["engine"] = "mock"

    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    log = RunLog(run_id + ("-mock" if args.mock else ""))
    upload = SETTINGS["youtube"]["upload"] and not args.no_upload and not args.mock
    try:
        if not args.mock:
            try:
                update_analytics(log)
            except Exception as e:
                log.stage("analytics", "warn", str(e)[:200])
        if args.analytics_only:
            log.finish("ok")
            return

        # 1. theme + questions -------------------------------------------------
        cat = planner.pick_category()
        questions = planner.remaining_topics(cat)
        max_eps = SETTINGS["video"]["max_episodes"]
        if len(questions) < max_eps and not args.mock:
            used = read_json("used_topics.json", [])
            planner.add_extra_topics(cat, scriptwriter.new_questions(cat, used + questions))
            questions = planner.remaining_topics(cat)
        log.stage("plan", "ok", f"theme={cat}, {len(questions)} questions available")

        # 2. scripts (AI writer + AI reviewer + hard checks) -------------------
        target = (args.minutes or SETTINGS["video"]["target_minutes"]) * 60
        episodes, est = [], 0.0
        for q in questions[:max_eps + 4]:
            if est >= target or len(episodes) >= max_eps:
                break
            ep = scriptwriter.mock_episode(q) if args.mock else scriptwriter.write_episode(q, log=print)
            if ep is None:
                log.stage("script", "warn", f"skipped after failed reviews: {q}")
                continue
            episodes.append(ep)
            est += scriptwriter.estimate_seconds(ep)
            log.stage("script", "ok", f"{len(episodes)}. {ep['title']} (~{est / 60:.0f} min total)")
        if not episodes:
            raise RuntimeError("no episode passed review")
        scripts_dir = DATA / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        with open(scripts_dir / f"{log.run['id']}.json", "w", encoding="utf-8") as f:
            json.dump({"category": cat, "episodes": episodes}, f, ensure_ascii=False, indent=1)
        log.run["episodes"] = [{"title": e["title"], "question": e["question"],
                                "attempts": e["review"].get("attempts")} for e in episodes]

        # 3. voices + timelines -------------------------------------------------
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir()
        jobs, tls = [], []
        for i, ep in enumerate(episodes):
            d = WORK / f"ep{i:02d}"
            tl = render.prepare(ep, i, d)
            rms = render.mix_audio(tl, d / "audio.wav")
            np.save(d / "rms.npy", rms)
            tls.append(tl)
            jobs.append({"ep": ep, "timeline": tl, "rms_path": str(d / "rms.npy"),
                         "wav": str(d / "audio.wav"), "out": str(d / "episode.mp4")})
        total = sum(t["duration"] for t in tls)
        log.stage("voices", "ok", f"{len(jobs)} episodes, {total / 60:.1f} min of audio")

        # 4. animation (one process per CPU core) ------------------------------
        with mp.Pool(max(1, os.cpu_count() or 1)) as pool:
            parts = pool.map(render_job, jobs, chunksize=1)
        log.stage("render", "ok", f"{len(parts)} episodes rendered")

        # 5. assemble ------------------------------------------------------------
        final = WORK / "final.mp4"
        assemble.concat(parts, final)
        offsets, t = [], 0.0
        intro = render.ASSETS / "intro.mp4"
        if intro.exists():
            t = assemble.probe_duration(intro)
        for p in parts:
            offsets.append(t)
            t += assemble.probe_duration(p)
        minutes = round(assemble.probe_duration(final) / 60)
        srt = assemble.subtitles(list(zip(episodes, tls)), offsets, WORK / "final.srt")
        thumb = assemble.thumbnail(cat, minutes, WORK / "thumb.jpg")
        meta = (scriptwriter.write_metadata(cat, episodes, minutes) if not args.mock else
                {"title": f"{SHOW['title']} - {cat} (mock)", "description": "test", "tags": []})
        meta["description"] = (f"{meta['description']}\n\nIn this video:\n"
                               f"{assemble.chapters(list(zip(episodes, tls)), offsets)}\n\n"
                               f"{SHOW['channel_tagline']}")
        thumbs = DATA / "thumbs"
        thumbs.mkdir(exist_ok=True)
        from PIL import Image
        Image.open(thumb).resize((480, 270)).save(thumbs / f"{log.run['id']}.jpg", quality=80)
        log.stage("assemble", "ok", f"{minutes} min, {final.stat().st_size / 1e6:.0f} MB")

        # 6. upload ---------------------------------------------------------------
        entry = {"run_id": log.run["id"], "title": meta["title"], "category": cat,
                 "minutes": minutes, "episodes": [e["title"] for e in episodes],
                 "thumb": f"data/thumbs/{log.run['id']}.jpg", "youtube_id": None,
                 "published_at": None, "stats": {}, "history": []}
        if upload:
            from pipeline import youtube
            res = youtube.upload(final, meta, SETTINGS["youtube"], thumb, srt, log=print)
            entry.update(youtube_id=res["id"], published_at=res["publish_at"])
            log.stage("upload", "ok", f"https://youtu.be/{res['id']} " + "; ".join(res["notes"]))
        else:
            out = DATA.parent.parent / "output"
            out.mkdir(exist_ok=True)
            shutil.copy(final, out / f"{log.run['id']}.mp4")
            log.stage("upload", "skip", f"saved to output/{log.run['id']}.mp4")
        log.run["video"] = entry
        if not args.mock:
            videos = read_json("videos.json", [])
            videos.append(entry)
            write_json("videos.json", videos)
            planner.mark_used([e["question"] for e in episodes])
        log.finish("ok")
    except Exception as e:
        traceback.print_exc()
        log.stage("error", "fail", str(e)[:300])
        log.finish("failed", str(e)[:500])
        sys.exit(1)


def render_job(job):
    return render.render_episode(job)


if __name__ == "__main__":
    main()
