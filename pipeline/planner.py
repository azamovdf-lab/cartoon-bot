"""Picks today's theme (category) and questions.

The algorithm (UCB1 "multi-armed bandit"):
  * Each category is an "arm". Its reward = how well its videos did:
    log(1 + views in first 7 days), with a smoothing prior so 1 lucky video
    doesn't dominate.
  * score = average reward + exploration bonus. The bonus is big for categories
    we've tried rarely, so new categories still get tested.
  * The category with the best score wins (never the same as yesterday).
Scores are saved to docs/data/algorithm.json so the dashboard can show them.
"""
import datetime as dt
import math
import random

from .common import SETTINGS, load_yaml, read_json, write_json


def _days_since(iso):
    t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return max((dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 86400, 0.05)


def video_reward(v):
    """Estimated views in the first 7 days, on a log scale."""
    views = (v.get("stats") or {}).get("views")
    if views is None or not v.get("published_at"):
        return None
    age = _days_since(v["published_at"])
    if age < 1:                 # too early to judge
        return None
    est7 = views if age >= 7 else views * 7 / age
    return math.log1p(est7)


def category_scores(categories):
    videos = read_json("videos.json", [])
    rewards = {c: [] for c in categories}
    for v in videos:
        r = video_reward(v)
        if r is not None and v.get("category") in rewards:
            rewards[v["category"]].append(r)
    all_r = [r for rs in rewards.values() for r in rs]
    prior_mean = sum(all_r) / len(all_r) if all_r else 0.0
    prior_w = SETTINGS["planner"].get("min_videos_for_score", 2)
    total = len(all_r)
    c = SETTINGS["planner"].get("ucb_c", 1.0)

    table = []
    for cat in categories:
        rs = rewards[cat]
        n = len(rs)
        mean = (sum(rs) + prior_mean * prior_w) / (n + prior_w)
        bonus = c * math.sqrt(math.log(total + 2) / (n + 1))
        table.append({"category": cat, "videos": n,
                      "avg_reward": round(sum(rs) / n, 3) if n else None,
                      "smoothed": round(mean, 3), "bonus": round(bonus, 3),
                      "score": round(mean + bonus, 3)})
    table.sort(key=lambda r: r["score"], reverse=True)
    return table


def remaining_topics(category):
    base = load_yaml("topics.yaml").get(category, []) or []
    extra = read_json("extra_topics.json", {}).get(category, [])
    used = set(read_json("used_topics.json", []))
    return [q for q in base + extra if q not in used]


def pick_category():
    topics = load_yaml("topics.yaml")
    cats = list(topics.keys())
    table = category_scores(cats)
    videos = read_json("videos.json", [])
    yesterday = videos[-1]["category"] if videos else None
    choices = [r for r in table if r["category"] != yesterday] or table
    best = choices[0]["score"]
    tied = [r["category"] for r in choices if abs(r["score"] - best) < 1e-9]
    chosen = random.choice(tied)
    write_json("algorithm.json", {"updated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                  "chosen": chosen, "method": "UCB1 bandit on log(7-day views)",
                                  "table": table})
    return chosen


def mark_used(questions):
    used = read_json("used_topics.json", [])
    used.extend(q for q in questions if q not in used)
    write_json("used_topics.json", used)


def add_extra_topics(category, questions):
    extra = read_json("extra_topics.json", {})
    have = set(extra.get(category, []))
    extra.setdefault(category, []).extend(q for q in questions if q not in have)
    write_json("extra_topics.json", extra)
