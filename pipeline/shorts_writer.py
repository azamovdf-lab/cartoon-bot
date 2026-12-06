"""Writes one YouTube Short: 5 AI drafts -> AI comedy/clarity/safety judge -> best one wins.

A Short = one question, one hero, one place, 20-40 seconds:
  hook (0-2 s) -> funny problem -> simple answer with one visual example -> punchline -> loop line
"""
import json

from . import llm
from .common import SHOW
from .scriptwriter import BANNED

N_DRAFTS = 5

SCHEMA = """Return JSON:
{"title": "max 60 chars, curious and honest, no clickbait",
 "background_prompt": "ONE location for the whole Short, described for an image AI (no characters)",
 "lines": [{"speaker": "<character id>", "text": "max 14 words"}],      // 6-9 lines, 60-95 words total
 "shots": [{"prompt": "what the hero visibly DOES in this 3-second shot, for a video AI"}],  // one per line
 "key_fact": "the answer in one simple sentence",
 "on_screen": ["2-4 word caption highlights, e.g. 'ICE = LIGHTER!'"]}"""

COMEDY = """Comedy rules (kids 5-8):
- Bolt takes words too literally (e.g. hears "break the ice" and tries to karate-chop an ice cube).
- One clear visual gag in the middle; physical, gentle, never mean.
- Rule of three: two normal attempts, the third goes silly.
- The last line calls back to the first line so the Short loops.
Clarity rules:
- First line is the hook: the question or a surprising sight, under 8 words.
- Exactly ONE fact, explained with ONE everyday example a 6-year-old knows.
Video rules (the video AI is simple, keep shots easy to animate):
- The hero stays in the same place; each shot = one simple action (waves, looks surprised, points,
  jumps, holds an object, spins). No crowds, no text, no fast camera, no scene changes."""


def _brief():
    chars = "\n".join(f"- id '{k}': {c['name']}: {c['personality']}" for k, c in SHOW["characters"].items())
    return (f"SHOW: {SHOW['title']} (kids {SHOW['age_range']}). {SHOW['premise']}\nCHARACTERS:\n{chars}\n"
            "In Shorts the HERO on screen is always Bolt; other characters may speak off-screen.\n"
            "RULES:\n" + "\n".join(f"- {r}" for r in SHOW["rules"]))


def _check(d):
    probs = []
    lines, shots = d.get("lines", []), d.get("shots", [])
    if not 5 <= len(lines) <= 10:
        probs.append(f"{len(lines)} lines (need 6-9)")
    if len(shots) != len(lines):
        d["shots"] = (shots + shots[-1:] * len(lines))[: len(lines)] if shots else []
        if not d["shots"]:
            probs.append("no shots")
    words = sum(len(l.get("text", "").split()) for l in lines)
    if not 45 <= words <= 120:
        probs.append(f"{words} words (need 60-95)")
    for l in lines:
        if l.get("speaker") not in SHOW["characters"]:
            l["speaker"] = "bolt"
        low = l.get("text", "").lower().split()
        if any(b in low for b in BANNED if " " not in b):
            probs.append(f"banned word in: {l['text']}")
    if not d.get("background_prompt"):
        probs.append("no background")
    return probs


JUDGE = """You judge YouTube Shorts scripts for kids aged {age}. Score each draft 1-10 on:
funny (would a 6-year-old laugh?), clear (one fact, easy to follow), correct (science is true),
safe (nothing dangerous to copy, nothing scary or rude), hook (first line grabs attention),
animatable (simple actions, one place). A draft with ANY factual or safety problem gets 0 total.
Drafts:
{drafts}
Return JSON: {{"scores": [{{"draft": 0, "funny": 0, "clear": 0, "correct": 0, "safe": 0, "hook": 0,
"animatable": 0, "total": 0, "note": "short reason"}}], "best": <draft index>}}"""


def write_short(question, log=print):
    drafts = []
    for i in range(N_DRAFTS):
        try:
            d = llm.ask_json(f"{_brief()}\n\n{COMEDY}\n\nWrite a YouTube Short answering: \"{question}\"\n"
                             f"Make draft #{i + 1} different in its joke from other drafts.\n{SCHEMA}",
                             temperature=1.0)
            if not _check(d):
                drafts.append(d)
        except Exception as e:
            log(f"  draft {i + 1} failed: {e}")
    if not drafts:
        return None
    verdict = llm.ask_json(JUDGE.format(age=SHOW["age_range"], drafts=json.dumps(
        [{"draft": i, **d} for i, d in enumerate(drafts)], ensure_ascii=False)), temperature=0.2)
    scores = verdict.get("scores", [])
    ok = [s for s in scores if s.get("total", 0) > 0 and s.get("correct", 0) >= 8 and s.get("safe", 0) >= 9]
    if not ok:
        log("  judge rejected all drafts")
        return None
    best = max(ok, key=lambda s: s.get("total", 0))
    d = drafts[int(best["draft"])]
    d["question"] = question
    d["review"] = {"judge": best, "drafts": len(drafts)}
    return d


def mock_short(question):
    lines = [("bolt", question), ("mia", "Let's find out, Bolt!"),
             ("bolt", "Beep-boop! I will try to sink it!"), ("owl", "Hoo-hoo! Ice is lighter than water."),
             ("bolt", "So the ice is the boss of the bath?"), ("mia", "Kind of! It always floats on top."),
             ("bolt", "Next question: why does ice float? Oh wait...")]
    return {"title": question, "question": question,
            "background_prompt": "a bright cozy kitchen with a glass bowl of water on the table",
            "lines": [{"speaker": s, "text": t} for s, t in lines],
            "shots": [{"prompt": p} for p in ["robot looks curious", "robot nods", "robot pushes down",
                                              "robot looks surprised", "robot laughs", "robot points up",
                                              "robot scratches head"]],
            "key_fact": "Ice floats because it is lighter than water.",
            "on_screen": ["WHY DOES ICE FLOAT?", "ICE = LIGHTER!"], "review": {"mock": True}}
