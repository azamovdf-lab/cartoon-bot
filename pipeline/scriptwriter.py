"""Writes episode scripts with the AI, then a second AI pass reviews them
(facts + child safety), then hard-coded checks. Bad scripts are rewritten."""
import json
import re

from . import llm
from .common import SETTINGS, SHOW

EMOTIONS = ["happy", "curious", "surprised", "thinking", "excited", "sad"]
ACTIONS = ["none", "wave", "jump", "tilt", "point", "spin"]
BANNED = ["kill", "die", "dead", "blood", "gun", "knife", "fire", "stupid", "hate", "shut up",
          "medicine", "pill", "bleach", "poison", "monster", "scary", "weapon", "bomb", "drug",
          "alcohol", "beer", "wine", "cigarette", "matches"]

WORDS_PER_SEC = 2.3 * SETTINGS["voices"].get("speed", 1.0)


def _show_brief():
    chars = "\n".join(f"- id '{k}': {c['name']} ({c['role']}): {c['personality']}"
                      for k, c in SHOW["characters"].items())
    rules = "\n".join(f"- {r}" for r in SHOW["rules"])
    return (f"SHOW: {SHOW['title']} for kids aged {SHOW['age_range']}.\n{SHOW['premise']}\n"
            f"CHARACTERS:\n{chars}\nBACKGROUNDS: {', '.join(SHOW['backgrounds'])}\nRULES:\n{rules}")


SCHEMA = """Return JSON exactly like:
{"title": "short fun episode title",
 "key_fact": "the answer in one simple sentence",
 "scenes": [
   {"background": "<one of the BACKGROUNDS>",
    "characters": ["<character id>", "..."],          // 1 to 3 ids who appear
    "fact_card": "optional short text shown big on screen, or empty string",
    "lines": [{"speaker": "<character id>", "text": "max 15 words",
               "emotion": "happy|curious|surprised|thinking|excited|sad",
               "action": "none|wave|jump|tilt|point|spin"}]}
 ],
 "quiz": {"question": "a question for the viewer", "answer": "the answer, said by a character"}}"""


def _writer_prompt(question, feedback=""):
    fb = f"\nA reviewer rejected the previous draft. Fix these problems:\n{feedback}\n" if feedback else ""
    return (f"{_show_brief()}\n\nWrite ONE episode answering: \"{question}\"\n"
            "Length: about 6 minutes spoken = 75 to 95 lines of dialogue in 5 to 8 scenes.\n"
            "Structure: funny opening problem -> Bolt asks the question -> explore with a safe "
            "experiment or adventure -> clear answer -> recap of the key fact -> viewer quiz.\n"
            f"{fb}\n{SCHEMA}")


REVIEW_PROMPT = """You are a strict reviewer for a children's educational TV channel (ages {age}).
Check this episode script for:
1. Scientific mistakes or misleading simplifications.
2. Anything unsafe for kids to copy, scary, violent, rude, or not age-appropriate.
3. Breaking the show rules below.
4. Boring or confusing parts a 6-year-old would not follow.
Show rules:
{rules}
Script:
{script}
Return JSON: {{"approved": true/false, "problems": ["..."]}}. Approve only if there are no
factual or safety problems (small style issues are OK)."""


def validate(ep):
    """Hard checks that don't need AI. Returns a list of problems."""
    probs = []
    chars = set(SHOW["characters"])
    bgs = set(SHOW["backgrounds"])
    lines = [l for s in ep.get("scenes", []) for l in s.get("lines", [])]
    if len(lines) < 40:
        probs.append(f"too short: only {len(lines)} lines (need 75+)")
    for s in ep.get("scenes", []):
        if s.get("background") not in bgs:
            s["background"] = "lab"
        s["characters"] = [c for c in s.get("characters", []) if c in chars] or ["bolt", "mia"]
        for l in s.get("lines", []):
            if l.get("speaker") not in chars:
                probs.append(f"unknown speaker {l.get('speaker')}")
            if l["speaker"] not in s["characters"] and l["speaker"] in chars:
                s["characters"].append(l["speaker"])
            l["emotion"] = l.get("emotion") if l.get("emotion") in EMOTIONS else "happy"
            l["action"] = l.get("action") if l.get("action") in ACTIONS else "none"
            low = l.get("text", "").lower()
            words = re.findall(r"[a-z']+", low)
            bad = [b for b in BANNED if (b in low if " " in b else b in words)]
            if bad:
                probs.append(f"banned word {bad} in: {l['text']}")
            if len(words) > 22:
                probs.append(f"line too long: {l['text'][:60]}")
        s["characters"] = s["characters"][:3]
    if not ep.get("quiz", {}).get("question"):
        probs.append("missing quiz")
    return probs


def estimate_seconds(ep):
    words = sum(len(l["text"].split()) for s in ep["scenes"] for l in s["lines"])
    nlines = sum(len(s["lines"]) for s in ep["scenes"])
    return words / WORDS_PER_SEC + nlines * 0.4 + 15


def write_episode(question, log=print):
    feedback = ""
    for attempt in range(SETTINGS["llm"]["max_retries"]):
        ep = llm.ask_json(_writer_prompt(question, feedback))
        probs = validate(ep)
        if not probs:
            review = llm.ask_json(REVIEW_PROMPT.format(
                age=SHOW["age_range"], rules="\n".join(SHOW["rules"]),
                script=json.dumps(ep, ensure_ascii=False)), temperature=0.2)
            if review.get("approved"):
                ep["question"] = question
                ep["review"] = {"approved": True, "attempts": attempt + 1}
                return ep
            probs = review.get("problems", ["rejected without reason"])
        feedback = "\n".join(f"- {p}" for p in probs[:12])
        log(f"  draft {attempt + 1} rejected: {probs[:3]}")
    return None


def new_questions(category, avoid, n=15):
    out = llm.ask_json(
        f"Give {n} new questions curious kids aged {SHOW['age_range']} ask about '{category}'. "
        f"Each must have a clear, true, simple answer. Do not repeat these: {avoid[-60:]}. "
        'Return JSON: {"questions": ["..."]}')
    return [q for q in out.get("questions", []) if isinstance(q, str)]


def write_metadata(category, episodes, minutes):
    titles = [e["title"] for e in episodes]
    try:
        m = llm.ask_json(
            f"Write YouTube metadata for a {minutes}-minute kids' science cartoon compilation "
            f"from the show '{SHOW['title']}', theme '{category.replace('_', ' ')}'. "
            f"Episodes: {titles}. Title max 90 characters, fun, honest, no clickbait, no ALL CAPS. "
            "Description: 2 short paragraphs for parents saying what kids will learn. "
            'Return JSON: {"title": "...", "description": "...", "tags": ["..."]}', temperature=0.7)
        assert m.get("title")
        return m
    except Exception:
        return {"title": f"{SHOW['title']}: {category.replace('_', ' ').title()} Questions for Kids",
                "description": f"Learn about {category.replace('_', ' ')} with Bolt, Mia and Professor Owl!",
                "tags": ["kids science", "cartoon for kids", category.replace('_', ' ')]}


# ---------- mock script for offline testing (no API key needed) ----------
def mock_episode(question, n_scenes=3):
    lines_pool = [
        ("bolt", "Beep-boop! Mia, I have a big question today!", "excited", "jump"),
        ("mia", "Hi Bolt! What do you want to know?", "happy", "wave"),
        ("bolt", question, "curious", "tilt"),
        ("owl", "Hoo-hoo! That is a great question. Let's find out!", "happy", "point"),
        ("mia", "Let's try a little experiment together.", "thinking", "none"),
        ("bolt", "Beep-boop, that's amazing!", "surprised", "spin"),
    ]
    scenes = []
    for i in range(n_scenes):
        scenes.append({"background": SHOW["backgrounds"][i % len(SHOW["backgrounds"])],
                       "characters": ["bolt", "mia", "owl"] if i % 2 else ["bolt", "mia"],
                       "fact_card": "Ice is lighter than water!" if i == 1 else "",
                       "lines": [{"speaker": s, "text": t, "emotion": e, "action": a}
                                 for s, t, e, a in lines_pool if i % 2 or s != "owl"]})
    return {"question": question, "title": question.rstrip("?"), "key_fact": "Ice floats.",
            "scenes": scenes, "quiz": {"question": "Does ice float or sink?", "answer": "It floats!"},
            "review": {"approved": True, "attempts": 0, "mock": True}}
