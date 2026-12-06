"""Tiny Gemini client using only the standard library (free API key from aistudio.google.com)."""
import json
import os
import time
import urllib.error
import urllib.request

from .common import SETTINGS

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"


class LLMError(RuntimeError):
    pass


def ask_json(prompt, system="", temperature=0.9, retries=4):
    """Send a prompt, get parsed JSON back. Retries on rate limits (free tier)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    models = SETTINGS["llm"]["model"]
    models = [models] if isinstance(models, str) else list(models)
    data = json.dumps(body).encode()
    last = None
    for model in models:
        try:
            return _call(API.format(model=model, key=key), data, retries)
        except _ModelGone as e:
            last = f"{model}: {e}"
            print(f"  model {model} unavailable, trying next", flush=True)
    raise LLMError(f"no available Gemini model ({last})")


class _ModelGone(Exception):
    pass


def _call(url, data, retries):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
            text = out["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
            if e.code == 404:                      # model retired -> caller tries the next model
                raise _ModelGone(last)
            if e.code in (429, 500, 503):          # rate limit / busy -> wait and retry
                time.sleep(20 * (attempt + 1))
                continue
            raise LLMError(last)
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            last = f"bad response: {e}"
            time.sleep(3)
    raise LLMError(last or "unknown LLM error")
