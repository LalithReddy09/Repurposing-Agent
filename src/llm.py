"""Free-tier LLM backends with on-disk caching.

Backends
--------
gemini : Google AI Studio free tier  (set GEMINI_API_KEY)
ollama : local open models, e.g. qwen3:4b (set LLM_BACKEND=ollama)
openai : paid fallback               (set OPENAI_API_KEY)

Every call is cached by a hash of (backend, model, prompt, system, temperature)
so reruns cost nothing and results are reproducible.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Optional

import requests

from . import config as C

_CACHE_PATH = C.PROC / "llm_cache.sqlite"
_CACHE_LOCK = threading.Lock()   # sqlite writes are serialised through this


def _cache() -> sqlite3.Connection:
    con = sqlite3.connect(_CACHE_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS cache ("
        "k TEXT PRIMARY KEY, response TEXT, backend TEXT, model TEXT, ts REAL)"
    )
    return con


def _key(backend: str, model: str, prompt: str, system: str, temperature: float) -> str:
    blob = json.dumps([backend, model, prompt, system, temperature], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _check(r: requests.Response) -> None:
    """Raise with the server's own error text, which is where the reason is."""
    if not r.ok:
        body = (r.text or "")[:500].replace("\n", " ")
        raise RuntimeError(f"HTTP {r.status_code} from {r.url.split('?')[0]}: {body}")


# --------------------------------------------------------------- backends
def _call_gemini(prompt: str, system: str, model: str, temperature: float) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 4096},
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    r = requests.post(
        url,
        params={"key": C.GEMINI_API_KEY},
        json=payload,
        timeout=180,
    )
    _check(r)
    data = r.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return ""


def _call_ollama(prompt: str, system: str, model: str, temperature: float) -> str:
    r = requests.post(
        f"{C.OLLAMA_HOST}/api/chat",
        json={
            "model": model,
            "messages": (
                ([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": prompt}]
            ),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": C.OLLAMA_NUM_CTX,
            },
        },
        timeout=900,
    )
    _check(r)
    return r.json()["message"]["content"]


def _call_openai(prompt: str, system: str, model: str, temperature: float) -> str:
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {C.OPENAI_API_KEY}"},
        json={
            "model": model,
            "messages": (
                ([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": prompt}]
            ),
            "temperature": temperature,
        },
        timeout=180,
    )
    _check(r)
    return r.json()["choices"][0]["message"]["content"]


_BACKENDS = {"gemini": _call_gemini, "ollama": _call_ollama, "openai": _call_openai}


# ------------------------------------------------------------------- api
def complete(
    prompt: str,
    system: str = "",
    *,
    model: Optional[str] = None,
    backend: Optional[str] = None,
    temperature: float = 0.0,
    max_retries: int = 5,
    use_cache: bool = True,
) -> str:
    """Return the model's text completion, cached on disk."""
    backend = backend or C.LLM_BACKEND
    model = model or C.LLM_MODEL
    if C.SYSTEM_SUFFIX:
        system = f"{system} {C.SYSTEM_SUFFIX}".strip()
    k = _key(backend, model, prompt, system, temperature)

    if use_cache:
        with _CACHE_LOCK:
            con = _cache()
            row = con.execute(
                "SELECT response FROM cache WHERE k=?", (k,)
            ).fetchone()
            con.close()
        if row is not None:
            return row[0]

    fn = _BACKENDS[backend]
    delay = 2.0
    last_err: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            out = fn(prompt, system, model, temperature)
            if out:
                with _CACHE_LOCK:
                    con = _cache()
                    con.execute(
                        "INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)",
                        (k, out, backend, model, time.time()),
                    )
                    con.commit()
                    con.close()
                if C.REQUEST_DELAY > 0:
                    time.sleep(C.REQUEST_DELAY)
                return out
            last_err = RuntimeError("empty completion")
        except Exception as e:  # rate limits, transient 5xx
            last_err = e
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"LLM call failed after {max_retries} tries: {last_err}")


def complete_json(prompt: str, system: str = "", **kw) -> object:
    """Completion parsed as JSON, tolerant of markdown fences."""
    txt = complete(prompt, system, **kw).strip()
    if "</think>" in txt:              # reasoning models wrap their monologue
        txt = txt.rsplit("</think>", 1)[1].strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        if txt.lstrip().lower().startswith("json"):
            txt = txt.lstrip()[4:]
    txt = txt.strip()
    # salvage the outermost JSON object/array
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = txt.find(opener), txt.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(txt[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from: {txt[:300]}")