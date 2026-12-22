"""AI text helper that always returns parsed JSON, spread across several free providers.

Order: Google Gemini first (best writing, and the only one with Google Search for trends), then
the OpenAI-compatible providers in config.yaml llm.providers:
- GitHub Models (free with the workflow's own GITHUB_TOKEN; needs `models: read` permission),
- Cloudflare Workers AI text models (same account as the pictures),
- Groq / OpenRouter if their key is added as a GitHub secret (optional).
When Gemini's daily quota is used up the run stops asking it and moves straight on.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time

import requests

from .common import log

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_GEMINI_OUT = False          # daily quota used up: skip Gemini for the rest of this run
_DEAD: set[str] = set()      # provider/model pairs that refused (retired, no access) or kept stalling this run
_STRIKES: dict[str, int] = {}      # timeouts and server errors per model: two and it is left alone for the run
_NO_THINKING: set[str] = set()     # models that don't take the thinking setting
TIMEOUT = 100


def _strike(tag: str, why: str) -> None:
    _STRIKES[tag] = _STRIKES.get(tag, 0) + 1
    if _STRIKES[tag] >= 2:
        _DEAD.add(tag)
    log(f"AI {tag}: {why}" + ("; skipped for the rest of this run" if tag in _DEAD else ""))


def _parse(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i = text.find("{")
        if i >= 0:                       # first complete JSON object, ignoring any text after it
            return json.JSONDecoder().raw_decode(text[i:])[0]
        raise


def _gemini(prompt: str, cfg: dict, temperature: float, images, search: bool):
    """One pass over the Gemini models. Returns parsed JSON or raises."""
    global _GEMINI_OUT
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or _GEMINI_OUT:
        raise RuntimeError("Gemini unavailable")
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(i).decode()}}
             for i in (images or [])] + [{"text": prompt}]
    models = [cfg["llm"]["model"]] + list(cfg["llm"].get("fallback_models", []))
    last = ""
    daily = 0
    for model in models:
        if f"gemini/{model}" in _DEAD:
            continue
        for attempt in range(2):
            tag, gen = f"gemini/{model}", {"temperature": temperature}
            if tag in _DEAD:
                break
            level = str(cfg["llm"].get("thinking", "low"))
            if level and model not in _NO_THINKING:          # long hidden reasoning made free calls stall for minutes
                gen["thinkingConfig"] = {"thinkingLevel": level}
            body = ({"contents": [{"role": "user", "parts": parts}], "tools": [{"google_search": {}}], "generationConfig": gen} if search else
                    {"contents": [{"role": "user", "parts": parts}], "generationConfig": dict(gen, responseMimeType="application/json")})
            t0 = time.time()
            try:
                r = requests.post(API.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=TIMEOUT)
            except requests.RequestException as e:
                last = str(e)
                _strike(tag, f"no answer in {time.time() - t0:.0f} s")
                continue
            if r.status_code == 400 and "thinking" in r.text.lower() and model not in _NO_THINKING:
                _NO_THINKING.add(model)
                body["generationConfig"].pop("thinkingConfig", None)
                try:
                    r = requests.post(API.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=TIMEOUT)
                except requests.RequestException as e:
                    last = str(e)
                    _strike(tag, f"no answer in {time.time() - t0:.0f} s")
                    continue
            if r.status_code == 200:
                try:
                    data = r.json()
                    out = _parse("".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought")))
                    log(f"AI answer from {model} in {time.time() - t0:.0f} s")
                    return out
                except Exception as e:  # noqa: BLE001
                    last = f"{model}: bad response {e}"
                    log(f"AI {tag}: unusable answer ({str(e)[:80]})")
                    continue
            last = f"{model}: HTTP {r.status_code} {r.text[:200]}"
            if r.status_code == 429:
                if "PerDay" in r.text or "per day" in r.text.lower() or "daily" in r.text.lower():
                    daily += 1
                    _DEAD.add(tag)
                    log(f"AI {tag}: daily quota used up")
                    break                       # this model's daily quota is gone: next model
                if attempt:                     # refused twice: treat this model as used up for this run
                    _DEAD.add(f"gemini/{model}")
                    daily += 1
                    break
                time.sleep(8)                   # short burst limit: brief wait, one retry
                continue
            if r.status_code >= 500:
                _strike(tag, f"HTTP {r.status_code} after {time.time() - t0:.0f} s")
                time.sleep(3)
                continue
            log(f"AI {tag}: HTTP {r.status_code} {r.text[:120]!r}")
            _DEAD.add(f"gemini/{model}")        # 4xx: retired or not allowed
            break
    if all(f"gemini/{m}" in _DEAD for m in models):
        backup = os.environ.get("GEMINI_PRO_API_KEY", "").strip()
        if backup and backup != key:
            # Hamid's second Google project has its own free daily quota: switch to it (voice and pictures
            # follow, as they read GEMINI_API_KEY) and give every model another chance
            os.environ["GEMINI_API_KEY"] = backup
            for m in models:
                _DEAD.discard(f"gemini/{m}")
            log("Gemini daily quota used up on the first key; switching to the backup key")
            return _gemini(prompt, cfg, temperature, images, search)
        _GEMINI_OUT = True
        log("Gemini daily quota used up; using the other AI providers for the rest of this run")
    raise RuntimeError(f"Gemini: {last}")


def _anthropic(p: dict, prompt: str, temperature: float, images):
    """Claude through Anthropic's Messages API (key from the Claude Console)."""
    key = os.environ.get(p.get("key_env", "ANTHROPIC_API_KEY"), "").strip()
    if not key:
        raise RuntimeError(f"{p['name']}: no key")
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(i).decode()}} for i in (images or [])]
    content.append({"type": "text", "text": prompt + "\n\nReply with valid JSON only."})
    last = ""
    for model in p.get("vision_models" if images else "models", []) or p.get("models", []):
        tag = f"{p['name']}/{model}"
        if tag in _DEAD:
            continue
        for attempt in range(2):
            try:
                r = requests.post("https://api.anthropic.com/v1/messages", timeout=TIMEOUT, json={
                    "model": model, "max_tokens": int(p.get("max_tokens", 4096)), "temperature": min(temperature, 1.0),
                    "messages": [{"role": "user", "content": content}]},
                    headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
            except requests.RequestException as e:
                last = f"{tag}: {e}"
                time.sleep(5)
                continue
            if r.status_code == 200:
                try:
                    return _parse("".join(b.get("text", "") for b in r.json().get("content", [])))
                except Exception as e:  # noqa: BLE001
                    last = f"{tag}: bad response {e}"
                    break
            last = f"{tag}: HTTP {r.status_code} {r.text[:200]}"
            if r.status_code in (429, 529) or r.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            _DEAD.add(tag)
            break
    raise RuntimeError(last or f"{p['name']}: failed")


def _google_open(p: dict, prompt: str, temperature: float, images):
    """Google's open Gemma models through the same free Gemini API key, on their own separate quota."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"{p['name']}: no key")
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(i).decode()}}
             for i in (images or [])] + [{"text": prompt + "\n\nReply with valid JSON only, no other text."}]
    last = ""
    for model in p.get("vision_models" if images else "models", []) or p.get("models", []):
        tag = f"{p['name']}/{model}"
        if tag in _DEAD:
            continue
        for attempt in range(2):
            try:
                r = requests.post(API.format(model=model), headers={"x-goog-api-key": key}, timeout=TIMEOUT,
                                  json={"contents": [{"role": "user", "parts": parts}],
                                        "generationConfig": {"temperature": temperature}})
            except requests.RequestException as e:
                last = f"{tag}: {e}"
                time.sleep(5)
                continue
            if r.status_code == 200:
                try:
                    data = r.json()
                    return _parse("".join(x.get("text", "") for x in data["candidates"][0]["content"]["parts"]))
                except Exception as e:  # noqa: BLE001
                    last = f"{tag}: bad response {e}"
                    break
            last = f"{tag}: HTTP {r.status_code} {r.text[:200]}"
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(8 * (attempt + 1))
                continue
            _DEAD.add(tag)
            break
    raise RuntimeError(last or f"{p['name']}: failed")


def _provider(p: dict, prompt: str, temperature: float, images):
    if p.get("type") == "google":
        return _google_open(p, prompt, temperature, images)
    if p.get("type") == "anthropic":
        return _anthropic(p, prompt, temperature, images)
    return _openai_compatible(p, prompt, temperature, images)


def _openai_compatible(p: dict, prompt: str, temperature: float, images):
    """One provider from config llm.providers (OpenAI chat-completions format)."""
    key = os.environ.get(p.get("key_env", ""), "").strip()
    if not key:
        raise RuntimeError(f"{p['name']}: no key")
    url = p["url"].format(**{k: os.environ.get(k, "") for k in ("CF_ACCOUNT_ID",)})
    models = p.get("vision_models", []) if images else p.get("models", [])
    if not models:
        raise RuntimeError(f"{p['name']}: no model for this request")
    content: object = prompt
    if images:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(i).decode(),
                                                "detail": "low"}} for i in images]
    last = ""
    for model in models:
        tag = f"{p['name']}/{model}"
        if tag in _DEAD:
            continue
        body = {"model": model, "temperature": temperature,
                "messages": [{"role": "system", "content": "Reply with valid JSON only."},
                             {"role": "user", "content": content}]}
        if p.get("json_mode", True):
            body["response_format"] = {"type": "json_object"}
        for attempt in range(2):
            try:
                r = requests.post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                  json=body, timeout=TIMEOUT)
            except requests.RequestException as e:
                last = f"{tag}: {e}"
                time.sleep(5)
                continue
            if r.status_code == 200:
                try:
                    msg = r.json()["choices"][0]["message"]
                    return _parse(msg.get("content") or "")
                except Exception as e:  # noqa: BLE001
                    last = f"{tag}: bad response {e}"
                    break
            last = f"{tag}: HTTP {r.status_code} {r.text[:200]}"
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            _DEAD.add(tag)
            break
    raise RuntimeError(last or f"{p['name']}: failed")


def _as_object(out):
    """Every prompt asks for one JSON object; some models send only the list inside it, or the object wrapped in a list."""
    if not isinstance(out, list):
        return out
    items = [x for x in out if isinstance(x, dict)]
    if any("sentences" in x for x in items):               # one or more parts: join their sentences
        return dict(items[0], sentences=[s for x in items for s in (x.get("sentences") or [])])
    if any("problem" in x for x in items) or not out:
        return {"errors": items, "sentences": []}
    if any("text" in x for x in items):
        return {"sentences": items}
    if len(items) == 1:
        return items[0]
    raise RuntimeError("the answer was a list instead of an object")


def ask_json(prompt: str, cfg: dict, temperature: float = 0.9, images: list[bytes] | None = None,
             search: bool = False, task: str = ""):
    return _as_object(_ask(prompt, cfg, temperature, images, search, task))


def _ask(prompt: str, cfg: dict, temperature: float, images: list[bytes] | None, search: bool, task: str):
    """images: optional JPEG frames sent with the prompt (for the quality check).
    search: needs Google Search (current trends): only Gemini can do it, so no other provider is used.
    task: e.g. "check" for fact-checks; providers listing it under `first_for` are asked before Gemini."""
    errors = []
    if task and not search:
        for p in cfg["llm"].get("providers", []):
            if task in (p.get("first_for") or []):
                try:
                    out = _provider(p, prompt, temperature, images)
                    log(f"AI answer from {p['name']} ({task})")
                    return out
                except Exception as e:  # noqa: BLE001
                    if "no key" not in str(e):
                        errors.append(str(e)[:200])
    if search and _GEMINI_OUT:
        raise RuntimeError("Google Search needs Gemini, whose daily quota is used up")
    for rnd in range(1 if search else 2):          # Google Search only exists on Gemini: no point waiting
        if rnd:
            log("All AI providers busy; waiting 60s for one more round")
            time.sleep(60)
        try:
            return _gemini(prompt, cfg, temperature, images, search)
        except Exception as e:  # noqa: BLE001
            errors.append(str(e)[:200])
        if search:
            continue
        for p in cfg["llm"].get("providers", []):
            try:
                out = _provider(p, prompt, temperature, images)
                log(f"AI answer from {p['name']}")
                return out
            except Exception as e:  # noqa: BLE001
                if "no key" not in str(e) and "no model" not in str(e):
                    errors.append(str(e)[:200])
    raise RuntimeError("All AI providers failed. " + " | ".join(errors[-4:]))



def available(cfg: dict, names: list[str]) -> list[str]:
    """Which of these writers can answer now (key present, quota not used up)."""
    out = []
    for n in names:
        if n == "gemini":
            if os.environ.get("GEMINI_API_KEY") and not _GEMINI_OUT:
                out.append(n)
            continue
        p = next((x for x in cfg["llm"].get("providers", []) if x["name"] == n), None)
        if not p:
            continue
        if p.get("type") == "google":
            ok = bool(os.environ.get("GEMINI_API_KEY"))
        else:
            ok = bool(os.environ.get(p.get("key_env", ""), ""))
        if ok:
            out.append(n)
    return out


def ask_json_from(name: str, prompt: str, cfg: dict, temperature: float = 0.9):
    """Ask one named writer only (no fallback), so the writers' room gets drafts from different models."""
    if name == "gemini":
        return _gemini(prompt, cfg, temperature, None, False)
    p = next(x for x in cfg["llm"].get("providers", []) if x["name"] == name)
    return _provider(p, prompt, temperature, None)
