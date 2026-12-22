"""Builds one finished video: voice -> scene timings -> animated chart scenes -> music, captions, mix."""
from __future__ import annotations

import re
from pathlib import Path

from . import captions, music, render, sfx, tts
from .common import FONTS_DIR, duration, log, run


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _sentence_starts(sentences: list[str], words: list[dict]) -> list[float]:
    """Start time of each sentence, found by counting the script's words through the timed words."""
    starts, k = [], 0
    timed = [w for w in words if _norm(w["word"])]
    for s in sentences:
        starts.append(timed[min(k, len(timed) - 1)]["start"] if timed else 0.0)
        k += len([x for x in s.split() if _norm(x)])
    starts[0] = 0.0
    return starts


def build(cfg: dict, video: dict, script: dict, facts: dict[str, dict], ctx: dict, job: Path) -> Path:
    job.mkdir(parents=True, exist_ok=True)
    sents = [s["text"] for s in script["sentences"]]
    voice = job / "voice.mp3"
    words = tts.speak(" ".join(sents), voice, cfg)
    cap = float(video.get("max_seconds") or 0)
    if cap and duration(voice) + 0.8 > cap:          # YouTube Shorts stop at 3 minutes: a gentle speed-up, at most 7%
        speed = min((duration(voice) + 0.8) / (cap - 0.3), 1.07)
        tmp = job / "voice_fast.mp3"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(voice), "-filter:a", f"atempo={speed:.4f}", str(tmp)])
        tmp.replace(voice)
        words = [dict(w, start=float(w["start"]) / speed, end=float(w["end"]) / speed) for w in words]
        log(f"Voice sped up {(speed - 1) * 100:.1f}% to stay under {cap:.0f}s")
    total = duration(voice) + 0.8
    starts = _sentence_starts(sents, words) + [total]
    lead = facts[video["lead"]]
    parts, plan = [], []
    for i, s in enumerate(script["sentences"]):
        sc = s.get("scene") or {}
        f = facts.get(str(sc.get("asset", "")).upper().replace("XAUUSD", "XAU").replace("GOLD", "XAU"), lead)
        kind = sc.get("type", "candles")
        if kind not in ("price", "candles", "levels", "averages", "rsi", "news", "board", "watch", "intro", "outro",
                        "event", *render.NEW_KINDS):
            kind = "candles"
        if kind in render.NEW_KINDS and not render.scene_ok(kind, f, ctx):
            kind = "candles"
        if kind == "board" and len(ctx.get("board", [])) < 2:
            kind = "outro" if s.get("fixed") else "candles"
        if kind == "event" and not ctx.get("events"):
            kind = "candles"
        c = dict(ctx)
        if kind == "section":
            c["section_title"] = sc.get("title") or s["text"].rstrip(".!").upper()[:24]
        if kind == "news":
            try:
                c["headline"] = script["headlines"][int(sc.get("headline", 1)) - 1]
            except (ValueError, IndexError, KeyError):
                kind = "candles"
        secs = max(starts[i + 1] - starts[i], 0.6)
        if plan and kind == "outro" and plan[-1][0] == "outro":
            plan[-1][3] += secs               # one continuous end screen, not a restart per sentence
            continue
        plan.append([kind, f, c, secs])
    fps = cfg["video"]["fps"]
    cuts, at = [], 0.0
    for i, (kind, f, c, secs) in enumerate(plan):
        c["camera"] = cfg.get("camera") or {}
        parts.append(render.render_scene(kind, f, dict(c, _cover=i == 0), secs, job / f"scene_{i:02d}.mp4", fps))
        at += max(int(round(secs * fps)), 1) / fps
        cuts.append(at)
    lst = job / "scenes.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(job / "video.mp4")])
    # music bed: mood follows the day's move
    chg = float(lead["change"].rstrip("%"))
    mood = video.get("music_mood") or ("epic" if chg >= 3 else "tension" if chg <= -3 else "mystery")
    bed = music.make(mood, total, job / "music.mp3") if (cfg.get("music") or {}).get("enabled", True) else None
    ass = captions.build_ass(words, job / "captions.ass", cfg, hook=script.get("hook_text", ""), hook_seconds=2.2,
                             total=total)
    out = job / "final.mp4"
    vol = float(cfg["video"].get("music_volume", 0.08))
    sc = cfg.get("sfx") or {}
    fx = (sfx.track(cuts[:-1], total, job / "sfx.wav", float(sc.get("volume", 0.35)))
          if sc.get("enabled", True) and len(cuts) > 1 else None)
    inputs = ["-i", str(job / "video.mp4"), "-i", str(voice)]
    chain, labels = [f"[1:a]apad,atrim=0:{total:.2f}[v]"], ["[v]"]
    for src, lab, gain in ((bed, "m", vol), (fx, "x", 1.0)):
        if src:
            inputs += ["-i", str(src)]
            chain.append(f"[{len(labels) + 1}:a]volume={gain},apad,atrim=0:{total:.2f}[{lab}]")
            labels.append(f"[{lab}]")
    mix = ";".join(chain) + (f";{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0[a]"
                             if len(labels) > 1 else ";[v]anull[a]")
    ld = cfg.get("loudness") or {}
    norm = f"loudnorm=I={float(ld.get('target_lufs', -14))}:TP={float(ld.get('true_peak', -1.0))}:LRA=11"
    mix = mix[:-len("[a]")] + "[pre];[pre]" + norm + ",aresample=48000[a]"   # feed-level loudness
    sub = f"subtitles={ass}:fontsdir={FONTS_DIR}"
    run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"[0:v]{sub}[vv];{mix}", "-map", "[vv]", "-map", "[a]",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
         "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)])
    log(f"Video built: {out.name}, {duration(out):.1f}s, {len(parts)} scenes, voice {tts.LAST_VOICE}")
    return out
