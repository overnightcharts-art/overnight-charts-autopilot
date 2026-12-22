"""Daily market recap autopilot.

    python -m src.main --video crypto            make and post today's crypto recap
    python -m src.main --video gold --dry-run    make it, don't post (the video is kept as a run artifact)
    python -m src.main --video all --data-only   just fetch and print today's facts and headlines (free, fast)
    python -m src.main --video all --review      make them, host them, save them as pending (nothing posted)
    python -m src.main --approve                 post the pending videos exactly as they were made
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from pathlib import Path

from . import analysis, host, longform, make, market, news, publish, writer
from .common import LOG_LINES, ROOT, STATE_FILE, State, load_config, log, slug


_CACHE: dict = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def facts_for(cfg: dict, video: dict) -> tuple[dict, dict, str]:
    facts, heads, texts = {}, {}, []
    for sym in video["assets"]:
        a = cfg["assets"][sym]
        a = dict(a, symbol=a.get("symbol", sym))
        rows, src = _cached(("rows", sym), lambda: market.candles(a))
        f = analysis.analyse(a, rows, src)
        key = "XAU" if f["kind"] != "crypto" else sym
        if key == "BTC":
            fg = _cached("fng", news.fear_greed)
            if fg:
                f["_fng"] = fg
                f["_extra"] = [news.fear_greed_text(fg)]
        facts[key] = f
        n = 6 if sym == video["lead"] else (5 if key == "XAU" else 3)
        heads[key] = _cached(("news", sym, n), lambda: news.headlines(a, hours=int(cfg.get("news_hours", 36)), limit=n))
        texts.append(analysis.facts_text(f))
    if "BTC" in facts and "XAU" in facts:
        cross = analysis.cross_facts(facts["BTC"], facts["XAU"])
        if cross:
            texts.append("BITCOIN VS GOLD\n" + "\n".join(cross))
            facts["BTC"]["_cross"] = cross
    return facts, heads, "\n\n".join(texts)


def run_video(cfg: dict, vid: str, dry: bool, data_only: bool, state: State, review: bool = False, force: bool = False) -> None:
    video = dict(cfg["videos"][vid], id=vid)
    today = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if today.isoweekday() not in video.get("days", [1, 2, 3, 4, 5, 6, 7]):
        log(f"{vid}: not scheduled today (UTC weekday {today.isoweekday()})")
        return
    if video.get("style") == "long":
        return run_long(cfg, video, dry, data_only, state, review, today, force)
    facts, heads, ftext = facts_for(cfg, video)
    lead = facts[video["lead"] if video["lead"] in facts else "XAU"]
    video["lead"] = lead["symbol"] if lead["kind"] == "crypto" else "XAU"
    if lead.get("stale") and not video.get("allow_stale", False):
        log(f"{vid}: the market was closed yesterday ({lead['day']} is the latest session); no video today")
        return
    done = [p for p in state.data["posts"] if p.get("video") == vid and p.get("day") == lead["date"] and p.get("ok")]
    if not done and review:
        done = [p for p in state.data.get("pending", []) if p.get("video") == vid and p.get("day") == lead["date"]]
    if done and not dry and not force:          # force: one video asked for by name, e.g. to replace a faulty one
        log(f"{vid}: {lead['day']} was already posted")
        return
    log("FACTS\n" + ftext)
    trouble = [x for k in ("XAU", "BTC") if k in facts for x in market.cross_check(k, facts[k]["_rows"])]
    if trouble and not review and not dry:
        log(f"{vid}: the two price sources disagree, so this video is held for approval instead of posted")
        review = True
    for k, h in heads.items():
        log(f"HEADLINES {k}\n" + news.as_text(h))
    events = news.upcoming_events(int(cfg.get("events_days", 3)))
    log("UPCOMING EVENTS\n" + news.events_text(events))
    if data_only:
        return
    script = writer.write(cfg, video, list(facts.values()), heads, ftext, events)
    log("SCRIPT\n" + "\n".join(f"[{s.get('scene', {}).get('type')}/{s.get('scene', {}).get('asset')}] {s['text']}"
                               for s in script["sentences"]))
    board = [{"sym": k, "name": f["asset"], "close": f["close"], "change": f["change"]} for k, f in facts.items()]
    board.sort(key=lambda b: -float(b["change"].rstrip("%")))
    ctx = {"channel": cfg["channel"]["name"], "board": board, "board_title": video.get("board_title", "MARKET BOARD"),
           "ask_title": video.get("ask_title", "WHICH COIN NEXT?"), "events": script.get("events", []),
           "facts": facts}
    job = ROOT / "out" / f"{today:%Y%m%d}-{vid}"
    path = make.build(cfg, video, script, facts, ctx, job)
    final = ROOT / "out" / f"{today:%Y%m%d}-{slug(script['title'])}.mp4"
    path.replace(final)
    tags = " ".join("#" + t.lstrip("#").replace(" ", "") for t in script.get("hashtags", [])[:8])
    foot = " ".join(x for x in (str(video.get("caption_extra") or ""), str(cfg["channel"].get("caption_footer") or "")) if x)
    text = f"{script.get('caption', '')}\n\n{foot}\n\n{tags}".strip()
    short = {"kind": "recap", "title": script["title"], "text": text, "path": str(final),
             "platforms": video.get("platforms")}
    rec = {"date": today.isoformat(timespec="minutes"), "video": vid, "day": lead["date"], "title": script["title"],
           "ok": False}
    if dry:
        log(f"Dry run: not posting {final.name}")
        return
    url = host.publish([final], cfg)[final.name]
    if review:
        lines = [f"[{(s.get('scene') or {}).get('type')}/{(s.get('scene') or {}).get('asset')}] {s['text']}" for s in script["sentences"]]
        state.data.setdefault("pending", []).append(dict(rec, short=short, url=url, script=lines))
        log(f"Review: {final.name} is hosted and waiting for approval ({', '.join(video.get('platforms') or ['all'])})")
        return
    res = publish.post_everywhere(short, url, cfg)
    rec.update(ok=any(v.startswith("ok") for v in res.values()), results=res, url=url)
    state.add_post(rec)


def run_long(cfg: dict, video: dict, dry: bool, data_only: bool, state: State, review: bool, today: dt.datetime,
             force: bool = False) -> None:
    """The landscape YouTube breakdown (src/longform.py): one a day, a different format every weekday."""
    vid, day = video["id"], today.date().isoformat()
    pool = state.data["posts"] + (state.data.get("pending", []) if review else [])
    if not dry and not force and any(p.get("video") == vid and p.get("day") == day and (p.get("ok") or p.get("short")) for p in pool):
        log(f"{vid}: this day's video already exists")
        return
    if data_only:
        g = longform.gather(cfg)
        for k, v in g["T"].items():
            log(f"LONG FACTS {k}\n{v}")
        longform.ready(cfg, g)                  # says whether a hand-written script is waiting and passes its checks
        return
    r = longform.make(cfg, state, ROOT / "out" / f"{today:%Y%m%d}-{vid}")
    final = ROOT / "out" / f"{today:%Y%m%d}-{slug(r['title'])}.mp4"
    r["path"].replace(final)
    thumb = final.with_suffix(".jpg")
    r["thumb"].replace(thumb)
    if r["trouble"] and not review and not dry:
        log(f"{vid}: the two price sources disagree, so this video is held for approval instead of posted")
        review = True
    log(f"LONG DESCRIPTION\n{r['title']}\n{r['text']}")
    short = {"kind": "long", "title": r["title"], "text": r["text"], "path": str(final), "platforms": video.get("platforms")}
    rec = {"date": today.isoformat(timespec="minutes"), "video": vid, "day": day, "title": r["title"], "format": r["format"], "ok": False}
    if dry:
        log(f"Dry run: not posting {final.name}")
        return
    urls = host.publish([final, thumb], cfg)
    rec["thumb"] = urls[thumb.name]
    if review:
        state.data.setdefault("pending", []).append(dict(rec, short=short, url=urls[final.name], script=r["script"], facts=r["facts"]))
        log(f"Review: {final.name} is hosted and waiting for approval ({', '.join(video.get('platforms') or ['all'])})")
        return
    res = publish.post_everywhere(short, urls[final.name], cfg)
    rec.update(ok=any(v.startswith("ok") for v in res.values()), results=res, url=urls[final.name])
    state.add_post(rec)


def approve(cfg: dict, state: State, only: str = "all") -> bool:
    """Posts the videos made by a review run, exactly as they were made (all of them, or one kind)."""
    cfg = dict(cfg, review_mode=False)          # approved videos go live
    held = state.data.get("pending", [])
    fresh = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=2)).date().isoformat()
    held = [p for p in held if str(p.get("date", ""))[:10] >= fresh]              # a recap older than that is stale news
    state.data["pending"] = held
    pend = [p for p in held if only in ("all", p.get("video"))]
    if not pend:
        log("Nothing is waiting for approval")
        return True
    ok = True
    for rec in pend:
        log(f"Posting {rec['video']}: {rec['title']}")
        res = publish.post_everywhere(rec["short"], rec["url"], cfg)
        rec = {k: v for k, v in rec.items() if k not in ("short", "script", "facts")}
        rec.update(ok=any(v.startswith("ok") for v in res.values()), results=res,
                   date=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="minutes"))
        ok = ok and rec["ok"]
        state.add_post(rec)
    state.data["pending"] = [p for p in held if p not in pend]
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--approve", action="store_true")
    ap.add_argument("--scheduled", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.scheduled:
        mode = str(cfg.get("schedule_mode", "post")).lower()
        a.review = mode == "review"
        cfg["review_mode"] = False if mode == "post" else cfg.get("review_mode", False)
        log(f"Scheduled run: {mode}")
    state = State()
    if a.approve:
        ok = approve(cfg, state, a.video)
        state.save()
        host.save_file(STATE_FILE, "state/history.json", "Update history [skip ci]")
        sys.exit(0 if ok else 1)
    vids = list(cfg["videos"]) if a.video == "all" else [a.video]
    if a.review and a.video != "all":           # asking for one video again replaces the version that was waiting
        state.data["pending"] = [p for p in state.data.get("pending", []) if p.get("video") != a.video]
    failed = False

    def keep() -> None:                         # after every video, so a crash later in the run can't lose what was already posted
        if not a.dry_run and not a.data_only:
            state.data["last_log"] = LOG_LINES[-200:]
            state.save()
            host.save_file(STATE_FILE, "state/history.json", "Update history [skip ci]")

    for vid in vids:
        tries = 2 if cfg["videos"][vid].get("style") == "long" and not a.data_only else 1       # the one YouTube video of the day
        for t in range(tries):
            try:
                run_video(cfg, vid, a.dry_run, a.data_only, state, review=a.review, force=a.review and a.video != "all")
                break
            except Exception as e:  # noqa: BLE001
                log(f"{vid} FAILED: {e}" + ("; starting it again" if t + 1 < tries else ""))
                traceback.print_exc()
                failed = failed or t + 1 == tries
        if vid != vids[-1]:
            keep()
    keep()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
