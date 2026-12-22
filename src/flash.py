"""Short videos for TikTok, Instagram and YouTube Shorts: 20 to 35 seconds, one idea, a moving chart from the first frame.

Built after the first posts were measured (22 Dec 2026): two-minute recaps were watched for 4 to 9 seconds on average and most
viewers left at 0:01. Every story below is counted from the same price data as the long video, so no number is made up, and the
words are written here with the numbers dropped in, so nothing waits for (or is invented by) a language model."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from . import captions, flashdraw as D, music, sfx, tts
from .analysis import money
from .common import FONTS_DIR, duration, log, run
from .writer import BANNED

ORANGE, GREY, BLUE = (247, 147, 26), (128, 140, 165), (96, 165, 250)
SHORT = {"XAU": "gold", "BTC": "btc"}
NAMES = {"XAU": "gold", "BTC": "Bitcoin", "XAG": "silver", "ETH": "Ethereum"}
HOT_DATA = (("core pce", "the inflation number the Fed watches most", "PCE INFLATION"), ("cpi", "the US inflation report", "CPI INFLATION"),
            ("non-farm", "the US jobs report", "JOBS REPORT"), ("ppi", "US wholesale inflation", "PPI INFLATION"),
            ("retail sales", "US retail sales", "RETAIL SALES"), ("gdp", "US growth data", "US GDP"), ("ism", "the US business survey, ISM", "ISM SURVEY"))


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _nice(s: str, year: bool = False) -> str:
    x = _d(s)
    return f"{x.day} {x:%B}" + (f" {x.year}" if year else "")


def _k(v: float) -> str:
    return f"{v:.0f}%"


def _var(g: dict, key: str, options: list):
    """One of several wordings, changing from day to day."""
    return options[(g["today"].toordinal() + len(key)) % len(options)]


def _close_word(f: dict) -> str:
    return f"{_d(f['date']):%A}"


def _pc(x: float) -> str:
    return f"{abs(x):.1f}%"


def _replay(f: dict, window: int = 46, n: int = 0) -> D.Replay:
    return D.Replay(f["_rows"][-(n or window * 3):], window)


def _story(id_, asset, title, beats, caption, tags, mood="tension", **kw) -> dict:
    return dict(id=id_, asset=asset, title=title[:90], beats=beats, caption=caption, tags=tags, mood=mood, **kw)


def _poll(rp=None, a="UP", b="DOWN", **kw) -> dict:
    return dict(kind="poll", rp=rp, a=a, b=b, **kw)


# ---------------------------------------------------------------- stories
def event(g):
    """Hours before a big US release: gold, up or down?"""
    now, f = g["now"], g["F"]["XAU"]
    pick = None
    for key, spoken, label in HOT_DATA:
        for e in g["events"]:
            h = (e["time"].replace(tzinfo=None) - now).total_seconds() / 3600
            if pick is None and key in e["title"].lower() and 0.7 < h < 23 and e.get("forecast"):
                pick = (e, spoken, label)
    if not pick or not f["support"] or not f["resistance"]:
        return None
    e, spoken, label = pick
    ny = e["time"].replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("America/New_York"))
    ny_t = f"{ny.hour % 12 or 12}:{ny:%M}" if ny.minute else f"{ny.hour % 12 or 12}"
    half = "AM" if ny.hour < 12 else "PM"
    rp = _replay(f)
    s, r = f["_levels"]["support"][0], f["_levels"]["resistance"][0]
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=["GOLD:", "UP OR DOWN TODAY?"], hot=1,
             say=f"Gold: up or down today? At {ny_t} {half} New York time, the US releases {spoken}."),
        dict(kind="stat", value=float(re.sub(r"[^\d.\-]", "", e["forecast"]) or 0), fmt=(lambda v, u=re.sub(r"[\d.\-]", "", e["forecast"]): f"{v:.1f}{u}"),
             label="forecast", sub=f"last time: {e['previous']}" if e.get("previous") else "", head=[label, f"{e['time']:%H:%M} UTC"], hot=0,
             say=f"The forecast is {e['forecast']}" + (f", after {e['previous']} last time." if e.get("previous") else ".")),
        dict(kind="effect", rows=[("HIGHER THAN FORECAST", D.DOWN, [("YIELDS", True), ("DOLLAR", True), ("GOLD", False)]),
                                  ("LOWER THAN FORECAST", D.UP, [("YIELDS", False), ("DOLLAR", False), ("GOLD", True)])],
             head=["WHAT USUALLY", "HAPPENS FIRST"], hot=1,
             say="A higher number usually lifts yields and the dollar, and that weighs on gold. A lower one usually does the opposite."),
        dict(kind="replay", rp=rp, hold=True, levels=[(s, money(s), D.UP, 0.5), (r, money(r), D.DOWN, 1.5)], head=["THE TWO LINES", "TO WATCH"], hot=1,
             say=f"The lines to watch are {money(s)} below, and {money(r)} above."),
        dict(_poll(rp, ask="COMMENT BEFORE THE NUMBER"), head=["UP OR DOWN?", "CALL IT NOW"], hot=0, say="So, up or down? Call it before the number drops."),
    ]
    return _story("event", "XAU", f"Gold before {label.replace('INFLATION', 'inflation')}: up or down today?", beats,
                  f"Gold price today: up or down after {label.replace("INFLATION", "inflation").replace("REPORT", "report").replace("SALES", "sales").replace("SURVEY", "survey")}? It lands at {ny_t} {half} New York time ({e['time']:%H:%M} UTC), forecast {e['forecast']}. "
                  f"Gold closed {_close_word(f)} at {f['close']}. Comment UP or DOWN before the number.",
                  ["gold", "xauusd", "goldprice", "inflation", "forex"], due=e["time"].replace(tzinfo=None) - dt.timedelta(minutes=100), event=e["title"])


def _moved(g, sym, limit):
    f = g["F"][sym]
    ch, rows = float(f["change"].rstrip("%")), f["_long"]
    if abs(ch) < limit or f.get("stale"):
        return None
    c = [r["c"] for r in rows]
    prev = next((i for i in range(len(c) - 2, 0, -1) if (c[i] / c[i - 1] - 1) * 100 * (1 if ch > 0 else -1) >= abs(ch)), None)
    days = (_d(rows[-1]["t"]) - _d(rows[prev]["t"])).days if prev else 0
    up, n = ch > 0, NAMES[sym]
    lv = f["_levels"]["resistance" if up else "support"]
    rp = _replay(f, 34)
    beats = [dict(kind="replay", rp=rp, rewind=True, head=[f"{n} {'JUMPED' if up else 'DROPPED'}", _pc(ch) + " IN A DAY"], hot=1,
                  say=f"{n[0].upper() + n[1:]} just {'jumped' if up else 'dropped'} {_pc(ch)} in one day, to {f['close']}."),
             dict(kind="stat", value=abs(ch), fmt=lambda v: f"{'+' if up else '-'}{v:.1f}%", col=D.UP if up else D.DOWN, label=f"{_close_word(f)}, {_nice(f['date'])}",
                  sub=f"biggest since {_nice(rows[prev]['t'], True)}" if days > 13 else f"{f['change_usd']} per {'ounce' if sym == 'XAU' else 'coin'}",
                  head=["HOW BIG", "IS THAT?"], hot=0,
                  say=(f"That's its biggest one-day {'gain' if up else 'fall'} since {_nice(rows[prev]['t'], True)}." if days > 13 else
                       f"That's {f['change_usd']} {'added' if up else 'gone'} in a single session."))]
    if lv:
        beats.append(dict(kind="replay", rp=rp, hold=True, levels=[(lv[0], money(lv[0]), D.DOWN if up else D.UP, 0.4)], head=["NEXT LINE", money(lv[0])], hot=1,
                          say=f"The next line {'above' if up else 'below'} is {money(lv[0])}. Price has turned there before."))
    beats.append(dict(_poll(rp, "BOUNCE" if not up else "MORE", "MORE" if not up else "FADE", arrows=False), head=["WHAT COMES", "NEXT?"], hot=1,
                      say=_var(g, sym, ["Bounce, or more of the same? Tell me in the comments." if not up else "More of the same, or does it fade? Tell me in the comments.",
                                        "What happens next? Leave your call in the comments."])))
    return _story(f"moved_{SHORT[sym]}", sym, f"{n[0].upper() + n[1:]} {'jumps' if up else 'drops'} {_pc(ch)} in one day: what now?", beats,
                  f"{n[0].upper() + n[1:]} price today: {f['change']} on {_close_word(f)}, closing at {f['close']}. What comes next?",
                  ["bitcoin", "btc", "crypto", "cryptonews"] if sym == "BTC" else ["gold", "xauusd", "goldprice", "forex"], mood="epic")


def moved_btc(g):
    return _moved(g, "BTC", 4.0)


def moved_gold(g):
    return _moved(g, "XAU", 2.2)


def cycle(g):
    """This Bitcoin crash, day by day, against the two before it."""
    rows = g["F"]["BTC"]["_long"]
    spans = [("2018", "2017-08-01", "2018-06-30", BLUE), ("2022", "2021-01-01", "2022-03-31", (196, 150, 255)), ("NOW", "2025-01-01", "9999", ORANGE)]
    S, info = [], []
    for name, a, b, col in spans:
        win = [i for i, r in enumerate(rows) if a <= r["t"] <= b]
        if len(win) < 60:
            return None
        p = max(win, key=lambda i: rows[i]["h"])
        top, d0 = rows[p]["h"], _d(rows[p]["t"])
        seg = [(( _d(r["t"]) - d0).days, (r["c"] / top - 1) * 100, (r["l"] / top - 1) * 100) for r in rows[p:]]
        seg = [x for x in seg if x[0] <= 520]
        low = min(seg, key=lambda x: x[2])
        S.append(dict(name=name, col=col, pts=[(x, y) for x, y, _ in seg], w=9 if name == "NOW" else 5, live=name == "NOW", full=False))
        info.append(dict(day=low[0], fall=-low[2], last=seg[-1][0]))
    now = info[2]["last"]
    if now < 40 or now > 519 or -S[2]["pts"][-1][1] < 25:
        return None
    base = dict(kind="lines", xr=(0, 520), yr=(-92, 2), ticks=[0, -20, -40, -60, -80], fmt=lambda v: f"{v:.0f}%")
    late = now > max(info[0]["day"], info[1]["day"])
    say_now = f"This time, the deepest point so far is {_k(info[2]['fall'])}, on day {info[2]['day']}."
    beats = [
        dict(base, series=[S[2]], rewind=True, speed=0.85, tags=False, head=[f"DAY {now}", "OF BITCOIN'S CRASH"], hot=0, **{"from": 0.1},
             say=f"This is day {now} of Bitcoin's crash. " + _var(g, "cycle", ["Look at where the last two ended.", "Now compare it with the last two."])),
        dict(base, series=[S[0], dict(S[2], full=True)], speed=0.7, marks=[(info[0]["day"], -info[0]["fall"], f"DAY {info[0]['day']}: -{_k(info[0]['fall'])}", BLUE, 1.5, False)],
             head=["2018: THE LOW", f"CAME ON DAY {info[0]['day']}"], hot=1,
             say=f"In 2018, the low came on day {info[0]['day']}, after a fall of {_k(info[0]['fall'])}."),
        dict(base, series=[dict(S[0], full=True, w=3), S[1], dict(S[2], full=True)], speed=0.7,
             marks=[(info[1]["day"], -info[1]["fall"], f"DAY {info[1]['day']}: -{_k(info[1]['fall'])}", (196, 150, 255), 1.3, False)],
             head=(["2022: ALMOST", f"THE SAME. DAY {info[1]['day']}"] if abs(info[0]["day"] - info[1]["day"]) < 30 else ["2022: THE LOW", f"CAME ON DAY {info[1]['day']}"]), hot=1,
             say=f"In 2022, it came on day {info[1]['day']}, after {_k(info[1]['fall'])}."),
        dict(base, series=[dict(S[0], full=True, w=3), dict(S[1], full=True, w=3), dict(S[2], full=True)],
             tags=False, marks=[(info[2]["day"], -info[2]["fall"], f"DAY {info[2]['day']}: -{_k(info[2]['fall'])}", ORANGE, 0.3, True)],
             head=["THIS TIME:", f"-{_k(info[2]['fall'])} SO FAR"], hot=1, say=say_now),
        dict(_poll(None, "LOW IS IN", "NOT YET", arrows=False, ask="COMMENT: IN OR NOT YET"), head=["IS THE LOW", "ALREADY IN?"], hot=1,
             say=("So is the low in, or is this cycle just slower? Two past cycles can't prove it. What's your call?" if late else
                  "Is this one on the same clock? Two past cycles can't prove it. What's your call?")),
    ]
    return _story("cycle", "BTC", f"Day {now} of Bitcoin's crash vs 2018 and 2022", beats,
                  f"Bitcoin cycle comparison: day {now} since the peak. In 2018 the low came on day {info[0]['day']}, in 2022 on day {info[1]['day']}. Is this time different? Comment IN or NOT YET.",
                  ["bitcoin", "btc", "crypto", "bitcoincycle", "cryptonews"], mood="mystery")


def fear(g):
    """How long has the market been scared, and what came after earlier days like this?"""
    try:
        r = requests.get("https://api.alternative.me/fng/", params={"limit": 0}, timeout=25).json()["data"]
        h = sorted((dt.datetime.fromtimestamp(int(x["timestamp"]), dt.timezone.utc).date(), int(x["value"])) for x in r)
    except Exception as e:  # noqa: BLE001
        log(f"Fear history skipped: {str(e)[:90]}")
        return None
    now = h[-1][1]
    if now > 24:
        return None
    streak = next((i for i, (_, v) in enumerate(reversed(h)) if v > 24), len(h))
    lim = max(10, (now + 4) // 5 * 5)
    px = {r["t"]: r["c"] for r in g["F"]["BTC"]["_long"]}
    res, last = [], None
    for d, v in h:
        if v <= lim and (last is None or (d - last).days >= 30):
            a, b = px.get(d.isoformat()), px.get((d + dt.timedelta(days=30)).isoformat())
            if a and b:
                res.append(b > a)
                last = d
    if len(res) < 8 or streak < 5:
        return None
    k, n = sum(res), len(res)
    pts = [(i, v) for i, (_, v) in enumerate(h[-365:])]
    rp = _replay(g["F"]["BTC"])
    beats = [
        dict(kind="lines", rewind=True, speed=0.9, series=[dict(name=f"{now}", col=ORANGE, pts=pts, w=7, live=True)], xr=(0, 365), yr=(0, 100), ticks=[0, 25, 50, 75, 100],
             fmt=lambda v: f"{v:.0f}", head=["CRYPTO FEAR INDEX", f"JUST {now} OUT OF 100"], hot=1, say=f"Crypto's fear index is at {now} out of 100. That's extreme fear."),
        dict(kind="stat", value=streak, fmt=lambda v: f"{v:.0f}", col=D.DOWN, label="days in a row", sub="below 25", head=["AND IT WON'T", "LET GO"], hot=1,
             say=f"It has been below 25 for {streak} days in a row."),
        dict(kind="dots", n=n, k=k, seq=res, yes="higher", no="lower", head=["ONE MONTH AFTER", "DAYS THIS SCARED"], hot=1,
             say=f"So we checked every other time it got this low since 2018. That's {n} times. A month later, Bitcoin was higher {k} times, and lower {n - k} times."),
        dict(_poll(rp, "SCARED", "CALM", arrows=False, cols=(D.DOWN, D.UP), ask="COMMENT ONE WORD"), head=["ARE YOU SCARED", "OR CALM?"], hot=0,
             say=("That's better than a coin flip, but far from a promise. Are you scared, or calm?" if k / n > 0.57 else
                  "So extreme fear on its own tells you very little. Are you scared, or calm?")),
    ]
    return _story("fear", "BTC", f"Crypto fear index at {now}: what happened next, {n} times", beats,
                  f"The crypto Fear and Greed Index is at {now} (extreme fear) for {streak} days in a row. One month after earlier days like this, Bitcoin was higher {k} times out of {n}. Past behaviour only.",
                  ["bitcoin", "crypto", "feargreedindex", "btc", "cryptonews"], mood="mystery")


def _level(g, sym):
    f, n = g["F"][sym], NAMES[sym]
    rec = (g["ctx"]["record"].get(sym) or {}).get("rec", {}).get("support")
    if not f["_levels"]["support"] or not f["_levels"]["resistance"] or not rec or rec[0] < 20:
        return None
    s, r, c = f["_levels"]["support"][0], f["_levels"]["resistance"][0], f["_rows"][-1]["c"]
    dn, up = (1 - s / c) * 100, (r / c - 1) * 100
    if dn > 12 or up > 18:
        return None
    rp = _replay(f)
    N = n[0].upper() + n[1:]
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=[f"{n} IS {_pc(dn)}", "ABOVE THIS LINE"], hot=0, levels=[(s, money(s), D.UP, -9)],
             say=f"{N} is {_pc(dn)} above the line that matters most right now. That line is {money(s)}."),
        dict(kind="replay", rp=rp, hold=True, zoom=(46, 100), levels=[(s, money(s), D.UP, -9)], head=["PRICE HAS TURNED", "HERE BEFORE"], hot=1,
             say=_var(g, sym, ["It's where price turned around the last time.", "Price has turned around at it before."]) + " But do lines like that really work?"),
        dict(kind="dots", n=rec[0], k=rec[1], seq=_mix(rec[1], rec[0]), yes="held", no="broke", head=["WE TESTED", "250 DAYS"], hot=1,
             say=f"We tested ours on 250 days. Price touched the line {rec[0]} times, and it held {rec[1]} times. That's {rec[1] / rec[0] * 100:.0f}%."),
        dict(kind="replay", rp=rp, hold=True, levels=[(s, money(s), D.UP, -9), (r, money(r), D.DOWN, 0.4)], head=["ABOVE:", money(r)], hot=1, say=f"Above, the next wall is {money(r)}."),
        dict(_poll(rp, money(r), money(s), arrows=True, ask="WHICH ONE FIRST?"), head=["WHICH LINE", "BREAKS FIRST?"], hot=1, say="Which one breaks first? Comment your number."),
    ]
    return _story(f"level_{SHORT[sym]}", sym, f"{N}: {money(s)} or {money(r)} first?", beats,
                  f"{N} price levels: {money(s)} below, {money(r)} above. {N} closed {_close_word(f)} at {f['close']}. Our support line held {rec[1]} of {rec[0]} tests in the last 250 sessions. Which breaks first?",
                  ["bitcoin", "btc", "crypto", "technicalanalysis"] if sym == "BTC" else ["gold", "xauusd", "goldprice", "technicalanalysis"])


def _mix(k: int, n: int) -> list[int]:
    """k wins among n cases in a fixed, evenly scattered order (the picture shows the count, not the sequence)."""
    return [int((i * 7919 % n) < k) for i in range(n)] if n % 7919 else [1] * k + [0] * (n - k)


def level_btc(g):
    return _level(g, "BTC")


def level_gold(g):
    return _level(g, "XAU")


def support_gold(g):
    """Does support work at all?"""
    f, rec = g["F"]["XAU"], (g["ctx"]["record"].get("XAU") or {}).get("rec", {}).get("support")
    if not rec or rec[0] < 30 or not f["_levels"]["support"]:
        return None
    share, s, rp = rec[1] / rec[0] * 100, f["_levels"]["support"][0], _replay(f)
    beats = [
        dict(kind="replay", rp=rp, rewind=True, levels=[(s, "SUPPORT?", D.UP, -9)], head=["DOES SUPPORT", "EVEN WORK?"], hot=1, say="Everyone draws support lines. So we tested if they work."),
        dict(kind="stat", value=250, fmt=lambda v: f"{v:.0f}", label="trading days of gold", sub=f"line touched {rec[0]} times", head=["THE TEST"], hot=0,
             say=f"250 trading days of gold. Price touched the nearest line {rec[0]} times."),
        dict(kind="dots", n=rec[0], k=rec[1], seq=_mix(rec[1], rec[0]), yes="held", no="broke", head=["IT HELD", f"{share:.0f}% OF THE TIME"], hot=1,
             say=f"It held {rec[1]} times, and broke {rec[0] - rec[1]} times. {share:.0f}%. " + ("Basically a coin flip." if abs(share - 50) < 6 else "Better than a coin flip." if share > 50 else "Worse than a coin flip.")),
        dict(kind="replay", rp=rp, hold=True, levels=[(s, money(s), D.UP, 0.2)], head=["THE LINE UNDER", f"GOLD NOW: {money(s)}"], hot=1, say=f"The one under gold right now is {money(s)}."),
        dict(_poll(rp, "TRUST IT", "DON'T", arrows=False, ask="COMMENT YOUR ANSWER"), head=["DO YOU STILL", "TRUST SUPPORT?"], hot=1, say="Do you still trust support lines? Be honest."),
    ]
    return _story("support_gold", "XAU", f"We tested gold support lines {rec[0]} times", beats,
                  f"Does support work in trading? We tested it on 250 days of gold (XAUUSD): touched {rec[0]} times, held {rec[1]}. The line under gold now is {money(s)}. Do you trust support?",
                  ["gold", "xauusd", "supportandresistance", "technicalanalysis", "trading"], mood="mystery")


def _signal(cond: str) -> str:
    """The condition of the history check in a few words, for the screen."""
    m = re.search(r"RSI (below|above|between) (\d+)(?: and (\d+))?", cond)
    if m:
        return f"RSI {m[2]} TO {m[3]}" if m[3] else f"RSI {m[1].upper()} {m[2]}"
    m = re.search(r"(fallen|risen) ([\d.]+)%", cond)
    if m:
        return f"{'DOWN' if m[1] == 'fallen' else 'UP'} {m[2]}% IN A DAY"
    m = re.search(r"closed (lower|higher) at least (\d+) days", cond)
    if m:
        return f"{m[2]} {'RED' if m[1] == 'lower' else 'GREEN'} DAYS IN A ROW"
    return "A VERY TIGHT RANGE" if "tight" in cond else "THIS PATTERN"


def _history(g, sym):
    h, f, n = g["ctx"]["history"].get(sym), g["F"][sym], NAMES[sym]
    if not h or 20 not in h["h"] or h["cases"] > 260:
        return None
    x, rp, N = h["h"][20], _replay(f), n[0].upper() + n[1:]
    total, gap = h["cases"], x["share"] - x["base"]
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=[f"{n} DID THIS", f"{total} TIMES BEFORE"], hot=1, say=f"{N} has looked like this {total} times since {h['since']}. So we checked what came next."),
        dict(kind="replay", rp=rp, hold=True, zoom=(46, 90), head=["THE SIGNAL:", _signal(h["cond"])], hot=1, say=f"The signal: it has {h['cond']}."),
        dict(kind="dots", n=total, k=x["up"], seq=[int(v > 0) for v in x["fw"]], yes="higher", no="lower", head=["ONE MONTH", "LATER"], hot=1,
             say=f"A month later, it was higher {x['up']} times, and lower {x['down']} times."),
        dict(kind="bars", rows=[("after this signal", x["share"], D.HOT), ("after any random day", x["base"], GREY)], head=["COMPARED WITH", "ANY RANDOM DAY"], hot=1,
             say=f"That's {_k(x['share'])}. For any random day, it's {_k(x['base'])}. " + ("So this signal tells you almost nothing." if abs(gap) < 6 else "So it was better than random, but not by much." if 0 < gap < 12 else
                                                                                          "So history leans up from here, without any promise." if gap > 0 else "So it was worse than a random day.")),
        dict(kind="picks", options=[("RSI", D.HOT), ("MACD", BLUE), ("Golden cross", ORANGE), ("Volume", (52, 211, 153))], ask="OR NAME YOUR OWN", head=["WHAT DO WE", "TEST NEXT?"], hot=1, say="Which signal do we test next? Drop it in the comments."),
    ]
    return _story(f"history_{SHORT[sym]}", sym, f"{N} did this {total} times before. What came next?", beats,
                  f"We checked {total} earlier days when {n} had {h['cond']}. A month later: higher {x['up']}, lower {x['down']}. Any random day: {_k(x['base'])} higher. Which signal do we test next?",
                  (["bitcoin", "btc", "crypto"] if sym == "BTC" else ["gold", "xauusd", "goldprice"]) + ["technicalanalysis", "trading"], mood="mystery")


def history_gold(g):
    return _history(g, "XAU")


def history_btc(g):
    return _history(g, "BTC")


def ratio(g):
    r = g["ctx"].get("ratio")
    if not r or "XAG" not in g["F"]:
        return None
    v = r["v"][-260:]
    now, lo, hi = r["now"], min(v), max(v)
    pts = list(enumerate(v))
    side = "silver" if now > r["avg"] else "gold"
    pad = (hi - lo) * 0.16
    line = dict(kind="lines", series=[dict(name=f"{now:.0f}", col=D.ACC["XAG"], pts=pts, w=7, live=True)], xr=(0, len(v)), yr=(lo - pad, hi + pad),
                ticks=[round(lo + (hi - lo) * q) for q in (0, 0.25, 0.5, 0.75, 1)], fmt=lambda x: f"{x:.0f}")
    beats = [
        dict(line, rewind=True, speed=0.9, head=["1 OUNCE OF GOLD =", f"{now:.0f} OUNCES OF SILVER"], hot=1, say=f"One ounce of gold now costs {now:.0f} ounces of silver."),
        dict(line, **{"from": 0.99}, marks=[(v.index(lo), lo, f"LOW: {lo:.0f}", D.HOT, 0.5, False), (v.index(hi), hi, f"HIGH: {hi:.0f}", (255, 255, 255), 1.6, True)], head=["THE LAST YEAR:", f"FROM {lo:.0f} TO {hi:.0f}"], hot=1,
             say=f"Within the past year, it was as low as {lo:.0f}, and as high as {hi:.0f}."),
        dict(kind="bars", rows=[("now", now / (hi * 1.08) * 100, D.HOT, f"{now:.0f}"), (f"average since {r['since']}", r["avg"] / (hi * 1.08) * 100, GREY, f"{r['avg']:.0f}")], head=["NOW VS", "THE AVERAGE"], hot=0, plain=True,
             say=f"The average since {r['since']} is {r['avg']:.0f}. So by this measure, {side} has been the weaker metal."),
        dict(_poll(_replay(g["F"]["XAG"]), "GOLD", "SILVER", arrows=False, cols=(D.ACC["XAU"], D.ACC["XAG"]), ask="PICK ONE"), head=["GOLD OR SILVER", "FOR 2027?" if g["today"].month > 10 else "FROM HERE?"], hot=0,
             say="If you could only hold one of them, which would it be?"),
    ]
    return _story("ratio", "XAU", f"1 ounce of gold = {now:.0f} ounces of silver", beats,
                  f"The gold/silver ratio is {now:.1f}. Its one-year range is {lo:.0f} to {hi:.0f}, and the average since {r['since']} is {r['avg']:.0f}. Gold or silver?", ["gold", "silver", "goldsilverratio", "preciousmetals", "investing"], mood="mystery")


def race(g):
    """$1,000 in each, from a round date."""
    t = g["today"]
    y = t.year if t.timetuple().tm_yday > 45 else t.year - 1
    start = f"{y}-01-01"
    S, end = [], []
    for sym, col in (("XAU", D.ACC["XAU"]), ("XAG", D.ACC["XAG"]), ("BTC", D.ACC["BTC"]), ("ETH", D.ACC["ETH"])):
        f = g["F"].get(sym)
        rows = f and f["_long"]
        base = rows and next((r["c"] for r in reversed(rows) if r["t"] < start), None)
        if not base:
            continue
        pts = [(0, 1000.0)] + [((_d(r["t"]) - _d(start)).days + 1, 1000 * r["c"] / base) for r in rows if r["t"] >= start]
        S.append(dict(name=NAMES[sym].upper(), col=col, pts=pts, w=7, live=True))
        end.append((pts[-1][1], NAMES[sym]))
    if len(S) < 3:
        return None
    end.sort(reverse=True)
    top, low = max(y for s in S for _, y in s["pts"]), min(y for s in S for _, y in s["pts"])
    xb = max(x for s in S for x, _ in s["pts"])
    usd = lambda v: f"${v:,.0f}"                                       # noqa: E731
    lost = [n for v, n in end if v < 1000]
    step = 250 if top - low < 1500 else 500
    base = dict(kind="lines", series=S, xr=(0, xb), yr=(low - 60, top + 60), ticks=[v for v in range(0, 8001, step) if low - 60 < v < top + 60], fmt=usd, values=True, vfmt=usd, x1=640)
    say_all = ", ".join(f"{n[0].upper() + n[1:] if i == 0 else n}: {usd(v)}" for i, (v, n) in enumerate(end))
    beats = [
        dict(base, rewind=True, speed=0.98, head=[f"$1,000 IN EACH", f"ON 1 JANUARY {y}"], hot=0, say=f"One thousand dollars in each, on the first of January {y}. Watch what's left."),
        dict(base, **{"from": 0.985}, head=["WHAT'S LEFT", "TODAY"], hot=0, say=say_all + "."),
        dict(kind="stat", value=end[0][0], fmt=usd, col=D.UP if end[0][0] >= 1000 else D.DOWN, label=f"best of the {len(end)}: {end[0][1]}", sub=f"{(end[0][0] / 10 - 100):+.0f}%",
             head=["EVEN THE BEST ONE", "LOST MONEY"] if len(lost) == len(end) else ["THE WINNER:", end[0][1]], hot=1,
             say=(f"Even the best one, {end[0][1]}, lost {100 - end[0][0] / 10:.0f}%." if len(lost) == len(end) else f"The winner is {end[0][1]}, up {end[0][0] / 10 - 100:.0f}%.")),
        dict(kind="picks", options=[(NAMES[k], D.ACC[k]) for k in ("XAU", "XAG", "BTC", "ETH") if any(n == NAMES[k] for _, n in end)], ask="COMMENT YOUR PICK", head=["WHICH ONE WOULD", "YOU HAVE PICKED?"], hot=1, say="Which one would you have picked? Be honest."),
    ]
    return _story("race", "BTC", f"$1,000 in gold, silver, Bitcoin and Ethereum in {y}: what's left", beats,
                  f"$1,000 in each on 1 January {y}: " + ", ".join(f"{n} {usd(v)}" for v, n in end) + ". Prices only, no fees. Which one would you have picked?",
                  ["bitcoin", "gold", "silver", "ethereum", "investing"], mood="epic")


def year_gold(g):
    """Gold's year as one fast chart."""
    f, W = g["F"]["XAU"], 64
    rows = f["_long"][-(250 + W + 6):]
    if len(rows) < 250 + W:
        return None
    k0 = len(rows) - 250                                                # the year starts here; the rows before it fill the window
    idx, c = range(k0, len(rows)), [r["c"] for r in rows]
    hi, lo, wd = max(idx, key=lambda i: rows[i]["h"]), min(idx, key=lambda i: rows[i]["l"]), min(idx, key=lambda i: c[i] / c[i - 1])
    worst, chg, end = (1 - c[wd] / c[wd - 1]) * 100, (c[-1] / c[k0 - 1] - 1) * 100, len(rows) - 1
    if abs(hi - lo) < 25 or min(abs(end - hi), abs(end - lo)) < 5:
        return None
    marks = [(hi, money(rows[hi]["h"]), D.HOT, True), (lo, money(rows[lo]["l"]), (255, 255, 255), False), (wd, f"-{worst:.1f}%", D.DOWN, True)]
    upto = lambda b: D.Replay(rows[:b + 1], W)                          # noqa: E731
    pts = [dict(i=hi, word="high", v=money(rows[hi]["h"])), dict(i=lo, word="low", v=money(rows[lo]["l"]))]
    pts.sort(key=lambda p: p["i"])
    beats, at = [dict(kind="replay", rp=D.Replay(rows, 250), rewind=True, start=k0, zoom=(250, 250), dates=True, marks=marks[:2], head=["GOLD'S YEAR", "IN 20 SECONDS"], hot=1,
                      say="Gold's whole year, in twenty seconds.")], k0
    if pts[0]["i"] < wd < pts[1]["i"]:
        pts.insert(1, dict(i=wd, word="worst", v=f"-{worst:.1f}%"))
    for p in pts:
        month = f"{_d(rows[p['i']]['t']):%B}"
        beats.append(dict(kind="replay", rp=upto(p["i"]), start=max(at, p["i"] - 90), dates=True, marks=marks, head=["WORST DAY" if p["word"] == "worst" else f"{month}: THE {p['word']}", p["v"]], hot=1,
                          say=f"The worst day, {_nice(rows[wd]['t'])}, took off {worst:.1f}%." if p["word"] == "worst" else f"{month}: the {p['word']}, {p['v']}."))
        at = p["i"]
    beats += [dict(kind="replay", rp=D.Replay(rows, W), start=at, dates=True, marks=marks, head=["AND NOW", f["close"]], hot=1, say=f"And now: {f['close']}, {'up' if chg > 0 else 'down'} {_pc(chg)} over the year."),
              dict(_poll(D.Replay(rows, W), "HIGHER", "LOWER", ask="COMMENT YOUR CALL"), head=["A YEAR FROM NOW:", "HIGHER OR LOWER?"], hot=1, say="A year from now: higher or lower?")]
    return _story("year_gold", "XAU", "Gold's whole year in 20 seconds", beats,
                  f"Gold price over one year: high {money(rows[hi]['h'])} ({_nice(rows[hi]['t'])}), low {money(rows[lo]['l'])} ({_nice(rows[lo]['t'])}), now {f['close']}. A year from now, higher or lower?",
                  ["gold", "xauusd", "goldprice", "investing", "2026"], mood="epic")


STORIES = {f.__name__: f for f in (event, moved_btc, moved_gold, cycle, fear, level_btc, level_gold, support_gold, history_gold, history_btc, ratio, race, year_gold)}
FIRST = ("event", "moved_btc", "moved_gold")          # news of the day beats the rotation


def choose(g: dict, slots: list[dict], used: dict[str, str]) -> list[tuple[dict, dict]]:
    """One story per slot: today's news first, then whichever story of the slot's pool was shown longest ago."""
    out, taken = [], set()
    for slot in slots:
        pool = [s for s in slot["pool"] if s in STORIES and s not in taken]
        order = [s for s in FIRST if s in pool] + sorted((s for s in pool if s not in FIRST), key=lambda s: (used.get(s, ""), pool.index(s)))
        for s in order:
            if used.get(s) == g["today"].isoformat():
                continue
            try:
                st = STORIES[s](g)
            except Exception as e:  # noqa: BLE001
                log(f"Short '{s}' skipped: {type(e).__name__} {str(e)[:140]}")
                continue
            if not st:
                continue
            bad = BANNED.findall(" ".join(b["say"] for b in st["beats"]))
            if bad:
                log(f"Short '{s}' skipped: wording {bad[:3]}")
                continue
            taken.add(s)
            out.append((slot, st))
            break
        else:
            log(f"Short slot {slot['name']}: no story fits today")
    return out


# ---------------------------------------------------------------- build
def _captions(words: list[dict], out: Path) -> Path:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {D.W}
PlayResY: {D.H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Anton,84,&H00FFFFFF,&H000000FF,&H000A0805,&H00000000,0,0,0,0,100,100,1,0,1,7,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    from .render import font
    clean = [dict(w, word=captions._esc(w["word"]).upper()) for w in words if captions._esc(w["word"])]
    groups, cur = [], []
    for i, w in enumerate(clean):
        cur.append(w)
        nxt = clean[i + 1] if i + 1 < len(clean) else None
        wide = nxt and font("anton", 84).getlength(" ".join(x["word"] for x in cur + [nxt])) > 840
        if nxt is None or len(cur) >= 4 or wide or w["word"].endswith((".", "?", "!", ":")) or (w["word"].endswith(",") and len(cur) > 1) or nxt["start"] - w["end"] > 0.45:
            groups.append(cur)
            cur = []
    ev = []
    for gi, gr in enumerate(groups):
        stop = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else gr[-1]["end"] + 0.6
        for k, w in enumerate(gr):
            a, b = w["start"], gr[k + 1]["start"] if k + 1 < len(gr) else min(stop, w["end"] + 0.6)
            if b - a < 0.03:
                continue
            txt = " ".join(("{\\c&H3DD1FF&}" + x["word"] + "{\\c&HFFFFFF&}") if j == k else x["word"] for j, x in enumerate(gr))
            pop = "{\\fscx92\\fscy92\\t(0,70,\\fscx100\\fscy100)}" if k == 0 else ""
            ev.append(f"Dialogue: 1,{captions._t(a)},{captions._t(b)},Cap,,0,0,0,,{{\\an5\\pos(490,1348)}}{pop}{txt}")
    out.write_text(head + "\n".join(ev) + "\n", encoding="utf-8")
    return out


DIRECTION = ("You are a sharp, friendly market storyteller in a very short video, talking to one viewer. Sound like a real person with something surprising to show: "
             "curious and warm, with natural ups and downs. Start straight away with energy on the first line, then keep a clear, relaxed pace; never rush. "
             "Give every number its full weight and say it exactly. End on the question as if you really want to know the answer. Neutral American accent.")


def build(cfg: dict, st: dict, g: dict, job: Path) -> Path:
    from .make import _sentence_starts
    v = cfg["voice"]
    cfg = dict(cfg, voice=dict(v, gemini=dict(v.get("gemini") or {}, direction=DIRECTION, max_pause=0.7)))
    job.mkdir(parents=True, exist_ok=True)
    f, fps = g["F"][st["asset"]], int(cfg["video"].get("fps", 30))
    says = [b["say"] for b in st["beats"]]
    vo = job / "voice.mp3"
    words = tts.speak(" ".join(says), vo, cfg)
    total = duration(vo) + 0.45
    starts = _sentence_starts(says, words)
    secs = [b - a for a, b in zip(starts, starts[1:] + [total])]
    glob = {"acc": D.ACC.get(st["asset"], D.HOT), "day": f"{_d(f['date']):%a} {_nice(f['date'])} close",
            "foot": "Counted from daily market data  ·  AI voice  ·  Information only, not financial advice"}
    clip = D.draw(st["beats"], secs, glob, job / "video.mp4", fps)
    ass = _captions(words, job / "cap.ass")
    bed = music.make(st["mood"], total, job / "bed.mp3")
    fx = sfx.track([0.42] + starts[1:], total, job / "sfx.wav", 0.4)
    inp, chain, labels = ["-i", str(clip), "-i", str(vo)], [f"[1:a]apad,atrim=0:{total:.2f}[v]"], "[v]"
    for src, lab, vol in ((bed, "m", 1.1), (fx, "x", 1.0)):
        if src:
            inp += ["-i", str(src)]
            chain.append(f"[{len(inp) // 2 - 1}:a]volume={vol},apad,atrim=0:{total:.2f}[{lab}]")
            labels += f"[{lab}]"
    out = job / "final.mp4"
    run(["ffmpeg", "-v", "error", "-y", *inp, "-filter_complex",
         f"[0:v]subtitles={ass}:fontsdir={FONTS_DIR}[vv];{';'.join(chain)};{labels}amix=inputs={labels.count('[')}:duration=first:normalize=0,loudnorm=I=-14:TP=-1:LRA=9,aresample=48000[a]",
         "-map", "[vv]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
         "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)])
    log(f"Short built: {st['id']}, {duration(out):.1f}s, {len(secs)} beats, {len(' '.join(says).split())} words, voice {tts.LAST_VOICE}")
    return out


def post_text(st: dict, cfg: dict) -> str:
    return (f"{st['caption']}\n\nInformation only, not financial advice. AI voice. Full breakdowns on YouTube: Overnight Charts.\n\n"
            + " ".join("#" + t for t in st["tags"][:5]))
