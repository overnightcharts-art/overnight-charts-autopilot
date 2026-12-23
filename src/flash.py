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
            if pick is None and key in e["title"].lower() and 0.7 < h < 15 and e.get("forecast"):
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
             say="Gold: up or down today?"),
        dict(kind="stat", value=float(re.sub(r"[^\d.\-]", "", e["forecast"]) or 0), fmt=(lambda v, u=re.sub(r"[\d.\-]", "", e["forecast"]): f"{v:.1f}{u}"),
             label="forecast", sub=f"last time: {e['previous']}" if e.get("previous") else "", head=[label, f"{e['time']:%H:%M} UTC"], hot=0,
             say=f"At {ny_t} {half} New York time, the US releases {spoken}. The forecast is {e['forecast']}" + (f", after {e['previous']} last time." if e.get("previous") else ".")),
        dict(kind="effect", rows=[("HIGHER THAN FORECAST", D.DOWN, [("YIELDS", True), ("DOLLAR", True), ("GOLD", False)]),
                                  ("LOWER THAN FORECAST", D.UP, [("YIELDS", False), ("DOLLAR", False), ("GOLD", True)])],
             head=["WHAT USUALLY", "HAPPENS FIRST"], hot=1,
             say="Higher usually lifts yields and the dollar, and that weighs on gold. Lower usually does the opposite."),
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
    thr, wk, sgn = int(abs(ch)), 7 if sym == "BTC" else 5, 1 if up else -1          # what came a week after earlier days this big
    after = [int(c[i + wk] > c[i]) for i in range(1, len(c) - wk) if (c[i] / c[i - 1] - 1) * 100 * sgn >= thr]
    if 10 <= len(after) <= 260:
        beats.append(dict(kind="dots", n=len(after), k=sum(after), seq=after, yes="higher", no="lower", head=["ONE WEEK AFTER", f"{'GAINS' if up else 'FALLS'} LIKE THIS"], hot=1,
                          say=f"It has {'gained' if up else 'lost'} {thr}% or more in a day {len(after)} times since {rows[0]['t'][:4]}. A week later, it was higher {sum(after)} times, and lower {len(after) - sum(after)}."))
    if lv:
        beats.append(dict(kind="replay", rp=rp, hold=True, levels=[(lv[0], money(lv[0]), D.DOWN if up else D.UP, 0.4)], head=["NEXT LINE", money(lv[0])], hot=1,
                          say=f"The next line {'above' if up else 'below'} is {money(lv[0])}."))
    beats.append(dict(_poll(rp, "BOUNCE" if not up else "MORE", "MORE" if not up else "FADE", arrows=False), head=["WHAT COMES", "NEXT?"], hot=1,
                      say=_var(g, sym, ["Bounce, or more of the same? Tell me in the comments." if not up else "More of the same, or does it fade? Tell me in the comments.",
                                        "What happens next? Leave your call in the comments."])))
    return _story(f"moved_{SHORT[sym]}", sym, f"{n[0].upper() + n[1:]} {'jumps' if up else 'drops'} {_pc(ch)} in one day: what now?", beats,
                  f"{n[0].upper() + n[1:]} price today: {f['change']} on {_close_word(f)}, closing at {f['close']}. "
                  + (f"One week after earlier days with a {'gain' if up else 'fall'} of {thr}% or more, it was higher {sum(after)} times out of {len(after)}. " if 10 <= len(after) <= 260 else "") + "What comes next?",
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
    say_now = f"This time, {_k(info[2]['fall'])} so far."
    beats = [
        dict(base, series=[dict(S[0], full=True, w=4), dict(S[1], full=True, w=4), S[2]], rewind=True, speed=0.85, tags=False, **{"from": 0.1},
             marks=[(info[0]["day"], -info[0]["fall"], f"2018: DAY {info[0]['day']}", BLUE, -9, False), (info[1]["day"], -info[1]["fall"], f"2022: DAY {info[1]['day']}", (196, 150, 255), -9, True)],
             head=(["THE LAST TWO WERE OVER", f"THIS IS DAY {now}"] if late else ["BITCOIN'S CRASH:", f"THIS IS DAY {now}"]), hot=1,
             say=f"Bitcoin's last two crashes ended on day {info[0]['day']}, and day {info[1]['day']}. This is day {now}."),
        dict(base, series=[S[0], dict(S[2], full=True)], speed=0.7, marks=[(info[0]["day"], -info[0]["fall"], f"DAY {info[0]['day']}: -{_k(info[0]['fall'])}", BLUE, None, False)],
             head=["2018: IT FELL", _k(info[0]["fall"])], hot=1, say=f"In 2018, it fell {_k(info[0]['fall'])}."),
        dict(base, series=[dict(S[0], full=True, w=3), S[1], dict(S[2], full=True)], speed=0.7,
             marks=[(info[1]["day"], -info[1]["fall"], f"DAY {info[1]['day']}: -{_k(info[1]['fall'])}", (196, 150, 255), None, False)],
             head=["2022: IT FELL", _k(info[1]["fall"])], hot=1, say=f"In 2022, {_k(info[1]['fall'])}."),
        dict(base, series=[dict(S[0], full=True, w=3), dict(S[1], full=True, w=3), dict(S[2], full=True)],
             tags=False, marks=[(info[2]["day"], -info[2]["fall"], f"DAY {info[2]['day']}: -{_k(info[2]['fall'])}", ORANGE, 0.3, True)],
             head=["THIS TIME:", f"-{_k(info[2]['fall'])} SO FAR"], hot=1, say=say_now),
        dict(base, series=[dict(S[0], full=True, w=3), dict(S[1], full=True, w=3), dict(S[2], full=True)], tags=False, head=["IS THE LOW", "ALREADY IN?"] if late else ["SAME CLOCK", "THIS TIME?"], hot=1,
             say="So is the low in, or is this cycle just slower?" if late else "Is this one on the same clock?"),
        dict(_poll(None, "LOW IS IN", "NOT YET", arrows=False, ask="COMMENT: IN OR NOT YET"), head=["TWO CYCLES", "PROVE NOTHING"], hot=1, say="Two past cycles can't prove it. What's your call?"),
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
             say=f"So we checked every other time it got this low since 2018, counting once a month. That's {n} times. A month later, Bitcoin was higher {k} times, and lower {n - k} times."),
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
    s2 = next((v for v in f["_levels"]["support"][1:] if 3 < (1 - v / s) * 100 < 15), None)
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=[f"IF {n} BREAKS THIS", f"THE NEXT LINE IS {money(s2)}"], hot=1, levels=[(s, money(s), D.UP, -9), (s2, money(s2), D.DOWN, -9)],
             say=f"If {n} breaks {money(s)}, the next line on our chart is all the way down at {money(s2)}.") if s2 else
        dict(kind="replay", rp=rp, rewind=True, head=[f"{n} IS {_pc(dn)}", "ABOVE THIS LINE"], hot=1, levels=[(s, money(s), D.UP, -9)],
             say=f"{N} is {_pc(dn)} above the line that matters most right now. That line is {money(s)}."),
        dict(kind="replay", rp=rp, hold=True, zoom=(46, 100), levels=[(s, money(s), D.UP, -9)], head=["PRICE HAS TURNED", "HERE BEFORE"], hot=1,
             say=_var(g, sym, ["It's where price turned around the last time.", "Price has turned around there before."]) + " But do lines like that really work?"),
        dict(kind="dots", n=rec[0], k=rec[1], seq=g["ctx"]["record"][sym]["seq"]["support"], yes="held", no="broke", head=["WE TESTED", "250 DAYS"], hot=1,
             say=f"We tested ours on 250 days. Price touched the line on {rec[0]} of them, and it held {rec[1]} times. That's {rec[1] / rec[0] * 100:.0f}%."),
        dict(kind="replay", rp=rp, hold=True, levels=[(s, money(s), D.UP, -9), (r, money(r), D.DOWN, 0.4)], head=["ABOVE:", money(r)], hot=1, say=f"Above, the next wall is {money(r)}."),
        dict(_poll(rp, money(r), money(s), arrows=True, ask="WHICH ONE FIRST?"), head=["WHICH LINE", "BREAKS FIRST?"], hot=1, say="Which one breaks first? Comment your number."),
    ]
    return _story(f"level_{SHORT[sym]}", sym, f"{N}: {money(s)} or {money(r)} first?", beats,
                  f"{N} price levels: {money(s)} below, {money(r)} above. {N} closed {_close_word(f)} at {f['close']}. Our support line held {rec[1]} of {rec[0]} tests in the last 250 sessions. Which breaks first?",
                  ["bitcoin", "btc", "crypto", "technicalanalysis"] if sym == "BTC" else ["gold", "xauusd", "goldprice", "technicalanalysis"])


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
        dict(kind="dots", n=rec[0], k=rec[1], seq=g["ctx"]["record"]["XAU"]["seq"]["support"], yes="held", no="broke", head=["IT HELD", f"{share:.0f}% OF THE TIME"], hot=1,
             say=f"It held {rec[1]} times, and broke {rec[0] - rec[1]} times. {share:.0f}%. " + ("Basically a coin flip." if abs(share - 50) < 6 else "Better than a coin flip." if share > 50 else "Worse than a coin flip.")),
        dict(kind="replay", rp=rp, hold=True, levels=[(s, money(s), D.UP, 0.2)], head=["THE LINE UNDER", f"GOLD NOW: {money(s)}"], hot=1, say=f"The one under gold right now is {money(s)}."),
        dict(_poll(rp, "TRUST IT", "DON'T", arrows=False, ask="COMMENT YOUR ANSWER"), head=["DO YOU STILL", "TRUST SUPPORT?"], hot=1, say="Do you still trust support lines? Be honest."),
    ]
    return _story("support_gold", "XAU", f"We tested gold support lines {rec[0]} times", beats,
                  f"Does support work in trading? We tested it on 250 days of gold (XAUUSD): touched {rec[0]} times, held {rec[1]}. The line under gold now is {money(s)}. Do you trust support?",
                  ["gold", "xauusd", "supportandresistance", "technicalanalysis", "trading"], mood="mystery")


def _past(cond: str) -> str:
    return cond if cond.startswith("had ") else "had " + cond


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
                  f"We checked {total} earlier days when {n} {_past(h['cond'])}. A month later: higher {x['up']}, lower {x['down']}. Any random day: {_k(x['base'])} higher. Which signal do we test next?",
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
    worst, hue = end[::-1], {NAMES[k]: D.ACC[k] for k in ("XAU", "XAG", "BTC", "ETH")}          # one at a time, the best one last
    full, btc = max(end[0][0], 1000), next(v for v, n in end if n == "Bitcoin")
    rows = [(n, v / full * 92, hue[n], usd(v)) for v, n in worst]
    reveal = [dict(kind="bars", plain=True, room=len(rows), rows=rows[:i + 1], new=i, head=["WHAT'S LEFT:", f"{n} {usd(v)}"], hot=1, say=f"{n[0].upper() + n[1:]}: {usd(v)}.") for i, (v, n) in enumerate(worst)]
    beats = [
        dict(base, rewind=True, speed=0.98, head=["$1,000 IN BITCOIN", f"IS NOW {usd(btc)}"], hot=1, say=f"$1,000 in Bitcoin on the first of January {y} is now {usd(btc)}. But what about the others?"),
        *reveal,
        dict(kind="stat", value=end[0][0], fmt=usd, col=D.UP if end[0][0] >= 1000 else D.DOWN, label=f"best of the {len(end)}: {end[0][1]}", sub=f"{(end[0][0] / 10 - 100):+.0f}%",
             head=["EVEN THE BEST ONE", "LOST MONEY"] if len(lost) == len(end) else ["THE WINNER:", end[0][1]], hot=1,
             say=(f"Even the best one, {end[0][1]}, lost {100 - end[0][0] / 10:.0f}%." if len(lost) == len(end) else f"The winner is {end[0][1]}, up {end[0][0] / 10 - 100:.0f}%.")),
        dict(kind="picks", options=[(NAMES[k], D.ACC[k]) for k in ("XAU", "XAG", "BTC", "ETH") if any(n == NAMES[k] for _, n in end)], ask="COMMENT YOUR PICK", head=["WHICH ONE WOULD", "YOU HAVE PICKED?"], hot=1, say="Which one would you have picked? Be honest."),
    ]
    return _story("race", "BTC", f"$1,000 in gold, silver, Bitcoin and Ethereum in {y}: what's left", beats,
                  f"$1,000 in each on 1 January {y}: " + ", ".join(f"{n} {usd(v)}" for v, n in end) + ". Prices only, no fees. Which one would you have picked?",
                  ["bitcoin", "gold", "silver", "ethereum", "investing"], mood="epic")


def _year(g, sym):
    """One market's year as one fast chart."""
    f, W, Y, N = g["F"][sym], 64, 250 if sym == "XAU" else 365, NAMES[sym][0].upper() + NAMES[sym][1:]
    rows = f["_long"][-(Y + W + 6):]
    if len(rows) < Y + W:
        return None
    k0 = len(rows) - Y                                                # the year starts here; the rows before it fill the window
    idx, c = range(k0, len(rows)), [r["c"] for r in rows]
    hi, lo, wd = max(idx, key=lambda i: rows[i]["h"]), min(idx, key=lambda i: rows[i]["l"]), min(idx, key=lambda i: c[i] / c[i - 1])
    worst, chg, end = (1 - c[wd] / c[wd - 1]) * 100, (c[-1] / c[k0 - 1] - 1) * 100, len(rows) - 1
    if abs(hi - lo) < 25 or min(abs(end - hi), abs(end - lo)) < 5:
        return None
    marks = [(hi, money(rows[hi]["h"]), D.HOT, True), (lo, money(rows[lo]["l"]), (255, 255, 255), False), (wd, f"-{worst:.1f}%", D.DOWN, True)]
    upto = lambda b: D.Replay(rows[:b + 1], W)                          # noqa: E731
    pts = [dict(i=hi, word="high", v=money(rows[hi]["h"])), dict(i=lo, word="low", v=money(rows[lo]["l"]))]
    pts.sort(key=lambda p: p["i"])
    beats, at = [dict(kind="replay", rp=D.Replay(rows, Y), rewind=True, start=k0, zoom=(Y, Y), dates=True, marks=marks[:2], head=[f"{N}'S YEAR", "IN 20 SECONDS"], hot=1,
                      say=f"{N}'s whole year, in twenty seconds.")], k0
    if pts[0]["i"] < wd < pts[1]["i"]:
        pts.insert(1, dict(i=wd, word="worst", v=f"-{worst:.1f}%"))
    for p in pts:
        when = _d(rows[p["i"]]["t"])
        month = f"{when:%B}" + (f" {when.year}" if when.year != g["today"].year else "")
        beats.append(dict(kind="replay", rp=upto(p["i"]), start=max(at, p["i"] - 90), dates=True, marks=marks, head=["WORST DAY" if p["word"] == "worst" else f"{month}: THE {p['word']}", p["v"]], hot=1,
                          say=f"The worst day, {_nice(rows[wd]['t'])}, took off {worst:.1f}%." if p["word"] == "worst" else f"{month}: the {p['word']}, {p['v']}."))
        at = p["i"]
    beats += [dict(kind="replay", rp=D.Replay(rows, W), start=at, dates=True, marks=marks, head=["AND NOW", f["close"]], hot=1, say=f"And now: {f['close']}, {'up' if chg > 0 else 'down'} {_pc(chg)} over the year."),
              dict(_poll(D.Replay(rows, W), "HIGHER", "LOWER", ask="COMMENT YOUR CALL"), head=["A YEAR FROM NOW:", "HIGHER OR LOWER?"], hot=1, say="A year from now: higher or lower?")]
    return _story(f"year_{SHORT[sym]}", sym, f"{N}'s whole year in 20 seconds", beats,
                  f"{N} price over one year: high {money(rows[hi]['h'])} ({_nice(rows[hi]['t'])}), low {money(rows[lo]['l'])} ({_nice(rows[lo]['t'])}), now {f['close']}. A year from now, higher or lower?",
                  ["gold", "xauusd", "goldprice", "investing"] if sym == "XAU" else ["bitcoin", "btc", "crypto", "cryptonews"], mood="epic")


def year_gold(g):
    return _year(g, "XAU")


def year_btc(g):
    return _year(g, "BTC")


def climb(g):
    """What a fall needs to be made good: the sum most people get wrong."""
    f = g["F"]["BTC"]
    rows = f["_long"]
    p = max(range(len(rows)), key=lambda i: rows[i]["h"])
    top, now = rows[p]["h"], rows[-1]["c"]
    fall, need = (1 - now / top) * 100, (top / now - 1) * 100
    if fall < 25:
        return None
    rp = D.Replay(rows[p - 20:], len(rows) - p + 20)
    lo = min((i for i, r in enumerate(rows) if "2022-06-01" <= r["t"] <= "2023-03-01"), key=lambda i: rows[i]["l"], default=None)
    old = max((r["h"] for r in rows if "2021-01-01" <= r["t"] <= "2022-01-31"), default=None)
    back = next((i for i in range(lo, len(rows)) if rows[i]["h"] > old), None) if lo and old else None
    days = (_d(rows[back]["t"]) - _d(rows[lo]["t"])).days if back else 0
    pc = lambda v: f"{v:.0f}%"                                          # noqa: E731
    beats = [
        dict(kind="replay", rp=rp, rewind=True, zoom=(len(rows) - p + 20,) * 2, head=[f"BITCOIN FELL {pc(fall)}", f"TO GET BACK: +{pc(need)}"], hot=1,
             say=f"Bitcoin has fallen {pc(fall)} from its high. To get back there, it needs {pc(need)}."),
        dict(kind="bars", plain=True, rows=[("fall 20%", 25 / need * 88, GREY, "needs +25%"), ("fall 50%", 100 / need * 88, BLUE, "needs +100%"), (f"fall {pc(fall)}", 88, D.HOT, f"needs +{pc(need)}")],
             head=["THE MATHS", "PEOPLE FORGET"], hot=1, say=f"Fall 20%, and you need 25% to recover. Fall 50%, and you need 100%. The deeper the hole, the steeper the climb."),
    ]
    if days > 100:
        beats.append(dict(kind="stat", value=days, fmt=lambda v: f"{v:.0f}", label="days from the low", sub="to a new record high", head=["LAST TIME", "IT TOOK"], hot=0,
                          say=f"Last time, after the 2022 low, a new record took {days} days."))
    beats.append(dict(kind="picks", options=[("2027", D.HOT), ("2028", BLUE), ("Later", ORANGE), ("Never", (248, 130, 130))], ask="COMMENT YOUR ANSWER", head=["WHEN DOES IT", "GET BACK?"], hot=1,
                      say="So when does it get back? Pick one, in the comments."))
    return _story("climb", "BTC", f"Bitcoin fell {pc(fall)}. It needs +{pc(need)} to get back", beats,
                  f"Bitcoin is {pc(fall)} below its record high, so it needs +{pc(need)} to get back." + (f" After the 2022 low, a new record took {days} days." if days else "") + " When does it get back: 2027, 2028, later or never?",
                  ["bitcoin", "btc", "crypto", "cryptonews", "investing"], mood="tension")


def best_days(g):
    """How much of Bitcoin's return came from a handful of days."""
    rows = [r for r in g["F"]["BTC"]["_long"] if r["t"] >= "2018-12-31"]
    if len(rows) < 1500 or rows[0]["t"] > "2019-01-05":
        return None
    r = [b["c"] / a["c"] for a, b in zip(rows, rows[1:])]
    total, order = rows[-1]["c"] / rows[0]["c"], sorted(r)
    no_best, no_worst = total, total
    for x in order[-10:]:
        no_best /= x
    for x in order[:10]:
        no_worst /= x
    a, b, c, usd = 1000 * total, 1000 * no_best, 1000 * no_worst, lambda v: f"${v:,.0f}"
    if a < 1500 or b > a * 0.7:
        return None
    base, pts = rows[0]["c"], []
    pts = [(i, 1000 * q["c"] / base) for i, q in enumerate(rows)]
    hi = max(v for _, v in pts)
    step = next(s for s in (2000, 5000, 10000, 20000, 50000) if hi / s < 6)
    top = max(a, b, c)
    beats = [
        dict(kind="lines", rewind=True, speed=0.95, series=[dict(name="", col=D.ACC["BTC"], pts=pts, w=6, live=True)], xr=(0, len(pts)), yr=(-hi * 0.04, hi * 1.05), ticks=list(range(0, int(hi) + 1, step)), fmt=usd,
             values=True, vfmt=usd, x1=700, head=["MISS JUST 10 DAYS:", f"YOU LOSE {usd(a - b)}"], hot=1, say=f"Miss just ten days of Bitcoin, and {usd(a)} becomes {usd(b)}."),
        dict(kind="stat", value=10, fmt=lambda v: f"{v:.0f}", label="best days", sub=f"out of {len(r):,}", head=["$1,000 IN BITCOIN", "SINCE 2019"], hot=0,
             say=f"That's $1,000 put in at the start of 2019, without its ten best days. Ten, out of {len(r):,}."),
        dict(kind="bars", plain=True, rows=[("stayed the whole time", a / top * 92, GREY, usd(a)), ("missed the 10 best days", max(b / top * 92, 6), D.DOWN, usd(b)), ("missed the 10 worst days", c / top * 92, D.UP, usd(c))],
             head=["MISS THE 10 WORST:", usd(c)], hot=1, say=f"But miss the ten worst instead, and it's {usd(c)}. Nobody knows either list in advance."),
        dict(_poll(None, "STAY IN", "TIME IT", arrows=False, cols=(BLUE, ORANGE), ask="WHICH ONE ARE YOU?"), head=["STAY IN", "OR TIME IT?"], hot=1, say="So, would you stay in, or try to time it?"),
    ]
    return _story("best_days", "BTC", "What if you missed Bitcoin's 10 best days?", beats,
                  f"$1,000 in Bitcoin since the start of 2019: {usd(a)}. Without the 10 best days: {usd(b)}. Without the 10 worst days: {usd(c)}. Prices only, no fees. Do you stay in or time it?",
                  ["bitcoin", "btc", "crypto", "investing", "trading"], mood="epic")


def _month(g, sym):
    """What this market did in the coming (or current) month, every year on record."""
    t, f, n = g["today"], g["F"][sym], NAMES[sym]
    m = t.month if t.day < 18 else t.month % 12 + 1
    ends = {}
    for r in f["_long"]:
        ends[r["t"][:7]] = r["c"]
    keys = sorted(ends)[1:]
    keys = [k for k in keys if k < t.isoformat()[:7]]                   # full months only
    prev = lambda k: f"{int(k[:4]) - (k[5:] == '01')}-{(int(k[5:]) - 2) % 12 + 1:02d}"       # noqa: E731
    ret = {k: (ends[k] / ends[prev(k)] - 1) * 100 for k in keys if prev(k) in ends}
    mine = [(k, v) for k, v in sorted(ret.items()) if int(k[5:]) == m]
    if len(mine) < 7:
        return None
    up, tot = sum(v > 0 for _, v in mine), len(mine)
    anyup = sum(v > 0 for v in ret.values()) / len(ret) * 100
    best, worst = max(mine, key=lambda x: x[1]), min(mine, key=lambda x: x[1])
    name, N, rp = f"{dt.date(2026, m, 1):%B}", n[0].upper() + n[1:], _replay(f)
    gap = up / tot * 100 - anyup
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=[f"WHAT DOES {n}", f"DO IN {name}?"], hot=1, say=f"What does {n} usually do in {name}? We counted every one since {mine[0][0][:4]}."),
        dict(kind="dots", n=tot, k=up, seq=[int(v > 0) for _, v in mine], yes="up", no="down", head=[f"{name}, SINCE {mine[0][0][:4]}:", f"UP {up} OF {tot}"], hot=1, say=f"It rose {up} times out of {tot}."),
        dict(kind="bars", rows=[(name, up / tot * 100, D.HOT), ("any month", anyup, GREY)], head=["COMPARED WITH", "ANY MONTH"], hot=1,
             say=f"That's {_k(up / tot * 100)}, against {_k(anyup)} for any month. " + ("Basically no difference." if abs(gap) < 7 else "Better than usual." if gap > 0 else "Worse than usual.")),
        dict(kind="bars", plain=True, rows=[(f"best: {best[0][:4]}", abs(best[1]) / max(abs(best[1]), abs(worst[1])) * 90, D.UP, f"{best[1]:+.1f}%"),
                                            (f"worst: {worst[0][:4]}", max(abs(worst[1]) / max(abs(best[1]), abs(worst[1])) * 90, 5), D.DOWN, f"{worst[1]:+.1f}%")], head=[f"BEST AND WORST", name], hot=1,
             say=f"The best was {best[0][:4]}, up {_pc(best[1])}. The worst was {worst[0][:4]}, {'down' if worst[1] < 0 else 'up'} {_pc(worst[1])}."),
        dict(_poll(rp, "UP", "DOWN", ask=f"COMMENT YOUR CALL FOR {name.upper()}"), head=[f"THIS {name}:", "UP OR DOWN?"], hot=1, say=f"So this {name}: up or down?"),
    ]
    return _story(f"month_{SHORT[sym]}", sym, f"What does {n} usually do in {name}?", beats,
                  f"{N} in {name}: up {up} of {tot} years since {mine[0][0][:4]} ({_k(up / tot * 100)}; any month: {_k(anyup)}). Best {best[0][:4]} {best[1]:+.1f}%, worst {worst[0][:4]} {worst[1]:+.1f}%. Up or down this time?",
                  ["gold", "xauusd", "goldprice", "seasonality"] if sym == "XAU" else ["bitcoin", "btc", "crypto", "seasonality"], mood="mystery")


def month_gold(g):
    return _month(g, "XAU")


def month_btc(g):
    return _month(g, "BTC")


def weekday_btc(g):
    """Is there a bad day of the week?"""
    rows = [r for r in g["F"]["BTC"]["_long"] if r["t"] >= "2017-12-31"]
    if len(rows) < 1500:
        return None
    by = {i: [] for i in range(7)}
    for a, b in zip(rows, rows[1:]):
        by[_d(b["t"]).weekday()].append(b["c"] > a["c"])
    sh = {i: sum(v) / len(v) * 100 for i, v in by.items()}
    best, worst = max(sh, key=sh.get), min(sh, key=sh.get)
    dn = lambda i: ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[i]       # noqa: E731
    gap, rp = sh[best] - sh[worst], _replay(g["F"]["BTC"])
    beats = [
        dict(kind="replay", rp=rp, rewind=True, head=["BITCOIN'S WORST DAY", "OF THE WEEK IS..."], hot=1, say=f"Does Bitcoin have a worst day of the week? We checked {len(rows) - 1:,} days."),
        dict(kind="bars", rows=[(dn(worst), sh[worst], D.DOWN)], head=[f"WORST: {dn(worst)}", f"GREEN {_k(sh[worst])} OF THE TIME"], hot=0, say=f"The worst is {dn(worst)}. It closed higher only {_k(sh[worst])} of the time."),
        dict(kind="bars", rows=[(dn(worst), sh[worst], D.DOWN), (dn(best), sh[best], D.UP)], head=[f"BEST: {dn(best)}", f"GREEN {_k(sh[best])} OF THE TIME"], hot=0, say=f"The best is {dn(best)}, with {_k(sh[best])}."),
        dict(kind="stat", value=gap, fmt=lambda v: f"{v:.0f}", label="points between them", sub="over 8 years" if len(rows) > 2900 else "since 2018", head=["SO IS IT", "A REAL PATTERN?"], hot=1,
             say=f"That's a gap of {gap:.0f} points. " + ("Small enough to be pure chance." if gap < 9 else "Big enough to notice, but no guarantee.")),
        dict(_poll(rp, "REAL", "LUCK", arrows=False, cols=(BLUE, ORANGE), ask="COMMENT ONE WORD"), head=["REAL PATTERN", "OR LUCK?"], hot=1, say="Real pattern, or luck? You decide."),
    ]
    return _story("weekday_btc", "BTC", f"Bitcoin's worst day of the week, checked on {len(rows) - 1:,} days", beats,
                  f"Bitcoin by day of the week since 2018: {dn(worst)} closed higher {_k(sh[worst])} of the time, {dn(best)} {_k(sh[best])}. Real pattern or luck?", ["bitcoin", "btc", "crypto", "trading", "cryptonews"], mood="mystery")


def dca(g):
    """Ten dollars a day since New Year, in gold and in Bitcoin."""
    t = g["today"]
    y = t.year if t.timetuple().tm_yday > 75 else t.year - 1
    start = f"{y}-01-01"
    put, S, end, usd = 0, [], [], lambda v: f"${v:,.0f}"
    days = sorted({r["t"] for r in g["F"]["BTC"]["_long"] if r["t"] >= start})
    if len(days) < 60:
        return None
    for sym in ("XAU", "BTC"):
        px, last, units, pts = {r["t"]: r["c"] for r in g["F"][sym]["_long"]}, None, 0.0, []
        last = next((r["c"] for r in reversed(g["F"][sym]["_long"]) if r["t"] < start), None)
        for i, d in enumerate(days):
            last = px.get(d, last)
            if not last:
                return None
            units += 10 / last
            pts.append((i, units * last))
        S.append(dict(name=NAMES[sym].upper(), col=D.ACC[sym], pts=pts, w=7, live=True))
        end.append((pts[-1][1], NAMES[sym]))
    put = 10 * len(days)
    S.insert(0, dict(name="PAID IN", col=GREY, pts=[(i, 10 * (i + 1)) for i in range(len(days))], w=4))
    top = max(v for s in S for _, v in s["pts"])
    step = next(s for s in (500, 1000, 2000) if top / s < 6)
    line = dict(kind="lines", series=S, xr=(0, len(days)), yr=(-top * 0.03, top * 1.05), ticks=list(range(0, int(top) + 1, step)), fmt=usd, values=True, vfmt=usd, x1=640)
    pct = lambda v: (v / put - 1) * 100                                 # noqa: E731
    txt = lambda v: f"{'up' if pct(v) > 0 else 'down'} {abs(pct(v)):.0f}%"       # noqa: E731
    (gv, _), (bv, _) = end
    gap = bv - put
    beats = [                                                             # the result first: "$10 a day, all of 2026" gave nobody a reason to stay
        dict(line, rewind=True, speed=0.97, head=["$10 A DAY IN BITCOIN:", f"{'UP' if gap > 0 else 'DOWN'} {usd(abs(gap))}"], hot=1, say=f"$10 a day in Bitcoin since January {y}, and you'd be {'up' if gap > 0 else 'down'} {usd(abs(gap))}."),
        dict(line, **{"from": 0.99}, head=[f"PAID IN {usd(put)}", f"WORTH {usd(bv)}"], hot=1, say=f"You'd have paid in {usd(put)}. It's now worth {usd(bv)}."),
        dict(line, **{"from": 0.99}, head=["THE SAME IN GOLD:", usd(gv)], hot=1, say=f"The same in gold: {usd(gv)}. That's {txt(gv)}."),
        dict(_poll(None, "GOLD", "BITCOIN", arrows=False, cols=(D.ACC["XAU"], D.ACC["BTC"]), ask="COMMENT ONE"), head=["$10 A DAY FROM HERE:", "GOLD OR BITCOIN?"], hot=1, say="$10 a day from here: gold, Bitcoin, or neither?"),
    ]
    return _story("dca", "BTC", f"$10 a day in Bitcoin vs gold since January {y}", beats,
                  f"$10 a day since 1 January {y} ({usd(put)} paid in): gold {usd(gv)} ({txt(gv)}), Bitcoin {usd(bv)} ({txt(bv)}). Prices only, no fees. Which one, or neither?", ["bitcoin", "gold", "dca", "investing", "crypto"], mood="epic")


def gold_aud(g):
    """The same gold in Australian dollars: 70 to 80% of the first TikTok viewers were in Australia (measured 23 December 2026)."""
    t, aud = g["today"], {r["t"]: r["c"] for r in g.get("aud") or []}
    y = t.year if t.timetuple().tm_yday > 45 else t.year - 1
    start, rows, last = f"{y}-01-01", [], None
    for r in g["F"]["XAU"]["_long"]:
        last = aud.get(r["t"], last)
        if last:
            rows.append((r["t"], r["c"], r["c"] / last, last))
    base = next((r for r in reversed(rows) if r[0] < start), None)
    if not base or rows[-1][0] not in aud or not 0.4 < rows[-1][3] < 1.1:               # today's exchange rate has to be there
        return None
    rows = [base] + [r for r in rows if r[0] >= start]
    us, au, fx = ((rows[-1][k] / base[k] - 1) * 100 for k in (1, 2, 3))
    if len(rows) < 30 or abs(us - au) < 1.5 or min(abs(us), abs(au)) < 1:                # nothing to tell
        return None
    x = lambda d: 0 if d < start else (_d(d) - _d(start)).days + 1       # noqa: E731
    S = [dict(name=n, col=col, pts=[(x(r[0]), (r[k] / base[k] - 1) * 100) for r in rows], w=7, live=True) for n, col, k in (("US$", D.ACC["XAU"], 1), ("A$", BLUE, 2))]
    top, low = max(v for s in S for _, v in s["pts"]), min(v for s in S for _, v in s["pts"])
    pct, pad = lambda v: f"{v:+.0f}%" if round(v) else "0%", (top - low) * 0.06                # noqa: E731
    step = next(s for s in (5, 10, 20, 50) if (top - low) / s < 7)
    line = dict(kind="lines", series=S, xr=(0, x(rows[-1][0])), yr=(low - pad, top + pad), ticks=[v for v in range(-100, 401, step) if low - pad < v < top + pad], fmt=pct, values=True, vfmt=pct, x1=700)
    txt = lambda v: f"{'up' if v > 0 else 'down'} {abs(v):.0f}%"          # noqa: E731
    since = "this year" if y == t.year else f"since the start of {y}"
    if us * au < 0:
        both = f"In Aussie dollars, it's {txt(au)}."
        why = "enough to turn the loss into a gain" if au > 0 else "enough to turn the gain into a loss"
    else:
        both = f"In Aussie dollars, it's {txt(au)}."
        why = ("and that softened the fall" if au > us else "and that made the fall bigger") if us < 0 else ("and that added to the gain" if au > us else "and that ate into the gain")
    moved = f"The Aussie {'gained' if fx > 0 else 'lost'} {abs(fx):.0f}% against the US dollar" + (", " if why.startswith(("and", "enough")) else " ") + why + "."
    price = f"${rows[-1][2]:,.0f}"
    beats = [
        dict(line, rewind=True, speed=0.97, head=["GOLD IN AUSTRALIA:", f"A{price}"], hot=1, say=f"In Australian dollars, gold now costs {price} an ounce."),
        dict(line, **{"from": 0.99}, head=["IN US DOLLARS:", pct(us)], hot=1, say=f"In US dollars, gold is {txt(us)} {since}."),
        dict(line, **{"from": 0.99}, head=["IN AUSSIE DOLLARS:", pct(au)], hot=1, say=both),
        dict(kind="stat", value=fx, fmt=pct, col=D.UP if fx > 0 else D.DOWN, label="Aussie dollar vs US dollar", sub=since, head=["THE REASON:", "THE AUSSIE DOLLAR"], hot=1, say=moved),
        dict(_poll(None, "A$", "US$", arrows=False, cols=(BLUE, D.ACC["XAU"]), ask="COMMENT ONE"), head=["WHICH PRICE", "DO YOU WATCH?"], hot=1, say="Which gold price do you watch: Aussie or US dollars?"),
    ]
    return _story("gold_aud", "XAU", f"Gold price in Australian dollars: A{price}", beats,
                  f"Gold price in Australian dollars: A{price} an ounce at {_close_word(g['F']['XAU'])}'s close, {txt(au)} {since}. In US dollars: {g['F']['XAU']['close']}, {txt(us)}. Which one do you watch?",
                  ["gold", "goldprice", "goldaustralia", "audusd", "xauusd"], mood="epic")


STORIES = {f.__name__: f for f in (event, moved_btc, moved_gold, cycle, fear, level_btc, level_gold, support_gold, history_gold, history_btc, ratio, race, year_gold,
                                     year_btc, climb, best_days, month_gold, month_btc, weekday_btc, dca, gold_aud)}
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


DIRECTION = ("Curious and warm, like a friend with something surprising to show you. Lively on the first line, then clear and relaxed, "
             "never rushed. Natural ups and downs. Every number gets its full weight. The last question sounds like you really want to know the answer.")


def build(cfg: dict, st: dict, g: dict, job: Path) -> Path:
    from .make import _sentence_starts
    v = cfg["voice"]
    cfg = dict(cfg, voice=dict(v, gemini=dict(v.get("gemini") or {}, direction=DIRECTION, max_pause=0.55, even_pace=False)))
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
    return (f"{st['caption']}\n\nInformation only, not financial advice. AI voice and replies. Full breakdowns on YouTube: Overnight Charts.\n\n"
            + " ".join("#" + t for t in st["tags"][:5]))
