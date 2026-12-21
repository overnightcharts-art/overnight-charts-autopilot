"""Trader-style chart work, done by code on the daily candles: market structure, divergences, chart patterns,
trendlines, candlestick signals, liquidity sweeps, fair value gaps, volume profile, weekly pivots, confluence
zones and a bull/bear signal scorecard. Everything here is a description of the chart, never a trade call.
Each detector returns plain-English facts (the only numbers the script may use) plus the data the scenes draw."""
from __future__ import annotations

import datetime as dt


def money(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:.4f}"


def rsi_series(c: list[float], n: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(c)
    if len(c) < n + 2:
        return out
    gains = [max(c[i] - c[i - 1], 0) for i in range(1, len(c))]
    losses = [max(c[i - 1] - c[i], 0) for i in range(1, len(c))]
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n
    out[n] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    for i in range(n, len(gains)):
        ag, al = (ag * (n - 1) + gains[i]) / n, (al * (n - 1) + losses[i]) / n
        out[i + 1] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def swings(rows: list[dict], w: int = 3, upto: int | None = None) -> list[dict]:
    """Confirmed swing highs and lows (a bar that is the extreme of w bars on each side), oldest first."""
    rs = rows if upto is None else rows[:upto]
    out = []
    for i in range(w, len(rs) - w):
        win = rs[i - w:i + w + 1]
        if rs[i]["h"] == max(x["h"] for x in win):
            out.append({"i": i, "kind": "H", "p": rs[i]["h"], "t": rs[i]["t"]})
        if rs[i]["l"] == min(x["l"] for x in win):
            out.append({"i": i, "kind": "L", "p": rs[i]["l"], "t": rs[i]["t"]})
    return out


def _nice(d: str) -> str:
    x = dt.date.fromisoformat(d)
    return f"{x.day} {x:%B}"


# ---------------------------------------------------------------- market structure
def structure(rows: list[dict], sw: list[dict]) -> dict:
    hs = [s for s in sw if s["kind"] == "H"][-3:]
    ls = [s for s in sw if s["kind"] == "L"][-3:]
    labels = []
    for seq, up, dn in ((hs, "HH", "LH"), (ls, "HL", "LL")):
        for a, b in zip(seq, seq[1:]):
            labels.append(dict(b, label=up if b["p"] > a["p"] else dn))
    lab = {x["label"] for x in labels[-4:]}
    if {"HH", "HL"} >= lab and lab:
        bias = "bullish: higher highs and higher lows"
    elif {"LH", "LL"} >= lab and lab:
        bias = "bearish: lower highs and lower lows"
    else:
        bias = "mixed: the swings are not making a clean staircase in either direction"
    out = {"labels": labels, "bias": bias, "event": None}
    c = rows[-1]["c"]
    if hs and ls:
        last_h, last_l = hs[-1], ls[-1]
        prev_c = rows[-2]["c"]
        bear = bias.startswith("bearish")
        bull = bias.startswith("bullish")
        if prev_c <= last_h["p"] < c:
            kind = "change of character (CHoCH): the first break above a swing high after a run of lower highs" if bear \
                else "break of structure (BOS) to the upside"
            out["event"] = {"dir": "up", "level": last_h["p"],
                            "text": f"closed above the last swing high at {money(last_h['p'])} ({_nice(last_h['t'])}), a {kind}"}
        elif prev_c >= last_l["p"] > c:
            kind = "change of character (CHoCH): the first break below a swing low after a run of higher lows" if bull \
                else "break of structure (BOS) to the downside"
            out["event"] = {"dir": "down", "level": last_l["p"],
                            "text": f"closed below the last swing low at {money(last_l['p'])} ({_nice(last_l['t'])}), a {kind}"}
        out["last_high"], out["last_low"] = last_h, last_l
    return out


# ---------------------------------------------------------------- divergences
def divergences(rows: list[dict], sw: list[dict], rsi: list, macd_hist: list[float]) -> list[dict]:
    """Regular divergence between the last two swing lows (or highs) within 40 bars, on RSI and MACD histogram."""
    n = len(rows)
    found = []
    for kind, word in (("L", "bullish"), ("H", "bearish")):
        pts = [s for s in sw if s["kind"] == kind and s["i"] >= n - 45][-2:]
        if len(pts) < 2:
            continue
        a, b = pts
        if b["i"] - a["i"] < 5:
            continue
        price_ext = b["p"] < a["p"] if kind == "L" else b["p"] > a["p"]
        if not price_ext:
            continue
        for name, ser in (("RSI", rsi), ("MACD", macd_hist)):
            va, vb = ser[a["i"]], ser[b["i"]]
            if va is None or vb is None:
                continue
            if (kind == "L" and vb > va) or (kind == "H" and vb < va):
                found.append({"dir": "up" if kind == "L" else "down", "ind": name, "a": a, "b": b, "va": va, "vb": vb,
                              "text": (f"{word} {name} divergence: price made a {'lower low' if kind == 'L' else 'higher high'} "
                                       f"({money(a['p'])} on {_nice(a['t'])}, then {money(b['p'])} on {_nice(b['t'])}) "
                                       f"but {name} made a {'higher low' if kind == 'L' else 'lower high'}; "
                                       f"momentum is not confirming the move")})
    return found


# ---------------------------------------------------------------- trendlines and patterns
def _line(p1: dict, p2: dict):
    m = (p2["p"] - p1["p"]) / (p2["i"] - p1["i"])
    return lambda i: p1["p"] + m * (i - p1["i"]), m


def patterns(rows: list[dict], sw: list[dict], atr: float) -> dict:
    n = len(rows)
    c = rows[-1]["c"]
    hs = [s for s in sw if s["kind"] == "H" and s["i"] >= n - 90]
    ls = [s for s in sw if s["kind"] == "L" and s["i"] >= n - 90]
    out: dict = {"lines": [], "facts": [], "pattern": None}
    # trendlines through the last two swing highs / lows
    tl = {}
    tol0 = max(atr * 0.6, c * 0.012) * 0.3
    # the textbook lines: support joins rising (or flat) lows, resistance joins falling (or flat) highs
    if len(ls) >= 2 and ls[-1]["p"] >= ls[-2]["p"] - tol0:
        f, m = _line(ls[-2], ls[-1])
        tl["support"] = (ls[-2], ls[-1], f(n - 1), m)
    if len(hs) >= 2 and hs[-1]["p"] <= hs[-2]["p"] + tol0:
        f, m = _line(hs[-2], hs[-1])
        tl["resistance"] = (hs[-2], hs[-1], f(n - 1), m)
    for name, (a, b, now, m) in tl.items():
        slope = "rising" if m > 0 else "falling"
        out["lines"].append({"name": name, "a": a, "b": b, "now": now})
        side = "above" if c > now else "below"
        out["facts"].append(f"{slope} {name} trendline (through {money(a['p'])} and {money(b['p'])}) sits at about "
                            f"{money(now)} today; price is {abs(c / now - 1) * 100:.1f}% {side} it")
    tol = max(atr * 0.6, c * 0.012)
    # double top / bottom on the last two swings
    if len(hs) >= 2 and abs(hs[-1]["p"] - hs[-2]["p"]) <= tol and hs[-1]["i"] - hs[-2]["i"] >= 8 \
            and c < max(hs[-1]["p"], hs[-2]["p"]):
        neck = min(r["l"] for r in rows[hs[-2]["i"]:hs[-1]["i"] + 1])
        state = "confirmed (closed below the neckline)" if c < neck else "forming (the neckline has not broken)"
        out["pattern"] = {"name": "double top", "dir": "down", "pts": [hs[-2], hs[-1]], "neck": neck,
                          "text": f"double top {state}: two peaks near {money(hs[-2]['p'])} and {money(hs[-1]['p'])}, "
                                  f"neckline {money(neck)}"}
    elif len(ls) >= 2 and abs(ls[-1]["p"] - ls[-2]["p"]) <= tol and ls[-1]["i"] - ls[-2]["i"] >= 8 \
            and c > min(ls[-1]["p"], ls[-2]["p"]):
        neck = max(r["h"] for r in rows[ls[-2]["i"]:ls[-1]["i"] + 1])
        state = "confirmed (closed above the neckline)" if c > neck else "forming (the neckline has not broken)"
        out["pattern"] = {"name": "double bottom", "dir": "up", "pts": [ls[-2], ls[-1]], "neck": neck,
                          "text": f"double bottom {state}: two lows near {money(ls[-2]['p'])} and {money(ls[-1]['p'])}, "
                                  f"neckline {money(neck)}"}
    elif "support" in tl and "resistance" in tl:
        ms, mr = tl["support"][3], tl["resistance"][3]
        width_now = tl["resistance"][2] - tl["support"][2]
        width_then = _line(hs[-2], hs[-1])[0](ls[-2]["i"]) - ls[-2]["p"]
        flat = atr * 0.08
        name = None
        if width_now > 0 and width_now < width_then * 0.8:          # converging lines
            if abs(mr) <= flat and ms > flat:
                name, d = "ascending triangle", "up"
            elif abs(ms) <= flat and mr < -flat:
                name, d = "descending triangle", "down"
            elif mr < -flat and ms > flat:
                name, d = "symmetrical triangle", None
            elif mr > 0 and ms > 0:
                name, d = "rising wedge", "down"
            elif mr < 0 and ms < 0:
                name, d = "falling wedge", "up"
        elif width_now > 0 and abs(ms - mr) <= flat * 1.5 and abs(ms) > flat:
            name, d = ("rising channel" if ms > 0 else "falling channel"), None
        if name:
            lean = {"up": "it usually leans bullish if it breaks upward", "down": "it usually leans bearish if it breaks downward",
                    None: "the break direction decides it"}[d]
            out["pattern"] = {"name": name, "dir": d, "text": f"{name} on the daily chart between the trendlines "
                              f"({money(tl['support'][2])} and {money(tl['resistance'][2])} today); {lean}"}
    if out["pattern"]:
        out["facts"].insert(0, "chart pattern: " + out["pattern"]["text"])
    return out


# ---------------------------------------------------------------- candles, sweeps, gaps
def candle_signal(rows: list[dict], near_support: bool, near_resistance: bool) -> dict | None:
    y, p = rows[-1], rows[-2]
    body = abs(y["c"] - y["o"])
    rng = (y["h"] - y["l"]) or 1e-9
    up_w, lo_w = y["h"] - max(y["o"], y["c"]), min(y["o"], y["c"]) - y["l"]
    pb = abs(p["c"] - p["o"])
    sig = None
    if y["c"] > y["o"] and p["c"] < p["o"] and y["c"] >= p["o"] and y["o"] <= p["c"] and body > pb:
        sig = ("bullish engulfing", "up", "a green candle that swallowed the previous red one")
    elif y["c"] < y["o"] and p["c"] > p["o"] and y["o"] >= p["c"] and y["c"] <= p["o"] and body > pb:
        sig = ("bearish engulfing", "down", "a red candle that swallowed the previous green one")
    elif lo_w >= 2 * body and lo_w >= 0.55 * rng and up_w <= 0.25 * rng:
        sig = ("hammer" if near_support else "bullish pin bar", "up", "a long lower wick: sellers pushed it down and buyers pushed it back")
    elif up_w >= 2 * body and up_w >= 0.55 * rng and lo_w <= 0.25 * rng:
        sig = ("shooting star" if near_resistance else "bearish pin bar", "down", "a long upper wick: buyers pushed it up and sellers pushed it back")
    elif body <= 0.1 * rng:
        sig = ("doji", None, "open and close almost equal: indecision")
    elif y["h"] <= p["h"] and y["l"] >= p["l"]:
        sig = ("inside bar", None, "the whole day stayed inside the previous day's range: a pause before the next move")
    if not sig:
        return None
    art = "an" if sig[0][0] in "aeiou" else "a"
    return {"name": sig[0], "dir": sig[1], "text": f"yesterday's candle is {art} {sig[0]}: {sig[2]}"}


def sweep(rows: list[dict], sw: list[dict]) -> dict | None:
    """A wick through a recent swing level that closed back inside: a liquidity sweep (stop hunt)."""
    y = rows[-1]
    n = len(rows)
    lows = [s for s in sw if s["kind"] == "L" and n - 40 <= s["i"] < n - 2]
    highs = [s for s in sw if s["kind"] == "H" and n - 40 <= s["i"] < n - 2]
    for s in sorted(lows, key=lambda s: -s["p"]):
        if y["l"] < s["p"] < y["c"]:
            return {"dir": "up", "level": s["p"], "text": f"liquidity sweep: the low dipped under the {money(s['p'])} swing "
                    f"low from {_nice(s['t'])} and closed back above it (stops below it were likely taken out)"}
    for s in sorted(highs, key=lambda s: s["p"]):
        if y["h"] > s["p"] > y["c"]:
            return {"dir": "down", "level": s["p"], "text": f"liquidity sweep: the high poked above the {money(s['p'])} swing "
                    f"high from {_nice(s['t'])} and closed back below it (stops above it were likely taken out)"}
    return None


def fair_value_gaps(rows: list[dict], lookback: int = 40) -> list[dict]:
    """Three-candle imbalances (candle 1's high below candle 3's low, or the reverse) that price has not filled."""
    n = len(rows)
    out = []
    for i in range(max(2, n - lookback), n):
        a, b = rows[i - 2], rows[i]
        if b["l"] > a["h"]:
            lo, hi, d = a["h"], b["l"], "up"
        elif b["h"] < a["l"]:
            lo, hi, d = b["h"], a["l"], "down"
        else:
            continue
        later = rows[i + 1:]
        filled = any(r["l"] <= lo for r in later) if d == "up" else any(r["h"] >= hi for r in later)
        if not filled:
            out.append({"lo": lo, "hi": hi, "dir": d, "t": rows[i - 1]["t"], "i": i - 1})
    c = rows[-1]["c"]
    out.sort(key=lambda g: abs((g["lo"] + g["hi"]) / 2 - c))
    return out[:2]


# ---------------------------------------------------------------- volume profile and pivots
def volume_profile(rows: list[dict], n: int = 90, bins: int = 40) -> dict | None:
    rs = rows[-n:]
    if sum(r["v"] for r in rs) <= 0 or sum(1 for r in rs if r["v"] > 0) < n * 0.8:
        return None
    lo, hi = min(r["l"] for r in rs), max(r["h"] for r in rs)
    step = (hi - lo) / bins
    vol = [0.0] * bins
    for r in rs:                                   # spread each day's volume evenly over its range
        a, b = int((r["l"] - lo) / step), min(int((r["h"] - lo) / step), bins - 1)
        for k in range(a, b + 1):
            vol[k] += r["v"] / (b - a + 1)
    poc = max(range(bins), key=lambda k: vol[k])
    order = sorted(range(bins), key=lambda k: -vol[k])
    tot, acc, va = sum(vol), 0.0, []
    for k in order:
        va.append(k)
        acc += vol[k]
        if acc >= 0.7 * tot:
            break
    price = lambda k: lo + step * (k + 0.5)   # noqa: E731
    return {"lo": lo, "hi": hi, "step": step, "vol": vol, "poc": price(poc), "val": price(min(va)) - step / 2,
            "vah": price(max(va)) + step / 2}


def weekly_pivots(rows: list[dict]) -> dict | None:
    """Classic floor pivots from the last complete Monday-Sunday week."""
    by: dict = {}
    for r in rows:
        y, w, _ = dt.date.fromisoformat(r["t"]).isocalendar()
        by.setdefault((y, w), []).append(r)
    weeks = list(by.values())
    last_day = dt.date.fromisoformat(rows[-1]["t"])
    wk = weeks[-1] if last_day.isoweekday() == 7 else (weeks[-2] if len(weeks) > 1 else None)
    if not wk:
        return None
    h, l, c = max(r["h"] for r in wk), min(r["l"] for r in wk), wk[-1]["c"]
    p = (h + l + c) / 3
    return {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l)}


# ---------------------------------------------------------------- confluence and scorecard
def confluence(c: float, atr: float, items: list[tuple[str, float]]) -> list[dict]:
    """Groups the levels that sit within half a day's range of each other: where several reasons line up."""
    items = sorted((p, name) for name, p in items if p and 0.7 * c < p < 1.3 * c)
    zones: list[list] = []
    for p, name in items:
        if zones and p - zones[-1][-1][0] <= atr * 0.5 and p - zones[-1][0][0] <= atr * 0.9:
            zones[-1].append((p, name))
        else:
            zones.append([(p, name)])
    out = []
    for z in zones:
        names = sorted({n for _, n in z})
        if len(names) < 2:
            continue
        lo, hi = min(p for p, _ in z), max(p for p, _ in z)
        mid = (lo + hi) / 2
        side = "price is inside this" if lo <= c <= hi else "support" if mid < c else "resistance"
        out.append({"lo": lo, "hi": hi, "mid": mid, "names": names, "side": side,
                    "dist": (mid / c - 1) * 100})
    out.sort(key=lambda z: abs(z["dist"]))
    return out[:3]


def detect(rows: list[dict], f: dict, atr: float, macd_line: list[float], macd_sig: list[float]) -> dict:
    """All of the above for one asset; adds facts to f and returns what the scenes draw."""
    c = rows[-1]["c"]
    sw = swings(rows)
    rsi = rsi_series([r["c"] for r in rows])
    hist = [a - b for a, b in zip(macd_line, macd_sig)]
    st = structure(rows, sw)
    dv = divergences(rows, sw, rsi, hist)
    pt = patterns(rows, sw, atr)
    lv = f.get("_levels", {})
    near_s = bool(lv.get("support")) and abs(c / lv["support"][0] - 1) < 0.03
    near_r = bool(lv.get("resistance")) and abs(lv["resistance"][0] / c - 1) < 0.03
    cs = candle_signal(rows, near_s, near_r)
    sp = sweep(rows, sw)
    fv = fair_value_gaps(rows)
    vp = volume_profile(rows)
    pv = weekly_pivots(rows)
    lines = [f"market structure: {st['bias']}"]
    if st["event"]:
        lines.append("structure break: " + st["event"]["text"])
    lines += [d["text"] for d in dv]
    lines += pt["facts"]
    if cs:
        lines.append("candlestick: " + cs["text"])
    if sp:
        lines.append(sp["text"])
    for g in fv:
        lines.append(f"unfilled fair value gap (imbalance) {'below' if g['hi'] < c else 'above' if g['lo'] > c else 'around'} "
                     f"the price between {money(g['lo'])} and {money(g['hi'])}, left on {_nice(g['t'])}; price often "
                     f"returns to fill these")
    if vp:
        lines.append(f"volume profile (90 days): the most traded price (point of control) is {money(vp['poc'])}; 70% of "
                     f"the volume traded between {money(vp['val'])} and {money(vp['vah'])}")
    if pv:
        lines.append(f"weekly pivot points: pivot {money(pv['P'])}, R1 {money(pv['R1'])}, S1 {money(pv['S1'])}, "
                     f"R2 {money(pv['R2'])}, S2 {money(pv['S2'])}")
    # confluence: every level the analysis found
    levels: list[tuple[str, float]] = []
    for p in lv.get("support", []) + lv.get("resistance", []):
        levels.append(("swing level", p))
    for r, v in (f.get("_fib") or {}).get("levels", {}).items():
        levels.append((f"Fibonacci {r * 100:.1f}%", v))
    for n_, v in (f.get("_ma_raw") or {}).items():
        levels.append((f"{n_}-day average", v))
    if pv:
        levels += [(f"weekly {k}", v) for k, v in pv.items()]
    if vp:
        levels.append(("volume point of control", vp["poc"]))
    for ln in pt["lines"]:
        levels.append((f"{ln['name']} trendline", ln["now"]))
    for g in fv:
        levels.append(("fair value gap", (g["lo"] + g["hi"]) / 2))
    cz = confluence(c, atr, levels)
    for z in cz:
        where = ("price is sitting inside it" if z["side"].startswith("price") else
                 f"{abs(z['dist']):.1f}% {'below' if z['dist'] < 0 else 'above'}")
        kind = "confluence zone" if z["side"].startswith("price") else f"confluence {z['side']} zone"
        lines.append(f"{kind} {money(z['lo'])}-{money(z['hi'])} ({where}): {', '.join(z['names'])} all line up there")
    # scorecard: each signal counted once
    bull, bear = [], []

    def add(cond_up: bool | None, name: str):
        if cond_up is True:
            bull.append(name)
        elif cond_up is False:
            bear.append(name)
    add(True if st["bias"].startswith("bullish") else False if st["bias"].startswith("bearish") else None, "market structure")
    if st["event"]:
        add(st["event"]["dir"] == "up", "structure break")
    for d in dv:
        add(d["dir"] == "up", f"{d['ind']} divergence")
    if pt["pattern"] and pt["pattern"].get("dir"):
        add(pt["pattern"]["dir"] == "up", pt["pattern"]["name"])
    if cs and cs["dir"]:
        add(cs["dir"] == "up", cs["name"])
    if sp:
        add(sp["dir"] == "up", "liquidity sweep")
    above = f.get("above_ma", {})
    for k in ("50-day average", "200-day average"):
        if k in above:
            add(above[k], f"price vs {k}")
    if "rsi" in f:
        add(True if f["rsi"] > 55 else False if f["rsi"] < 45 else None, "RSI")
    m = f.get("macd") or {}
    if m:
        add(m["hist"] > 0, "MACD")
    if pv:
        add(c > pv["P"], "weekly pivot")
    lines.append(f"signal scorecard: {len(bull)} bullish ({', '.join(bull) or 'none'}) vs {len(bear)} bearish "
                 f"({', '.join(bear) or 'none'})")
    f["setup_lines"] = lines
    return {"swings": sw, "structure": st, "div": dv, "pattern": pt, "candle": cs, "sweep": sp, "fvg": fv,
            "vp": vp, "pivots": pv, "zones": cz, "bull": bull, "bear": bear, "rsi": rsi}
