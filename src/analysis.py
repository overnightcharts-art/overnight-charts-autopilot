"""Turns daily candles into checked facts: what happened yesterday, the trend, key levels, what broke,
and what to watch. Every number the script may say comes from here (the quality check enforces it)."""
from __future__ import annotations

import datetime as dt
import math


def money(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:.4f}"


def pct(x: float) -> str:
    return f"{x:+.1f}%"


def _sma(c: list[float], n: int) -> float | None:
    return sum(c[-n:]) / n if len(c) >= n else None


def _rsi(c: list[float], n: int = 14) -> float | None:
    if len(c) < n + 2:
        return None
    gains = [max(c[i] - c[i - 1], 0) for i in range(1, len(c))]
    losses = [max(c[i - 1] - c[i], 0) for i in range(1, len(c))]
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n
    for g, l in zip(gains[n:], losses[n:]):
        ag, al = (ag * (n - 1) + g) / n, (al * (n - 1) + l) / n
    return 100.0 if al == 0 else 100 - 100 / (1 + ag / al)


def _atr(rows: list[dict], n: int = 14) -> float:
    tr = [max(r["h"] - r["l"], abs(r["h"] - p["c"]), abs(r["l"] - p["c"])) for p, r in zip(rows, rows[1:])]
    return sum(tr[-n:]) / min(n, len(tr))


def _levels(rows: list[dict], atr: float, lookback: int = 150, w: int = 4) -> list[dict]:
    """Swing highs/lows of the last `lookback` days, merged when within half an ATR; strength = touches."""
    rs = rows[-lookback:-1]          # yesterday is judged against levels made before it
    piv = []
    for i in range(w, len(rs) - w):
        win = rs[i - w:i + w + 1]
        if rs[i]["h"] == max(x["h"] for x in win):
            piv.append((rs[i]["h"], rs[i]["t"]))
        if rs[i]["l"] == min(x["l"] for x in win):
            piv.append((rs[i]["l"], rs[i]["t"]))
    piv.sort()
    groups: list[list] = []
    for p in piv:
        if groups and p[0] - groups[-1][-1][0] <= atr * 0.5:
            groups[-1].append(p)
        else:
            groups.append([p])
    out = [{"price": sum(x[0] for x in g) / len(g), "touches": len(g), "last": max(x[1] for x in g)} for g in groups]
    return out


def _ema(c: list[float], n: int) -> list[float]:
    k, out = 2 / (n + 1), []
    for i, v in enumerate(c):
        out.append(v if i == 0 else v * k + out[-1] * (1 - k))
    return out


def macd_series(c: list[float]) -> tuple[list[float], list[float]]:
    """MACD line (12-26 EMA) and its 9-day signal line."""
    e12, e26 = _ema(c, 12), _ema(c, 26)
    line = [a - b for a, b in zip(e12, e26)]
    return line, _ema(line, 9)


def weekly(rows: list[dict]) -> list[dict]:
    """Daily candles grouped into ISO weeks (Monday-Sunday), oldest first."""
    out: dict = {}
    for r in rows:
        y, w, _ = dt.date.fromisoformat(r["t"]).isocalendar()
        k = (y, w)
        if k not in out:
            out[k] = {"t": r["t"], "o": r["o"], "h": r["h"], "l": r["l"], "c": r["c"], "v": r["v"], "days": 1}
        else:
            b = out[k]
            b.update(h=max(b["h"], r["h"]), l=min(b["l"], r["l"]), c=r["c"], v=b["v"] + r["v"], days=b["days"] + 1)
    return list(out.values())


def fib_levels(rows: list[dict], n: int = 90) -> dict:
    """Fibonacci retracement of the biggest swing of the last n days (from its high to its low, or back)."""
    win = rows[-n:]
    hi_i = max(range(len(win)), key=lambda i: win[i]["h"])
    lo_i = min(range(len(win)), key=lambda i: win[i]["l"])
    hi, lo = win[hi_i]["h"], win[lo_i]["l"]
    down = hi_i < lo_i                      # the swing went down (high first): retracements measure a bounce
    lv = {r: (lo + (hi - lo) * r) if down else (hi - (hi - lo) * r) for r in (0.236, 0.382, 0.5, 0.618, 0.786)}
    return {"high": hi, "low": lo, "down": down, "levels": lv, "high_date": win[hi_i]["t"], "low_date": win[lo_i]["t"]}


def correlation(a: list[dict], b: list[dict], n: int = 30) -> float | None:
    """Correlation of daily % moves over the last n days both markets traded."""
    ca = {r["t"]: r["c"] for r in a}
    cb = {r["t"]: r["c"] for r in b}
    days = sorted(set(ca) & set(cb))
    ra, rb = [], []
    for d0, d1 in zip(days, days[1:]):
        ra.append(ca[d1] / ca[d0] - 1)
        rb.append(cb[d1] / cb[d0] - 1)
    ra, rb = ra[-n:], rb[-n:]
    if len(ra) < 15:
        return None
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va and vb else None


def cross_facts(btc: dict, gold: dict) -> list[str]:
    """Bitcoin vs gold: how they moved against each other (for the combined video)."""
    out = []
    for n in (7, 30):
        a, b = btc.get(f"change_{n}d"), gold.get(f"change_{n}d")
        if a and b:
            lead = "Bitcoin" if float(a.rstrip("%")) > float(b.rstrip("%")) else "gold"
            out.append(f"{n}-day performance: Bitcoin {a}, gold {b} ({lead} did better)")
    r = correlation(btc["_rows"], gold["_rows"], 30)
    if r is not None:
        word = ("moving together strongly" if r > 0.6 else "moving loosely together" if r > 0.25
                else "moving in opposite directions" if r < -0.25 else "moving mostly independently")
        out.append(f"30-day correlation of daily moves between Bitcoin and gold: {r:.2f} ({word}; 1 = in step, "
                   f"-1 = opposite, 0 = unrelated)")
    return out


def _since(rows: list[dict], value: float, higher: bool) -> str | None:
    """Last date before yesterday with a close at least as high (or low) as `value`."""
    for r in reversed(rows[:-1]):
        if (r["c"] >= value) if higher else (r["c"] <= value):
            return r["t"]
    return None


def _nice_date(d: str) -> str:
    x = dt.date.fromisoformat(d)
    return f"{x:%A} {x.day} {x:%B}"


def analyse(asset: dict, rows: list[dict], source: str) -> dict:
    c = [r["c"] for r in rows]
    y, p = rows[-1], rows[-2]
    atr = _atr(rows)
    chg = (y["c"] / p["c"] - 1) * 100
    rng = y["h"] - y["l"]
    pos = (y["c"] - y["l"]) / rng if rng else 0.5
    f: dict = {
        "asset": asset["name"], "symbol": asset["symbol"], "kind": asset.get("kind", "crypto"),
        "source": source, "date": y["t"], "day": _nice_date(y["t"]),
        "close": money(y["c"]), "open": money(y["o"]), "high": money(y["h"]), "low": money(y["l"]),
        "change": pct(chg), "change_usd": money(abs(y["c"] - p["c"])), "up": chg >= 0,
        "range": money(rng), "range_vs_normal": round(rng / atr, 1) if atr else 1.0,
        "closed_near": "the high" if pos > 0.8 else "the low" if pos < 0.2 else "the middle of its range",
    }
    for n in (7, 30):
        if len(c) > n:
            f[f"change_{n}d"] = pct((c[-1] / c[-1 - n] - 1) * 100)
    sma = {n: _sma(c, n) for n in (20, 50, 200)}
    f["ma"] = {f"{n}-day average": money(v) for n, v in sma.items() if v}
    f["above_ma"] = {f"{n}-day average": c[-1] > v for n, v in sma.items() if v}
    rsi = _rsi(c)
    if rsi is not None:
        f["rsi"] = round(rsi)
        f["rsi_note"] = "overbought (above 70)" if rsi > 70 else "oversold (below 30)" if rsi < 30 else "neutral"
    # trend
    s20, s50, s200 = sma[20], sma[50], sma[200]
    s20_prev = _sma(c[:-10], 20)
    if s50 and s200 and c[-1] > s50 > s200 and s20_prev and s20 > s20_prev:
        trend = "uptrend: price above the 50-day and 200-day averages, and the 20-day average is rising"
    elif s50 and s200 and c[-1] < s50 < s200 and s20_prev and s20 < s20_prev:
        trend = "downtrend: price below the 50-day and 200-day averages, and the 20-day average is falling"
    else:
        trend = "no clear trend: price is mixed around its main moving averages"
    f["trend"] = trend
    # moving-average crosses in the last 10 days
    for a, b, name in ((50, 200, "50-day average crossed {dir} the 200-day average ({kind})"),):
        for k in range(1, 11):
            if len(c) < b + k + 1:
                break
            now = _sma(c[:len(c) - k + 1], a) - _sma(c[:len(c) - k + 1], b)
            before = _sma(c[:len(c) - k], a) - _sma(c[:len(c) - k], b)
            if now > 0 >= before or now < 0 <= before:
                up = now > 0
                f["ma_cross"] = name.format(dir="above" if up else "below",
                                            kind="often called a golden cross" if up else "often called a death cross") \
                    + f", {k} day{'s' if k > 1 else ''} ago"
                break
    # squeeze: last 10 days' range vs normal
    r10 = max(r["h"] for r in rows[-10:]) - min(r["l"] for r in rows[-10:])
    r60 = [max(r["h"] for r in rows[i - 10:i]) - min(r["l"] for r in rows[i - 10:i]) for i in range(len(rows) - 60, len(rows))]
    if r60 and r10 < 0.6 * (sum(r60) / len(r60)):
        f["squeeze"] = "the last 10 days have been unusually tight; tight ranges often end with a big move (direction unknown)"
    # highs / lows
    for n in (30, 90, 365):
        if len(rows) > n:
            win = rows[-n - 1:-1]
            if y["h"] > max(r["h"] for r in win):
                f["new_high"] = f"highest price in {n} days"
            if y["l"] < min(r["l"] for r in win):
                f["new_low"] = f"lowest price in {n} days"
    since = _since(rows, y["c"], higher=chg >= 0)
    if since and (dt.date.fromisoformat(y["t"]) - dt.date.fromisoformat(since)).days >= 14:
        f["since"] = f"its {'highest' if chg >= 0 else 'lowest'} close since {_nice_date(since)}, {dt.date.fromisoformat(since).year}"
    # volume
    vols = [r["v"] for r in rows[-21:-1] if r["v"]]
    if y["v"] and len(vols) >= 10:
        f["volume_vs_avg"] = round(y["v"] / (sum(vols) / len(vols)), 1)
    # key levels
    lv = _levels(rows, atr)
    sup = sorted([l for l in lv if l["price"] < y["c"]], key=lambda l: -l["price"])[:2]
    res = sorted([l for l in lv if l["price"] > y["c"]], key=lambda l: l["price"])[:2]
    f["support"] = [money(l["price"]) for l in sup]
    f["resistance"] = [money(l["price"]) for l in res]
    f["_levels"] = {"support": [l["price"] for l in sup], "resistance": [l["price"] for l in res]}
    broke = []
    for l in lv:
        if p["c"] < l["price"] <= y["c"] and l["touches"] >= 2:
            broke.append(f"closed above {money(l['price'])}, a level that capped price {l['touches']} times before")
        if p["c"] > l["price"] >= y["c"] and l["touches"] >= 2:
            broke.append(f"closed below {money(l['price'])}, a level that held {l['touches']} times before")
    if broke:
        f["broke"] = broke[:2]
    # what to watch (conditional, never a forecast)
    watch = []
    if res:
        nxt = money(res[1]["price"]) if len(res) > 1 else None
        watch.append(f"a daily close above {money(res[0]['price'])} would break the nearest resistance"
                     + (f"; the next level above is {nxt}" if nxt else ""))
    if sup:
        nxt = money(sup[1]["price"]) if len(sup) > 1 else None
        watch.append(f"a daily close below {money(sup[0]['price'])} would lose the nearest support"
                     + (f"; the next level below is {nxt}" if nxt else ""))
    f["watch"] = watch
    # ---- deeper analysis ----
    ml, sg = macd_series(c)
    f["macd"] = {"line": ml[-1], "signal": sg[-1], "hist": ml[-1] - sg[-1], "hist_prev": ml[-2] - sg[-2]}
    hist_txt = "above" if ml[-1] > sg[-1] else "below"
    grow = abs(ml[-1] - sg[-1]) > abs(ml[-2] - sg[-2])
    f["macd_note"] = (f"MACD is {hist_txt} its signal line ({'bullish' if ml[-1] > sg[-1] else 'bearish'} momentum), "
                      f"and the gap is {'widening' if grow else 'narrowing'}"
                      + ("; the MACD line is below zero, so the bigger momentum is still down" if ml[-1] < 0
                         else "; the MACD line is above zero, so the bigger momentum is up"))
    for k in range(1, 6):
        a0, a1 = ml[-k - 1] - sg[-k - 1], ml[-k] - sg[-k]
        if a0 <= 0 < a1 or a0 >= 0 > a1:
            f["macd_cross"] = (f"MACD crossed {'above' if a1 > 0 else 'below'} its signal line {k} day"
                               f"{'s' if k > 1 else ''} ago ({'a bullish' if a1 > 0 else 'a bearish'} momentum signal)")
            break
    if len(c) >= 20:
        m20 = sum(c[-20:]) / 20
        sd = math.sqrt(sum((x - m20) ** 2 for x in c[-20:]) / 20)
        up_b, lo_b = m20 + 2 * sd, m20 - 2 * sd
        f["bands"] = {"upper": money(up_b), "lower": money(lo_b)}
        pb = (c[-1] - lo_b) / (up_b - lo_b) if up_b > lo_b else 0.5
        f["bands_note"] = ("closed above the upper Bollinger Band (stretched to the upside)" if pb > 1 else
                           "closed below the lower Bollinger Band (stretched to the downside)" if pb < 0 else
                           "near the upper Bollinger Band" if pb > 0.8 else "near the lower Bollinger Band" if pb < 0.2
                           else "inside the middle of its Bollinger Bands")
    fb = fib_levels(rows, 90)
    f["_fib"] = fb
    near = min(fb["levels"].items(), key=lambda kv: abs(kv[1] - c[-1]))
    f["fib"] = {f"{r * 100:.1f}%": money(v) for r, v in fb["levels"].items()}
    f["fib_note"] = (f"the 90-day swing ran {'down' if fb['down'] else 'up'} from {money(fb['high'] if fb['down'] else fb['low'])} "
                     f"to {money(fb['low'] if fb['down'] else fb['high'])}; the nearest Fibonacci retracement level is "
                     f"{near[0] * 100:.1f}% at {money(near[1])}, "
                     f"{abs(c[-1] / near[1] - 1) * 100:.1f}% {'below' if near[1] < c[-1] else 'above'} the close")
    wk = weekly(rows)
    if len(wk) >= 6:
        last_full = wk[-1] if wk[-1]["days"] >= 7 or f.get("kind") != "crypto" else wk[-2]
        prev_w = wk[wk.index(last_full) - 1]
        f["_weekly"] = wk[-26:]
        streak, d = 0, None
        for b in reversed(wk[:wk.index(last_full) + 1]):
            u = b["c"] >= b["o"]
            if d is None:
                d = u
            if u != d:
                break
            streak += 1
        f["weekly_note"] = (f"last full week closed at {money(last_full['c'])}, {pct((last_full['c'] / prev_w['c'] - 1) * 100)} "
                            f"on the week; {streak} {'green' if d else 'red'} week{'s' if streak > 1 else ''} in a row")
    hi365 = max(r["h"] for r in rows[-365:])
    lo365 = min(r["l"] for r in rows[-365:])
    f["from_high"] = f"{(1 - c[-1] / hi365) * 100:.1f}% below its 1-year high of {money(hi365)}"
    f["from_low"] = f"{(c[-1] / lo365 - 1) * 100:.1f}% above its 1-year low of {money(lo365)}"
    f["_ma_raw"] = {n: v for n, v in sma.items() if v}
    from . import setups
    f["_setup"] = setups.detect(rows, f, atr, ml, sg)
    f["atr_pct"] = f"an average day moves about {atr / c[-1] * 100:.1f}% (14-day average true range {money(atr)})"
    # gold trades Monday-Friday: over the weekend the latest candle is Friday's
    f["stale"] = f["kind"] != "crypto" and (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).date() - dt.date.fromisoformat(y["t"])).days > 1
    f["_rows"] = rows
    return f


def facts_text(f: dict) -> str:
    """The facts as plain lines for the writer (no private _ fields)."""
    lines = [f"{f['asset']} ({f['symbol']}), daily candle for {f['day']} (UTC), data: {f['source']}"]
    if f.get("stale"):
        lines.append("NOTE: this market was closed after this day (weekend or holiday); it is the latest session.")
    lines += [f"close {f['close']}, {f['change']} on the day ({'up' if f['up'] else 'down'} {f['change_usd']})",
              f"open {f['open']}, high {f['high']}, low {f['low']}, range {f['range']} "
              f"({f['range_vs_normal']}x a normal day's range), closed near {f['closed_near']}"]
    for k in ("change_7d", "change_30d"):
        if k in f:
            lines.append(f"{k.replace('change_', '').replace('d', '-day')} change: {f[k]}")
    for k, v in f["ma"].items():
        lines.append(f"{k}: {v} (price is {'above' if f['above_ma'][k] else 'below'} it)")
    if "rsi" in f:
        lines.append(f"RSI (14-day): {f['rsi']}, {f['rsi_note']}")
    lines.append(f"trend: {f['trend']}")
    for k in ("ma_cross", "squeeze", "new_high", "new_low", "since"):
        if k in f:
            lines.append(f"{k.replace('_', ' ')}: {f[k]}")
    if "volume_vs_avg" in f:
        lines.append(f"volume: {f['volume_vs_avg']}x its 20-day average")
    if "macd_note" in f:
        lines.append(f"MACD (12/26/9): {f['macd_note']}")
    for k in ("macd_cross", "bands_note", "fib_note", "weekly_note", "from_high", "from_low", "atr_pct"):
        if k in f:
            lines.append(f"{k.replace('_note', '').replace('_', ' ')}: {f[k]}")
    if "fib" in f:
        lines.append("Fibonacci levels: " + ", ".join(f"{k} {v}" for k, v in f["fib"].items()))
    if "bands" in f:
        lines.append(f"Bollinger Bands (20-day): upper {f['bands']['upper']}, lower {f['bands']['lower']}")
    for x in f.get("_extra", []):
        lines.append(x)
    if f.get("setup_lines"):
        lines.append("SETUP ANALYSIS (what traders look for on this chart):")
        lines += ["  " + x for x in f["setup_lines"]]
    lv = f.get("_levels", {})
    close = f["_rows"][-1]["c"] if f.get("_rows") else None
    if close and lv.get("support"):
        lines.append(f"nearest support is {(1 - lv['support'][0] / close) * 100:.1f}% below the close")
    if close and lv.get("resistance"):
        lines.append(f"nearest resistance is {(lv['resistance'][0] / close - 1) * 100:.1f}% above the close")
    lines.append(f"nearest support levels (below): {', '.join(f['support']) or 'none nearby'}")
    lines.append(f"nearest resistance levels (above): {', '.join(f['resistance']) or 'none nearby'}")
    for b in f.get("broke", []):
        lines.append(f"BREAK: {b}")
    for w in f["watch"]:
        lines.append(f"watch: {w}")
    return "\n".join(lines)
