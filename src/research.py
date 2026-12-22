"""Original research for the long-form videos, computed from years of daily candles (no AI involved):

- history_check: what happened after earlier days that looked like yesterday, next to what happens after ANY day,
  so a coin flip is reported as a coin flip.
- level_record: how often this channel's own nearest support/resistance method held in a back-test.
- ratio: gold/silver ratio and where it sits in its range.
- macro: US 10-year yield, real yield, Fed target rate (FRED, free) and the dollar (EUR/USD).
Every function returns plain-English facts plus the data the scenes draw. All of it is description, never a forecast."""
from __future__ import annotations

import csv
import datetime as dt
import io

import requests

from .common import log

UA = {"User-Agent": "Mozilla/5.0 (market-recap-autopilot; research)"}


def _median(v: list[float]) -> float:
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _year(d: str) -> str:
    return d[:4]


# ---------------------------------------------------------------- history check
def _conditions(rows: list[dict]) -> list[tuple[int, str, list[bool]]]:
    """(priority, description, flag per day). Only conditions true on the last day are considered later."""
    from .setups import rsi_series
    c = [r["c"] for r in rows]
    n = len(c)
    ch = [0.0] + [(c[i] / c[i - 1] - 1) * 100 for i in range(1, n)]
    rsi = rsi_series(c)
    pre = [0.0]
    for x in c:
        pre.append(pre[-1] + x)
    sma = lambda i, k: (pre[i + 1] - pre[i + 1 - k]) / k if i + 1 >= k else None   # noqa: E731
    below200 = [sma(i, 200) is not None and c[i] < sma(i, 200) for i in range(n)]
    above200 = [sma(i, 200) is not None and c[i] > sma(i, 200) for i in range(n)]
    last = ch[-1]
    out = []
    side, word = (below200, "below") if below200[-1] else (above200, "above")
    for lim in (5, 4, 3, 2, 1.5, 1):
        if abs(last) >= lim:
            down = last < 0
            fl = [side[i] and ((ch[i] <= -lim) if down else (ch[i] >= lim)) for i in range(n)]
            out.append((10 + lim, f"{'fallen' if down else 'risen'} {lim:g}% or more in a day while {word} the 200-day average", fl))
            break
    # losing / winning streaks
    st = [0] * n
    for i in range(1, n):
        st[i] = st[i - 1] - 1 if ch[i] < 0 and st[i - 1] <= 0 else st[i - 1] + 1 if ch[i] > 0 and st[i - 1] >= 0 else \
            (-1 if ch[i] < 0 else 1 if ch[i] > 0 else 0)
    if abs(st[-1]) >= 3:
        k = min(abs(st[-1]), 5)
        neg = st[-1] < 0
        out.append((9 + k, f"closed {'lower' if neg else 'higher'} at least {k} days in a row",
                    [(s <= -k) if neg else (s >= k) for s in st]))
    r = rsi[-1]
    if r is not None:
        for lo, hi, w, pr in ((0, 30, "RSI below 30 (oversold)", 14), (30, 40, "RSI between 30 and 40", 6),
                              (40, 50, "RSI between 40 and 50", 1), (50, 60, "RSI between 50 and 60", 1),
                              (60, 70, "RSI between 60 and 70", 6), (70, 101, "RSI above 70 (overbought)", 14)):
            if lo <= r < hi:
                out.append((pr, f"had a 14-day {w} while {word} the 200-day average",
                            [side[i] and rsi[i] is not None and lo <= rsi[i] < hi for i in range(n)]))
    # squeeze: 10-day range vs its own 60-day average
    rng = [max(x["h"] for x in rows[i - 9:i + 1]) / min(x["l"] for x in rows[i - 9:i + 1]) - 1 if i >= 9 else None
           for i in range(n)]
    sq = [False] * n
    for i in range(70, n):
        avg = sum(rng[i - 60:i]) / 60
        sq[i] = rng[i] < 0.6 * avg
    if sq[-1]:
        out.append((8, "traded in an unusually tight 10-day range", sq))
    return out


def history_check(name: str, rows: list[dict], horizons: tuple[int, ...] = (5, 20), min_cases: int = 25) -> dict | None:
    """Compares the days that looked like the last one with every other day. Cases closer than 5 sessions apart
    count once, so one long slide isn't counted ten times."""
    if len(rows) < 700:
        return None
    n, c = len(rows), [r["c"] for r in rows]
    best = None
    for pr, text, fl in sorted(_conditions(rows), key=lambda x: -x[0]):
        if not fl[-1]:
            continue
        idx, last = [], -99
        for i in range(200, n - 1 - max(horizons)):
            if fl[i] and i - last >= 5:
                idx.append(i)
                last = i
        if len(idx) >= min_cases:
            best = (text, idx)
            break
    if not best:
        return None
    text, idx = best
    res = {"name": name, "cond": text, "cases": len(idx), "since": _year(rows[200]["t"]), "h": {}}
    lines = [f"HISTORY CHECK for {name} (our own count on daily data since {res['since']}): it has {text} "
             f"{len(idx)} separate times before"]
    for h in horizons:
        fw = [(c[i + h] / c[i] - 1) * 100 for i in idx]
        allf = [(c[i + h] / c[i] - 1) * 100 for i in range(200, n - h)]
        up, base = sum(1 for x in fw if x > 0), sum(1 for x in allf if x > 0) / len(allf) * 100
        share = up / len(fw) * 100
        gap = share - base
        read = ("about the same as any random day, so this signal alone says very little" if abs(gap) < 6 else
                f"{'better' if gap > 0 else 'worse'} than a random day, by {abs(gap):.0f} percentage points")
        res["h"][h] = {"up": up, "down": len(fw) - up, "share": share, "base": base, "median": _median(fw),
                       "best": max(fw), "worst": min(fw), "fw": fw}
        lines.append(f"  {h} trading days later: higher {up} times, lower {len(fw) - up} times ({share:.0f}% higher; for any "
                     f"random day it is {base:.0f}%): {read}; median move {_median(fw):+.1f}%, best {max(fw):+.1f}%, worst "
                     f"{min(fw):+.1f}%")
    lines.append("  (past behaviour only; it does not say what happens next)")
    res["lines"] = lines
    log(f"History detail {name}: " + "; ".join(f"{h}d up {v['up']}/{len(idx)}, any day {v['base']:.2f}%, median {v['median']:+.3f}%" for h, v in res["h"].items())
        + f"; {sum(1 for i in range(1, n) if c[i] == c[i - 1])} unchanged closes of {n}; sample "
        + ", ".join(f"{rows[i]['t']} {c[i]:.0f}>{c[i + horizons[0]]:.0f}>{c[i + horizons[-1]]:.0f}" for i in idx[::max(len(idx) // 9, 1)]))
    return res


# ---------------------------------------------------------------- how the channel's own levels have done
def level_record(name: str, rows: list[dict], sessions: int = 250) -> dict | None:
    """Back-test: for each of the last sessions, take the nearest support/resistance this method would have shown the
    evening before, and see whether the next session touched it and where it closed."""
    from .analysis import _atr, _levels
    if len(rows) < sessions + 200:
        return None
    rec = {"support": [0, 0], "resistance": [0, 0]}         # tested, held
    last, seq = None, {"support": [], "resistance": []}
    for i in range(len(rows) - sessions, len(rows)):
        hist = rows[:i]
        y, day = hist[-1], rows[i]
        lv = _levels(hist[-400:], _atr(hist[-60:]))
        sup = max((l["price"] for l in lv if l["price"] < y["c"]), default=None)
        res = min((l["price"] for l in lv if l["price"] > y["c"]), default=None)
        out = {}
        if sup and day["l"] <= sup:
            rec["support"][0] += 1
            held = day["c"] > sup
            rec["support"][1] += held
            seq["support"].append(int(held))
            out["support"] = (sup, held)
        if res and day["h"] >= res:
            rec["resistance"][0] += 1
            held = day["c"] < res
            rec["resistance"][1] += held
            seq["resistance"].append(int(held))
            out["resistance"] = (res, held)
        last = {"day": day, "sup": sup, "res": res, "out": out}
    from .setups import money
    lines = [f"LEVEL RECORD for {name} (back-test of this channel's level method over the last {sessions} sessions):"]
    for k, verb in (("support", "closed back above it"), ("resistance", "closed back below it")):
        t, h = rec[k]
        if t >= 8:
            lines.append(f"  nearest {k} was touched on {t} days and price {verb} on {h} of them ({h / t * 100:.0f}%)")
    if last:
        parts = []
        for k, p in (("support", last["sup"]), ("resistance", last["res"])):
            if p is None:
                continue
            if k in last["out"]:
                parts.append(f"nearest {k} going into the last session was {money(p)}: it was touched and "
                             f"{'held' if last['out'][k][1] else 'broke on the close'}")
            else:
                parts.append(f"nearest {k} going into the last session was {money(p)}: not touched")
        lines += ["  " + x for x in parts]
    return {"name": name, "rec": rec, "last": last, "lines": lines, "sessions": sessions, "seq": seq} if len(lines) > 1 else None


# ---------------------------------------------------------------- gold/silver ratio
def ratio(gold: list[dict], silver: list[dict]) -> dict | None:
    g, s = {r["t"]: r["c"] for r in gold}, {r["t"]: r["c"] for r in silver}
    days = sorted(set(g) & set(s))
    if len(days) < 260:
        return None
    v = [g[d] / s[d] for d in days]
    now, yr = v[-1], v[-260:]
    rank = sum(1 for x in v if x < now) / len(v) * 100
    lines = [f"GOLD/SILVER RATIO: {now:.1f} ounces of silver buy one ounce of gold (a month ago {v[-22]:.1f}); "
             f"1-year range {min(yr):.1f} to {max(yr):.1f}; higher than on {rank:.0f}% of days since {_year(days[0])}; "
             f"average since then {sum(v) / len(v):.1f}",
             "  a rising ratio means silver is weaker than gold; a falling ratio means silver is stronger"]
    return {"days": days[-520:], "v": v[-520:], "now": now, "avg": sum(v) / len(v), "since": _year(days[0]), "lines": lines}


# ---------------------------------------------------------------- macro (FRED, free, no key)
def _fred(series: str, days: int = 420) -> list[tuple[str, float]]:
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series, "cosd": start},
                     headers=UA, timeout=12)
    r.raise_for_status()
    out = []
    for row in list(csv.reader(io.StringIO(r.text)))[1:]:
        try:
            out.append((row[0], float(row[1])))
        except (ValueError, IndexError):
            pass
    if len(out) < 5:
        raise RuntimeError("no data")
    return out


def _yield10() -> list[tuple[str, float]]:
    """US 10-year Treasury yield, daily (Yahoo ^TNX; FRED blocks or stalls on cloud servers)."""
    from .market import _day
    r = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/%5ETNX", params={"range": "2y", "interval": "1d"}, headers=UA, timeout=25)
    r.raise_for_status()
    x = r.json()["chart"]["result"][0]
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    out = [(_day(t), float(c)) for t, c in zip(x["timestamp"], x["indicators"]["quote"][0]["close"]) if c and _day(t) < today]
    if len(out) < 30 or not 0.1 < out[-1][1] < 20:
        raise RuntimeError("no usable data")
    return out[-300:]


def _nice(d: str) -> str:
    x = dt.date.fromisoformat(d)
    return f"{x:%A} {x.day} {x:%B}"


def macro(eurusd: list[dict] | None = None) -> dict:
    """Yields, the Fed rate and the dollar. Each part is optional: what can't be fetched is left out."""
    out: dict = {"lines": [], "series": {}}
    for key, fn, label in (("y10", _yield10, "US 10-year Treasury yield"),
                           ("real", lambda: _fred("DFII10"), "US 10-year real yield (after expected inflation)")):
        try:
            s = fn()
            now = s[-1]
            cut = lambda d: next((v for t, v in reversed(s) if t <= (dt.date.fromisoformat(now[0]) - dt.timedelta(days=d)).isoformat()), None)  # noqa: E731,E501
            wk, mo = cut(7), cut(30)
            out["series"][key] = s
            out["lines"].append(f"{label}: {now[1]:.2f}% on {_nice(now[0])}" + (f", a week earlier {wk:.2f}%" if wk else "")
                                + (f", a month earlier {mo:.2f}%" if mo else ""))
        except Exception as e:  # noqa: BLE001
            log(f"{label} skipped: {str(e)[:80]}")
    try:                                                # New York Fed, official and free
        r = requests.get("https://markets.newyorkfed.org/api/rates/unsecured/effr/last/300.json", headers=UA, timeout=25)
        r.raise_for_status()
        v = sorted((x["effectiveDate"], float(x["targetRateFrom"]), float(x["targetRateTo"])) for x in r.json()["refRates"] if x.get("targetRateTo"))
        now = v[-1]
        k = next((i for i in range(len(v) - 1, 0, -1) if v[i - 1][2] != now[2]), None)
        line = f"Fed funds target range: {now[1]:.2f}% to {now[2]:.2f}%"
        if k:
            line += (f", in effect since {_nice(v[k][0])} {v[k][0][:4]}, when it was {'raised' if now[2] > v[k - 1][2] else 'cut'} from "
                     f"{v[k - 1][1]:.2f}% to {v[k - 1][2]:.2f}%")
        out["lines"].append(line)
    except Exception as e:  # noqa: BLE001
        log(f"Fed rate skipped: {str(e)[:80]}")
    if eurusd and len(eurusd) > 40:
        from .analysis import _close_days_ago
        c = eurusd[-1]["c"]
        w, m = _close_days_ago(eurusd, 7), _close_days_ago(eurusd, 30)
        if w and m:
            out["series"]["eur"] = [(r["t"], r["c"]) for r in eurusd[-260:]]
            out["lines"].append(f"Euro/dollar: {c:.4f}, {(c / w - 1) * 100:+.1f}% over 7 days and {(c / m - 1) * 100:+.1f}% over "
                                f"30 days (a falling euro/dollar means a stronger dollar)")
    if out["lines"]:
        out["lines"].insert(0, "MACRO BACKDROP:")
        out["lines"].append("  (general background: gold and silver pay no interest and are priced in dollars, so higher yields "
                            "and a stronger dollar usually weigh on them)")
    return out
