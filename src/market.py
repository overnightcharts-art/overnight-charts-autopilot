"""Daily price candles (UTC days) for each asset, from free public sources, tried in order.

Crypto: Coinbase Exchange -> Kraken -> CoinGecko (all keyless). Twelve Data first when TWELVEDATA_API_KEY is set.
Gold (XAUUSD): Twelve Data XAU/USD spot (free key, recommended) -> Stooq XAUUSD spot -> Yahoo GC=F
(COMEX gold futures, a few dollars off spot; the video then says "gold futures").
Every candle is {"t": date "YYYY-MM-DD", "o","h","l","c", "v" (volume or 0)}, oldest first, and only
CLOSED days are kept: today's unfinished candle is dropped, so "yesterday" is always a complete day."""
from __future__ import annotations

import csv
import datetime as dt
import io
import os
import time

import requests

from .common import log

UA = {"User-Agent": "Mozilla/5.0 (market-recap-autopilot; daily candles)"}


def _get(url: str, **kw) -> requests.Response:
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=30, **kw)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code} {r.text[:120]}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(last or "no answer")


def _day(ts: float) -> str:
    return dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")


def _closed(rows: list[dict]) -> list[dict]:
    today = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d")
    rows = sorted({r["t"]: r for r in rows if r["t"] < today}.values(), key=lambda r: r["t"])
    return rows


# ---------------------------------------------------------------- crypto
def _coinbase(sym: str, days: int) -> list[dict]:
    rows = []
    end = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    while len(rows) < days:                     # 300 candles per request
        start = end - dt.timedelta(days=299)
        r = _get(f"https://api.exchange.coinbase.com/products/{sym}-USD/candles",
                 params={"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}).json()
        if not r:
            break
        rows += [{"t": _day(x[0]), "l": x[1], "h": x[2], "o": x[3], "c": x[4], "v": x[5]} for x in r]
        end = start - dt.timedelta(days=1)
    return rows


def _kraken(sym: str, days: int) -> list[dict]:
    pair = {"BTC": "XBTUSD"}.get(sym, f"{sym}USD")
    r = _get("https://api.kraken.com/0/public/OHLC", params={"pair": pair, "interval": 1440}).json()
    if r.get("error"):
        raise RuntimeError(str(r["error"]))
    data = next(v for k, v in r["result"].items() if k != "last")
    return [{"t": _day(x[0]), "o": float(x[1]), "h": float(x[2]), "l": float(x[3]), "c": float(x[4]),
             "v": float(x[6])} for x in data]


def _coingecko(cg_id: str, days: int) -> list[dict]:
    r = _get(f"https://api.coingecko.com/api/v3/coins/{cg_id}/ohlc", params={"vs_currency": "usd", "days": 365}).json()
    out = {}
    for ts, o, h, l, c in r:                    # 4-day candles past 30 days on the free API: good enough as a last resort
        out[_day(ts / 1000 - 1)] = {"t": _day(ts / 1000 - 1), "o": o, "h": h, "l": l, "c": c, "v": 0}
    return list(out.values())


# ---------------------------------------------------------------- gold and anything Twelve Data has
def _twelvedata(symbol: str, days: int) -> list[dict]:
    key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("no key")
    for attempt in range(2):
        raw = requests.get("https://api.twelvedata.com/time_series", headers=UA, timeout=30,
                           params={"symbol": symbol, "interval": "1day", "outputsize": min(days, 5000), "apikey": key, "timezone": "UTC"})
        try:
            r = raw.json()
        except ValueError:
            r = {"status": "error", "message": f"HTTP {raw.status_code}"}
        if r.get("status") == "ok" or "current minute" not in str(r.get("message", "")) or attempt:
            break
        log("Twelve Data: 8 requests a minute on the free plan; waiting a minute")
        time.sleep(62)
    if r.get("status") != "ok":
        raise RuntimeError(r.get("message", str(r))[:160])
    return [{"t": x["datetime"][:10], "o": float(x["open"]), "h": float(x["high"]), "l": float(x["low"]),
             "c": float(x["close"]), "v": float(x.get("volume") or 0)} for x in r["values"]]


def _stooq(symbol: str, days: int) -> list[dict]:
    txt = _get("https://stooq.com/q/d/l/", params={"s": symbol, "i": "d"}).text
    if "Date" not in txt[:40]:
        raise RuntimeError(f"no CSV ({txt[:60]!r})")
    rows = []
    for x in csv.DictReader(io.StringIO(txt)):
        rows.append({"t": x["Date"], "o": float(x["Open"]), "h": float(x["High"]), "l": float(x["Low"]),
                     "c": float(x["Close"]), "v": float(x.get("Volume") or 0)})
    return rows[-days:]


def _yahoo(symbol: str, days: int) -> list[dict]:
    r = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", params={"range": "2y", "interval": "1d"}).json()
    res = r["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    rows = []
    for i, ts in enumerate(res["timestamp"]):
        if None in (q["open"][i], q["high"][i], q["low"][i], q["close"][i]):
            continue
        rows.append({"t": _day(ts), "o": q["open"][i], "h": q["high"][i], "l": q["low"][i], "c": q["close"][i],
                     "v": q["volume"][i] or 0})
    return rows


def _yahoo_hourly(symbol: str) -> list[dict]:
    """Two years of hourly bars grouped into days, Sunday evening counted as Monday (the usual five-day week). Yahoo's own
    daily bars for futures are thin and late: on 22 Dec 2026 silver's were up to 3% off and a session behind."""
    r = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", params={"range": "730d", "interval": "60m"}).json()
    res = r["chart"]["result"][0]
    q, out = res["indicators"]["quote"][0], {}
    for i, ts in enumerate(res["timestamp"]):
        o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
        if None in (o, h, l, c):
            continue
        d = dt.date.fromisoformat(_day(ts))
        if d.isoweekday() == 6:
            continue
        k = (d + dt.timedelta(days=1) if d.isoweekday() == 7 else d).isoformat()
        x = out.setdefault(k, {"t": k, "o": o, "h": h, "l": l, "c": c, "v": 0, "_n": 0})
        x.update(h=max(x["h"], h), l=min(x["l"], l), c=c, v=x["v"] + (q["volume"][i] or 0), _n=x["_n"] + 1)
    return [{k: v for k, v in x.items() if k != "_n"} for x in out.values() if x["_n"] >= 6]      # skip half-holidays with no trade


# symbol -> (Twelve Data, Stooq, Yahoo) names for markets that aren't crypto
SPOT = {"XAU": ("XAU/USD", "xauusd", "GC=F"), "XAG": ("XAG/USD", "xagusd", "SI=F"), "EUR": ("EUR/USD", "eurusd", "EURUSD=X"),
        "AUD": ("AUD/USD", "audusd", "AUDUSD=X")}


def _holiday(d: dt.date) -> bool:
    """Days without a gold session: Christmas Day, New Year's Day and Good Friday."""
    if (d.month, d.day) in ((12, 25), (1, 1)):
        return True
    a, b, c = d.year % 19, d.year // 100, d.year % 100                    # Easter Sunday (Gregorian calendar)
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    x = h + k - 7 * m + 114
    return d == dt.date(d.year, x // 31, x % 31 + 1) - dt.timedelta(days=2)


def _weekdays(rows: list[dict]) -> list[dict]:
    """Metals and currencies are charted Monday to Friday, without the closed days. Twelve Data started sending weekend candles for
    gold in October 2026, which bent every average and even flipped the MACD (checked against TradingView, 22 Dec 2026)."""
    days = [(r, dt.date.fromisoformat(r["t"])) for r in rows]
    return [r for r, d in days if d.isoweekday() <= 5 and not _holiday(d)]


def candles(asset: dict, days: int = 400) -> tuple[list[dict], str]:
    """(closed daily candles, source name). Raises if every source fails."""
    sym, kind = asset["symbol"], asset.get("kind", "crypto")
    if kind == "crypto":
        tries = [("Twelve Data", lambda: _twelvedata(f"{sym}/USD", days)),
                 ("Coinbase", lambda: _coinbase(sym, days)),
                 ("Kraken", lambda: _kraken(sym, days)),
                 ("CoinGecko", lambda: _coingecko(asset.get("coingecko_id", sym.lower()), days))]
    else:      # gold, silver, currencies
        td, st, yh = SPOT[sym]
        fut = " futures" if yh.endswith("=F") else ""
        tries = [(f"Twelve Data {td} spot", lambda: _weekdays(_twelvedata(td, days))),
                 (f"Yahoo {asset['name'].lower()}{fut} ({yh})", lambda: _yahoo_hourly(yh)),
                 (f"Stooq {st.upper()} spot", lambda: _weekdays(_stooq(st, days)))]
    errors = []
    for name, fn in tries:
        try:
            rows = _closed(fn())
            if len(rows) >= 60:
                if errors:
                    log(f"{asset['name']}: tried first: {' | '.join(errors)}")
                log(f"{asset['name']}: {len(rows)} daily candles from {name} (last {rows[-1]['t']})")
                return rows[-days:], name
            errors.append(f"{name}: only {len(rows)} candles")
        except Exception as e:  # noqa: BLE001
            if "no key" not in str(e):
                errors.append(f"{name}: {str(e)[:120]}")
    raise RuntimeError(f"No price data for {asset['name']}: " + " | ".join(errors))


def cross_check(sym: str, rows: list[dict]) -> list[str]:
    """Compares our candles with a second source (Yahoo futures for gold, Coinbase for Bitcoin): last close, day change, and where price sits against its 20 and
    50-day averages. Futures and spot differ a little, so only the relations are compared. Returns what doesn't match."""
    try:
        other = {"XAU": lambda: _yahoo_hourly("GC=F"), "BTC": lambda: _closed(_coinbase("BTC", 120))}[sym]()
    except KeyError:
        return []
    except Exception as e:  # noqa: BLE001
        log(f"{sym}: second source unavailable, not cross-checked ({str(e)[:80]})")
        return []
    last = rows[-1]["t"]
    other = [r for r in other if r["t"] <= last]
    if len(other) < 55 or other[-1]["t"] != last:
        log(f"{sym}: second source has no candle for {last}, not cross-checked")
        return []

    def shape(rs):
        c = [r["c"] for r in rs]
        return {"day change": (c[-1] / c[-2] - 1) * 100, "distance from the 20-day average": (c[-1] / (sum(c[-20:]) / 20) - 1) * 100,
                "distance from the 50-day average": (c[-1] / (sum(c[-50:]) / 50) - 1) * 100}

    a, b, out = shape(rows), shape(other), []
    if abs(rows[-1]["c"] / other[-1]["c"] - 1) > 0.025:
        out.append(f"close {rows[-1]['c']:.2f} vs {other[-1]['c']:.2f}")
    for k, tol in (("day change", 0.9), ("distance from the 20-day average", 1.2), ("distance from the 50-day average", 1.7)):
        if abs(a[k] - b[k]) > tol:
            out.append(f"{k} {a[k]:+.1f}% vs {b[k]:+.1f}%")
    log(f"{sym}: " + (f"DATA CHECK FAILED against the second source: {'; '.join(out)}" if out else
                      f"data check passed (20-day {a['distance from the 20-day average']:+.1f}% vs {b['distance from the 20-day average']:+.1f}%, "
                      f"50-day {a['distance from the 50-day average']:+.1f}% vs {b['distance from the 50-day average']:+.1f}%)"))
    return out
