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
        r = _get("https://api.twelvedata.com/time_series",
                 params={"symbol": symbol, "interval": "1day", "outputsize": min(days, 5000), "apikey": key,
                         "timezone": "UTC"}).json()
        if r.get("status") == "ok" or "minute" not in str(r.get("message", "")) or attempt:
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
SPOT = {"XAU": ("XAU/USD", "xauusd", "GC=F"), "XAG": ("XAG/USD", "xagusd", "SI=F"), "EUR": ("EUR/USD", "eurusd", "EURUSD=X")}


def _weekdays(rows: list[dict]) -> list[dict]:
    """Metals and currencies are charted Monday to Friday. Twelve Data started sending weekend candles for gold in October
    2026, which bent every average and even flipped the MACD (checked against TradingView, 22 Dec 2026)."""
    return [r for r in rows if dt.date.fromisoformat(r["t"]).isoweekday() <= 5]


def candles(asset: dict, days: int = 400) -> tuple[list[dict], str]:
    """(closed daily candles, source name). Raises if every source fails."""
    sym, kind = asset["symbol"], asset.get("kind", "crypto")
    if kind == "crypto":
        tries = [("Twelve Data", lambda: _twelvedata(f"{sym}/USD", days)),
                 ("Coinbase", lambda: _coinbase(sym, days)),
                 ("Kraken", lambda: _kraken(sym, days)),
                 ("CoinGecko", lambda: _coingecko(asset.get("coingecko_id", sym.lower()), days))]
    else:      # gold, silver, euro/dollar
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
