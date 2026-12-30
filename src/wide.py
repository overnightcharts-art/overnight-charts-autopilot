"""Landscape (1920x1080) scenes for the long-form YouTube videos: chart on the left, the key points of the chapter
building up on the right, a price ticker on top and a chapter bar at the bottom. Same data and look as the Shorts."""
from __future__ import annotations

import math
import re
import os
import subprocess
import textwrap
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import covers
from .analysis import money
from .common import log
from .render import (ACCENT, BLUE, DIM, DOWN, GOLD_C, GRID, PINK, TXT, UP, YEL, Canvas, _ma, ease, fit, font)

W, H = 1920, 1080
P = (40, 156, 1352, 900)                 # chart panel
S = (1384, 156, 1880, 900)               # key points panel
CARD, CARD2, EDGE = (17, 24, 41), (24, 33, 55), (40, 52, 78)
GREY = (148, 163, 184)
ORANGE = (251, 146, 60)
ACC = dict(ACCENT, XAG=(192, 200, 214))
KINDS = ("price", "candles", "levels", "averages", "weekly", "rsi", "macd", "fib", "structure", "pattern", "divergence",
         "confluence", "liquidity", "candle", "scorecard", "scenario", "news", "event", "sentiment", "alts", "versus",
         "ratio", "history", "record", "macro", "board", "roadmap", "recap", "intro", "outro")


@lru_cache(None)
def _bg() -> np.ndarray:
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img = (np.array([8, 12, 22], np.float32) * (1 - g) + np.array([13, 19, 34], np.float32) * g).repeat(W, axis=1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img += (np.exp(-(((xx - W * 0.35) / 900) ** 2 + ((yy - 200) / 500) ** 2)) * 12)[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


class C(Canvas):
    def __init__(self, base: np.ndarray | None = None):
        self._a = (_bg() if base is None else base).copy()
        self._img = None

    def box(self, b, fill=CARD, edge=EDGE, r: int = 18, k: float = 1.0):
        x0, y0, x1, y1 = map(int, b)
        if k < 1:
            a = self.a
            under = a[y0:y1 + 1, x0:x1 + 1].copy()
            self.pil().rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill, outline=edge, width=2)
            a = self.a
            a[y0:y1 + 1, x0:x1 + 1] = cv2.addWeighted(a[y0:y1 + 1, x0:x1 + 1], k, under, 1 - k, 0)
            self.a = a
        else:
            self.pil().rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill, outline=edge, width=2)

    def band(self, b, col, alpha: float):
        x0, y0, x1, y1 = map(int, b)
        x0, x1, y0, y1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            return
        a = self.a
        roi = a[y0:y1, x0:x1]
        a[y0:y1, x0:x1] = cv2.addWeighted(np.full_like(roi, col), alpha, roi, 1 - alpha, 0)
        self.a = a

    def poly(self, pts, col, w: int = 4):
        if len(pts) > 1:
            cv2.polylines(self.a, [np.array(pts, np.int32)], False, col, w, cv2.LINE_AA)

    def dash(self, y, x0, x1, col, k: float = 1.0, w: int = 3):
        xe = int(x0 + (x1 - x0) * k)
        a = self.a
        for x in range(int(x0), xe, 26):
            cv2.line(a, (x, int(y)), (min(x + 15, xe), int(y)), col, w, cv2.LINE_AA)


class Ch:
    """A candlestick chart in any box."""
    def __init__(self, rows, n, box, extra=()):
        self.rows, self.box = rows[-n:], box
        self.off, self.n = len(rows) - len(self.rows), len(self.rows)
        lo = min([r["l"] for r in self.rows] + [e for e in extra if e])
        hi = max([r["h"] for r in self.rows] + [e for e in extra if e])
        pad = (hi - lo) * 0.07 or 1
        self.lo, self.hi = lo - pad, hi + pad

    def x(self, i):
        x0, _, x1, _ = self.box
        return int(x0 + (x1 - x0) * (i + 0.5) / self.n)

    def y(self, p):
        _, y0, _, y1 = self.box
        return int(y1 - (p - self.lo) / (self.hi - self.lo) * (y1 - y0))

    def loc(self, i):
        return i - self.off

    def grid(self, c: C, lines=6, dates=True):
        x0, y0, x1, y1 = self.box
        for k in range(lines):
            p = self.lo + (self.hi - self.lo) * (k + 0.5) / lines
            cv2.line(c.a, (x0, self.y(p)), (x1, self.y(p)), GRID, 1, cv2.LINE_AA)
            c.text((x1 + 14, self.y(p)), money(p), font("bold", 22), fill=DIM, anchor="lm")
        if dates:
            import datetime as dt
            for k in range(5):
                i = int((self.n - 1) * (k + 0.5) / 5)
                d = dt.date.fromisoformat(self.rows[i]["t"])
                c.text((self.x(i), y1 + 12), f"{d.day} {d:%b}".upper(), font("bold", 18), fill=(92, 103, 126), anchor="ma")

    def candles(self, c: C, upto=1e9, dim=1.0, last=True):
        a = c.a
        x0, _, x1, _ = self.box
        bw = max(int((x1 - x0) / self.n * 0.62), 2)
        for i, r in enumerate(self.rows):
            if i > upto:
                break
            col = UP if r["c"] >= r["o"] else DOWN
            col = tuple(int(v * dim + 18 * (1 - dim)) for v in col)
            xx = self.x(i)
            cv2.line(a, (xx, self.y(r["h"])), (xx, self.y(r["l"])), col, 2, cv2.LINE_AA)
            ya, yb = sorted((self.y(r["o"]), self.y(r["c"])))
            cv2.rectangle(a, (xx - bw // 2, ya), (xx + bw // 2, max(yb, ya + 2)), col, -1)
        if last and upto >= self.n - 1:
            r = self.rows[-1]
            yy = self.y(r["c"])
            cv2.line(a, (x0, yy), (x1, yy), (92, 103, 128), 1, cv2.LINE_AA)
            cv2.circle(a, (self.x(self.n - 1), yy), 16, (255, 255, 255), 2, cv2.LINE_AA)
            c.pill(x1 + 6, yy - 21, money(r["c"]), font("bold", 24), UP if r["c"] >= r["o"] else DOWN, pad=(9, 7))

    def line(self, c: C, vals, col, upto=1e9, w=4):
        c.poly([(self.x(i), self.y(v)) for i, v in enumerate(vals) if v is not None and i <= upto], col, w)


FULL = (P[0] + 28, P[1] + 116, P[2] - 138, P[3] - 48)
TOP = (P[0] + 28, P[1] + 116, P[2] - 138, P[1] + 470)
SUB = (P[0] + 28, P[1] + 520, P[2] - 138, P[3] - 24)


def _sym(f):
    return {"XAU": "XAU", "XAG": "XAG"}.get(f["symbol"], f["symbol"])


def _head(c: C, title, sub="", right=None):
    c.text((P[0] + 28, P[1] + 8), title, fit("anton", 42, title, 860))
    if sub:
        c.text((P[0] + 28, P[1] + 74), sub, font("bold", 19), fill=DIM)
    if right:
        c.pill(P[2] - 24, P[1] + 22, right[0], font("anton", 32), right[1], anchor="r", pad=(18, 8))


def _tag(c: C, x, y, s, col, used=None, size=22, anchor="l"):
    """A label that moves away from labels already placed."""
    if used is not None:
        for _ in range(8):
            if all(abs(y - q) >= size + 18 for q in used):
                break
            y += size + 18
        used.append(y)
    return c.pill(int(x), int(y), s, font("bold", size), col, anchor=anchor, pad=(11, 7))


# ---------------------------------------------------------------- chart scenes
def s_price(c, t, f, ctx):
    k = ease(t / 1.1)
    acc = ACC.get(_sym(f), BLUE)
    cx = P[0] + 330
    cv2.circle(c.a, (cx, P[1] + 130), 66, acc, -1, cv2.LINE_AA)
    c.text((cx, P[1] + 130), _sym(f)[:4], font("anton", 52), fill=(12, 14, 22), anchor="mm")
    c.text((cx, P[1] + 250), f["asset"].upper(), font("anton", 74), anchor="mm")
    a, b = f["_rows"][-2]["c"], f["_rows"][-1]["c"]
    s = money(a + (b - a) * k)
    c.text((cx, P[1] + 372), s, fit("anton", 124, s, 560), anchor="mm")
    c.pill(cx, P[1] + 462, f"{f['change']}  {f['day'].upper()}", font("bold", 28), UP if f["up"] else DOWN, anchor="c")
    ch = Ch(f["_rows"], 45, (P[0] + 680, P[1] + 60, P[2] - 130, P[1] + 520))
    ch.grid(c, 5)
    ch.candles(c, k * (ch.n - 1))
    items = [("HIGH", f["high"]), ("LOW", f["low"]), ("7 DAYS", f.get("change_7d", "–")), ("30 DAYS", f.get("change_30d", "–")),
             ("RSI 14", str(f.get("rsi", "–")))]
    w = (P[2] - P[0] - 56 - 4 * 18) // 5
    for j, (lab, v) in enumerate(items):
        kk = ease((t - 0.4 - 0.12 * j) / 0.4)
        if kk <= 0:
            continue
        x = P[0] + 28 + j * (w + 18)
        c.box((x, P[1] + 580, x + w, P[1] + 710), CARD2, EDGE, 16, kk)
        c.text((x + w // 2, P[1] + 612), lab, font("bold", 20), fill=DIM, anchor="mm")
        col = TXT if not v.startswith(("+", "-")) else UP if v.startswith("+") else DOWN
        c.text((x + w // 2, P[1] + 664), v, fit("anton", 46, v, w - 24), fill=col, anchor="mm")


def s_candles(c, t, f, ctx):
    _head(c, f"{f['asset'].upper()}: THE DAILY CHART", "LAST 120 SESSIONS  ·  EACH CANDLE IS ONE DAY", (f["change"], UP if f["up"] else DOWN))
    ch = Ch(f["_rows"], 120, FULL)
    ch.grid(c)
    ch.candles(c, ease(t / 1.4) * (ch.n - 1))


def s_levels(c, t, f, ctx):
    lv = f["_levels"]
    _head(c, f"{f['asset'].upper()}: SUPPORT AND RESISTANCE", "WHERE PRICE HAS TURNED BEFORE")
    ch = Ch(f["_rows"], 120, FULL, lv["support"] + lv["resistance"])
    ch.grid(c)
    ch.candles(c, dim=0.8)
    used = []
    for j, (p, col, lab) in enumerate([(p, DOWN, "RESISTANCE") for p in reversed(lv["resistance"])] + [(p, UP, "SUPPORT") for p in lv["support"]]):
        k = ease((t - 0.2 - 0.25 * j) / 0.6)
        if k > 0:
            c.dash(ch.y(p), FULL[0], FULL[2], col, k)
        if k > 0.7:
            _tag(c, FULL[0] + 10, ch.y(p) - 40, f"{lab} {money(p)}", col, used)


def s_averages(c, t, f, ctx):
    n = 160
    cols = ((20, BLUE), (50, YEL), (200, PINK))
    mas = {m: _ma(f["_rows"], m, min(n, len(f["_rows"]))) for m, _ in cols}
    vals = [v for m in mas.values() for v in m if v]
    _head(c, f"{f['asset'].upper()}: THE TREND", "20, 50 AND 200-DAY AVERAGES")
    ch = Ch(f["_rows"], n, FULL, [min(vals), max(vals)] if vals else [])
    ch.grid(c)
    ch.candles(c, dim=0.55)
    k = ease((t - 0.2) / 1.4)
    for j, (m, col) in enumerate(cols):
        ch.line(c, mas[m], col, k * (ch.n - 1), 5)
        c.pill(P[2] - 24 - (2 - j) * 212, P[1] + 26, f"{m}D {f['ma'].get(f'{m}-day average', '')}", font("bold", 20), col, anchor="r", pad=(11, 7))


def s_weekly(c, t, f, ctx):
    from .analysis import _last_days, weekly
    wk = weekly(f.get("_long") or f["_rows"])
    _head(c, f"{f['asset'].upper()}: THE BIGGER PICTURE", "WEEKLY CANDLES  ·  LAST TWO YEARS")
    ch = Ch(wk, 104, FULL)
    ch.grid(c)
    ch.candles(c, ease(t / 1.5) * (ch.n - 1))
    hi = max(r["h"] for r in _last_days(f["_rows"], 365) + f["_rows"][-1:])
    if ch.lo < hi < ch.hi and t > 1.0:
        c.dash(ch.y(hi), FULL[0], FULL[2], GOLD_C, ease((t - 1.0) / 0.6))
        _tag(c, FULL[0] + 10, ch.y(hi) + 10, f"1-YEAR HIGH {money(hi)}", GOLD_C)


def _subpanel(c, title):
    c.box((SUB[0] - 8, SUB[1] - 34, SUB[2] + 8, SUB[3]), (13, 19, 33), (30, 40, 62), 12)
    c.text((SUB[0] + 8, SUB[1] - 28), title, font("bold", 20), fill=DIM)


def s_rsi(c, t, f, ctx):
    from .setups import rsi_series
    _head(c, f"{f['asset'].upper()}: MOMENTUM (RSI)", "ABOVE 70 = STRETCHED UP  ·  BELOW 30 = STRETCHED DOWN", (f"RSI {f.get('rsi', '')}", PINK))
    ch = Ch(f["_rows"], 120, TOP)
    ch.grid(c, 4, False)
    ch.candles(c, dim=0.8)
    v = rsi_series([r["c"] for r in f["_rows"]])[-ch.n:]
    _subpanel(c, "RSI, 14 DAYS")
    yv = lambda q: int(SUB[3] - 10 - q / 100 * (SUB[3] - SUB[1] - 10))   # noqa: E731
    for lvl, col in ((70, DOWN), (30, UP)):
        c.dash(yv(lvl), SUB[0], SUB[2], col, 1, 2)
        c.text((SUB[2] + 16, yv(lvl)), str(lvl), font("bold", 20), fill=col, anchor="lm")
    k = ease((t - 0.2) / 1.2)
    pts = [(ch.x(i), yv(q)) for i, q in enumerate(v) if q is not None and i <= k * (ch.n - 1)]
    c.poly(pts, PINK, 4)
    if pts and k > 0.97:
        cv2.circle(c.a, pts[-1], 9, TXT, -1, cv2.LINE_AA)


def s_macd(c, t, f, ctx):
    from .analysis import macd_series
    _head(c, f"{f['asset'].upper()}: MOMENTUM (MACD)", "BLUE ABOVE ORANGE = MOMENTUM IMPROVING")
    ch = Ch(f["_rows"], 120, TOP)
    ch.grid(c, 4, False)
    ch.candles(c, dim=0.8)
    ml, sg = macd_series([r["c"] for r in f["_rows"]])
    ml, sg = ml[-ch.n:], sg[-ch.n:]
    _subpanel(c, "MACD 12/26/9")
    m = max(abs(v) for v in ml + sg) * 1.12 or 1
    mid, half = (SUB[1] + SUB[3]) // 2, (SUB[3] - SUB[1]) / 2 - 8
    yv = lambda q: int(mid - q / m * half)   # noqa: E731
    cv2.line(c.a, (SUB[0], mid), (SUB[2], mid), GRID, 1)
    k = ease((t - 0.2) / 1.2) * (ch.n - 1)
    a = c.a
    for i in range(ch.n):
        if i > k:
            break
        h = ml[i] - sg[i]
        col = UP if h >= 0 else DOWN
        if i and abs(h) < abs(ml[i - 1] - sg[i - 1]):
            col = tuple(int(q * 0.55) for q in col)
        cv2.rectangle(a, (ch.x(i) - 3, min(mid, yv(h))), (ch.x(i) + 3, max(mid, yv(h))), col, -1)
    for vals, col in ((ml, BLUE), (sg, ORANGE)):
        c.poly([(ch.x(i), yv(q)) for i, q in enumerate(vals) if i <= k], col, 4)
    up = ml[-1] > sg[-1]
    if t > 1.2:
        c.pill(P[2] - 24, P[1] + 22, "ABOVE SIGNAL" if up else "BELOW SIGNAL", font("anton", 32), UP if up else DOWN, anchor="r", pad=(18, 8))


def s_fib(c, t, f, ctx):
    fb = f["_fib"]
    _head(c, f"{f['asset'].upper()}: FIBONACCI LEVELS", f"RETRACEMENTS OF THE 90-SESSION SWING, {money(fb['high'])} TO {money(fb['low'])}")
    ch = Ch(f["_rows"], 110, FULL, [fb["high"], fb["low"]])
    ch.grid(c)
    ch.candles(c, dim=0.6)
    cols = {0.236: GREY, 0.382: BLUE, 0.5: YEL, 0.618: GOLD_C, 0.786: PINK}
    used = []
    for j, (r, v) in enumerate(sorted(fb["levels"].items(), key=lambda x: -x[1])):
        k = ease((t - 0.2 - 0.15 * j) / 0.6)
        if k > 0:
            c.dash(ch.y(v), FULL[0], FULL[2], cols[r], k)
        if k > 0.7:
            _tag(c, FULL[0] + 10, ch.y(v) - 18, f"{r * 100:.1f}%  {money(v)}", cols[r], used, 20)


def s_structure(c, t, f, ctx):
    su, st = f["_setup"], f["_setup"]["structure"]
    bias = st["bias"].split(":")[0].upper()
    _head(c, f"{f['asset'].upper()}: MARKET STRUCTURE", "HH/HL = HIGHER HIGHS AND LOWS  ·  LH/LL = LOWER HIGHS AND LOWS",
          (bias, UP if bias == "BULLISH" else DOWN if bias == "BEARISH" else GREY))
    ch = Ch(f["_rows"], 90, FULL)
    ch.grid(c)
    ch.candles(c, dim=0.5)
    pts = sorted([q for q in su["swings"] if ch.loc(q["i"]) >= 0], key=lambda q: q["i"])[-10:]
    k = ease((t - 0.2) / 1.4) * max(len(pts) - 1, 1)
    xy = [(ch.x(ch.loc(q["i"])), ch.y(q["p"])) for q in pts]
    for j in range(len(xy) - 1):
        kk = min(max(k - j, 0), 1)
        if kk > 0:
            a, b = xy[j], xy[j + 1]
            cv2.line(c.a, a, (int(a[0] + (b[0] - a[0]) * kk), int(a[1] + (b[1] - a[1]) * kk)), (205, 214, 232), 3, cv2.LINE_AA)
    if t > 1.1:
        for lb in st["labels"]:
            if ch.loc(lb["i"]) >= 0:
                c.pill(ch.x(ch.loc(lb["i"])), ch.y(lb["p"]) + (-50 if lb["kind"] == "H" else 14), lb["label"], font("anton", 26),
                       UP if lb["label"] in ("HH", "HL") else DOWN, anchor="c", pad=(9, 4))
        ev = st.get("event")
        if ev:
            c.dash(ch.y(ev["level"]), FULL[0], FULL[2], YEL)
            _tag(c, FULL[0] + 10, ch.y(ev["level"]) + 8, f"{'CHoCH' if 'CHoCH' in ev['text'] else 'BOS'} {money(ev['level'])}", YEL)


def s_pattern(c, t, f, ctx):
    pt = f["_setup"]["pattern"]
    pat = pt.get("pattern")
    name = (pat["name"] if pat else "trendlines").upper()
    d = (pat or {}).get("dir")
    _head(c, f"{f['asset'].upper()}: {name}", "DRAWN FROM THE LAST CONFIRMED SWING POINTS")
    ch = Ch(f["_rows"], 90, FULL, [ln["now"] for ln in pt["lines"]] + ([pat["neck"]] if pat and pat.get("neck") else []))
    ch.grid(c)
    ch.candles(c, dim=0.65)
    k = ease((t - 0.2) / 1.0)
    for ln in pt["lines"]:
        ia, ib = ch.loc(ln["a"]["i"]), ch.loc(ln["b"]["i"])
        if ia < 0:
            continue
        col = UP if ln["name"] == "support" else DOWN
        m = (ln["b"]["p"] - ln["a"]["p"]) / max(ib - ia, 1)
        x0, y0 = ch.x(ia), ch.y(ln["a"]["p"])
        x1, y1 = ch.x(ch.n - 1), ch.y(ln["a"]["p"] + m * (ch.n - 1 - ia))
        cv2.line(c.a, (x0, y0), (int(x0 + (x1 - x0) * k), int(y0 + (y1 - y0) * k)), col, 5, cv2.LINE_AA)
        for q in (ln["a"], ln["b"]):
            cv2.circle(c.a, (ch.x(ch.loc(q["i"])), ch.y(q["p"])), 9, col, -1, cv2.LINE_AA)
    if pat and pat.get("neck") and t > 0.8:
        c.dash(ch.y(pat["neck"]), FULL[0], FULL[2], YEL, ease((t - 0.8) / 0.6))
        _tag(c, FULL[0] + 10, ch.y(pat["neck"]) + 8, f"NECKLINE {money(pat['neck'])}", YEL)
        for q in pat.get("pts", []):
            if ch.loc(q["i"]) >= 0:
                cv2.circle(c.a, (ch.x(ch.loc(q["i"])), ch.y(q["p"])), 22, YEL, 3, cv2.LINE_AA)


def s_divergence(c, t, f, ctx):
    from .analysis import macd_series
    d = sorted(f["_setup"]["div"], key=lambda x: x["ind"] != "RSI")[0]
    col = UP if d["dir"] == "up" else DOWN
    _head(c, f"{f['asset'].upper()}: {'BULLISH' if d['dir'] == 'up' else 'BEARISH'} DIVERGENCE", f"PRICE AND {d['ind']} DISAGREE")
    ch = Ch(f["_rows"], 80, TOP)
    ch.grid(c, 4, False)
    ch.candles(c, dim=0.75)
    ser = f["_setup"]["rsi"] if d["ind"] == "RSI" else [a - b for a, b in zip(*macd_series([r["c"] for r in f["_rows"]]))]
    ser = ser[-ch.n:]
    good = [v for v in ser if v is not None]
    lo, hi = min(good), max(good)
    _subpanel(c, "RSI, 14 DAYS" if d["ind"] == "RSI" else "MACD HISTOGRAM")
    yv = lambda q: int(SUB[3] - 14 - (q - lo) / ((hi - lo) or 1) * (SUB[3] - SUB[1] - 26))   # noqa: E731
    c.poly([(ch.x(i), yv(v)) for i, v in enumerate(ser) if v is not None], PINK, 4)
    ia, ib = ch.loc(d["a"]["i"]), ch.loc(d["b"]["i"])
    k = ease((t - 0.4) / 0.9)
    if ia >= 0:
        for (p0, p1) in (((ch.x(ia), ch.y(d["a"]["p"])), (ch.x(ib), ch.y(d["b"]["p"]))), ((ch.x(ia), yv(ser[ia])), (ch.x(ib), yv(ser[ib])))):
            cv2.line(c.a, p0, (int(p0[0] + (p1[0] - p0[0]) * k), int(p0[1] + (p1[1] - p0[1]) * k)), col, 6, cv2.LINE_AA)


def s_confluence(c, t, f, ctx):
    z = f["_setup"]["zones"]
    _head(c, f"{f['asset'].upper()}: WHERE LEVELS STACK UP", "MORE INDEPENDENT REASONS AT ONE PRICE = A STRONGER ZONE")
    ch = Ch(f["_rows"], 90, FULL, [q["lo"] for q in z] + [q["hi"] for q in z])
    ch.grid(c)
    ch.candles(c, dim=0.65)
    used = []
    for j, q in enumerate(sorted(z, key=lambda q: -q["mid"])):
        k = ease((t - 0.2 - 0.3 * j) / 0.6)
        if k <= 0:
            continue
        col = UP if q["side"] == "support" else DOWN if q["side"] == "resistance" else YEL
        ya, yb = ch.y(q["hi"]), ch.y(q["lo"])
        if yb - ya < 12:
            ya, yb = (ya + yb) // 2 - 6, (ya + yb) // 2 + 6
        c.band((FULL[0], ya, FULL[0] + (FULL[2] - FULL[0]) * k, yb), col, 0.3)
        if k > 0.8:
            s = f"{money(q['lo'])}–{money(q['hi'])}: " + ", ".join(q["names"][:3]).upper() + (" +" + str(len(q["names"]) - 3) if len(q["names"]) > 3 else "")
            _tag(c, FULL[0] + 10, ya - 40, s, col, used, 20)


def s_liquidity(c, t, f, ctx):
    su = f["_setup"]
    gaps, sp = su["fvg"], su["sweep"]
    _head(c, f"{f['asset'].upper()}: {'LIQUIDITY SWEEP' if sp else 'FAIR VALUE GAPS'}",
          "A WICK THROUGH A LEVEL THAT CLOSES BACK INSIDE" if sp else "PRICE MOVED SO FAST IT LEFT A GAP IN TRADING")
    ch = Ch(f["_rows"], 60, FULL, [g["lo"] for g in gaps] + [g["hi"] for g in gaps] + ([sp["level"]] if sp else []))
    ch.grid(c)
    ch.candles(c, dim=0.8)
    k, used = ease((t - 0.3) / 0.8), []
    for g in gaps:
        x = ch.x(max(ch.loc(g["i"]), 0))
        c.band((x, ch.y(g["hi"]), x + (FULL[2] - x) * k, max(ch.y(g["lo"]), ch.y(g["hi"]) + 8)), PINK, 0.35)
        if k > 0.8:
            _tag(c, min(x, FULL[2] - 330), ch.y(g["hi"]) - 40, f"GAP {money(g['lo'])}–{money(g['hi'])}", PINK, used, 20)
    if sp and k > 0.4:
        c.dash(ch.y(sp["level"]), FULL[0], FULL[2], YEL)
        r = f["_rows"][-1]
        cv2.circle(c.a, (ch.x(ch.n - 1), ch.y(r["l"] if sp["dir"] == "up" else r["h"])), 24, YEL, 4, cv2.LINE_AA)
        _tag(c, FULL[0] + 10, ch.y(sp["level"]) + 8, f"SWEPT {money(sp['level'])}", YEL, used)


def s_candle(c, t, f, ctx):
    cs = f["_setup"]["candle"]
    col = UP if cs["dir"] == "up" else DOWN if cs["dir"] == "down" else YEL
    _head(c, f"{f['asset'].upper()}: {cs['name'].upper()}", "THE LAST 12 SESSIONS UP CLOSE")
    ch = Ch(f["_rows"], 12, FULL)
    ch.grid(c)
    ch.candles(c)
    r, xx = f["_rows"][-1], ch.x(ch.n - 1)
    if t > 0.3:
        cv2.rectangle(c.a, (xx - 44, ch.y(r["h"]) - 14), (xx + 44, ch.y(r["l"]) + 14), col, 5, cv2.LINE_AA)


def s_scorecard(c, t, f, ctx):
    bull, bear = f["_setup"]["bull"], f["_setup"]["bear"]
    _head(c, f"{f['asset'].upper()}: SIGNAL SCORECARD", "WHAT EACH SIGNAL ON THE CHART SAYS RIGHT NOW")
    x0, x1, y = P[0] + 40, P[2] - 40, P[1] + 120
    k, tot = ease((t - 0.1) / 1.1), max(len(bull) + len(bear), 1)
    c.box((x0, y, x1, y + 54), CARD2, EDGE, 10)
    a = c.a
    cv2.rectangle(a, (x0 + 3, y + 3), (int(x0 + 3 + (x1 - x0 - 6) * len(bull) / tot * k), y + 51), UP, -1)
    cv2.rectangle(a, (int(x1 - 3 - (x1 - x0 - 6) * len(bear) / tot * k), y + 3), (x1 - 3, y + 51), DOWN, -1)
    c.text((x0, y + 78), f"{len(bull)} BULLISH", font("anton", 48), fill=UP)
    c.text(((x0 + x1) // 2 + 20, y + 78), f"{len(bear)} BEARISH", font("anton", 48), fill=DOWN)
    for col_i, (items, col) in enumerate(((bull, UP), (bear, DOWN))):
        for j, nm in enumerate(items[:7]):
            kk = ease((t - 0.5 - 0.1 * j) / 0.35)
            if kk <= 0:
                continue
            xx, yy = (x0 if col_i == 0 else (x0 + x1) // 2 + 20), y + 165 + j * 58
            cv2.circle(c.a, (xx + 14, yy + 18), 10, col, -1, cv2.LINE_AA)
            lab = nm.upper().replace("PRICE VS ", "ABOVE THE " if col_i == 0 else "BELOW THE ")
            c.text((xx + 40, yy), lab, fit("bold", 28, lab, (x1 - x0) // 2 - 90))


def s_scenario(c, t, f, ctx):
    lv = f["_levels"]
    _head(c, f"{f['asset'].upper()}: THE TWO SCENARIOS", "CONDITIONS TO WATCH, NOT PREDICTIONS")
    ch = Ch(f["_rows"], 50, (P[0] + 28, P[1] + 122, P[0] + 640, P[3] - 60), lv["resistance"][:1] + lv["support"][:1])
    ch.grid(c, 4, False)
    ch.candles(c, dim=0.8, last=False)
    for j, (nm, col, cond, arr, tail) in enumerate((("BULL CASE", UP, "A DAILY CLOSE ABOVE", lv["resistance"], "NEXT LEVEL ABOVE"),
                                                    ("BEAR CASE", DOWN, "A DAILY CLOSE BELOW", lv["support"], "NEXT LEVEL BELOW"))):
        k = ease((t - 0.2 - 0.5 * j) / 0.5)
        if k <= 0 or not arr:
            continue
        c.dash(ch.y(arr[0]), ch.box[0], ch.box[2], col, k)
        x, y = P[0] + 800, P[1] + 122 + j * 300
        c.box((x, y, P[2] - 28, y + 270), CARD2, EDGE, 18, k)
        cv2.rectangle(c.a, (x, y + 14), (x + 10, y + 256), col, -1)
        c.text((x + 40, y + 22), nm, font("anton", 40), fill=col)
        c.text((x + 40, y + 84), cond, font("bold", 24), fill=DIM)
        c.text((x + 40, y + 118), money(arr[0]), font("anton", 72))
        c.text((x + 40, y + 222), f"{tail}: {money(arr[1])}" if len(arr) > 1 else "NO CLOSE LEVEL BEYOND IT", font("bold", 22), fill=DIM)


def s_news(c, t, f, ctx):
    hs = ctx.get("headlines") or []
    _head(c, "THE NEWS BEHIND THE MOVE", "HEADLINES FROM THE LAST 36 HOURS")
    main = ctx.get("headline") or (hs[0] if hs else None)
    if not main:
        return s_candles(c, t, f, ctx)
    rest = [h for h in hs if h is not main][:2]
    k = ease(t / 0.5)
    lines = textwrap.wrap(main["title"], 46)[:4]
    b = (P[0] + 28, P[1] + 122, P[2] - 28, P[1] + 122 + 100 + 66 * len(lines))
    c.box(b, CARD2, EDGE, 18, k)
    cv2.rectangle(c.a, (b[0], b[1] + 14), (b[0] + 10, b[3] - 14), ORANGE, -1)
    c.text((b[0] + 40, b[1] + 26), f"{main['source'].upper()}  ·  {main['time']:%d %b %H:%M} UTC", font("bold", 22), fill=ORANGE)
    for j, ln in enumerate(lines):
        c.text((b[0] + 40, b[1] + 70 + j * 66), ln, font("bold", 46))
    y = b[3] + 28
    for j, h in enumerate(rest):
        kk = ease((t - 0.8 - 0.4 * j) / 0.5)
        ls = textwrap.wrap(h["title"], 78)[:2]
        hh = 66 + 36 * len(ls)
        if kk > 0 and y + hh < P[3] - 10:
            c.box((b[0], y, b[2], y + hh), CARD2, EDGE, 14, kk)
            c.text((b[0] + 30, y + 16), f"{h['source'].upper()}  ·  {h['time']:%d %b}", font("bold", 18), fill=DIM)
            for q, ln in enumerate(ls):
                c.text((b[0] + 30, y + 44 + q * 36), ln, font("bold", 27))
        y += hh + 18


HOT_DATA = re.compile(r"\b(pce|cpi|ppi|non-?farm|gdp|retail sales|ism|average hourly earnings)\b", re.I)   # higher = usually higher yields


def s_event(c, t, f, ctx):
    _head(c, "COMING UP", "HIGH-IMPACT US RELEASES  ·  TIMES IN UTC")
    evs = (ctx.get("events") or [])[:5]
    if len(evs) <= 3 and evs and HOT_DATA.search(evs[0]["title"]):     # room left: what a surprise usually does
        mid = (P[0] + P[2]) // 2
        for j, (x0, x1, head, col, rows) in enumerate((
                (P[0] + 28, mid - 10, "HIGHER THAN FORECAST", DOWN, (("YIELDS", 1), ("DOLLAR", 1), ("GOLD", 0), ("BITCOIN", 0))),
                (mid + 10, P[2] - 28, "LOWER THAN FORECAST", UP, (("YIELDS", 0), ("DOLLAR", 0), ("GOLD", 1), ("BITCOIN", 1))))):
            k = ease((t - 0.9 - 0.25 * j) / 0.5)
            if k <= 0:
                continue
            y0, y1 = P[3] - 236, P[3] - 28
            c.box((x0, y0, x1, y1), CARD2, EDGE, 16, k)
            c.text((x0 + 30, y0 + 20), head, font("anton", 34), fill=col)
            c.text((x0 + 30, y0 + 68), "WHAT USUALLY HAPPENS FIRST, NOT A PREDICTION", font("bold", 16), fill=DIM)
            for q, (n, up) in enumerate(rows):
                cx = x0 + 30 + q * ((x1 - x0 - 60) // 4)
                c.text((cx, y0 + 104), n, font("bold", 22), fill=TXT)
                tri = [(cx + 2, y0 + 176), (cx + 38, y0 + 176), (cx + 20, y0 + 146)] if up else [(cx + 2, y0 + 146), (cx + 38, y0 + 146), (cx + 20, y0 + 176)]
                cv2.fillPoly(c.a, [np.array(tri, np.int32)], UP if up else DOWN, cv2.LINE_AA)
    for j, e in enumerate(evs):
        k = ease((t - 0.2 - 0.22 * j) / 0.5)
        if k <= 0:
            continue
        y = P[1] + 122 + j * 122
        c.box((P[0] + 28, y, P[2] - 28, y + 104), CARD2, EDGE, 16, k)
        cv2.rectangle(c.a, (P[0] + 28, y + 12), (P[0] + 38, y + 92), PINK, -1)
        c.text((P[0] + 66, y + 30), f"{e['time']:%A}".upper(), font("anton", 36), fill=PINK)
        c.text((P[0] + 270, y + 16), f"{e['time']:%d %b  %H:%M}".upper(), font("bold", 20), fill=DIM)
        c.text((P[0] + 270, y + 46), e["title"], fit("anton", 38, e["title"], 620))
        fc = "  ".join(x for x in (f"FORECAST {e['forecast']}" if e.get("forecast") else "", f"PREVIOUS {e['previous']}" if e.get("previous") else "") if x)
        if fc:
            c.text((P[2] - 54, y + 54), fc, font("bold", 22), fill=TXT, anchor="rm")


def s_sentiment(c, t, f, ctx):
    fg = ctx.get("fng")
    if not fg:
        return s_candles(c, t, f, ctx)
    _head(c, "CRYPTO FEAR & GREED INDEX", "0 = EXTREME FEAR  ·  100 = EXTREME GREED  ·  SOURCE: ALTERNATIVE.ME")
    cx, cy, R = P[0] + 460, P[1] + 520, 330
    for j, col in enumerate((DOWN, ORANGE, GREY, (163, 230, 53), UP)):
        cv2.ellipse(c.a, (cx, cy), (R, R), 0, 180 + 36 * j + 1, 180 + 36 * (j + 1) - 1, col, 38, cv2.LINE_AA)
    v = fg["now"]["value"] * ease(t / 1.2)
    a = math.radians(180 + 1.8 * v)
    cv2.line(c.a, (cx, cy), (int(cx + (R - 60) * math.cos(a)), int(cy + (R - 60) * math.sin(a))), TXT, 11, cv2.LINE_AA)
    cv2.circle(c.a, (cx, cy), 22, TXT, -1, cv2.LINE_AA)
    c.text((cx, cy + 95), str(round(v)), font("anton", 110), anchor="mm")
    c.text((cx, cy + 182), fg["now"]["label"].upper(), font("bold", 32), fill=DIM, anchor="mm")
    for j, (key, lab) in enumerate((("now", "NOW"), ("week", "A WEEK AGO"), ("month", "A MONTH AGO"))):
        o = fg.get(key)
        k = ease((t - 0.5 - 0.3 * j) / 0.5)
        if o and k > 0:
            y = P[1] + 150 + j * 170
            c.box((P[0] + 930, y, P[2] - 28, y + 146), CARD2, EDGE, 16, k)
            c.text((P[0] + 960, y + 22), lab, font("bold", 22), fill=DIM)
            c.text((P[0] + 960, y + 56), str(o["value"]), font("anton", 60))
            c.text((P[0] + 1060, y + 90), o["label"].upper(), font("bold", 24), fill=DIM, anchor="lm")


def s_alts(c, t, f, ctx):
    fs = [ctx["facts"][k] for k in ("ETH", "SOL", "XRP") if k in ctx["facts"]]
    _head(c, "THE ALTCOINS", "LAST 60 DAYS  ·  R = NEAREST RESISTANCE, S = NEAREST SUPPORT")
    w = (P[2] - P[0] - 56 - 36) // 3
    for j, a in enumerate(fs):
        k = ease((t - 0.15 - 0.25 * j) / 0.5)
        if k <= 0:
            continue
        x, y = P[0] + 28 + j * (w + 18), P[1] + 122
        c.box((x, y, x + w, P[3] - 30), CARD2, EDGE, 18, k)
        cv2.circle(c.a, (x + 56, y + 60), 34, ACC.get(a["symbol"], BLUE), -1, cv2.LINE_AA)
        c.text((x + 56, y + 60), a["symbol"], font("anton", 26), fill=(12, 14, 22), anchor="mm")
        c.text((x + 106, y + 22), a["asset"].upper(), fit("anton", 38, a["asset"].upper(), w - 130))
        c.text((x + 106, y + 72), a["close"], font("bold", 24), fill=DIM)
        ch = Ch(a["_rows"], 60, (x + 18, y + 135, x + w - 18, y + 430))
        ch.candles(c, last=False)
        c.pill(x + 24, y + 456, a["change"], font("anton", 36), UP if a["up"] else DOWN, pad=(14, 7))
        lv = a["_levels"]
        if lv["resistance"]:
            c.text((x + w - 24, y + 452), f"R {money(lv['resistance'][0])}", font("bold", 24), fill=DOWN, anchor="ra")
        if lv["support"]:
            c.text((x + w - 24, y + 490), f"S {money(lv['support'][0])}", font("bold", 24), fill=UP, anchor="ra")
        c.text((x + 24, y + 546), f"30 DAYS {a.get('change_30d', '–')}   RSI {a.get('rsi', '–')}", font("bold", 21), fill=DIM)


def _two_lines(c, t, days, series, box, fmt="{:.0f}"):
    allv = [v for s, _, _ in series for v in s]
    lo, hi = min(allv), max(allv)
    pad = (hi - lo) * 0.1 or 1
    lo, hi = lo - pad, hi + pad
    x0, y0, x1, y1 = box
    yv = lambda v: int(y1 - (v - lo) / (hi - lo) * (y1 - y0))   # noqa: E731
    for k in range(6):
        v = lo + (hi - lo) * (k + 0.5) / 6
        cv2.line(c.a, (x0, yv(v)), (x1, yv(v)), GRID, 1, cv2.LINE_AA)
        c.text((x1 + 14, yv(v)), fmt.format(v), font("bold", 22), fill=DIM, anchor="lm")
    n, k = len(days), ease((t - 0.1) / 1.5)
    for s, col, _ in series:
        c.poly([(int(x0 + (x1 - x0) * i / (n - 1)), yv(v)) for i, v in enumerate(s) if i <= k * (n - 1)], col, 5)
    y = -99
    for s, col, lab in sorted(series, key=lambda x: -x[0][-1]):     # labels last, never on top of each other
        if k > 0.97 and lab:
            y = max(yv(s[-1]) - 44, y + 42)
            c.pill(x1 - 8, y, lab, font("bold", 22), col, anchor="r", pad=(11, 7))
    import datetime as dt
    for q in range(5):
        i = int((n - 1) * (q + 0.5) / 5)
        d = dt.date.fromisoformat(days[i])
        c.text((int(x0 + (x1 - x0) * i / (n - 1)), y1 + 12), f"{d.day} {d:%b} {d:%y}".upper(), font("bold", 18), fill=(92, 103, 126), anchor="ma")
    return yv


def s_versus(c, t, f, ctx):
    fs = ctx["facts"]
    pairs = [("XAU", "GOLD", GOLD_C), ("XAG", "SILVER", ACC["XAG"]), ("BTC", "BITCOIN", ORANGE)]
    from .analysis import rebased
    days, ser = rebased({k: fs[k]["_rows"] for k, _, _ in pairs if k in fs})
    _head(c, "GOLD VS SILVER VS BITCOIN", "LAST 30 DAYS, ALL STARTING AT 100")
    _two_lines(c, t, days, [(ser[k], col, f"{nm} {fs[k].get('change_30d') or f'{ser[k][-1] - 100:+.1f}%'}") for k, nm, col in pairs if k in ser], FULL)


def s_ratio(c, t, f, ctx):
    r = ctx.get("ratio")
    if not r:
        return s_versus(c, t, f, ctx)
    _head(c, "THE GOLD / SILVER RATIO", "OUNCES OF SILVER NEEDED TO BUY ONE OUNCE OF GOLD  ·  LAST TWO YEARS", (f"{r['now']:.1f}", GOLD_C))
    yv = _two_lines(c, t, r["days"], [(r["v"], GOLD_C, "")], FULL)
    if t > 1.2 and FULL[1] < yv(r["avg"]) < FULL[3]:
        c.dash(yv(r["avg"]), FULL[0], FULL[2], GREY)
        _tag(c, FULL[0] + 10, yv(r["avg"]) + 8, f"AVERAGE SINCE {r['since']}: {r['avg']:.1f}", GREY)


def s_history(c, t, f, ctx):
    h = (ctx.get("history") or {}).get(_sym(f)) or next(iter((ctx.get("history") or {}).values()), None)
    if not h:
        return s_weekly(c, t, f, ctx)
    hz = max(h["h"])
    d = h["h"][hz]
    _head(c, f"HISTORY CHECK: {h['name'].upper()}", f"{h['cases']} SIMILAR DAYS SINCE {h['since']}  ·  WHAT HAPPENED {hz} TRADING DAYS LATER")
    fw = sorted(d["fw"])
    x0, y0, x1, y1 = P[0] + 40, P[1] + 120, P[2] - 330, P[3] - 90
    m = max(abs(fw[0]), abs(fw[-1])) or 1
    mid = (y0 + y1) // 2
    cv2.line(c.a, (x0, mid), (x1, mid), (92, 103, 126), 2)
    n, k, a = len(fw), ease((t - 0.1) / 1.6), c.a
    bw = max(int((x1 - x0) / n * 0.75), 1)
    for i, v in enumerate(fw):
        if i > k * n:
            break
        x = int(x0 + (x1 - x0) * (i + 0.5) / n)
        yy = int(mid - v / m * (y1 - y0) / 2)
        cv2.rectangle(a, (x - bw // 2, min(mid, yy)), (x + bw // 2, max(mid, yy)), UP if v > 0 else DOWN, -1)
    c.text((x0, y1 + 16), "EACH BAR IS ONE PAST CASE, WORST TO BEST", font("bold", 19), fill=DIM)
    for j, (lab, v, col) in enumerate(((f"HIGHER AFTER {hz} DAYS", f"{d['share']:.0f}%", UP if d["share"] > d["base"] + 6 else DOWN if d["share"] < d["base"] - 6 else TXT), ("ANY RANDOM DAY", f"{d['base']:.0f}%", GREY),
                                       ("MIDDLE OUTCOME", f"{d['median']:+.1f}%", TXT))):
        kk = ease((t - 0.8 - 0.35 * j) / 0.5)
        if kk > 0:
            y = P[1] + 120 + j * 186
            c.box((P[2] - 296, y, P[2] - 24, y + 164), CARD2, EDGE, 16, kk)
            c.text((P[2] - 160, y + 36), lab, fit("bold", 20, lab, 250), fill=DIM, anchor="mm")
            c.text((P[2] - 160, y + 100), v, font("anton", 64), fill=col, anchor="mm")


def s_record(c, t, f, ctx):
    r = (ctx.get("record") or {}).get(_sym(f)) or next(iter((ctx.get("record") or {}).values()), None)
    if not r:
        return s_levels(c, t, f, ctx)
    _head(c, f"DO THESE LEVELS HOLD? {r['name'].upper()}", f"OUR LEVEL METHOD, TESTED ON THE LAST {r['sessions']} SESSIONS")
    for j, (k_, lab, col) in enumerate((("support", "NEAREST SUPPORT", UP), ("resistance", "NEAREST RESISTANCE", DOWN))):
        tested, held = r["rec"][k_]
        k = ease((t - 0.2 - 0.4 * j) / 0.6)
        if k <= 0 or not tested:
            continue
        y = P[1] + 130 + j * 290
        c.box((P[0] + 28, y, P[2] - 28, y + 260), CARD2, EDGE, 18, k)
        c.text((P[0] + 64, y + 26), lab, font("anton", 40), fill=col)
        c.text((P[0] + 64, y + 86), f"TOUCHED ON {tested} DAYS  ·  HELD ON {held}", font("bold", 26), fill=DIM)
        bx0, bx1, by = P[0] + 64, P[2] - 320, y + 150
        cv2.rectangle(c.a, (bx0, by), (bx1, by + 50), (40, 50, 74), -1)
        cv2.rectangle(c.a, (bx0, by), (int(bx0 + (bx1 - bx0) * held / tested * k), by + 50), col, -1)
        c.text((P[2] - 64, y + 140), f"{held / tested * 100 * k:.0f}%", font("anton", 100), anchor="rm")


def s_macro(c, t, f, ctx):
    m = (ctx.get("macro") or {}).get("series") or {}
    if not m:
        return s_versus(c, t, f, ctx)
    _head(c, "WHAT'S DRIVING IT: YIELDS AND THE DOLLAR", "US 10-YEAR TREASURY YIELD AND THE EURO AGAINST THE DOLLAR")
    parts = [(k, lab, col, fm) for k, lab, col, fm in (("y10", "US 10-YEAR YIELD", BLUE, "{:.2f}%"), ("eur", "EURO / DOLLAR (DOWN = STRONGER DOLLAR)", YEL, "{:.3f}"),
                                                       ("real", "US 10-YEAR REAL YIELD", PINK, "{:.2f}%")) if k in m][:2]
    hh = (P[3] - P[1] - 130) // len(parts)
    for j, (k_, lab, col, fm) in enumerate(parts):
        y = P[1] + 122 + j * hh
        c.text((P[0] + 32, y), lab, font("bold", 22), fill=col)
        d, v = [x[0] for x in m[k_]], [x[1] for x in m[k_]]
        _two_lines(c, t, d, [(v, col, fm.format(v[-1]))], (P[0] + 28, y + 40, P[2] - 138, y + hh - 50), fm)


def s_board(c, t, f, ctx):
    _head(c, "THE MARKET BOARD", "DAY CHANGE AT THE LAST CLOSE")
    b = ctx["board"][:7]
    mx = max(abs(float(x["change"].rstrip("%"))) for x in b) or 1
    hh = (P[3] - P[1] - 130) // max(len(b), 1)
    for j, x in enumerate(b):
        y = P[1] + 122 + j * hh
        v = float(x["change"].rstrip("%"))
        cv2.circle(c.a, (P[0] + 74, y + hh // 2), 32, ACC.get(x["sym"], BLUE), -1, cv2.LINE_AA)
        c.text((P[0] + 74, y + hh // 2), x["sym"], font("anton", 24), fill=(12, 14, 22), anchor="mm")
        c.text((P[0] + 126, y + hh // 2), x["name"].upper(), font("anton", 38), anchor="lm")
        c.text((P[0] + 560, y + hh // 2), x["close"], font("bold", 28), fill=DIM, anchor="rm")
        w = int(480 * abs(v) / mx * ease((t - 0.1 * j) / 0.8))
        cv2.rectangle(c.a, (P[0] + 600, y + hh // 2 - 18), (P[0] + 600 + max(w, 4), y + hh // 2 + 18), UP if v >= 0 else DOWN, -1)
        c.text((P[2] - 40, y + hh // 2), x["change"], font("anton", 38), fill=UP if v >= 0 else DOWN, anchor="rm")


def s_roadmap(c, t, f, ctx):
    q = ctx.get("question") or "THE FULL BREAKDOWN"
    lines = textwrap.wrap(q.upper(), 34)[:3]
    c.text((P[0] + 40, P[1] + 30), "THE QUESTION", font("bold", 24), fill=GOLD_C)
    for j, ln in enumerate(lines):
        c.text((P[0] + 40, P[1] + 66 + j * 78), ln, fit("anton", 66, ln, P[2] - P[0] - 90))
    y0 = P[1] + 100 + 78 * len(lines)
    chs = [x for x in ctx.get("chapters", [])][:10]
    rows_ = math.ceil(len(chs) / 2)
    for j, nm in enumerate(chs):
        k = ease((t - 0.3 - 0.12 * j) / 0.4)
        if k <= 0:
            continue
        x = P[0] + 40 + (j // max(rows_, 1)) * 640
        y = y0 + (j % max(rows_, 1)) * 78
        c.box((x, y, x + 610, y + 64), CARD2, EDGE, 14, k)
        c.text((x + 24, y + 32), f"{j + 1}", font("anton", 32), fill=GOLD_C, anchor="lm")
        c.text((x + 70, y + 32), nm.upper(), fit("bold", 25, nm.upper(), 520), anchor="lm")


def s_recap(c, t, f, ctx):
    _head(c, "WHAT TO REMEMBER", "THE LEVELS THAT MATTER NEXT")
    fs = [ctx["facts"][k] for k in ("XAU", "XAG", "BTC") if k in ctx["facts"]]
    hh = (P[3] - P[1] - 140) // max(len(fs), 1)
    for j, a in enumerate(fs):
        k = ease((t - 0.15 - 0.3 * j) / 0.5)
        if k <= 0:
            continue
        y = P[1] + 122 + j * hh
        c.box((P[0] + 28, y, P[2] - 28, y + hh - 18), CARD2, EDGE, 18, k)
        cv2.circle(c.a, (P[0] + 96, y + hh // 2 - 9), 42, ACC.get(_sym(a), BLUE), -1, cv2.LINE_AA)
        c.text((P[0] + 96, y + hh // 2 - 9), _sym(a), font("anton", 32), fill=(12, 14, 22), anchor="mm")
        c.text((P[0] + 164, y + hh // 2 - 52), a["asset"].upper(), font("anton", 44))
        c.text((P[0] + 164, y + hh // 2 + 8), f"{a['close']}  {a['change']}", font("bold", 26), fill=DIM)
        lv = a["_levels"]
        for q, (lab, arr, col) in enumerate((("BELOW", lv["support"], DOWN), ("ABOVE", lv["resistance"], UP))):
            if arr:
                x = P[0] + 560 + q * 370
                c.text((x, y + hh // 2 - 50), lab, font("bold", 22), fill=col)
                c.text((x, y + hh // 2 - 18), money(arr[0]), font("anton", 56))


def s_intro(c, t, f, ctx):
    k = ease(t / 0.6)
    cx = (P[0] + P[2]) // 2
    c.text((cx, P[1] + 200), "DEEP-DIVE MARKET BREAKDOWN", font("bold", 32), fill=DIM, anchor="mm")
    c.text((cx, P[1] + 330 + int(24 * (1 - k))), "OVERNIGHT CHARTS", font("anton", 132), anchor="mm")
    cv2.line(c.a, (int(cx - 420 * k), P[1] + 440), (int(cx + 420 * k), P[1] + 440), GOLD_C, 6, cv2.LINE_AA)
    c.text((cx, P[1] + 500), "GOLD  ·  SILVER  ·  BITCOIN", font("anton", 48), fill=GOLD_C, anchor="mm")
    c.text((cx, P[1] + 580), "EVERY NUMBER IS CALCULATED FROM MARKET DATA  ·  AI NARRATION", font("bold", 22), fill=DIM, anchor="mm")


def s_outro(c, t, f, ctx):
    k = ease(t / 0.6)
    cx = (P[0] + P[2]) // 2
    c.text((cx, P[1] + 170 + int(24 * (1 - k))), "WHICH MARKET NEXT?", font("anton", 120), anchor="mm")
    c.pill(cx, P[1] + 270, "TELL US IN THE COMMENTS", font("anton", 46), GOLD_C, anchor="c", pad=(34, 14))
    c.text((cx, P[1] + 450), "SUBSCRIBE FOR THE NEXT BREAKDOWN", font("anton", 54), fill=TXT, anchor="mm")
    c.text((cx, P[1] + 530), "GOLD, SILVER AND BITCOIN  ·  EVERY WEEKDAY", font("bold", 28), fill=DIM, anchor="mm")
    c.text((cx, P[1] + 640), "INFORMATION ONLY, NOT FINANCIAL ADVICE", font("bold", 24), fill=DIM, anchor="mm")


FUNCS = {k: globals()[f"s_{k}"] for k in KINDS}


def ok(kind: str, f: dict, ctx: dict) -> bool:
    """Whether the scene has the data it needs (the script writer only sees scenes that do)."""
    su = f.get("_setup") or {}
    pt = su.get("pattern") or {}
    return {"structure": bool((su.get("structure") or {}).get("labels")), "pattern": bool(pt.get("lines") or pt.get("pattern")),
            "divergence": bool(su.get("div")), "confluence": bool(su.get("zones")), "liquidity": bool(su.get("fvg") or su.get("sweep")),
            "candle": bool(su.get("candle")), "scorecard": bool(su.get("bull") or su.get("bear")), "fib": bool(f.get("_fib")),
            "news": bool(ctx.get("headlines")), "event": bool(ctx.get("events")), "sentiment": bool(ctx.get("fng")),
            "alts": any(k in ctx["facts"] for k in ("ETH", "SOL", "XRP")), "ratio": bool(ctx.get("ratio")),
            "versus": "XAU" in ctx["facts"] and "BTC" in ctx["facts"], "history": _sym(f) in (ctx.get("history") or {}),
            "record": _sym(f) in (ctx.get("record") or {}), "macro": bool((ctx.get("macro") or {}).get("series")),
            "scenario": bool(f["_levels"]["support"] and f["_levels"]["resistance"])}.get(kind, kind in KINDS)


# ---------------------------------------------------------------- frame around the scenes
def chrome(ctx: dict, chapter: str) -> np.ndarray:
    """Everything that stays still during a scene: top bar, ticker, empty panels, footer."""
    c = C()
    cv2.circle(c.a, (72, 42), 24, GOLD_C, -1, cv2.LINE_AA)
    cv2.circle(c.a, (83, 35), 21, (10, 15, 27), -1, cv2.LINE_AA)
    c.text((112, 42), "OVERNIGHT CHARTS", font("anton", 34), anchor="lm")
    x = 112 + font("anton", 34).getlength("OVERNIGHT CHARTS") + 26
    cv2.line(c.a, (int(x), 24), (int(x), 60), EDGE, 3)
    c.text((x + 26, 42), chapter.upper(), fit("bold", 26, chapter.upper(), 900), fill=GOLD_C, anchor="lm")
    c.text((W - 40, 42), ctx["day"].upper(), font("bold", 24), fill=DIM, anchor="rm")
    x = 40
    for b in ctx["ticker"]:
        s, v = f"{b['name'].upper()}  {b['close']}", b["change"]
        w1, w2 = font("bold", 21).getlength(s), font("bold", 21).getlength(v)
        if x + w1 + w2 + 52 > W - 40:
            break
        c.box((x, 88, x + w1 + w2 + 50, 138), CARD, EDGE, 12)
        c.text((x + 18, 113), s, font("bold", 21), anchor="lm")
        c.text((x + 32 + w1, 113), v, font("bold", 21), fill=UP if v.startswith("+") else DOWN, anchor="lm")
        x += w1 + w2 + 64
    c.box(P)
    c.box(S)
    c.text((S[0] + 28, S[1] + 22), "KEY POINTS", font("anton", 32), fill=GOLD_C)
    cv2.line(c.a, (S[0] + 28, S[1] + 74), (S[2] - 28, S[1] + 74), EDGE, 2)
    c.text((W // 2, 1040), ctx["foot"], font("reg", 19), fill=(108, 119, 141), anchor="mm")
    return c.a


def focus(c: C, f: dict):
    """Bottom of the right panel: the market being discussed and its nearest levels, for anyone who jumps in."""
    y, lv = S[3] - 176, f["_levels"]
    c.box((S[0] + 16, y, S[2] - 16, S[3] - 16), CARD2, EDGE, 14)
    cv2.circle(c.a, (S[0] + 60, y + 46), 27, ACC.get(_sym(f), BLUE), -1, cv2.LINE_AA)
    c.text((S[0] + 60, y + 46), _sym(f), font("anton", 21), fill=(12, 14, 22), anchor="mm")
    c.text((S[0] + 102, y + 46), f["close"], font("anton", 38), anchor="lm")
    c.pill(S[2] - 36, y + 26, f["change"], font("bold", 22), UP if f["up"] else DOWN, anchor="r", pad=(12, 8))
    for q, (lab, arr, col) in enumerate((("SUPPORT", lv["support"], UP), ("RESISTANCE", lv["resistance"], DOWN))):
        x = S[0] + 36 + q * 230
        c.text((x, y + 92), lab, font("bold", 18), fill=col)
        c.text((x, y + 116), money(arr[0]) if arr else "none near", font("bold", 25))


def side(c: C, points: list[tuple[float, str]], t: float):
    """Bullets revealed as they're spoken; the newest is bright, older ones dim. Oldest drop off when full."""
    shown = [(s, p) for s, p in points if t >= s]
    blocks = [(s, textwrap.wrap(p, 27)[:3]) for s, p in shown]
    while blocks and sum(34 * len(ls) + 40 for _, ls in blocks) > S[3] - S[1] - 290:
        blocks.pop(0)
    y = S[1] + 100
    for j, (s, ls) in enumerate(blocks):
        k = ease((t - s) / 0.35) if t - s < 0.35 else 1.0
        new = j == len(blocks) - 1
        h = 34 * len(ls) + 22
        if new:
            c.box((S[0] + 16, y - 10, S[2] - 16, y + h - 8), CARD2, GOLD_C, 12, k)
        cv2.circle(c.a, (S[0] + 40, y + 16), 6, GOLD_C if new else GREY, -1, cv2.LINE_AA)
        for q, ln in enumerate(ls):
            c.text((S[0] + 60 + int(16 * (1 - k)), y + q * 34), ln, font("bold", 24), fill=TXT if new else DIM)
        y += h + 18


def _progress(a: np.ndarray, ctx: dict, at: float):
    x0, x1, tot = 40, W - 40, ctx["total"]
    for s, e in ctx["spans"]:
        xa, xb = int(x0 + (x1 - x0) * s / tot) + 2, int(x0 + (x1 - x0) * e / tot) - 2
        cv2.rectangle(a, (xa, 1062), (xb, 1069), (38, 48, 72), -1)
        if at > s:
            cv2.rectangle(a, (xa, 1062), (min(int(x0 + (x1 - x0) * at / tot), xb), 1069), GOLD_C, -1)


def frame(seg: dict, ctx: dict, base: np.ndarray, t: float) -> np.ndarray:
    c = C(base)
    kind = seg["kind"] if ok(seg["kind"], seg["f"], seg["ctx"]) else "candles"
    FUNCS[kind](c, t, seg["f"], seg["ctx"])
    side(c, seg["points"], t)
    focus(c, seg["f"])
    return c.a


def render_segment(args) -> str:
    seg, ctx, out, fps = args
    n = max(int(round(seg["sec"] * fps)), 1)
    base = chrome(ctx, seg["chapter"])
    x0, y0, x1, y1 = P[0] + 6, P[1] + 104, P[2] - 6, P[3] - 6           # the zoom moves only the inside of the chart panel
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
                          "-i", "-", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p", str(out)],
                         stdin=subprocess.PIPE)
    still, zoomable = None, seg["kind"] in ("candles", "levels", "averages", "weekly", "structure", "pattern", "confluence", "liquidity",
                                            "fib", "versus", "ratio")
    try:
        for i in range(n):
            t = i / fps if i or seg["at"] > 0 else 6.0               # the first frame of the video is a finished picture
            if seg["kind"] == "cover":
                if t < 2.5 or still is None:
                    still = cover(seg["big"], seg["small"], seg["f"], t if seg["at"] == 0 else 99.0, fmt=seg.get("fmt", ""), ctx=seg["ctx"])
                z = 1 + 0.03 * min(i / n, 1)
                a = cv2.warpAffine(still, np.float32([[z, 0, W * 0.5 * (1 - z)], [0, z, H * 0.45 * (1 - z)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                _progress(a, ctx, seg["at"] + i / fps)
                p.stdin.write(a.tobytes())
                continue
            busy = i == 0 or t < 2.4 or any(0 <= t - s < 0.45 for s, _ in seg["points"])
            if busy:
                a, still = frame(seg, ctx, base, t), None
            else:
                if still is None:
                    still = frame(seg, ctx, base, t)
                a = still
            a = a.copy()
            if zoomable:
                z = 1 + 0.035 * min(t / max(seg["sec"], 6), 1)
                roi = a[y0:y1, x0:x1]
                m = np.float32([[z, 0, (x1 - x0) * (1 - z)], [0, z, (y1 - y0) * 0.5 * (1 - z)]])
                a[y0:y1, x0:x1] = cv2.warpAffine(roi, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if i < 6 and n > 12 and seg["at"] > 0:
                a = cv2.convertScaleAbs(a, alpha=0.6 + 0.4 * i / 6)
            _progress(a, ctx, seg["at"] + i / fps)
            p.stdin.write(a.tobytes())
    finally:
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on wide scene {seg['kind']}")
    return str(out)


def render_all(segs: list[dict], ctx: dict, job: Path, fps: int = 30) -> list[Path]:
    outs = [job / f"wide_{i:03d}.mp4" for i in range(len(segs))]
    jobs = [(s, ctx, str(o), fps) for s, o in zip(segs, outs)]
    with ProcessPoolExecutor(max_workers=max(os.cpu_count() or 2, 2)) as ex:
        list(ex.map(render_segment, jobs))
    return outs


# ---------------------------------------------------------------- cover and thumbnail
def cover(big: str, small: str, f: dict, t: float = 99.0, clean: bool = False, fmt: str = "", ctx: dict | None = None) -> np.ndarray:
    """The look of the day's format (src/covers.py), or the classic cover when that one can't be drawn."""
    try:
        a = covers.draw(C, fmt, big, small, f, ctx or {}, t, clean)
        if a is not None:
            return a
    except Exception as e:  # noqa: BLE001
        log(f"Cover '{fmt}' failed, using the classic one: {type(e).__name__} {str(e)[:120]}")
    return classic_cover(big, small, f, t, clean)


def classic_cover(big: str, small: str, f: dict, t: float = 99.0, clean: bool = False) -> np.ndarray:
    """A few huge words over the moving chart. It opens the video, and it sits exactly in the middle of it, because YouTube takes
    its automatic thumbnail from there; the thumbnail file is the same picture without room for captions (clean)."""
    c = C()
    rows, n = f["_rows"], 45
    k = ease(min(t / 2.4, 1))
    back = int(round((1 - k) * 26))
    ch = Ch(rows[:len(rows) - back] if back else rows, n, (760, 90, 1880, 960 if clean else 860))
    ch.candles(c, last=False)
    a = c.a
    fade = np.clip((np.arange(W, dtype=np.float32) - 560) / 620, 0.12, 1)[None, :, None]
    c.a = (a * fade + _bg() * (1 - fade)).astype(np.uint8)
    lines = textwrap.wrap(big.upper(), 9)[:2]
    top = 1.0 if clean else 0.86
    fonts = [fit("anton", int(360 * top), ln, 1180) for ln in lines]
    y = int((400 if small else 460) * (1 if clean else 0.86)) - sum(int(q.size * 1.12) for q in fonts) // 2
    d, low = c.pil(), 0
    for ln, q in zip(lines, fonts):
        hot = any(ch_.isdigit() for ch_ in ln)
        d.text((76, y), ln, font=q, fill=(255, 205, 64) if hot else TXT, stroke_width=14, stroke_fill=(6, 9, 17))
        low = d.textbbox((76, y), ln, font=q, stroke_width=14)[3]
        y += int(q.size * 1.12)
    if small:
        c.pill(80, max(low + 34, 868) if clean else low + 30, small.upper(), fit("anton", int(100 * top), small.upper(), 1200), DOWN if not f["up"] else UP, fg=(255, 255, 255), pad=(36, 20))
    cv2.circle(c.a, (1810, 90), 46, GOLD_C, -1, cv2.LINE_AA)
    cv2.circle(c.a, (1832, 76), 40, (10, 15, 27), -1, cv2.LINE_AA)
    return c.a


def thumbnail(big: str, small: str, f: dict, out: Path, fmt: str = "", ctx: dict | None = None) -> Path:
    """1280x720, readable at phone size."""
    img = cv2.resize(cv2.cvtColor(cover(big, small, f, clean=True, fmt=fmt, ctx=ctx), cv2.COLOR_RGB2BGR), (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out
