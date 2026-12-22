"""Draws the video: real candlestick charts from the day's data, animated, one scene per sentence.
OpenCV for shapes (anti-aliased), Pillow for text. 1080x1920, 30 fps, piped straight into ffmpeg."""
from __future__ import annotations

import math
import subprocess
import textwrap
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import money
from .common import FONTS_DIR

W, H = 1080, 1920
TXT, DIM, GRID = (236, 241, 250), (138, 149, 170), (38, 46, 64)
UP, DOWN = (34, 197, 94), (239, 68, 68)
CX0, CX1, CY0, CY1 = 60, 800, 430, 1130           # chart box; price labels right of it stay left of x 920
SAFE_RIGHT = 900                                  # the apps' like/comment/share buttons sit right of this
DISCLAIMER_Y = 1462                               # above the apps' bottom caption/nav overlay (y 1470+)
ACCENT = {"BTC": (247, 147, 26), "ETH": (98, 126, 234), "SOL": (153, 69, 255), "XRP": (0, 170, 228),
          "XAU": (212, 175, 55), "GOLD": (212, 175, 55)}


@lru_cache(None)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    paths = {"anton": [FONTS_DIR / "Anton-Regular.ttf"],
             "bold": [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")],
             "reg": [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]}[name]
    for p in paths:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def fit(name: str, size: int, text: str, max_w: int) -> ImageFont.FreeTypeFont:
    """The biggest font up to `size` that keeps `text` within `max_w` pixels."""
    while size > 20 and font(name, size).getlength(text) > max_w:
        size -= 4
    return font(name, size)


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


@lru_cache(None)
def background() -> np.ndarray:
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top, bot = np.array([9, 13, 24], np.float32), np.array([16, 22, 38], np.float32)
    img = (top * (1 - g) + bot * g).repeat(W, axis=1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)        # soft light from the top
    glow = np.exp(-(((xx - W * 0.5) / 700) ** 2 + ((yy - 300) / 600) ** 2)) * 14
    return np.clip(img + glow[:, :, None], 0, 255).astype(np.uint8)


class Canvas:
    def __init__(self):
        self._a = background().copy()
        self._img = None

    @property
    def a(self) -> np.ndarray:          # the pixel array for OpenCV: text drawn so far is merged in first
        self.flush()
        return self._a

    @a.setter
    def a(self, v: np.ndarray):
        self._img = None
        self._a = v

    # shapes go on the numpy array, text on a PIL view of it
    def pil(self) -> ImageDraw.ImageDraw:
        if self._img is None:
            self._img = Image.fromarray(self._a)
        return ImageDraw.Draw(self._img)

    def flush(self):
        if self._img is not None:
            self._a = np.asarray(self._img).copy()
            self._img = None

    def text(self, xy, s, f, fill=TXT, anchor="la"):
        self.pil().text(xy, s, font=f, fill=fill, anchor=anchor)

    def pill(self, x, y, s, f, bg, fg=(10, 12, 20), anchor="l", pad=(22, 12)):
        d = self.pil()
        l, t, r, b = d.textbbox((0, 0), s, font=f, anchor="lt")
        w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
        x0 = x if anchor == "l" else x - w if anchor == "r" else x - w // 2
        d.rounded_rectangle((x0, y, x0 + w, y + h), radius=h // 2, fill=bg)
        d.text((x0 + pad[0] - l, y + pad[1] - t), s, font=f, fill=fg, anchor="lt")
        return x0, y, x0 + w, y + h

    def frame(self) -> bytes:
        self.flush()
        return self._a.tobytes()


def _sym(f: dict) -> str:
    return "XAU" if f["kind"] != "crypto" else f["symbol"]


def header(c: Canvas, f: dict, channel: str, alpha: float = 1.0):
    acc = ACCENT.get(_sym(f), (120, 160, 255))
    cv2.circle(c.a, (110, 215), 50, acc, -1, cv2.LINE_AA)
    c.text((110, 215), _sym(f)[:4], font("anton", 40 if len(_sym(f)) > 3 else 46), fill=(12, 14, 22), anchor="mm")
    c.text((185, 168), f["asset"].upper(), font("anton", 58))
    c.text((185, 238), f["close"], font("bold", 44))
    w = font("bold", 44).getlength(f["close"])
    c.pill(int(185 + w + 24), 238, f["change"], font("bold", 36), UP if f["up"] else DOWN)
    c.text((W - 60, 70), channel.upper(), font("bold", 26), fill=DIM, anchor="ra")
    c.text((W - 60, 108), f["day"].upper(), font("bold", 26), fill=DIM, anchor="ra")


def footer(c: Canvas, f: dict, stats: bool = True):
    if stats:
        items = [("HIGH", f["high"]), ("LOW", f["low"])]
        items.append(("RSI 14", str(f["rsi"])) if "rsi" in f else ("RANGE", f["range"]))
        bw = (SAFE_RIGHT - 60 - 2 * 24) // 3
        for k, (label, val) in enumerate(items):
            x0 = 60 + k * (bw + 24)
            c.pil().rounded_rectangle((x0, 1170, x0 + bw, 1290), radius=24, fill=(22, 30, 50), outline=(44, 56, 82), width=2)
            c.text((x0 + bw // 2, 1198), label, font("bold", 24), fill=DIM, anchor="mm")
            c.text((x0 + bw // 2, 1250), val, fit("anton", 46, val, bw - 24), anchor="mm")
    c.text((W // 2, DISCLAIMER_Y), f"Data: {f['source']}  ·  Information only, not financial advice", font("reg", 24),
           fill=DIM, anchor="mm")


# ---------------------------------------------------------------- chart
class Chart:
    def __init__(self, rows: list[dict], n: int, extra: list[float] = (), box: tuple[int, int] | None = None):
        self.box = box
        self.rows = rows[-n:]
        lo = min(min(r["l"] for r in self.rows), *extra) if extra else min(r["l"] for r in self.rows)
        hi = max(max(r["h"] for r in self.rows), *extra) if extra else max(r["h"] for r in self.rows)
        pad = (hi - lo) * 0.08
        self.lo, self.hi = lo - pad, hi + pad
        self.n = len(self.rows)

    def y(self, p: float) -> int:
        y0, y1 = self.box or (CY0, CY1)
        return int(y1 - (p - self.lo) / (self.hi - self.lo) * (y1 - y0))

    def x(self, i: float) -> int:
        step = (CX1 - CX0) / self.n
        return int(CX0 + step * (i + 0.5))

    def grid(self, c: Canvas, lines: int = 6):
        for k in range(lines):
            p = self.lo + (self.hi - self.lo) * (k + 0.5) / lines
            yy = self.y(p)
            cv2.line(c.a, (CX0, yy), (CX1, yy), GRID, 1, cv2.LINE_AA)
            c.text((CX1 + 14, yy), money(p), font("bold", 24), fill=DIM, anchor="lm")

    def candles(self, c: Canvas, upto: float, dim: float = 1.0, highlight: float = 0.0):
        step = (CX1 - CX0) / self.n
        bw = max(int(step * 0.62), 3)
        for i, r in enumerate(self.rows):
            if i > upto:
                break
            col = UP if r["c"] >= r["o"] else DOWN
            col = tuple(int(v * dim + 20 * (1 - dim)) for v in col)
            xx = self.x(i)
            cv2.line(c.a, (xx, self.y(r["h"])), (xx, self.y(r["l"])), col, 2, cv2.LINE_AA)
            y0, y1 = sorted((self.y(r["o"]), self.y(r["c"])))
            cv2.rectangle(c.a, (xx - bw // 2, y0), (xx + bw // 2, max(y1, y0 + 2)), col, -1)
        if highlight > 0 and upto >= self.n - 1:
            r = self.rows[-1]
            xx, yy = self.x(self.n - 1), self.y(r["c"])
            rad = int(26 + 10 * math.sin(highlight * 6.28))
            cv2.circle(c.a, (xx, yy), rad, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(c.a, (CX0, yy), (CX1, yy), (90, 100, 125), 1, cv2.LINE_AA)
            c.pill(CX1 + 6, yy - 24, money(r["c"]), font("bold", 26), UP if r["c"] >= r["o"] else DOWN, pad=(10, 8))

    def line(self, c: Canvas, vals: list[float | None], col, upto: float, width: int = 4):
        pts = [(self.x(i), self.y(v)) for i, v in enumerate(vals) if v is not None and i <= upto]
        if len(pts) > 1:
            cv2.polylines(c.a, [np.array(pts, np.int32)], False, col, width, cv2.LINE_AA)


def _ma(rows: list[dict], n: int, show: int) -> list[float | None]:
    c = [r["c"] for r in rows]
    out = []
    for i in range(len(c) - show, len(c)):
        out.append(sum(c[i - n + 1:i + 1]) / n if i - n + 1 >= 0 else None)
    return out


def _dashed(c: Canvas, y: int, x0: int, x1: int, col, frac: float):
    xe = int(x1 - (x1 - x0) * frac)
    for x in range(x1, xe, -28):
        cv2.line(c.a, (x, y), (max(x - 16, xe), y), col, 3, cv2.LINE_AA)


# ---------------------------------------------------------------- scenes
CHART_KINDS = ("candles", "levels", "averages", "watch")


def _chart_for(kind: str, f: dict) -> "Chart":
    rows, lv = f["_rows"], f["_levels"]
    if kind == "levels":
        return Chart(rows, 90, lv["support"][:1] + lv["resistance"][:1])
    if kind == "watch":
        return Chart(rows, 40, lv["support"][:1] + lv["resistance"][:1])
    if kind == "averages":                       # make room for the averages too, so no line leaves the chart
        mas = [v for n in (20, 50, 200) for v in _ma(rows, n, 120) if v is not None]
        return Chart(rows, 120, [min(mas), max(mas)] if mas else [])
    return Chart(rows, 60)


def camera_zoom(t_sec: float, seconds: float, cam: dict) -> float:
    """Slow push-in over the scene; scenes longer than punch_after cut in closer halfway (a 0.3 s snap)."""
    z = 1.0 + float(cam.get("push", 0.06)) * min(t_sec / max(seconds, 0.1), 1.0)
    if seconds > float(cam.get("punch_after", 4.5)) and cam.get("_punch", True):
        k = ease((t_sec - seconds * 0.5) / 0.3)
        z *= 1.0 + (float(cam.get("punch", 1.22)) - 1.0) * k
    return z


def apply_camera(frame: np.ndarray, z: float, fx: float, fy: float) -> np.ndarray:
    """Zooms only the chart band around (fx, fy); the header, stats and footer stay still."""
    if z <= 1.001:
        return frame
    y0, y1 = CY0 - 30, CY1 + 30         # below the moving-average labels, above the stats row
    band = frame[y0:y1]
    m = np.float32([[z, 0, fx * (1 - z)], [0, z, (fy - y0) * (1 - z)]])
    out = frame.copy()
    out[y0:y1] = cv2.warpAffine(band, m, (W, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


# ---------------------------------------------------------------- deeper-analysis scenes
GOLD_C = (212, 175, 55)
BLUE, YEL, PINK = (56, 189, 248), (250, 204, 21), (232, 121, 249)
NEW_KINDS = ("weekly", "macd", "fib", "scenario", "sentiment", "alts", "versus", "section",
             "structure", "pattern", "divergence", "confluence", "volume", "liquidity", "scorecard", "candle")


def _fade_card(c: Canvas, box, k: float, fill=(22, 30, 50), alpha: float = 1.0):
    card = c.a.copy()
    cv2.rectangle(card, box[:2], box[2:], fill, -1)
    c.a = cv2.addWeighted(card, k * alpha, c.a, 1 - k * alpha, 0)


def _title(c: Canvas, big: str, small: str, y: int = 360):
    c.text((60, y), big, fit("anton", 72, big, SAFE_RIGHT - 60))
    c.text((60, y + 92), small, font("bold", 28), fill=DIM)


def _scene_weekly(c, t, sec, f, ctx):
    wk = f.get("_weekly")
    if not wk:
        return False
    header(c, f, ctx["channel"])
    _title(c, "THE BIGGER PICTURE", "WEEKLY CANDLES  ·  LAST 26 WEEKS", 330)
    ch = Chart(wk, 26, box=(520, 1120))
    ch.grid(c, 5)
    ch.candles(c, ease(t * sec / 1.4) * (ch.n - 1), highlight=t)
    from .analysis import _last_days
    hi = max(r["h"] for r in _last_days(f["_rows"], 365) + f["_rows"][-1:])
    if ch.lo < hi < ch.hi:
        yy = ch.y(hi)
        _dashed(c, yy, CX0, CX1, GOLD_C, ease((t * sec - 1.0) / 0.8))
        if t * sec > 1.6:
            c.pill(CX0 + 10, yy + 10, f"1-YEAR HIGH {money(hi)}", font("bold", 24), GOLD_C, pad=(12, 7))
    footer(c, f)
    return True


def _scene_macd(c, t, sec, f, ctx):
    from .analysis import macd_series
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    n = 60
    ch = Chart(rows, n, box=(380, 790))
    ch.grid(c, 4)
    ch.candles(c, ch.n, dim=0.8, highlight=t)
    ml, sg = macd_series([r["c"] for r in rows])
    ml, sg = ml[-n:], sg[-n:]
    hist = [a - b for a, b in zip(ml, sg)]
    y0, y1 = 850, 1130
    cv2.rectangle(c.a, (CX0, y0), (CX1, y1), (18, 24, 40), -1)
    c.text((CX0 + 16, y0 + 14), "MACD 12/26/9", font("bold", 26), fill=DIM)
    m = max(max(abs(v) for v in ml + sg), 1e-9) * 1.15
    mid = (y0 + 50 + y1) // 2
    ys = lambda v: int(mid - v / m * (y1 - y0 - 70) / 2)   # noqa: E731
    cv2.line(c.a, (CX0, mid), (CX1, mid), GRID, 1, cv2.LINE_AA)
    k = ease(t * sec / 1.3)
    upto = k * (n - 1)
    for i, h in enumerate(hist):
        if i > upto:
            break
        xx = ch.x(i)
        grow = i > 0 and abs(h) > abs(hist[i - 1])
        col = (UP if h >= 0 else DOWN) if grow else tuple(int(v * 0.55) for v in (UP if h >= 0 else DOWN))
        cv2.rectangle(c.a, (xx - 4, min(mid, ys(h))), (xx + 4, max(mid, ys(h))), col, -1)
    for vals, col in ((ml, BLUE), (sg, (251, 146, 60))):
        pts = [(ch.x(i), ys(v)) for i, v in enumerate(vals) if i <= upto]
        if len(pts) > 1:
            cv2.polylines(c.a, [np.array(pts, np.int32)], False, col, 4, cv2.LINE_AA)
    if t * sec > 1.4:
        bull = ml[-1] > sg[-1]
        c.pill(CX1 - 10, y0 + 10, "BULLISH" if bull else "BEARISH", font("bold", 22), UP if bull else DOWN,
               anchor="r", pad=(12, 7))
        lx = int(CX0 + 16 + font("bold", 26).getlength("MACD 12/26/9") + 16)
        r = c.pill(lx, y0 + 12, "MACD", font("bold", 20), BLUE, pad=(9, 5))
        c.pill(r[2] + 8, y0 + 12, "SIGNAL", font("bold", 20), (251, 146, 60), pad=(9, 5))
    footer(c, f)
    return True


def _scene_fib(c, t, sec, f, ctx):
    fb = f.get("_fib")
    if not fb:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    ch = Chart(rows, 90, [fb["high"], fb["low"]])
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.6, highlight=t)
    cols = {0.236: (148, 163, 184), 0.382: BLUE, 0.5: YEL, 0.618: GOLD_C, 0.786: PINK}
    last = rows[-1]["c"]
    near = min(fb["levels"], key=lambda r: abs(fb["levels"][r] - last))
    for j, (r, v) in enumerate(sorted(fb["levels"].items())):
        k = ease((t * sec - 0.3 - 0.18 * j) / 0.6)
        if k <= 0:
            continue
        yy = ch.y(v)
        _dashed(c, yy, CX0, CX1, cols[r], k)
        if k > 0.7:
            lab = f"{r * 100:.1f}%  {money(v)}"
            c.pill(CX0 + 10, yy - 20, lab, font("bold", 24 if r != near else 28), cols[r], pad=(12, 6))
    if t * sec > 1.6:
        c.pill(W // 2 - 40, 372, f"NEAREST: {near * 100:.1f}% AT {money(fb['levels'][near])}", font("bold", 28), GOLD_C,
               anchor="c", pad=(16, 9))
    footer(c, f)
    return True


def _scene_scenario(c, t, sec, f, ctx):
    lv = f["_levels"]
    header(c, f, ctx["channel"])
    _title(c, "THE TWO SCENARIOS", "CONDITIONS TO WATCH, NOT PREDICTIONS", 330)
    cases = []
    if lv["resistance"]:
        nxt = money(lv["resistance"][1]) if len(lv["resistance"]) > 1 else None
        cases.append(("BULL CASE", UP, f"IF IT CLOSES ABOVE", money(lv["resistance"][0]),
                      f"NEXT LEVEL ABOVE: {nxt}" if nxt else "FIRST RESISTANCE BROKEN"))
    if lv["support"]:
        nxt = money(lv["support"][1]) if len(lv["support"]) > 1 else None
        cases.append(("BEAR CASE", DOWN, f"IF IT CLOSES BELOW", money(lv["support"][0]),
                      f"NEXT LEVEL BELOW: {nxt}" if nxt else "NEAREST SUPPORT LOST"))
    for j, (name, col, cond, price, nxt) in enumerate(cases):
        k = ease((t * sec - 0.2 - 0.45 * j) / 0.5)
        if k <= 0:
            continue
        y = 520 + j * 320 + int(40 * (1 - k))
        _fade_card(c, (60, y, SAFE_RIGHT + 40, y + 295), k)
        cv2.rectangle(c.a, (60, y), (74, y + 295), col, -1)
        c.text((104, y + 26), name, font("anton", 50), fill=col)
        c.text((104, y + 100), cond, font("bold", 32), fill=DIM)
        c.text((104, y + 140), price, font("anton", 72))
        c.text((104, y + 262), nxt, font("bold", 28), fill=DIM, anchor="lm")
    footer(c, f)
    return True


def _scene_sentiment(c, t, sec, f, ctx):
    fg = f.get("_fng") or (ctx.get("facts", {}).get("BTC") or {}).get("_fng")
    if not fg:
        return False
    c.text((W - 60, 70), ctx["channel"].upper(), font("bold", 26), fill=DIM, anchor="ra")
    c.text((W // 2, 300), "CRYPTO FEAR & GREED", font("anton", 76), anchor="mm")
    c.text((W // 2, 380), "MARKET MOOD, 0 TO 100", font("bold", 30), fill=DIM, anchor="mm")
    cx, cy, R = W // 2, 860, 330
    segs = [(DOWN, "EXTREME\nFEAR"), ((251, 146, 60), "FEAR"), ((148, 163, 184), "NEUTRAL"), ((163, 230, 53), "GREED"),
            (UP, "EXTREME\nGREED")]
    for j, (col, _) in enumerate(segs):
        cv2.ellipse(c.a, (cx, cy), (R, R), 0, 180 + 36 * j + 1, 180 + 36 * (j + 1) - 1, col, 40, cv2.LINE_AA)

    def ang(v):
        return math.radians(180 + 180 * v / 100)
    used: list[tuple[int, int]] = []
    for key, lab in (("week", "WEEK AGO"), ("month", "MONTH AGO")):
        o = fg.get(key)
        if o and t * sec > 1.2:
            a = ang(o["value"])
            px, py = int(cx + (R + 46) * math.cos(a)), int(cy + (R + 46) * math.sin(a))
            cv2.circle(c.a, (px, py), 12, TXT, -1, cv2.LINE_AA)
            ty = py - 34
            if any(abs(ty - uy) < 30 and abs(px - ux) < 200 for ux, uy in used):
                ty -= 32                                 # two markers close together: lift the second label
            used.append((px, ty))
            c.text((px, ty), f"{lab} {o['value']}", font("bold", 22), fill=DIM, anchor="mm")
    v = fg["now"]["value"] * ease(t * sec / 1.2)
    a = ang(v)
    cv2.line(c.a, (cx, cy), (int(cx + (R - 70) * math.cos(a)), int(cy + (R - 70) * math.sin(a))), TXT, 12, cv2.LINE_AA)
    cv2.circle(c.a, (cx, cy), 26, TXT, -1, cv2.LINE_AA)
    c.text((cx, cy + 130), str(round(v)), font("anton", 150), anchor="mm")
    lab = fg["now"]["label"].upper()
    col = segs[min(int(fg["now"]["value"] // 20), 4)][0]
    c.pill(cx, cy + 230, lab, font("anton", 48), col, anchor="c", pad=(30, 12))
    c.text((W // 2, DISCLAIMER_Y), "Source: alternative.me  ·  Information only, not financial advice", font("reg", 24),
           fill=DIM, anchor="mm")
    return True


def _spark(c, vals, box, col, k):
    x0, y0, x1, y1 = box
    lo, hi = min(vals), max(vals)
    n = len(vals)
    pts = [(int(x0 + (x1 - x0) * i / (n - 1)), int(y1 - (v - lo) / ((hi - lo) or 1) * (y1 - y0)))
           for i, v in enumerate(vals) if i <= k * (n - 1)]
    if len(pts) > 1:
        cv2.polylines(c.a, [np.array(pts, np.int32)], False, col, 4, cv2.LINE_AA)


def _scene_alts(c, t, sec, f, ctx):
    fs = ctx.get("facts", {})
    alts = [fs[k] for k in ("ETH", "SOL", "XRP") if k in fs]
    if not alts:
        return False
    c.text((W - 60, 70), ctx["channel"].upper(), font("bold", 26), fill=DIM, anchor="ra")
    _title(c, "THE ALTCOINS", alts[0]["day"].upper() + "  ·  30-DAY CHART", 170)
    for j, a in enumerate(alts):
        k = ease((t * sec - 0.25 * j) / 0.55)
        if k <= 0:
            continue
        y = 390 + j * 335 + int(30 * (1 - k))
        _fade_card(c, (60, y, SAFE_RIGHT + 40, y + 305), k)
        acc = ACCENT.get(a["symbol"], (120, 160, 255))
        cv2.circle(c.a, (126, y + 70), 44, acc, -1, cv2.LINE_AA)
        c.text((126, y + 70), a["symbol"][:4], font("anton", 32), fill=(12, 14, 22), anchor="mm")
        c.text((196, y + 30), a["asset"].upper(), font("anton", 48))
        c.text((196, y + 92), a["close"], font("bold", 34), fill=DIM)
        c.pill(SAFE_RIGHT + 10, y + 34, a["change"], font("anton", 40), UP if a["up"] else DOWN, anchor="r", pad=(16, 8))
        _spark(c, [r["c"] for r in a["_rows"][-30:]], (96, y + 150, 560, y + 280), acc, ease((t * sec - 0.25 * j - 0.3) / 0.9))
        lv = a["_levels"]
        if lv["resistance"]:
            c.text((600, y + 172), f"R  {money(lv['resistance'][0])}", font("bold", 30), fill=DOWN)
        if lv["support"]:
            c.text((600, y + 232), f"S  {money(lv['support'][0])}", font("bold", 30), fill=UP)
    c.text((W // 2, DISCLAIMER_Y), "R = nearest resistance  ·  S = nearest support  ·  Not financial advice",
           font("reg", 24), fill=DIM, anchor="mm")
    return True


def _scene_versus(c, t, sec, f, ctx):
    fs = ctx.get("facts", {})
    if "BTC" not in fs or "XAU" not in fs:
        return False
    from .analysis import rebased
    days, v2 = rebased({"BTC": fs["BTC"]["_rows"], "XAU": fs["XAU"]["_rows"]})
    if len(days) < 10:
        return False
    sb, sg = v2["BTC"], v2["XAU"]
    c.text((W - 60, 70), ctx["channel"].upper(), font("bold", 26), fill=DIM, anchor="ra")
    _title(c, "BITCOIN VS GOLD", "LAST 30 DAYS, BOTH STARTING AT 100", 150)
    lo, hi = min(sb + sg), max(sb + sg)
    pad = (hi - lo) * 0.1
    lo, hi = lo - pad, hi + pad
    x0, x1, y0, y1 = CX0, CX1, 420, 1080
    yv = lambda v: int(y1 - (v - lo) / (hi - lo) * (y1 - y0))   # noqa: E731
    for k in range(5):
        v = lo + (hi - lo) * (k + 0.5) / 5
        cv2.line(c.a, (x0, yv(v)), (x1, yv(v)), GRID, 1, cv2.LINE_AA)
        c.text((x1 + 14, yv(v)), f"{v:.0f}", font("bold", 24), fill=DIM, anchor="lm")
    cv2.line(c.a, (x0, yv(100)), (x1, yv(100)), (90, 100, 125), 2, cv2.LINE_AA)
    k = ease(t * sec / 1.5)
    n = len(days)
    c.pill(60, 330, "BITCOIN", font("bold", 26), BLUE, pad=(14, 8))
    c.pill(240, 330, "GOLD", font("bold", 26), GOLD_C, pad=(14, 8))
    for vals, col in ((sg, GOLD_C), (sb, BLUE)):
        pts = [(int(x0 + (x1 - x0) * i / (n - 1)), yv(v)) for i, v in enumerate(vals) if i <= k * (n - 1)]
        if len(pts) > 1:
            cv2.polylines(c.a, [np.array(pts, np.int32)], False, col, 6, cv2.LINE_AA)
    if k > 0.95:
        ends = {"BTC": yv(sb[-1]) - 22, "GOLD": yv(sg[-1]) - 22}
        if abs(ends["BTC"] - ends["GOLD"]) < 50:                  # keep the two labels apart
            hi_, lo_ = sorted(ends, key=ends.get)
            ends[hi_], ends[lo_] = ends[hi_] - 25, ends[hi_] + 27
        for vals, col, name, sym in ((sb, BLUE, "BTC", "BTC"), (sg, GOLD_C, "GOLD", "XAU")):
            c.pill(x1 - 6, ends[name], f"{name} {fs[sym].get('change_30d') or f'{vals[-1] - 100:+.1f}%'}", font("bold", 26), col,
                   anchor="r", pad=(12, 7))
    from .analysis import correlation
    r = correlation(fs["BTC"]["_rows"], fs["XAU"]["_rows"], 30)
    if r is not None and t * sec > 1.2:
        c.pill(W // 2, 1150, f"30-DAY CORRELATION  {r:+.2f}", font("anton", 44), (22, 30, 50), fg=TXT, anchor="c",
               pad=(28, 12))
        word = ("MOVING TOGETHER" if r > 0.6 else "LOOSELY LINKED" if r > 0.25 else "MOVING OPPOSITE" if r < -0.25
                else "MOSTLY INDEPENDENT")
        c.text((W // 2, 1270), word, font("bold", 32), fill=DIM, anchor="mm")
    c.text((W // 2, DISCLAIMER_Y), "Information only, not financial advice", font("reg", 24), fill=DIM, anchor="mm")
    return True


def _scene_section(c, t, sec, f, ctx):
    title = str(ctx.get("section_title") or "NEXT").upper()
    k = ease(t * sec / 0.45)
    c.text((W - 60, 70), ctx["channel"].upper(), font("bold", 26), fill=DIM, anchor="ra")
    sym = "XAU" if "GOLD" in title else _sym(f)
    acc = ACCENT.get(sym, GOLD_C)
    cv2.circle(c.a, (W // 2, 640), int(120 * k) + 1, acc, -1, cv2.LINE_AA)
    if k > 0.6:
        c.text((W // 2, 640), sym[:4], font("anton", 86), fill=(12, 14, 22), anchor="mm")
    c.text((W // 2, 880 + int(40 * (1 - k))), title, fit("anton", 130, title, W - 120), anchor="mm")
    lw = int(320 * k)
    cv2.line(c.a, (W // 2 - lw, 990), (W // 2 + lw, 990), acc, 6, cv2.LINE_AA)
    c.text((W // 2, DISCLAIMER_Y), "Information only, not financial advice", font("reg", 24), fill=DIM, anchor="mm")
    return True



# ---------------------------------------------------------------- setup scenes (trader chart work)
SETUP_KINDS = ("structure", "pattern", "divergence", "confluence", "volume", "liquidity", "scorecard", "candle")


def _loc(ch: "Chart", rows: list[dict], i: int) -> int:
    return i - (len(rows) - ch.n)


def _seg(c, p0, p1, col, k, width=4):
    x = int(p0[0] + (p1[0] - p0[0]) * k)
    y = int(p0[1] + (p1[1] - p0[1]) * k)
    cv2.line(c.a, p0, (x, y), col, width, cv2.LINE_AA)


def _scene_structure(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    st = su.get("structure")
    if not st or not st["labels"]:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    ch = Chart(rows, 90)
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.55)
    pts = [s_ for s_ in su["swings"] if _loc(ch, rows, s_["i"]) >= 0][-8:]
    k = ease((t * sec - 0.2) / 1.4)
    xy = [(ch.x(_loc(ch, rows, s_["i"])), ch.y(s_["p"])) for s_ in sorted(pts, key=lambda s_: s_["i"])]
    for j in range(len(xy) - 1):
        kk = min(max(k * (len(xy) - 1) - j, 0), 1)
        if kk > 0:
            _seg(c, xy[j], xy[j + 1], (200, 210, 230), kk, 3)
    for lb in st["labels"]:
        li = _loc(ch, rows, lb["i"])
        if li < 0 or k < 0.6:
            continue
        col = UP if lb["label"] in ("HH", "HL") else DOWN
        y = ch.y(lb["p"]) + (-56 if lb["kind"] == "H" else 14)
        c.pill(ch.x(li), y, lb["label"], font("anton", 30), col, anchor="c", pad=(10, 4))
    ev = st.get("event")
    if ev and k > 0.8:
        yy = ch.y(ev["level"])
        _dashed(c, yy, CX0, CX1, YEL, 1.0)
        c.pill(CX1 - 6, yy - 24, "CHoCH" if "CHoCH" in ev["text"] else "BOS", font("anton", 30), YEL, anchor="r", pad=(12, 5))
    bias = st["bias"].split(":")[0].upper()
    c.pill(W // 2 - 40, 372, f"STRUCTURE: {bias}", font("bold", 30),
           UP if bias == "BULLISH" else DOWN if bias == "BEARISH" else (148, 163, 184), anchor="c", pad=(16, 9))
    footer(c, f)
    return True


def _scene_pattern(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    pt = su.get("pattern") or {}
    if not pt.get("lines") and not pt.get("pattern"):
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    extra = [ln["now"] for ln in pt.get("lines", [])]
    if pt.get("pattern") and pt["pattern"].get("neck"):
        extra.append(pt["pattern"]["neck"])
    ch = Chart(rows, 90, extra)
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.6, highlight=t)
    k = ease((t * sec - 0.2) / 1.0)
    for ln in pt.get("lines", []):
        a, b = ln["a"], ln["b"]
        ia, ib = _loc(ch, rows, a["i"]), _loc(ch, rows, b["i"])
        if ia < 0:
            continue
        col = UP if ln["name"] == "support" else DOWN
        m = (b["p"] - a["p"]) / max(ib - ia, 1)
        p0 = (ch.x(ia), ch.y(a["p"]))
        p1 = (ch.x(ch.n - 1), ch.y(a["p"] + m * (ch.n - 1 - ia)))
        _seg(c, p0, p1, col, k, 5)
        for q in (a, b):
            cv2.circle(c.a, (ch.x(_loc(ch, rows, q["i"])), ch.y(q["p"])), 9, col, -1, cv2.LINE_AA)
    pat = pt.get("pattern")
    if pat and pat.get("neck") and k > 0.5:
        yy = ch.y(pat["neck"])
        _dashed(c, yy, CX0, CX1, YEL, ease((t * sec - 0.8) / 0.8))
        if t * sec > 1.4:
            c.pill(CX0 + 10, yy + 10, f"NECKLINE {money(pat['neck'])}", font("bold", 24), YEL, pad=(12, 6))
    if pat and pat.get("pts"):
        for q in pat["pts"]:
            li = _loc(ch, rows, q["i"])
            if li >= 0:
                cv2.circle(c.a, (ch.x(li), ch.y(q["p"])), 22, YEL, 3, cv2.LINE_AA)
    name = (pat["name"] if pat else "TRENDLINES").upper()
    if t * sec > 0.8:
        d = (pat or {}).get("dir")
        c.pill(W // 2 - 40, 372, name, font("anton", 40), UP if d == "up" else DOWN if d == "down" else YEL, anchor="c",
               pad=(18, 6))
    footer(c, f)
    return True


def _scene_divergence(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    dv = (su.get("div") or [])
    if not dv:
        return False
    d = sorted(dv, key=lambda x: x["ind"] != "RSI")[0]
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    n = 60
    ch = Chart(rows, n, box=(400, 800))
    ch.grid(c, 4)
    ch.candles(c, ch.n, dim=0.7)
    col = UP if d["dir"] == "up" else DOWN
    k = ease((t * sec - 0.4) / 0.9)
    ia, ib = _loc(ch, rows, d["a"]["i"]), _loc(ch, rows, d["b"]["i"])
    if ia >= 0:
        _seg(c, (ch.x(ia), ch.y(d["a"]["p"])), (ch.x(ib), ch.y(d["b"]["p"])), col, k, 6)
    y0, y1 = 850, 1130
    cv2.rectangle(c.a, (CX0, y0), (CX1, y1), (18, 24, 40), -1)
    if d["ind"] == "RSI":
        ser = su["rsi"][-n:]
        lo, hi = 0, 100
        c.text((CX0 + 16, y0 + 14), "RSI 14", font("bold", 26), fill=DIM)
    else:
        from .analysis import macd_series
        ml, sg = macd_series([r["c"] for r in rows])
        ser = [a - b for a, b in zip(ml, sg)][-n:]
        m = max(abs(v) for v in ser) * 1.15
        lo, hi = -m, m
        c.text((CX0 + 16, y0 + 14), "MACD HISTOGRAM", font("bold", 26), fill=DIM)
    yv = lambda v: int(y1 - 20 - (v - lo) / (hi - lo) * (y1 - y0 - 70))   # noqa: E731
    pts = [(ch.x(i), yv(v)) for i, v in enumerate(ser) if v is not None]
    if len(pts) > 1:
        cv2.polylines(c.a, [np.array(pts, np.int32)], False, PINK, 4, cv2.LINE_AA)
    if ia >= 0 and ser[ia] is not None and ser[ib] is not None:
        _seg(c, (ch.x(ia), yv(ser[ia])), (ch.x(ib), yv(ser[ib])), col, k, 6)
    if k > 0.9:
        word = "BULLISH DIVERGENCE" if d["dir"] == "up" else "BEARISH DIVERGENCE"
        c.pill(W // 2 - 40, 372, word, font("anton", 40), col, anchor="c", pad=(18, 6))
        c.text((CX1 - 10, 828), "PRICE: LOWER LOW" if d["dir"] == "up" else "PRICE: HIGHER HIGH", font("bold", 24),
               fill=DIM, anchor="rm")
        c.text((CX1 - 10, y0 + 28), f"{d['ind']}: {'HIGHER LOW' if d['dir'] == 'up' else 'LOWER HIGH'}", font("bold", 24),
               fill=col, anchor="rm")
    footer(c, f)
    return True


def _scene_confluence(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    zones = su.get("zones") or []
    if not zones:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    ch = Chart(rows, 60, [z["lo"] for z in zones] + [z["hi"] for z in zones])
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.6, highlight=t)
    placed: list[int] = []
    for j, z in enumerate(sorted(zones, key=lambda z: -z["mid"])):
        k = ease((t * sec - 0.3 - 0.3 * j) / 0.6)
        if k <= 0:
            continue
        col = UP if z["side"] == "support" else DOWN if z["side"] == "resistance" else YEL
        ya, yb = ch.y(z["hi"]), ch.y(z["lo"])
        if yb - ya < 14:
            ya, yb = (ya + yb) // 2 - 7, (ya + yb) // 2 + 7
        band = c.a.copy()
        cv2.rectangle(band, (CX0, ya), (int(CX0 + (CX1 - CX0) * k), yb), col, -1)
        c.a = cv2.addWeighted(band, 0.28, c.a, 0.72, 0)
        if k > 0.8:
            names = z["names"]
            lab = f"{len(names)} LEVELS: " + ", ".join(n_.upper() for n_ in names[:2]) + ("…" if len(names) > 2 else "")
            ly = ya - 42
            for _ in range(6):                          # keep labels of nearby zones from stacking on each other
                if all(abs(ly - q) >= 44 for q in placed):
                    break
                ly = ly + 44 if ly + 44 < CY1 else ly - 88
            placed.append(ly)
            c.pill(CX0 + 10, ly, lab, fit("bold", 24, lab, CX1 - CX0 - 40), col, pad=(10, 6))
    if t * sec > 0.6:
        c.pill(W // 2 - 40, 372, "CONFLUENCE ZONES", font("anton", 40), YEL, anchor="c", pad=(18, 6))
    footer(c, f)
    return True


def _scene_volume(c, t, sec, f, ctx):
    vp = (f.get("_setup") or {}).get("vp")
    if not vp:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    ch = Chart(rows, 90, [vp["lo"], vp["hi"]])
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.45, highlight=t)
    mx = max(vp["vol"])
    k = ease((t * sec - 0.2) / 1.0)
    for j, v in enumerate(vp["vol"]):
        p0 = vp["lo"] + vp["step"] * j
        ya, yb = ch.y(p0 + vp["step"]), ch.y(p0)
        inva = vp["val"] <= p0 + vp["step"] / 2 <= vp["vah"]
        col = YEL if abs(p0 + vp["step"] / 2 - vp["poc"]) < vp["step"] / 2 else ((96, 165, 250) if inva else (71, 85, 105))
        wbar = int(380 * v / mx * k)
        band = c.a.copy()
        cv2.rectangle(band, (CX0, ya + 1), (CX0 + wbar, yb - 1), col, -1)
        c.a = cv2.addWeighted(band, 0.75, c.a, 0.25, 0)
    if k > 0.9:
        yy = ch.y(vp["poc"])
        cv2.line(c.a, (CX0, yy), (CX1, yy), YEL, 3, cv2.LINE_AA)
        c.pill(CX1 - 6, yy - 24, f"POC {money(vp['poc'])}", font("bold", 26), YEL, anchor="r", pad=(12, 7))
        c.pill(W // 2 - 40, 372, "VOLUME PROFILE · 90 DAYS", font("anton", 38), (96, 165, 250), anchor="c", pad=(16, 6))
    footer(c, f)
    return True


def _scene_liquidity(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    gaps, sp = su.get("fvg") or [], su.get("sweep")
    if not gaps and not sp:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    extra = [g["lo"] for g in gaps] + [g["hi"] for g in gaps] + ([sp["level"]] if sp else [])
    ch = Chart(rows, 45, extra)
    ch.grid(c)
    ch.candles(c, ch.n, dim=0.7, highlight=t)
    k = ease((t * sec - 0.3) / 0.8)
    for g in gaps:
        li = max(_loc(ch, rows, g["i"]), 0)
        ya, yb = ch.y(g["hi"]), max(ch.y(g["lo"]), ch.y(g["hi"]) + 8)
        band = c.a.copy()
        cv2.rectangle(band, (ch.x(li), ya), (int(ch.x(li) + (CX1 - ch.x(li)) * k), yb), PINK, -1)
        c.a = cv2.addWeighted(band, 0.35, c.a, 0.65, 0)
        if k > 0.8:
            c.pill(ch.x(li), ya - 38, f"GAP {money(g['lo'])}-{money(g['hi'])}", font("bold", 22), PINK, pad=(10, 5))
    if sp and k > 0.5:
        yy = ch.y(sp["level"])
        _dashed(c, yy, CX0, CX1, YEL, 1.0)
        xx = ch.x(ch.n - 1)
        cv2.circle(c.a, (xx, ch.y(rows[-1]["l"] if sp["dir"] == "up" else rows[-1]["h"])), 24, YEL, 4, cv2.LINE_AA)
        c.pill(CX0 + 10, yy + 8, f"SWEPT {money(sp['level'])}", font("bold", 24), YEL, pad=(10, 6))
    if t * sec > 0.6:
        title = "LIQUIDITY SWEEP" if sp else "FAIR VALUE GAPS"
        c.pill(W // 2 - 40, 372, title, font("anton", 40), YEL if sp else PINK, anchor="c", pad=(18, 6))
    footer(c, f)
    return True


def _scene_scorecard(c, t, sec, f, ctx):
    su = f.get("_setup") or {}
    bull, bear = su.get("bull") or [], su.get("bear") or []
    if not bull and not bear:
        return False
    header(c, f, ctx["channel"])
    _title(c, "SIGNAL SCORECARD", "WHAT THE CHART IS SAYING, SIGNAL BY SIGNAL", 330)
    tot = len(bull) + len(bear)
    k = ease((t * sec - 0.2) / 1.2)
    x0, x1, y = 60, SAFE_RIGHT + 40, 520
    wb = int((x1 - x0) * len(bull) / tot * k)
    wr = int((x1 - x0) * len(bear) / tot * k)
    cv2.rectangle(c.a, (x0, y), (x1, y + 60), (30, 38, 58), -1)
    cv2.rectangle(c.a, (x0, y), (x0 + wb, y + 60), UP, -1)
    cv2.rectangle(c.a, (x1 - wr, y), (x1, y + 60), DOWN, -1)
    c.text((x0, y + 90), f"{len(bull)} BULLISH", font("anton", 48), fill=UP)
    c.text((x1, y + 90), f"{len(bear)} BEARISH", font("anton", 48), fill=DOWN, anchor="ra")
    for col_i, (items, col) in enumerate(((bull, UP), (bear, DOWN))):
        for j, name in enumerate(items[:7]):
            kk = ease((t * sec - 0.5 - 0.12 * j - 0.2 * col_i) / 0.4)
            if kk <= 0:
                continue
            xx = x0 if col_i == 0 else (x0 + x1) // 2 + 10
            yy = 700 + j * 62
            cv2.circle(c.a, (xx + 14, yy + 18), 10, col, -1, cv2.LINE_AA)
            lab = name.upper().replace("PRICE VS ", "ABOVE " if col_i == 0 else "BELOW ")
            c.text((xx + 36, yy + 2), lab, fit("bold", 28, lab, (x1 - x0) // 2 - 60), fill=TXT)
    footer(c, f)
    return True


def _scene_candle(c, t, sec, f, ctx):
    cs = (f.get("_setup") or {}).get("candle")
    if not cs:
        return False
    rows = f["_rows"]
    header(c, f, ctx["channel"])
    ch = Chart(rows, 8)
    ch.grid(c, 4)
    ch.candles(c, ch.n, highlight=t)
    col = UP if cs["dir"] == "up" else DOWN if cs["dir"] == "down" else YEL
    xx = ch.x(ch.n - 1)
    k = ease((t * sec - 0.3) / 0.6)
    r = rows[-1]
    cv2.rectangle(c.a, (xx - 60, ch.y(r["h"]) - 20), (xx + 60, ch.y(r["l"]) + 20), col, max(int(5 * k), 1), cv2.LINE_AA)
    if k > 0.5:
        c.pill(W // 2 - 40, 372, cs["name"].upper(), font("anton", 44), col, anchor="c", pad=(20, 6))
    footer(c, f)
    return True


SETUP_FUNCS = {"structure": _scene_structure, "pattern": _scene_pattern, "divergence": _scene_divergence,
               "confluence": _scene_confluence, "volume": _scene_volume, "liquidity": _scene_liquidity,
               "scorecard": _scene_scorecard, "candle": _scene_candle}


def setup_ok(kind: str, f: dict) -> bool:
    su = f.get("_setup") or {}
    pt = su.get("pattern") or {}
    return {"structure": bool((su.get("structure") or {}).get("labels")), "pattern": bool(pt.get("lines") or pt.get("pattern")),
            "divergence": bool(su.get("div")), "confluence": bool(su.get("zones")), "volume": bool(su.get("vp")),
            "liquidity": bool(su.get("fvg") or su.get("sweep")), "scorecard": bool(su.get("bull") or su.get("bear")),
            "candle": bool(su.get("candle"))}.get(kind, False)

SCENE_FUNCS = {"weekly": _scene_weekly, "macd": _scene_macd, "fib": _scene_fib, "scenario": _scene_scenario,
               "sentiment": _scene_sentiment, "alts": _scene_alts, "versus": _scene_versus, "section": _scene_section,
               **SETUP_FUNCS}


def scene_ok(kind: str, f: dict, ctx: dict) -> bool:
    """Whether a new-type scene has the data it needs (otherwise the builder falls back to candles)."""
    fs = ctx.get("facts", {})
    if kind in SETUP_KINDS:
        return setup_ok(kind, f)
    return {"weekly": bool(f.get("_weekly")), "fib": bool(f.get("_fib")),
            "sentiment": bool(f.get("_fng") or (fs.get("BTC") or {}).get("_fng")),
            "alts": any(k in fs for k in ("ETH", "SOL", "XRP")), "versus": "BTC" in fs and "XAU" in fs,
            "scenario": bool(f["_levels"]["support"] or f["_levels"]["resistance"])}.get(kind, True)


def scene_frame(kind: str, t: float, sec: float, f: dict, ctx: dict) -> bytes:
    """t: 0..1 through the scene; sec: the scene's length in seconds."""
    c = Canvas()
    rows = f["_rows"]
    channel = ctx["channel"]
    grow = ease(t / min(1.0, 1.2 / max(sec, 0.1)))      # main reveal in ~1.2 s
    if kind in SCENE_FUNCS and SCENE_FUNCS[kind](c, t, sec, f, ctx):
        return c.frame()
    if kind == "price":
        acc = ACCENT.get(_sym(f), (120, 160, 255))
        c.text((W - 60, 70), channel.upper(), font("bold", 26), fill=DIM, anchor="ra")
        cv2.circle(c.a, (W // 2, 520), 80, acc, -1, cv2.LINE_AA)
        c.text((W // 2, 520), _sym(f)[:4], font("anton", 64), fill=(12, 14, 22), anchor="mm")
        c.text((W // 2, 680), f["asset"].upper(), font("anton", 96), anchor="mm")
        prev, last = rows[-2]["c"], rows[-1]["c"]
        c.text((W // 2, 840), money(prev + (last - prev) * ease(t * 1.6)), font("anton", 150), anchor="mm")
        c.pill(W // 2, 950, f"{f['change']}  {f['day'].upper()}", font("bold", 40), UP if f["up"] else DOWN, anchor="c")
        ch = Chart(rows, 30)
        old = (CY0, CY1)
        globals().update(CY0=1030, CY1=1140)
        ch.lo, ch.hi = min(r["c"] for r in ch.rows), max(r["c"] for r in ch.rows)
        ch.line(c, [r["c"] for r in ch.rows], UP if f["up"] else DOWN, grow * (ch.n - 1), 5)
        globals().update(CY0=old[0], CY1=old[1])
        footer(c, f)
        return c.frame()
    if kind == "board":
        c.text((60, 150), ctx.get("board_title", "MARKET BOARD"), font("anton", 72))
        c.text((60, 240), f["day"].upper() + " (UTC CLOSE)", font("bold", 30), fill=DIM)
        board = ctx["board"]
        mx = max(abs(float(b["change"].rstrip("%"))) for b in board) or 1
        for k, b in enumerate(board[:6]):
            y = 380 + k * 175
            acc = ACCENT.get(b["sym"], (120, 160, 255))
            cv2.circle(c.a, (110, y + 60), 44, acc, -1, cv2.LINE_AA)
            c.text((110, y + 60), b["sym"][:4], font("anton", 34), fill=(12, 14, 22), anchor="mm")
            c.text((180, y + 22), b["name"].upper(), font("anton", 46))
            c.text((180, y + 82), b["close"], font("bold", 34), fill=DIM)
            v = float(b["change"].rstrip("%"))
            wbar = int(170 * abs(v) / mx * ease((t * sec - 0.15 * k) / 0.8))
            col = UP if v >= 0 else DOWN
            cv2.rectangle(c.a, (560, y + 40), (560 + max(wbar, 4), y + 84), col, -1)
            c.text((SAFE_RIGHT, y + 62), b["change"], font("anton", 46), fill=col, anchor="rm")
        footer(c, f, stats=False)
        return c.frame()

    if kind == "intro":
        # channel card: what this channel covers, revealed line by line
        name = channel.upper()
        c.text((W // 2, 330), "DAILY MARKET BREAKDOWN", font("bold", 34), fill=DIM, anchor="mm")
        k0 = ease(t * sec / 0.5)
        c.text((W // 2, 450 + int(30 * (1 - k0))), name, fit("anton", 120, name, W - 120), anchor="mm")
        lw = int(360 * k0)
        cv2.line(c.a, (W // 2 - lw, 545), (W // 2 + lw, 545), (212, 175, 55), 6, cv2.LINE_AA)
        items = [("CHART ANALYSIS", (56, 189, 248)), ("NEWS IMPACT", (247, 147, 26)),
                 ("WHAT'S COMING NEXT", (232, 121, 249)), ("KEY LEVELS TO WATCH", UP)]
        for j, (label, col) in enumerate(items):
            k = ease((t * sec - 0.35 - 0.3 * j) / 0.45)
            if k <= 0:
                continue
            y = 640 + j * 140
            x0 = 140 + int(80 * (1 - k))
            card = c.a.copy()
            cv2.rectangle(card, (x0, y), (W - 140, y + 104), (22, 30, 50), -1)
            c.a = cv2.addWeighted(card, k, c.a, 1 - k, 0)
            cv2.circle(c.a, (x0 + 56, y + 52), 18, col, -1, cv2.LINE_AA)
            c.text((x0 + 100, y + 52), label, fit("anton", 54, label, W - 140 - x0 - 130), anchor="lm")
        c.text((W // 2, DISCLAIMER_Y), "Information only, not financial advice", font("reg", 24), fill=DIM, anchor="mm")
        return c.frame()
    if kind == "outro":
        # end screen: ask which coin to analyse next, point to the comments
        c.text((W // 2, 300), channel.upper(), font("bold", 34), fill=DIM, anchor="mm")
        words = ctx.get("ask_title", "WHICH COIN NEXT?").upper().split()
        lines = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [" ".join(words)]
        k0 = ease(t * sec / 0.5)
        big = min((fit("anton", 140, ln, W - 120) for ln in lines), key=lambda f_: f_.size)
        for j, ln in enumerate(lines):
            c.text((W // 2, 470 + j * 150 + int(40 * (1 - k0))), ln, big, anchor="mm")
        yb = 470 + len(lines) * 150 + 10
        c.pill(W // 2, yb, "COMMENT BELOW", font("anton", 60), (212, 175, 55), anchor="c", pad=(40, 18))
        bob = int(18 * math.sin(t * sec * 6))
        ya = yb + 150 + bob
        cv2.arrowedLine(c.a, (W // 2, ya), (W // 2, ya + 110), (212, 175, 55), 12, cv2.LINE_AA, tipLength=0.35)
        chips = [b["sym"] for b in ctx.get("board", [])][:6] or ["BTC", "ETH", "XAU"]
        cw = 150
        x = W // 2 - (len(chips) * cw + (len(chips) - 1) * 20) // 2
        for sym in chips:
            acc = ACCENT.get(sym, (120, 160, 255))
            cv2.circle(c.a, (x + cw // 2, 1150), 52, acc, -1, cv2.LINE_AA)
            c.text((x + cw // 2, 1150), sym[:4], font("anton", 38), fill=(12, 14, 22), anchor="mm")
            x += cw + 20
        c.text((W // 2, 1250), "+ MORE IN-DEPTH ANALYSIS EVERY DAY", font("bold", 32), fill=DIM, anchor="mm")
        c.text((W // 2, DISCLAIMER_Y), "Information only, not financial advice", font("reg", 24), fill=DIM, anchor="mm")
        return c.frame()
    if kind == "event":
        # upcoming scheduled events card (what's coming that can move the market)
        header(c, f, channel)
        c.text((60, 420), "COMING UP", font("anton", 80))
        c.text((60, 530), "HIGH-IMPACT US EVENTS  ·  TIMES IN UTC", font("bold", 28), fill=DIM)
        for j, e in enumerate(ctx.get("events", [])[:4]):
            k = ease((t * sec - 0.25 * j) / 0.5)
            if k <= 0:
                continue
            y = 600 + j * 140
            card = c.a.copy()
            cv2.rectangle(card, (60, y), (SAFE_RIGHT + 40, y + 124), (22, 30, 50), -1)
            c.a = cv2.addWeighted(card, k, c.a, 1 - k, 0)
            cv2.rectangle(c.a, (60, y), (72, y + 124), (232, 121, 249), -1)
            c.text((100, y + 22), f"{e['time']:%a %d %b  %H:%M}".upper(), font("bold", 28), fill=(232, 121, 249))
            title = e["title"] if len(e["title"]) <= 26 else e["title"][:25] + "…"
            c.text((100, y + 62), title, fit("anton", 50, title, SAFE_RIGHT - 120))
        footer(c, f)
        return c.frame()

    header(c, f, channel)
    if kind == "rsi" and "rsi" in f:
        cx, cy, R = W // 2 - 40, 900, 300
        for a0, a1, col in ((180, 234, UP), (234, 306, (90, 100, 125)), (306, 360, DOWN)):
            cv2.ellipse(c.a, (cx, cy), (R, R), 0, a0, a1, col, 34, cv2.LINE_AA)
        v = f["rsi"] * ease(t * 1.4)
        ang = math.radians(180 + 180 * v / 100)
        cv2.line(c.a, (cx, cy), (int(cx + (R - 60) * math.cos(ang)), int(cy + (R - 60) * math.sin(ang))), TXT, 10, cv2.LINE_AA)
        cv2.circle(c.a, (cx, cy), 22, TXT, -1, cv2.LINE_AA)
        c.text((cx, 560), "RSI (14 DAYS)", font("bold", 40), fill=DIM, anchor="mm")
        c.text((cx - R, cy + 50), "OVERSOLD 30", font("bold", 26), fill=UP, anchor="mm")
        c.text((cx + R, cy + 50), "OVERBOUGHT 70", font("bold", 26), fill=DOWN, anchor="mm")
        c.text((cx, cy + 130), str(round(v)), font("anton", 140), anchor="mm")
        c.text((cx, cy + 225), f["rsi_note"].upper(), font("bold", 34), fill=DIM, anchor="mm")
        footer(c, f)
        return c.frame()

    if kind == "news":
        ch = Chart(rows, 60)
        ch.candles(c, ch.n, dim=0.25)
        hl = ctx.get("headline")
        if hl:
            k = ease(t * sec / 0.5)
            lines = textwrap.wrap(hl["title"], 25)[:6]
            hh = 150 + 76 * len(lines)
            y0 = int(800 - hh // 2 + 80 * (1 - k))
            card = c.a.copy()
            cv2.rectangle(card, (60, y0), (SAFE_RIGHT + 40, y0 + hh), (24, 32, 54), -1)
            c.a = cv2.addWeighted(card, 0.92 * k, c.a, 1 - 0.92 * k, 0)
            cv2.rectangle(c.a, (60, y0), (72, y0 + hh), ACCENT.get(_sym(f), (120, 160, 255)), -1)
            c.text((100, y0 + 40), f"{hl['source'].upper()}  ·  {hl['time']:%d %b %H:%M} UTC", font("bold", 30),
                   fill=ACCENT.get(_sym(f), (120, 160, 255)))
            for j, ln in enumerate(lines):
                c.text((100, y0 + 110 + j * 76), ln, font("bold", 54))
        footer(c, f)
        return c.frame()

    # chart scenes
    lv = f["_levels"]
    ch = _chart_for(kind, f)
    ch.grid(c)
    reveal = grow * (ch.n - 1) if kind in ("candles", "averages") else ch.n
    ch.candles(c, reveal, dim=0.55 if kind in ("averages", "watch") else 1.0, highlight=t if kind != "averages" else 0)
    if kind == "averages":
        later = ease((t * sec - 0.9) / 1.2)
        for n, col in ((20, (56, 189, 248)), (50, (250, 204, 21)), (200, (232, 121, 249))):
            ch.line(c, _ma(rows, n, ch.n), col, later * (ch.n - 1), 5)
        for k, (n, col) in enumerate(((20, (56, 189, 248)), (50, (250, 204, 21)), (200, (232, 121, 249)))):
            c.pill(60 + k * 270, 345, f"{n}-DAY {f['ma'].get(f'{n}-day average', '')}", font("bold", 24), col, pad=(14, 8))
    if kind in ("levels", "watch"):
        fr = ease((t * sec - (0.2 if kind == "levels" else 0)) / 0.9)
        placed: list[int] = []
        for p, col, label in ([(p, UP, "SUPPORT") for p in lv["support"][:1 if kind == "watch" else 2]]
                              + [(p, DOWN, "RESISTANCE") for p in lv["resistance"][:1 if kind == "watch" else 2]]):
            yy = ch.y(p)
            _dashed(c, yy, CX0, CX1, col, fr)
            if fr > 0.6 and kind == "levels":       # the watch scene's arrows already carry the prices
                ly = yy - 50
                if any(abs(ly - q) < 46 for q in placed):   # two levels close together: label below the line
                    ly = yy + 12
                placed.append(ly)
                lx = CX0 + 10
                if ctx.get("_cam"):                    # keep the label inside the frame when the camera zooms
                    z, fx = ctx["_cam"]
                    lx = int(fx + (CX0 + 10 - fx) / z)
                c.pill(lx, ly, f"{label} {money(p)}", font("bold", 26), col, pad=(14, 8))
    if kind == "watch":
        last = rows[-1]["c"]
        x0, y0 = ch.x(ch.n - 1), ch.y(last)
        k = ease((t * sec - 0.6) / 1.0)
        for p, col, txt in ((lv["resistance"][0] if lv["resistance"] else None, UP, "IF ABOVE"),
                            (lv["support"][0] if lv["support"] else None, DOWN, "IF BELOW")):
            if p is None or k <= 0:
                continue
            y1 = int(y0 + (ch.y(p) - y0) * k)
            cv2.arrowedLine(c.a, (x0 - 140, y0), (x0 - 140, y1), col, 8, cv2.LINE_AA, tipLength=0.12)
            if k > 0.9:
                c.pill(x0 - 160, y1 + (-60 if col == UP else 14), f"{txt} {money(p)}", font("bold", 28), col, anchor="r", pad=(14, 8))
    footer(c, f)
    return c.frame()


def render_scene(kind: str, f: dict, ctx: dict, seconds: float, out: Path, fps: int = 30) -> Path:
    n = max(int(round(seconds * fps)), 1)
    cam = ctx.get("camera") or {}
    focus = None
    if cam.get("enabled", True) and kind in CHART_KINDS:
        ch = _chart_for(kind, f)                    # the camera aims at yesterday's candle
        focus = (min(ch.x(ch.n - 1) + 20, CX1), min(max(ch.y(f["_rows"][-1]["c"]), CY0 + 60), CY1 - 60))
        cam = dict(cam, _punch=kind not in ("averages", "watch"))   # these need the whole chart in view
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    try:
        for i in range(n):
            cover = i == 0 and ctx.get("_cover")     # the very first frame is what Instagram and TikTok use as the cover:
            if cover:                                # show the finished card, not the start of the animation
                fr = scene_frame(kind, 1.0, seconds, f, ctx)
            elif focus:
                z = camera_zoom(i / fps, seconds, cam)
                fr = scene_frame(kind, i / max(n - 1, 1), seconds, f, dict(ctx, _cam=(z, focus[0])))
                fr = apply_camera(np.frombuffer(fr, np.uint8).reshape(H, W, 3), z, *focus).tobytes()
            else:
                fr = scene_frame(kind, i / max(n - 1, 1), seconds, f, ctx)
            if i < 6 and n > 12 and not ctx.get("_cover"):   # a quick pop-in: 3% zoom settling + brightness lift (0.2 s)
                k = ease(i / 6)
                z = 1.03 - 0.03 * k
                a = np.frombuffer(fr, np.uint8).reshape(H, W, 3)
                m = np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]])
                a = cv2.warpAffine(a, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fr = cv2.convertScaleAbs(a, alpha=0.55 + 0.45 * k).tobytes()
            p.stdin.write(fr)
    finally:
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on scene {kind}")
    return out
