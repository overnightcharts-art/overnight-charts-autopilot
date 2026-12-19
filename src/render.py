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
        d.text((x0 + pad[0], y + pad[1] - t), s, font=f, fill=fg)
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
    def __init__(self, rows: list[dict], n: int, extra: list[float] = ()):
        self.rows = rows[-n:]
        lo = min(min(r["l"] for r in self.rows), *extra) if extra else min(r["l"] for r in self.rows)
        hi = max(max(r["h"] for r in self.rows), *extra) if extra else max(r["h"] for r in self.rows)
        pad = (hi - lo) * 0.08
        self.lo, self.hi = lo - pad, hi + pad
        self.n = len(self.rows)

    def y(self, p: float) -> int:
        return int(CY1 - (p - self.lo) / (self.hi - self.lo) * (CY1 - CY0))

    def x(self, i: float) -> int:
        step = (CX1 - CX0) / self.n
        return int(CX0 + step * (i + 0.5))

    def grid(self, c: Canvas):
        for k in range(6):
            p = self.lo + (self.hi - self.lo) * (k + 0.5) / 6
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


def scene_frame(kind: str, t: float, sec: float, f: dict, ctx: dict) -> bytes:
    """t: 0..1 through the scene; sec: the scene's length in seconds."""
    c = Canvas()
    rows = f["_rows"]
    channel = ctx["channel"]
    grow = ease(t / min(1.0, 1.2 / max(sec, 0.1)))      # main reveal in ~1.2 s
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
            if focus:
                z = camera_zoom(i / fps, seconds, cam)
                fr = scene_frame(kind, i / max(n - 1, 1), seconds, f, dict(ctx, _cam=(z, focus[0])))
                fr = apply_camera(np.frombuffer(fr, np.uint8).reshape(H, W, 3), z, *focus).tobytes()
            else:
                fr = scene_frame(kind, i / max(n - 1, 1), seconds, f, ctx)
            p.stdin.write(fr)
    finally:
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on scene {kind}")
    return out
