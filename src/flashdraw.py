"""Pictures for the short vertical videos (src/flash.py): moving charts from the first frame, one big line of text per beat.
1080x1920, 30 fps. OpenCV draws the shapes with sub-pixel positions (scrolling candles would jitter otherwise), Pillow the text."""
from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .analysis import money
from .render import ease, fit, font

W, H = 1080, 1920
BOX = (44, 640, 770, 1235)                 # the chart; its price tags end at x 935, left of the apps' buttons
TXT, DIM, GRID = (240, 244, 252), (142, 153, 176), (30, 38, 56)
UP, DOWN, HOT = (34, 197, 94), (240, 68, 68), (255, 209, 61)
ACC = {"XAU": (255, 196, 46), "XAG": (190, 202, 220), "BTC": (247, 147, 26), "ETH": (128, 150, 255), "SOL": (170, 100, 255)}
SH = 4                                     # fixed-point bits for cv2's sub-pixel drawing


def smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@lru_cache(None)
def background(acc: tuple) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.empty((H, W, 3), np.float32)
    g = yy / H
    for k, (a, b) in enumerate(zip((7, 10, 19), (13, 18, 32))):
        img[:, :, k] = a * (1 - g) + b * g
    glow = np.exp(-(((xx - W * 0.42) / 620) ** 2 + ((yy - 900) / 560) ** 2)) * 0.075
    img += glow[:, :, None] * np.array(acc, np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


class C:
    """Shapes go on a numpy array, text on a Pillow view of it; switching merges them."""

    def __init__(self, acc):
        self._a, self._i = background(tuple(acc)).copy(), None

    @property
    def a(self) -> np.ndarray:
        if self._i is not None:
            self._a, self._i = np.asarray(self._i).copy(), None
        return self._a

    def d(self) -> ImageDraw.ImageDraw:
        if self._i is None:
            self._i = Image.fromarray(self._a)
        return ImageDraw.Draw(self._i)

    def text(self, xy, s, f, fill=TXT, anchor="la", stroke=0):
        self.d().text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=(5, 8, 15))

    def pill(self, x, y, s, f, bg, fg=(255, 255, 255), anchor="lm", pad=(20, 12), radius=None):
        d = self.d()
        l, t, r, b = d.textbbox((0, 0), s, font=f, anchor="lt")
        w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
        x0 = x if anchor[0] == "l" else x - w if anchor[0] == "r" else x - w // 2
        y0 = y if anchor[1] == "a" else y - h // 2
        d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=h // 2 if radius is None else radius, fill=bg)
        d.text((x0 + pad[0] - l, y0 + pad[1] - t), s, font=f, fill=fg, anchor="lt")
        return x0, y0, x0 + w, y0 + h

    def line(self, p, q, col, w=2):
        k = 1 << SH
        cv2.line(self.a, (int(p[0] * k), int(p[1] * k)), (int(q[0] * k), int(q[1] * k)), col, w, cv2.LINE_AA, SH)

    def rect(self, x0, y0, x1, y1, col):
        k = 1 << SH
        cv2.fillPoly(self.a, [np.array([[x0 * k, y0 * k], [x1 * k, y0 * k], [x1 * k, y1 * k], [x0 * k, y1 * k]], np.int32)], col, cv2.LINE_AA, SH)

    def dash(self, y, x0, x1, col, frac=1.0, w=3):
        xe, x = x0 + (x1 - x0) * frac, x0
        while x < xe:
            self.line((x, y), (min(x + 18, xe), y), col, w)
            x += 30

    def dot(self, x, y, r, col, ring=0.0):
        k = 1 << SH
        cv2.circle(self.a, (int(x * k), int(y * k)), int(r * k), col, -1, cv2.LINE_AA, SH)
        if ring:
            cv2.circle(self.a, (int(x * k), int(y * k)), int((r + 6 + 16 * ring) * k), tuple(int(v * (1 - ring) + 12 * ring) for v in col), 3, cv2.LINE_AA, SH)


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Moves labels apart so none overlap, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    over = out[order[-1]] - hi if order else 0
    if over > 0:
        out[order[-1]] = hi
        for a, b in zip(reversed(order[:-1]), reversed(order[1:])):
            out[a] = min(out[a], out[b] - gap)
    if order and out[order[0]] < lo:
        d = lo - out[order[0]]
        out = [y + d for y in out]
    return out


# ---------------------------------------------------------------- moving candles
class Replay:
    """A chart that plays forward candle by candle. `head` may be fractional: the newest candle is still forming then."""

    def __init__(self, rows: list[dict], window: int, lines: list[float] = ()):
        self.r, self.w0, self.lines = rows, window, list(lines)

    def range(self, head: float, window: float) -> tuple[float, float]:
        def at(i):
            i = max(min(i, len(self.r) - 1), 1)
            win = self.r[max(int(i - window), 0):i + 1]
            return min(r["l"] for r in win), max(r["h"] for r in win)
        lo = hi = wt = 0.0
        for k in range(-5, 6):                                       # averaged over neighbours: the axis glides, it doesn't jump
            i, f = int(math.floor(head)) + k, head - math.floor(head)
            for j, m in ((i, 1 - f), (i + 1, f)):
                a, b = at(j)
                g = m * (6 - abs(k))
                lo, hi, wt = lo + a * g, hi + b * g, wt + g
        return lo / wt, hi / wt

    @staticmethod
    def forming(r: dict, f: float) -> tuple[float, float, float, float]:
        o, h, l, c = r["o"], r["h"], r["l"], r["c"]
        a, b = (l, h) if c >= o else (h, l)
        p = o + (a - o) * f / 0.3 if f < 0.3 else a + (b - a) * (f - 0.3) / 0.4 if f < 0.7 else b + (c - b) * (f - 0.7) / 0.3
        hh = max(o, p, *([a] if f >= 0.3 else []), *([b] if f >= 0.7 else []))
        ll = min(o, p, *([a] if f >= 0.3 else []), *([b] if f >= 0.7 else []))
        return o, hh, ll, p

    def draw(self, c: C, head: float, window: float | None = None, pulse: float = 0.0, dim: float = 1.0, box=BOX, show_lines: list[tuple] = (),
             marks: list[tuple] = (), tag: bool = True, zoom_to: list[float] = ()) -> dict:
        x0, y0, x1, y1 = box
        n = window or self.w0
        lo, hi = self.range(head, n)
        for v, k in zoom_to:                                          # levels outside the visible prices slide into view
            lo, hi = min(lo, lo + (v - lo) * k), max(hi, hi + (v - hi) * k)
        pad = (hi - lo) * 0.09
        lo, hi = lo - pad, hi + pad
        Y = lambda p: y1 - (p - lo) / (hi - lo) * (y1 - y0)           # noqa: E731
        step = (x1 - x0) / (n + 1.5)
        X = lambda i: x1 - step * (head - i + 1.1)                    # noqa: E731
        raw = (hi - lo) / 5
        mag = 10 ** math.floor(math.log10(raw))
        gap = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
        p = math.ceil(lo / gap) * gap
        while p < hi:
            c.line((x0, Y(p)), (x1, Y(p)), GRID, 1)
            c.text((x1 + 16, Y(p)), money(p) if gap >= 1 or p < 1000 else f"${p:,.0f}", font("bold", 22), fill=(92, 102, 124), anchor="lm")
            p += gap
        bw, last = max(step * 0.66, 2.2), None
        fi = int(math.floor(head))
        for i in range(max(fi - int(n) - 1, 0), min(fi + 1, len(self.r) - 1) + 1):
            if X(i) < x0 + bw / 2:
                continue
            if i <= fi:
                o, h, l, cl = (self.r[i][k] for k in "ohlc")
            else:
                if head - fi < 0.02:
                    continue
                o, h, l, cl = self.forming(self.r[i], head - fi)
            col = UP if cl >= o else DOWN
            if dim < 1:
                col = tuple(int(v * dim + b * (1 - dim)) for v, b in zip(col, (12, 17, 30)))
            xx = X(i)
            c.line((xx, Y(h)), (xx, Y(l)), col, max(int(step * 0.13), 2))
            a, b = sorted((Y(o), Y(cl)))
            c.rect(xx - bw / 2, a, xx + bw / 2, max(b, a + 2.5), col)
            last = (xx, cl, o)
        for v, label, col, k in show_lines:
            if k > 0 and y0 - 30 < Y(v) < y1 + 30:
                c.dash(Y(v), x0, x1, col, ease(k), 5)
                if k > 0.35:
                    c.pill(x0 + 4, Y(v) - 34, label, font("anton", 38), col, fg=(255, 255, 255), pad=(16, 9), radius=12)
        for i, label, col, k, above in marks:
            if k > 0 and x0 + 20 < X(i) <= x1 + 4:
                r = self.r[min(int(i), len(self.r) - 1)]
                yy = Y(r["h"]) - 20 if above else Y(r["l"]) + 20
                c.dot(X(i), Y(r["h"] if above else r["l"]), 10, col)
                f = font("anton", 40)
                half = f.getlength(label) / 2 + 20
                c.pill(int(min(max(X(i), x0 + half), 920 - half)), int(yy + (-34 if above else 34)), label, f, col, fg=(12, 14, 22), anchor="mm", pad=(16, 10), radius=12)
        if last and tag:
            xx, cl, o = last
            col = UP if cl >= o else DOWN
            c.dash(Y(cl), xx, x1 + 4, col, 1.0, 2)
            c.dot(xx, Y(cl), 7, (255, 255, 255), pulse)
            c.pill(x1 + 8, int(Y(cl)), money(cl), font("bold", 28), col, pad=(10, 9), radius=8)
        return {"Y": Y, "X": X}


# ---------------------------------------------------------------- beats
def _head(c: C, lines: list[str], t: float, hot: int = 0, y: int = 215, still: bool = False):
    """The line that tells the story without sound: up to two rows, the hot one in yellow."""
    lines = [x for x in lines if x][:2]
    sizes = [fit("anton", 138 if len(lines) > 1 else 156, x.upper(), 960) for x in lines]
    for k, (x, f) in enumerate(zip(lines, sizes)):
        a = 1.0 if still else ease((t - 0.07 * k) / 0.22)
        if a <= 0:
            return
        size = f.size if a >= 1 else max(int(f.size * (0.72 + 0.28 * a)), 20)
        if still and k == hot:                                         # the opening: dark on a bright box, the first thing the eye lands on
            fb = font("anton", int(f.size * 0.94))
            y += 22 if k else -14
            w = fb.getlength(x.upper()) / 2 + 34
            c.d().rounded_rectangle((W // 2 - w, y + 2, W // 2 + w, y + int(f.size * 1.26)), radius=26, fill=HOT)
            c.text((W // 2, y + 2 + int(f.size * 0.63)), x.upper(), fb, fill=(10, 13, 22), anchor="mm")
            y += int(f.size * 1.36)
            continue
        c.text((W // 2, y + (f.size - size) // 2), x.upper(), font("anton", size), fill=HOT if k == hot else TXT, anchor="ma", stroke=8)
        y += int(f.size * 1.2)


def _axis_lines(c: C, box, vals, fmt, lo, hi):
    x0, y0, x1, y1 = box
    for v in vals:
        yy = y1 - (v - lo) / (hi - lo) * (y1 - y0)
        c.line((x0, yy), (x1, yy), GRID, 1)
        c.text((x1 + 14, yy), fmt(v), font("bold", 24), fill=(92, 102, 124), anchor="lm")


def b_replay(c, t, sec, b, st):
    rp, end = b["rp"], len(b["rp"].r) - 1
    s = b.get("start", max(end - rp.w0 * 1.4, rp.w0 * 0.5))
    play = max(min(sec * 0.86, sec - 0.35), 0.6)
    if b.get("rewind") and t < 0.42:
        head = end + (s - end) * smooth(t / 0.42)
    elif b.get("hold"):
        head = end
    else:
        t0 = 0.42 if b.get("rewind") else 0.0
        head = s + (end - s) * min(smooth((t - t0) / (play - t0)) * 0.55 + 0.45 * min(max((t - t0) / (play - t0), 0), 1), 1)
    w = b.get("zoom")
    win = w[0] + (w[1] - w[0]) * smooth(t / max(sec * 0.8, 0.5)) if w else None
    ln = [(v, lab, col, (t - at) / 0.45) for v, lab, col, at in b.get("levels", [])]
    zt = [(v, smooth((t - at + 0.25) / 0.6)) for v, _, _, at in b.get("levels", [])]
    mk = [(i, lab, col, (0 if head < i else 1) if not b.get("hold") else (t - 0.1) / 0.2, ab) for i, lab, col, ab in b.get("marks", [])]
    rp.draw(c, head, win, pulse=(t * 1.3) % 1 if head >= end - 0.01 else 0.0, show_lines=ln, marks=mk, zoom_to=zt, dim=b.get("dim", 1.0))
    if b.get("dates"):
        r = rp.r[min(int(round(head)), end)]
        c.pill(BOX[0] + 6, BOX[1] - 22, f"{int(r['t'][8:])} {'JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split()[int(r['t'][5:7]) - 1]} {r['t'][:4]}",
               font("anton", 44), (28, 37, 58), fg=TXT, pad=(18, 11), radius=12)


def b_lines(c, t, sec, b, st):
    """Lines that race each other, or the current one against history. pts = [(x, y)], drawn left to right."""
    box = (44, 660, b.get("x1", 770), 1225)
    x0, y0, x1, y1 = box
    S, (xa, xb), (lo, hi) = b["series"], b["xr"], b["yr"]
    _axis_lines(c, box, b.get("ticks", []), b["fmt"], lo, hi)
    run = max(min(sec * b.get("speed", 0.8), sec - 0.3), 0.9)
    if b.get("rewind") and t < 0.42:                                  # frame one is the finished chart: it is also the cover
        p = 1 - (1 - b.get("from", 0.0)) * smooth(t / 0.42)
    else:
        t0 = 0.42 if b.get("rewind") else 0.0
        p = b.get("from", 0.0) + (1 - b.get("from", 0.0)) * smooth((t - t0) / (run - t0))
    X = lambda v: x0 + (v - xa) / (xb - xa) * (x1 - x0)               # noqa: E731
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)               # noqa: E731
    now, ends = xa + (xb - xa) * p, []
    for s in S:
        lim = xb if s.get("full") else now
        pts = [(X(x), Y(y)) for x, y in s["pts"] if x <= lim]
        if len(pts) < 2:
            continue
        nxt = next(((x, y) for x, y in s["pts"] if x > lim), None)
        if nxt and s["pts"][len(pts) - 1][0] < lim:                   # the tip moves smoothly between two days
            q = s["pts"][len(pts) - 1]
            f = (lim - q[0]) / (nxt[0] - q[0])
            pts.append((X(lim), Y(q[1] + (nxt[1] - q[1]) * f)))
        cv2.polylines(c.a, [np.array([(px * 16, py * 16) for px, py in pts], np.int32)], False, s["col"], s.get("w", 5), cv2.LINE_AA, SH)
        val = lo + (y1 - pts[-1][1]) / (y1 - y0) * (hi - lo)
        ends.append((s, pts[-1], val))
    for s, (px, py), _ in ends:
        c.dot(px, py, 9 if s.get("w", 5) > 5 else 7, s["col"], (t * 1.3) % 1 if s.get("live") else 0.0)
    if b.get("tags", True) and ends:
        ys = spread([py for _, (_, py), _ in ends], 62, y0 - 10, y1 + 10)
        for (s, (px, py), val), yy in zip(ends, ys):
            lab = s["name"] if not b.get("values") else f"{s['name']} {b['vfmt'](val)}"
            f = font("anton", 36)
            wd = f.getlength(lab) + 28
            xx = min(px + 18, 938 - wd)
            c.pill(int(xx), int(yy), lab, f, s["col"], fg=(12, 14, 22) if sum(s["col"]) > 380 else (255, 255, 255), pad=(14, 9), radius=10)
    for x, y, lab, col, at, above in b.get("marks", []):
        k = ease((t - at) / 0.3) if at is not None else ease((now - x) / ((xb - xa) * 0.03))         # None: when the line gets there
        if k > 0:
            c.dot(X(x), Y(y), 12 * k, col)
            f = font("anton", 40)
            half = f.getlength(lab) / 2 + 18
            c.pill(int(min(max(X(x), x0 + half), 935 - half)), int(Y(y) + (-48 if above else 48)), lab, f, col, fg=(12, 14, 22), anchor="mm", pad=(16, 10), radius=12)


def b_dots(c, t, sec, b, st):
    """One dot per case, so a percentage becomes something you can see."""
    n, k = b["n"], b["k"]
    cols = max(int(math.ceil(math.sqrt(n * 1.55))), 8)
    rows = math.ceil(n / cols)
    x0, y0, x1, y1 = 90, 640, 930, 1010
    g = min((x1 - x0) / cols, (y1 - y0) / rows)
    ox, oy = (x0 + x1) / 2 - g * cols / 2, (y0 + y1) / 2 - g * rows / 2
    seq = b["seq"]
    shown = int(n * smooth(t / max(sec * 0.62, 0.5)))
    good = 0
    for i in range(n):
        x, y = ox + g * (i % cols + 0.5), oy + g * (i // cols + 0.5)
        if i < shown:
            good += seq[i]
            c.dot(x, y, g * 0.36, UP if seq[i] else DOWN)
        else:
            c.dot(x, y, g * 0.3, (30, 38, 56))
    for x, v, lab, col in ((290, good, b["yes"], UP), (730, shown - good, b["no"], DOWN)):
        c.text((x, 1040), str(v), font("anton", 130), fill=col, anchor="ma")
        c.text((x, 1195), lab.upper(), font("anton", 44), fill=TXT, anchor="ma")


def b_poll(c, t, sec, b, st):
    if b.get("rp"):
        rp = b["rp"]
        rp.draw(c, len(rp.r) - 1, None, dim=0.4, tag=False)
    bob = math.sin(t * 5.2) * 12
    ca, cb = b.get("cols", (UP, DOWN))
    for x0, x1, lab, col, s in ((70, 470, b["a"], ca, -1), (500, 900, b["b"], cb, 1)):
        fg = (12, 14, 22) if sum(col) > 430 else (255, 255, 255)
        k = ease(t / 0.25) if not b.get("still") else 1.0
        yy = 780 + (1 - k) * 90 * s + bob * s
        c.d().rounded_rectangle((x0, yy, x1, yy + 300), radius=36, fill=col)
        cx = (x0 + x1) // 2
        if b.get("arrows", True):
            tri = [(cx - 62, yy + 150), (cx + 62, yy + 150), (cx, yy + 48)] if s < 0 else [(cx - 62, yy + 52), (cx + 62, yy + 52), (cx, yy + 154)]
            c.d().polygon(tri, fill=(255, 255, 255))
            c.text((cx, yy + 222), lab, fit("anton", 88, lab, 350), fill=fg, anchor="mm")
        else:
            c.text((cx, yy + 150), lab, fit("anton", 110, lab, 350), fill=fg, anchor="mm")
    left = max(1 - t / max(sec - 0.1, 0.5), 0)
    c.d().rounded_rectangle((70, 1140, 900, 1158), radius=9, fill=(28, 36, 54))
    c.d().rounded_rectangle((70, 1140, 70 + max(int(830 * left), 18), 1158), radius=9, fill=HOT)
    c.text((485, 1180), b.get("ask", "COMMENT YOUR ANSWER"), fit("anton", 56, b.get("ask", "COMMENT YOUR ANSWER"), 820), fill=TXT, anchor="ma")


def b_stat(c, t, sec, b, st):
    k = 1.0 if st.get("first") else ease(t / 0.55)
    s = b["fmt"](b["value"] * k)
    c.text((490, 860), s, fit("anton", 330, b["fmt"](b["value"]), 800), fill=b.get("col", HOT), anchor="mm", stroke=6)
    c.text((490, 1075), b["label"].upper(), fit("anton", 60, b["label"].upper(), 830), anchor="mm")
    if b.get("sub") and t > 0.45:
        c.pill(490, 1165, b["sub"].upper(), fit("anton", 44, b["sub"].upper(), 760), (30, 39, 60), fg=TXT, anchor="mm", pad=(24, 14), radius=14)


def b_effect(c, t, sec, b, st):
    """If the number is higher or lower: what usually moves which way."""
    for j, (head, col, arrows) in enumerate(b["rows"]):
        k = ease((t - sec * 0.42 * j) / 0.3)
        if k <= 0:
            continue
        y0 = 650 + j * 300
        c.d().rounded_rectangle((60, y0, 930, y0 + 270), radius=26, fill=(20, 27, 44), outline=col, width=4)
        c.text((95, y0 + 22), head, font("anton", 62), fill=col)
        for q, (n, up) in enumerate(arrows):
            if t < sec * 0.42 * j + 0.18 * (q + 1):
                continue
            cx = 95 + q * 275
            tri = [(cx, y0 + 214), (cx + 56, y0 + 214), (cx + 28, y0 + 160)] if up else [(cx, y0 + 160), (cx + 56, y0 + 160), (cx + 28, y0 + 214)]
            c.d().polygon(tri, fill=UP if up else DOWN)
            c.text((cx + 72, y0 + 188), n, font("anton", 52), anchor="lm")


def b_bars(c, t, sec, b, st):
    n = b.get("room") or len(b["rows"])
    pitch, top, tall, size = {1: (250, 80, 90, 52), 2: (250, 80, 90, 52), 3: (192, 62, 84, 44)}.get(n, (148, 50, 72, 36))
    first = 690 if n < 3 else 645
    for j, (lab, v, col, *txt) in enumerate(b["rows"]):
        k = ease((t - 0.35 * j) / 0.7) if "new" not in b else 1.0 if j < b["new"] else ease(t / 0.6)       # "new": only this row grows
        y0 = first + j * pitch
        c.text((70, y0), lab.upper(), fit("anton", size, lab.upper(), 840), fill=TXT)
        c.d().rounded_rectangle((70, y0 + top, 900, y0 + top + tall), radius=18, fill=(24, 32, 50))
        if k > 0:
            c.d().rounded_rectangle((70, y0 + top, 70 + max(int(830 * v / 100 * k), 40), y0 + top + tall), radius=18, fill=col)
            s = txt[0] if txt else f"{v * k:.0f}%"
            f = font("anton", 64 if n < 4 else 52)
            inside = 830 * v / 100 > f.getlength(s) + 50
            c.text((94 if inside else 70 + max(830 * v / 100, 40) + 20, y0 + top + tall / 2), s, f, fill=(12, 14, 22) if inside else TXT, anchor="lm")
    x = 70 + 415
    if not b.get("plain"):                      # the 50% line
        c.d().line((x, first + top - 20, x, first + (n - 1) * pitch + top + tall + 15), fill=(150, 160, 182), width=3)


def b_picks(c, t, sec, b, st):
    """Four tiles to choose from."""
    for j, (name, col) in enumerate(b["options"][:4]):
        k = ease((t - 0.09 * j) / 0.25)
        if k <= 0:
            continue
        x0, y0 = 60 + (j % 2) * 440, 660 + (j // 2) * 235 + (1 - k) * 60 + math.sin(t * 5 + j * 1.6) * 7
        c.d().rounded_rectangle((x0, y0, x0 + 420, y0 + 210), radius=30, fill=col)
        c.text((x0 + 210, y0 + 105), name.upper(), fit("anton", 92, name.upper(), 370), fill=(12, 14, 22), anchor="mm")
    c.text((490, 1172), b.get("ask", "COMMENT YOURS"), font("anton", 58), fill=TXT, anchor="ma")


BEATS = {"picks": b_picks, "replay": b_replay, "lines": b_lines, "dots": b_dots, "poll": b_poll, "stat": b_stat, "effect": b_effect, "bars": b_bars}


def frame(c: C, b: dict, t: float, sec: float, glob: dict, first: bool) -> np.ndarray:
    BEATS[b["kind"]](c, t, sec, b, dict(glob, first=first))
    _head(c, b["head"], t, b.get("hot", 0), still=first)
    # name and date sit under the words: at the top of the frame TikTok's own tabs cover them (seen in Buffer's preview, 23 Dec 2026)
    c.text((490, 1424), f"OVERNIGHT CHARTS  ·  {glob['day'].upper()}", font("bold", 23), fill=DIM, anchor="mm")
    c.text((490, 1457), glob["foot"], font("reg", 21), fill=(104, 114, 136), anchor="mm")
    return c.a


def draw(beats: list[dict], secs: list[float], glob: dict, out: Path, fps: int = 30) -> Path:
    """All beats into one silent clip. A short push-in at every cut keeps it moving."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    at, f0 = 0.0, 0
    for j, (b, sec) in enumerate(zip(beats, secs)):
        f1 = round((at + sec) * fps)
        for i in range(f1 - f0):
            t = i / fps
            a = frame(C(glob["acc"]), b, t, sec, glob, first=j == 0)
            if j and t < 0.2:                                          # each new beat lands with a small zoom
                z = 1.05 - 0.05 * ease(t / 0.2)
                m = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * 900]])
                a = cv2.warpAffine(a, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            p.stdin.write(a.tobytes())
        at, f0 = at + sec, f1
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not write the short video")
    return out


def still(b: dict, t: float, sec: float, glob: dict, first: bool = False) -> np.ndarray:
    return frame(C(glob["acc"]), b, t, sec, glob, first)
