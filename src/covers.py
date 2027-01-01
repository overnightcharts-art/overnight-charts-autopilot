"""Covers for the long YouTube video: one look per weekday format, so five videos in a row don't look like the same one.

- The week ahead: blue, the last sessions as a line and the five days still to come as empty columns.
- The level: gold with dark letters, one line right across the picture.
- The event: red, the name of the release is the biggest thing on it.
- The history check: violet, the number of past cases, and every one of them as a bar.
- Head to head: two markets side by side, the ones the title names.
Everything drawn comes from the day's own data. `draw` returns None when a format has no layout or its data is missing, and
wide.cover then draws the classic cover: a cover must never stop a video."""
from __future__ import annotations

import datetime as dt
import re

import cv2
import numpy as np

from .render import DOWN, TXT, UP, ease, fit, font

W, H = 1920, 1080
DARK, AMBER = (13, 17, 28), (255, 205, 64)
RELEASES = ((r"\bPCE\b", "PCE"), (r"\bCPI\b", "CPI"), (r"\bPPI\b", "PPI"), (r"Non-?Farm|Unemployment Rate|Employment Change", "JOBS"),
            (r"FOMC|Fed(?:eral)? Funds|Fed Chair", "FED"), (r"\bGDP\b", "GDP"), (r"Retail Sales", "RETAIL"), (r"\bISM\b|\bPMI\b", "PMI"))


def _ground(top, low) -> np.ndarray:
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    return (np.array(top, np.float32) * (1 - g) + np.array(low, np.float32) * g).repeat(W, axis=1).astype(np.uint8)


def _words(c, x, y, s, size, width, fill, edge=DARK, anchor="ls", line=14):
    """Huge letters standing on the line y; returns the box they fill."""
    q = fit("anton", size, s, width)
    kw = {"stroke_width": line, "stroke_fill": edge} if edge else {}
    c.pil().text((x, y), s, font=q, fill=fill, anchor=anchor, **kw)
    return c.pil().textbbox((x, y), s, font=q, anchor=anchor)


def _pill(c, x, y, s, size, width, bg, fg, anchor="l"):
    return c.pill(x, y, s, fit("anton", size, s, width), bg, fg=fg, pad=(34, 20), anchor=anchor)


def _line(vals, box):
    x0, y0, x1, y1 = box
    lo, hi = min(vals), max(vals)
    return [(int(x0 + (x1 - x0) * i / (len(vals) - 1)), int(y1 - (v - lo) / ((hi - lo) or 1) * (y1 - y0))) for i, v in enumerate(vals)]


def _split(big: str, f: dict) -> tuple[str, str]:
    """'GOLD $3,620' -> ('GOLD', '$3,620'); the price falls back to the day's close."""
    m = re.search(r"\$?\d[\d,.]*\d", big)
    return (re.sub(r"\s+", " ", big.replace(m.group(0), " ") if m else big).strip(" ,.;:").upper() or f["asset"].upper(), m.group(0) if m else str(f["close"]))


def _week(C, big, small, f, ctx, k, low):
    c = C(_ground((6, 34, 62), (4, 74, 104)))
    name, price = _split(big, f)
    rows = f["_rows"][-22:]
    x0, x1, x2 = 880, 1230, 1880
    pts = _line([r["c"] for r in rows], (x0, 250, x1, low - 150))[:max(int(len(rows) * k), 2)]
    a = c.a
    day = dt.datetime.now(dt.timezone.utc).date() if not ctx.get("today") else ctx["today"]
    monday = day - dt.timedelta(days=day.weekday())
    tags = {}
    for e in ctx.get("events") or []:
        tag = next((n for p, n in RELEASES if re.search(p, e["title"], re.I)), "")
        if tag and 0 <= (e["time"].date() - monday).days < 5:
            tags.setdefault((e["time"].date() - monday).days, tag)
    w = (x2 - x1 - 40) // 5
    for i in range(5):
        xa = x1 + 40 + i * w
        hot = i in tags
        shade = a[150:low, xa:xa + w - 12]
        a[150:low, xa:xa + w - 12] = cv2.addWeighted(shade, 0.72 if hot else 0.86, np.full_like(shade, AMBER if hot else (255, 255, 255)), 0.28 if hot else 0.14, 0)
    cv2.polylines(a, [np.array(pts, np.int32)], False, AMBER, 12, cv2.LINE_AA)
    cv2.circle(a, pts[-1], 20, (255, 255, 255), -1, cv2.LINE_AA)
    for i, d in enumerate(("MON", "TUE", "WED", "THU", "FRI")):
        xm = x1 + 40 + i * w + (w - 12) // 2
        c.text((xm, 176), d, font("anton", 44), fill=TXT, anchor="mt")
        if i in tags:
            c.text((xm, (150 + low) // 2), tags[i], fit("anton", 60, tags[i], w - 24), fill=AMBER, anchor="mm")
        else:
            c.text((xm, (150 + low) // 2), "?", font("anton", 110), fill=(150, 196, 214), anchor="mm")
    _words(c, 70, 400, name, 300, 760, TXT, (3, 22, 40))
    _words(c, 70, 730, price, 300, 780, AMBER, (3, 22, 40))
    if small:
        _pill(c, 74, 790, small, 92, 760, (255, 255, 255), (4, 46, 74))
    return c.a


def _level(C, big, small, f, ctx, k, low):
    lv = [(p, side) for side in ("support", "resistance") for p in (f.get("_levels") or {}).get(side, [])[:1]]
    if not lv:
        return None
    name, price = _split(big, f)
    said, close = float(re.sub(r"[^\d.]", "", price).strip(".") or 0), f["_rows"][-1]["c"]
    near = said if any(abs(p - said) < p * 0.005 for p, _ in lv) else close          # the level the title names, else the closest one
    level, side = min(lv, key=lambda x: abs(x[0] - near))
    c = C(_ground((255, 204, 62), (240, 160, 20)))
    rows = f["_rows"][-24:]
    lo, hi = min([r["l"] for r in rows] + [level]), max([r["h"] for r in rows] + [level])
    y = lambda p: int(low - 60 - (p - lo) / ((hi - lo) or 1) * (low - 210))   # noqa: E731
    a, x0, x1 = c.a, 960, 1860
    n = max(int(len(rows) * k), 1)
    bw = int((x1 - x0) / len(rows) * 0.66)
    for i, r in enumerate(rows[:n]):
        xx, up = int(x0 + (x1 - x0) * (i + 0.5) / len(rows)), r["c"] >= r["o"]
        cv2.line(a, (xx, y(r["h"])), (xx, y(r["l"])), DARK, 4, cv2.LINE_AA)
        ya, yb = sorted((y(r["o"]), y(r["c"])))
        cv2.rectangle(a, (xx - bw // 2, ya), (xx + bw // 2, max(yb, ya + 4)), (255, 244, 214) if up else DARK, -1)
        cv2.rectangle(a, (xx - bw // 2, ya), (xx + bw // 2, max(yb, ya + 4)), DARK, 3)
    yl = y(level)
    cv2.rectangle(a, (0, yl - 9), (W, yl + 9), (200, 24, 36), -1)
    tag = f"{'SUPPORT' if side == 'support' else 'RESISTANCE'} ${level:,.0f}" if level >= 100 else f"{side.upper()} ${level:,.2f}"
    under = yl > low * 0.55                                           # the words stand on the free side of the line
    top, end = (120, yl - 96) if under else (yl + 90, low - (130 if small else 20))
    s1, s2 = int((end - top) * 0.40), int((end - top) * 0.46)
    _words(c, 66, top + s1, name, int(s1 * 1.16), 850, DARK, None)
    _words(c, 66, top + s1 + s2 + 30, price, int(s2 * 1.16), 880, (255, 255, 255), DARK)
    c.pill(70, yl - 58, tag, fit("anton", 76, tag, 860), (200, 24, 36), fg=(255, 255, 255), pad=(34, 20))
    if small:
        at = yl + 84 if under else end + 40
        if at + 110 < low + 90:
            _pill(c, 70, at, small, 80, 860, DARK, (255, 255, 255))
    return c.a


def _event(C, big, small, f, ctx, k, low):
    if not small:
        return None
    c = C(_ground((168, 18, 34), (92, 8, 22)))
    rows = f["_rows"][-45:]
    pts = _line([r["c"] for r in rows], (760, 170, W + 4, low - 60))[:max(int(len(rows) * k), 2)]
    plain, over = c.a.copy(), c.a.copy()
    cv2.fillPoly(over, [np.array(pts + [(pts[-1][0], H), (pts[0][0], H)], np.int32)], (214, 52, 62))
    over = cv2.addWeighted(over, 0.55, plain, 0.45, 0)
    cv2.polylines(over, [np.array(pts, np.int32)], False, (255, 176, 170), 9, cv2.LINE_AA)
    fade = np.clip((np.arange(W, dtype=np.float32) - 780) / 420, 0, 1)[None, :, None]
    c.a = (over * fade + plain * (1 - fade)).astype(np.uint8)
    ws = small.upper().split()                                        # one or two lines, as even as possible, no word lost
    cut = min(range(1, len(ws)), key=lambda i: abs(len(" ".join(ws[:i])) - len(" ".join(ws[i:])))) if len(ws) > 1 else 1
    ls = [x for x in (" ".join(ws[:cut]), " ".join(ws[cut:])) if x]
    ev = next((e for e in ctx.get("events") or [] for p, n in RELEASES if re.search(p, e["title"], re.I) and n in small.upper()), None)
    y0 = 90
    if ev:
        y0 = _pill(c, 70, 70, f"{ev['time']:%A}".upper(), 76, 700, AMBER, DARK)[3] + 20
    each = (low - 210 - y0) // len(ls)
    y = y0
    for i, s in enumerate(ls):
        y += each
        _words(c, 66, y, s, min(int(each * 1.05), 420), 1500, TXT if i or len(ls) == 1 else AMBER, (60, 4, 14))
    _pill(c, 70, y + 50, " ".join(_split(big, f)), 100, 1100, (255, 255, 255), (120, 10, 26))
    return c.a


def _history(C, big, small, f, ctx, k, low):
    h = (ctx.get("history") or {}).get(f.get("symbol") or "")
    if not h or not h.get("h"):
        return None
    fw = h["h"][max(h["h"])]["fw"]                                     # one bar for every past case, oldest first
    c = C(_ground((44, 22, 92), (16, 10, 42)))
    a, mid, span = c.a, low - (175 if low > 900 else 120), 165 if low > 900 else 120
    top = max(sorted(abs(v) for v in fw)[int(len(fw) * 0.97) - 1], 0.1)
    bw = (W - 120) / len(fw)
    for i, v in enumerate(fw[:max(int(len(fw) * k), 1)]):
        x = 60 + i * bw
        e = mid - int(np.clip(v / top, -1, 1) * span)
        cv2.rectangle(a, (int(x), min(mid, e)), (max(int(x + bw * 0.72), int(x) + 2), max(mid, e)), UP if v > 0 else DOWN, -1)
    cv2.line(a, (60, mid), (W - 60, mid), (190, 180, 230), 3, cv2.LINE_AA)
    end = mid - span - 40
    b = _words(c, 66, end, f"{h['cases']}", 520 if low > 900 else 480, 1000, AMBER, (12, 6, 34))
    x = b[2] + 50
    _words(c, x, end - 190, "TIMES BEFORE" if h["cases"] != 1 else "TIME BEFORE", 230, W - x - 90, TXT, (12, 6, 34))
    say = small.upper() if small and str(h["cases"]) not in small and "BEFORE" not in small.upper() else "WHAT CAME NEXT?"
    _pill(c, x, end - 135, say, 104, W - x - 90, (255, 255, 255), (52, 26, 110))
    _words(c, x, end - 395, " ".join(_split(big, f)), 92, W - x - 90, (200, 188, 240), None)
    return c.a


SIDES = {"XAU": ("GOLD", (255, 196, 46)), "XAG": ("SILVER", (202, 212, 228)), "BTC": ("BITCOIN", (247, 147, 26))}


def _pair(title: str, F: dict) -> tuple[str, str] | None:
    """The first two markets the title names; a title with only one of them gets its natural rival."""
    at = {s: m.start() for s, p in (("XAU", r"\bgold\b"), ("XAG", r"\bsilver\b"), ("BTC", r"\bbitcoin\b|\bbtc\b")) if s in F and (m := re.search(p, title, re.I))}
    named = sorted(at, key=at.get)[:2]
    named += [s for s in ({"XAU": ["BTC"], "XAG": ["XAU"], "BTC": ["XAU"]}[named[0]] if len(named) == 1 else ["XAU", "BTC"] if not named else []) if s in F]
    return tuple(sorted(named, key=list(SIDES).index)) if len(named) == 2 else None


def _versus(C, big, small, f, ctx, k, low):
    F = ctx.get("facts") or {}
    pair = _pair(ctx.get("title") or "", F)
    if not pair:
        return None
    one, two = pair
    (n1, _), (n2, hue) = SIDES[one], SIDES[two]
    c = C(_ground((255, 204, 62), (238, 158, 22)) if one == "XAU" else _ground((226, 232, 242), (160, 172, 192)))
    a = c.a
    right = np.zeros((H, W), np.uint8)
    cv2.fillPoly(right, [np.array([(1040, 0), (W, 0), (W, H), (880, H)], np.int32)], 255)
    a[right > 0] = _ground((14, 22, 44), (8, 12, 26))[right > 0]
    cv2.line(a, (1040, 0), (880, H), (255, 255, 255), 14, cv2.LINE_AA)
    for sym, box, col in ((one, (60, 640, 830, low - 40), DARK), (two, (1060, 640, 1860, low - 40), hue)):
        v = [r["c"] for r in F[sym]["_rows"][-30:]]
        pts = _line(v, box)[:max(int(len(v) * k), 2)]
        cv2.polylines(a, [np.array(pts, np.int32)], False, col, 13, cv2.LINE_AA)
        cv2.circle(a, pts[-1], 20, col, -1, cv2.LINE_AA)
    c.a = a
    _words(c, 66, 320, n1, 270, 760, DARK, None)
    _words(c, 66, 570, str(F[one]["close"]), 230, 790, (255, 255, 255), DARK)
    _words(c, 1112, 320, n2, 270, 700, TXT, None)
    _words(c, 1112, 570, str(F[two]["close"]), 215, 730, hue, (6, 9, 17))
    cv2.circle(c.a, (962, 520), 100, (255, 255, 255), -1, cv2.LINE_AA)
    c.text((962, 520), "VS", font("anton", 110), fill=(200, 24, 36), anchor="mm")
    return c.a


LAYOUTS = {"The week ahead": _week, "The level": _level, "The event": _event, "The history check": _history, "Head to head": _versus}


def draw(C, fmt: str, big: str, small: str, f: dict, ctx: dict, t: float = 99.0, clean: bool = False) -> np.ndarray | None:
    """clean = the thumbnail file; otherwise the lowest part stays free for the captions and the progress bar."""
    fn = LAYOUTS.get(fmt)
    if not fn:
        return None
    a = fn(C, big or "", (small or "").upper(), f, ctx or {}, ease(min(t / 2.4, 1)), 1000 if clean else 880)
    return a if a is not None and a.shape == (H, W, 3) else None
