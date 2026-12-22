"""Yesterday's headlines for each asset from free RSS feeds (Google News search + crypto news sites).
Only headlines and sources go to the writer: the script may say what was reported, never invent news."""
from __future__ import annotations

import datetime as dt
import email.utils
import re
import xml.etree.ElementTree as ET

import requests

from .common import log

# listings, price-prediction bait and market-data pages are not news
JUNK = re.compile(r"\bfor [A-Z]+:[A-Z]+ by \w+|price prediction|predictions? market|live chart|market ?cap|price at \w+ \d|price today|"
                  r"price, |exchange rate|\(\w+\) - \$|bold claim|to the moon|\bhow to buy\b|\bbest .* to buy\b", re.I)
UA = {"User-Agent": "Mozilla/5.0 (market-recap-autopilot; news)"}
CRYPTO_FEEDS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss",
                "https://decrypt.co/feed"]


NAMES = {"tmgm": "TMGM", "stonex": "StoneX", "cointelegraph": "Cointelegraph", "coindesk": "CoinDesk", "fxstreet": "FXStreet", "cnbc": "CNBC",
         "marketwatch": "MarketWatch", "theblock": "The Block", "fxempire": "FX Empire"}


def _name(source: str) -> str:
    """"www.tmgm.com" -> "TMGM": a web address reads badly on screen and worse out loud."""
    m = re.fullmatch(r"(?:https?://)?(?:www\.)?([a-z0-9-]+)(?:\.[a-z0-9-]+)*\.[a-z]{2,}/?", source.strip().lower())
    if not m or not source.strip().islower():
        return source.strip()
    return NAMES.get(m.group(1), m.group(1).replace("-", " ").title())


def _items(url: str) -> list[dict]:
    try:
        r = requests.get(url, headers=UA, timeout=25)
        r.raise_for_status()
        root = ET.fromstring(r.content)
    except Exception as e:  # noqa: BLE001
        log(f"News feed skipped ({url.split('/')[2]}): {str(e)[:80]}")
        return []
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        when = it.findtext("pubDate") or ""
        src = it.find("source")
        source = (src.text if src is not None and src.text else url.split("/")[2].replace("www.", ""))
        try:
            t = email.utils.parsedate_to_datetime(when).astimezone(dt.timezone.utc)
        except Exception:  # noqa: BLE001
            continue
        title = re.sub(r"\s+-\s+[^-]{2,60}$", "", title) if " - " in title and src is not None else title
        out.append({"title": title, "source": _name(source), "time": t})
    return out


def headlines(asset: dict, hours: int = 36, limit: int = 10) -> list[dict]:
    q = asset.get("news_query") or asset["name"]
    urls = [f"https://news.google.com/rss/search?q={requests.utils.quote(q)}+when:2d&hl=en-US&gl=US&ceid=US:en"]
    if asset.get("kind", "crypto") == "crypto":
        urls += CRYPTO_FEEDS
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    words = [w.lower() for w in asset.get("news_words", [asset["name"], asset["symbol"]])]
    seen, out = set(), []
    for url in urls:
        for it in _items(url):
            if it["time"] < since:
                continue
            if not any(re.search(rf"\b{re.escape(w)}\b", it["title"].lower()) for w in words) or JUNK.search(it["title"]):
                continue
            key = re.sub(r"[^a-z0-9]", "", it["title"].lower())[:60]
            if key in seen:
                continue
            seen.add(key)
            out.append(it)
    out.sort(key=lambda x: x["time"], reverse=True)
    log(f"{asset['name']}: {len(out)} headlines from the last {hours} h")
    return out[:limit]


def as_text(items: list[dict]) -> str:
    return "\n".join(f"- {i['title']} ({i['source']}, {i['time']:%d %b %H:%M} UTC)" for i in items) or "- (no headlines found)"


# ---------------------------------------------------------------- upcoming events
CALENDAR_FEEDS = ["https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                  "https://nfs.faireconomy.media/ff_calendar_nextweek.json"]


def upcoming_events(days: int = 3, limit: int = 4) -> list[dict]:
    """High-impact US economic releases in the next few days (CPI, Fed decisions, jobs report...), from a free
    public calendar feed. These move gold and crypto through the dollar and interest rates. Never fatal."""
    now = dt.datetime.now(dt.timezone.utc)
    end = now + dt.timedelta(days=days)
    seen, out = set(), []
    for url in CALENDAR_FEEDS:
        try:
            r = requests.get(url, headers=UA, timeout=25)
            if r.status_code != 200:
                continue
            items = r.json()
        except Exception as e:  # noqa: BLE001
            log(f"Calendar feed skipped ({url.rsplit('/', 1)[-1]}): {str(e)[:80]}")
            continue
        for it in items if isinstance(items, list) else []:
            try:
                if it.get("country") != "USD" or str(it.get("impact", "")).lower() != "high":
                    continue
                t = dt.datetime.fromisoformat(str(it["date"])).astimezone(dt.timezone.utc)
            except Exception:  # noqa: BLE001
                continue
            title = str(it.get("title", "")).strip()
            if not title or not now <= t <= end or (title, t) in seen:
                continue
            seen.add((title, t))
            out.append({"title": title, "time": t, "forecast": str(it.get("forecast") or "").strip(),
                        "previous": str(it.get("previous") or "").strip()})
    out.sort(key=lambda e: e["time"])
    log(f"Upcoming high-impact US events (next {days} days): {len(out)}")
    return out[:limit]


def events_text(events: list[dict]) -> str:
    lines = []
    for e in events:
        extra = ", ".join(x for x in (f"forecast {e['forecast']}" if e["forecast"] else "",
                                      f"previous {e['previous']}" if e["previous"] else "") if x)
        lines.append(f"- US {e['title']}: {e['time']:%A %d %b, %H:%M} UTC" + (f" ({extra})" if extra else ""))
    return "\n".join(lines) or "- (no high-impact US events in the next few days)"


def fear_greed() -> dict | None:
    """The Crypto Fear & Greed Index (alternative.me, free, no key): today, a week ago, a month ago."""
    try:
        r = requests.get("https://api.alternative.me/fng/", params={"limit": 31}, headers=UA, timeout=20).json()
        d = r["data"]
        pick = lambda i: {"value": int(d[i]["value"]), "label": d[i]["value_classification"]}  # noqa: E731
        out = {"now": pick(0), "week": pick(7) if len(d) > 7 else None, "month": pick(30) if len(d) > 30 else None}
        log(f"Fear & Greed: {out['now']['value']} ({out['now']['label']})")
        return out
    except Exception as e:  # noqa: BLE001
        log(f"Fear & Greed index skipped: {str(e)[:100]}")
        return None


def fear_greed_text(fg: dict | None) -> str:
    if not fg:
        return ""
    s = f"Crypto Fear & Greed Index (0 = extreme fear, 100 = extreme greed): {fg['now']['value']} ({fg['now']['label']})"
    if fg.get("week"):
        s += f"; a week ago {fg['week']['value']} ({fg['week']['label']})"
    if fg.get("month"):
        s += f"; a month ago {fg['month']['value']} ({fg['month']['label']})"
    return s
