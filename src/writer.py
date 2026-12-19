"""Writes the daily recap script from the checked facts and headlines, then checks every number in it."""
from __future__ import annotations

import json
import re

from . import llm
from .common import log

SCENES = """Scene types (pick the one that shows what the sentence says):
  "price"    - big price card: asset, close, day change (use for the first sentence)
  "candles"  - candlestick chart of the last 60 days, yesterday's candle highlighted
  "levels"   - candlestick chart with the support and resistance lines labelled
  "averages" - candlestick chart with the 20/50/200-day moving averages
  "rsi"      - RSI gauge (overbought / neutral / oversold)
  "news"     - one headline card; give "headline": its number in the headline list (1 = first)
  "board"    - every asset in today's list side by side with its day change (multi-asset videos)
  "watch"    - two arrows from the price: up to the resistance, down to the support (the what-to-watch part)
  "event"    - the upcoming-events card (use for a sentence about a scheduled event coming up)
Every scene also names "asset": the symbol it shows (e.g. "BTC")."""

PROMPT = """You write the script of a daily market recap Short/Reel for the channel {channel}.
Video: {video_name}. Audience: everyday people curious about {topic}, not professional traders.

TODAY'S CHECKED FACTS (the only numbers you may use):
{facts}

YESTERDAY'S HEADLINES (the only news you may mention):
{news}

SCHEDULED EVENTS COMING UP (high-impact US releases; the only upcoming events you may mention):
{events}

TIMING: the candles are for {day} (UTC). The viewer watches this the next day, so that day is "yesterday"
(or say the weekday). Never call it "today". Headlines may be from after that day: say "since then" if so.

Write a {min_words} to {max_words} word voiceover script (this count covers YOUR generated sentences only, before
the automatic intro/outro are added; target total video length ~{seconds} seconds) as JSON.
Structure:
1. HOOK (sentence 1, under 12 words): the single most striking fact of the day, with its number
   (a break of a level, a new high or low, a big move, an unusual squeeze), said so a holder feels it matters
   to them, e.g. "Bitcoin just jumped 2% off its lows, but the real test is $51,100." or "Gold just closed above
   a level it failed at three times." Lead with what actually happened (the move, a break, a new high or low).
   Name a support or resistance level in the hook only if it is within 3% of the close (see "nearest support/
   resistance is X% below/above"). Urgent but true: no "crash", "collapse" or "explode" unless the facts show a move that big.
   Never open with a greeting or the date.
   (A short channel intro is added automatically right after your hook, so never greet the viewer or
   introduce the channel yourself.)
2. WHAT HAPPENED: the close, the day's change, the high and low, how it closed, in plain words.
3. WHY: the news behind it, only from the headlines above, attributed ("CoinDesk reported...", "reports
   said..."). If no headline explains the move, say the move came without a clear headline. Never invent news,
   causes, quotes, people or numbers.
   Then ONE short bridge sentence that raises the stakes before the chart, e.g. "But here's the thing: the chart
   tells a bigger story." (only if it is true to the facts that follow).
4. THE CHART: the trend, the moving averages, RSI, and any level that broke or held, explained simply
   (say what support/resistance/RSI mean in a few words the first time).
5. COMING UP: if the scheduled events list has one, name the most important one and its day in one sentence,
   and say in plain words how releases like it usually affect {topic} (e.g. through the dollar and interest
   rates), without predicting the result. Skip this part if the list is empty.
6. WHAT TO WATCH: the levels from the "watch" lines, as IF-THEN conditions ("if it closes above X... if it
   loses Y..."). Never predict, never give targets as expectations, never say buy, sell, long, short, entry,
   take profit, "should", "will reach" or "guaranteed".
7. LAST SENTENCE exactly: "{closing}"
   (A line promising deeper analysis and a question asking which {ask} viewers want analysed next are added
   automatically just before it, so don't write your own call to action or comment question.)
Rules:
- Numbers & rounding: Always write numbers as digits with $ and commas (never spell numbers out as words, and
  never use shorthand like "forty-three eight"). For large prices over $1,000, you may round naturally the way a
  presenter speaks (e.g. "about $45,700" instead of "$45,742") as long as the rounded number stays within 0.5% of
  the exact fact; the exact price stays on screen. For percentages and prices under $1,000, use the exact numbers
  from the facts. No number may appear that is not in the facts, except a date or a count of days.
- Natural speech & rhythm: Write the way people talk: use contractions ("it's", "here's", "that's") and spoken
  transitions ("now", "so", "here's the thing"). Vary sentence length: mostly short spoken sentences (under 18
  words, since each sentence is its own scene), with one or two slightly longer explaining sentences (up to 24
  words) so the rhythm doesn't feel clipped. Confident, clear, a little dramatic, no jargon without a quick meaning.
- Every price level you say should be one the scene can show (support, resistance, averages, high, low).
- {extra}

{scenes}

Return only JSON:
{{"title": "under 70 characters, specific and curiosity-driven, with the key level or move (no clickbait lies)",
  "hook_text": "2 to 6 words on screen for the first 2 seconds",
  "sentences": [{{"text": "...", "scene": {{"type": "price", "asset": "BTC"}}}}, ...],
  "caption": "1-2 sentence post caption, ending by asking which {ask} viewers want analysed next (answer in the comments)",
  "hashtags": ["5 to 8 relevant hashtags without #"]}}"""

BANNED = re.compile(r"\b(buy|sell|buying|selling|long|short|entry|take profit|stop loss|should|will reach|"
                    r"guarantee\w*|moon|to the moon|100x|not financial advice)\b", re.I)


def _nums(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"\$?\d[\d,]*(?:\.\d+)?", text):
        s = m.group(0).replace("$", "").replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def check_numbers(script: dict, allowed_text: str) -> list[str]:
    """Numbers in the script that are not in the facts/headlines (small counts and years are fine)."""
    allowed = _nums(allowed_text)
    for m in re.finditer(r"\$?(\d+(?:\.\d+)?)\s?([kKmM])\b", allowed_text):   # "$50K" in a headline = 50,000
        allowed.append(float(m.group(1)) * (1e3 if m.group(2).lower() == "k" else 1e6))
    bad = []
    for s in script.get("sentences", []):
        for n in _nums(s["text"]):
            if n <= 31 and n == int(n) and not any(abs(a - n) < 1e-9 for a in allowed) and n in (1, 2, 3, 7, 10, 14, 20, 30):
                continue                       # counts ("two levels", "30 days")
            if 2000 <= n <= 2100 and n == int(n):
                continue                       # years
            if not any(abs(a - n) <= max(0.0051 * abs(a), 0.051) for a in allowed):
                bad.append(f"{n:g} (in: {s['text'][:70]})")
    return bad


def check_words(script: dict, closing: str) -> list[str]:
    problems = []
    body = " ".join(s["text"] for s in script.get("sentences", [])).replace(closing, "")
    for m in BANNED.finditer(body):
        problems.append(f"forbidden word '{m.group(0)}'")
    if not script.get("sentences") or script["sentences"][-1]["text"].strip() != closing:
        problems.append("last sentence is not the closing line")
    return problems


def _pick(options: list, key: str):
    """Rotate through the variants day by day (stable for a given day)."""
    if not options:
        return None
    return options[sum(map(ord, key)) % len(options)]


def add_channel_lines(script: dict, cfg: dict, video: dict, day: str) -> dict:
    """Puts the channel intro right after the hook and the deeper-analysis promise + comment question
    right before the closing line. These are fixed lines from config.yaml, so they are never mis-written."""
    ch = cfg["channel"]
    ask = video.get("ask", "coin")
    sents = script["sentences"]
    intro = _pick(ch.get("intro_lines") or [], day + "i")
    outro = _pick(ch.get("outro_lines") or [], day + "o") or []
    if isinstance(outro, str):
        outro = [outro]
    if intro:
        sents.insert(1, {"text": intro, "scene": {"type": "intro"}, "fixed": True})
    sents[-1]["scene"] = {"type": "outro"}          # the end screen stays up through the closing line
    for k, line in enumerate(outro):
        sents.insert(len(sents) - 1, {"text": line.format(ask=ask), "scene": {"type": "outro" if k else "board"},
                                      "fixed": True})
    return script


def write(cfg: dict, video: dict, facts: list[dict], news: dict[str, list[dict]], facts_text: str,
          events: list[dict] | None = None) -> dict:
    ch = cfg["channel"]
    closing = ch["closing_line"]
    headlines = []
    for sym, items in news.items():
        headlines += [dict(i, asset=sym) for i in items]
    news_text = "\n".join(f"{k + 1}. [{h['asset']}] {h['title']} ({h['source']})" for k, h in enumerate(headlines)) \
        or "(no headlines found today)"
    from .news import events_text
    ev_text = events_text(events or [])
    prompt = PROMPT.format(channel=ch["name"], events=ev_text, ask=video.get("ask", "coin"), video_name=video["name"], topic=video.get("topic", "markets"),
                           facts=facts_text, news=news_text, min_words=video["min_words"], max_words=video["max_words"],
                           seconds=round((video["max_words"] + 35) / 2.4), closing=closing, extra=video.get("extra", ""),
                           scenes=SCENES, day=facts[0]["day"])
    allowed = facts_text + "\n" + news_text + "\n" + ev_text
    feedback = ""
    for attempt in range(3):
        script = llm.ask_json(prompt + feedback, cfg, temperature=0.6 if attempt == 0 else 0.4)
        bad = check_numbers(script, allowed)
        problems = check_words(script, closing)
        if bad:
            problems.append("numbers not in the facts: " + "; ".join(bad[:6]))
        n = sum(len(s["text"].split()) for s in script.get("sentences", []))
        if not video["min_words"] * 0.85 <= n <= video["max_words"] * 1.15:
            problems.append(f"{n} words (needs {video['min_words']}-{video['max_words']})")
        if not problems:
            log(f"Script OK: {script.get('title')!r}, {n} words, attempt {attempt + 1}")
            script["headlines"] = headlines
            script["events"] = events or []
            return add_channel_lines(script, cfg, video, facts[0]["date"])
        log(f"Script problems (attempt {attempt + 1}): {' | '.join(problems)[:400]}")
        feedback = ("\n\nYOUR LAST ANSWER HAD THESE PROBLEMS, FIX THEM ALL:\n- " + "\n- ".join(problems)
                    + "\nYour last answer was:\n" + json.dumps(script)[:4000])
    raise RuntimeError("Script failed its checks 3 times: " + " | ".join(problems)[:400])
