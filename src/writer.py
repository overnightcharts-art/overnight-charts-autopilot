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
  "weekly"   - weekly candlestick chart of the last 26 weeks (the bigger picture, weekly streaks, 1-year high/low)
  "macd"     - MACD panel under the price (momentum: MACD vs signal line, histogram growing or shrinking)
  "fib"      - Fibonacci retracement levels of the 90-day swing drawn on the chart
  "scenario" - two cards: the bull case (IF it closes above X) and the bear case (IF it closes below Y)
  "sentiment"- Crypto Fear & Greed gauge, today vs a week ago (crypto only, only if the index is in the facts)
  "alts"     - Ethereum, Solana and XRP side by side: price, day change and nearest support/resistance (crypto)
  "versus"   - Bitcoin vs gold: their last 60 days rebased to the same start, plus the correlation (only when
               both are in the facts)
  "structure"  - swing points labelled HH/HL/LH/LL and any break of structure (BOS) or change of character (CHoCH)
  "pattern"    - the chart pattern and/or trendlines drawn on the chart (double top/bottom, triangle, wedge, channel)
  "divergence" - price vs RSI or MACD with the divergence lines drawn (only if a divergence is in the facts)
  "confluence" - the confluence zones shaded on the chart, with how many levels stack in each
  "volume"     - the 90-day volume profile with the point of control (crypto; only if it is in the facts)
  "liquidity"  - fair value gaps shaded and/or yesterday's liquidity sweep marked
  "candle"     - the last few candles up close with yesterday's candlestick signal boxed
  "scorecard"  - bullish vs bearish signal count with the list of signals
  "section"  - a big title card that opens a new part of the video; give "title" (2-3 words, e.g. "NOW: GOLD")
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
{structure}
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
{{"title": "under 70 characters, specific and curiosity-driven, with the key level or move (no clickbait lies); start with the searchable words people type, e.g. 'Bitcoin Price Analysis:' or 'Gold Price Today:' (or 'Bitcoin & Gold Analysis:' for a video on both)",
  "hook_text": "2 to 6 words on screen for the first 2 seconds",
  "sentences": [{{"text": "...", "scene": {{"type": "price", "asset": "BTC"}}}}, ...],
  "caption": "1-2 sentence post caption, ending by asking which {ask} viewers want analysed next (answer in the comments)",
  "hashtags": ["5 to 8 relevant hashtags without #"]}}"""

STRUCTURE_SINGLE = """Structure (an in-depth breakdown; every part uses only the facts above):
1. HOOK (sentence 1, under 12 words): the single most striking fact of the day, with its number
   (a break of a level, a new high or low, a big move, an unusual squeeze), said so a holder feels it matters
   to them, e.g. "Bitcoin just jumped 2% off its lows, but the real test is $51,100." Lead with what actually
   happened. Name a support or resistance level in the hook only if it is within 3% of the close (see "nearest
   support/resistance is X% below/above"). Urgent but true: no "crash", "collapse" or "explode" unless the facts
   show a move that big. Never open with a greeting or the date. (A short channel intro is added automatically
   right after your hook, so never greet the viewer or introduce the channel yourself.)
   OPEN LOOP (sentence 2, under 16 words): one honest tease of the payoff the video really delivers later, so
   viewers stay to the end, e.g. "Stick around: by the end you'll know the exact levels that decide the next move."
   Use the scene that previews it (e.g. "confluence" or "scenario"). Never promise anything the video doesn't show.
2. WHAT HAPPENED: the close, the day's change, the high and low, how it closed, and the range or volume versus
   normal when it stands out.
3. WHY: the news behind it, only from the headlines above, attributed ("CoinDesk reported..."). If no headline
   explains the move, say the move came without a clear headline. Never invent news, causes, quotes or people.
   Then ONE short bridge sentence that raises the stakes, e.g. "But here's the thing: the chart tells a bigger story."
4. THE BIGGER PICTURE: the trend and moving averages, the weekly picture (weekly close, streak) and how far it is
   from its 1-year high or low.
5. MOMENTUM: RSI and MACD together in plain words (what each says, whether they agree), and the Bollinger Bands
   if price is stretched. Explain each term in a few words the first time.
6. THE SETUP (the heart of the video, about a third of the words): walk through the "SETUP ANALYSIS" lines the way
   a pro trader reads a chart, one idea per sentence, each on its scene: the market structure (and any BOS or
   CHoCH), any divergence, the chart pattern or trendlines, yesterday's candlestick signal, any liquidity sweep or
   unfilled fair value gap, the volume point of control, and the strongest confluence zone (name what stacks up
   there and why that matters). Skip what is not in the facts or adds nothing; finish with the signal scorecard
   (how many bullish vs bearish signals). Explain each term in a few plain words the first time.
   Also mention the nearest Fibonacci level here if it is part of a confluence zone.
7. {section_extra}
8. COMING UP: if the scheduled events list has one, name the most important one and its day in one sentence and
   say in plain words how releases like it usually affect {topic}, without predicting the result. Skip if empty.
9. SCENARIOS: the bull case and the bear case as IF-THEN conditions from the "watch" lines ("if it closes above
   X, the next level is Y; if it loses Z, ..."). Never predict, never give targets as expectations, never say buy,
   sell, long, short, entry, take profit, "should", "will reach" or "guaranteed".
10. LAST SENTENCE exactly: "{closing}"
   (A line promising deeper analysis and a question asking which {ask} viewers want analysed next are added
   automatically just before it, so don't write your own call to action or comment question.)"""

STRUCTURE_COMBINED = """Structure (the full daily breakdown of BOTH markets, in this order; every part uses only the facts above):
1. HOOK (sentence 1, under 12 words): the single most striking fact across crypto and gold, with its number,
   e.g. "Bitcoin fell 2% while gold quietly hit a 30-day high." Lead with what actually happened. Urgent but
   true. Never open with a greeting or the date. (A short channel intro is added automatically right after your
   hook, so never greet the viewer or introduce the channel yourself.)
   OPEN LOOP (sentence 2, under 16 words): one honest tease of the payoff the video really delivers later, so
   viewers stay to the end, e.g. "Stick around: by the end you'll know the exact levels that decide the next move."
   Use the scene that previews it (e.g. "confluence" or "scenario"). Never promise anything the video doesn't show.
PART 1, CRYPTO (about 55% of the words; keep every sentence tight, there is a lot to cover):
2. Bitcoin: what happened (close, change, high and low, how it closed), the news behind it (only from the
   headlines, attributed), then the bigger picture (trend, averages, weekly picture), momentum (RSI and MACD in
   plain words), then Bitcoin's SETUP from its "SETUP ANALYSIS" lines: the 3 or 4 most important of market
   structure, divergence, chart pattern or trendlines, candlestick signal, liquidity sweep or fair value gap, and the
   strongest confluence zone, each on its scene, then its signal scorecard. Explain each term briefly the first time.
3. Crypto sentiment: the Fear & Greed Index and how it changed since last week (if in the facts).
4. The altcoins: one "alts" sentence on Ethereum, Solana and XRP (who led, who lagged), and one more only if one
   broke a level or moved more than 5%.
PART 2, GOLD (about 30% of the words):
5. Open with ONE short "section" sentence such as "Now, gold." (scene "section", title "NOW: GOLD").
6. Gold: what happened, the news behind it (dollar, rates, inflation or the Fed explained in one sentence when a
   headline is about them), the trend and momentum, then gold's 2 or 3 most important SETUP points (structure,
   pattern, divergence, candle signal or confluence zone) and its scorecard in one sentence. If the facts note the market was closed
   after that day, say it's the latest session (e.g. "Friday's session").
PART 3, THE BIG PICTURE:
7. Bitcoin vs gold: how they performed against each other over 7 and 30 days and what the correlation says,
   in plain words (scene "versus").
8. COMING UP: the most important scheduled event and its day, and how releases like it usually move crypto and
   gold, without predicting the result. Skip if the list is empty.
9. SCENARIOS: Bitcoin's bull and bear case, then gold's, as IF-THEN conditions from the "watch" lines (scene
   "scenario" with asset BTC, then XAU). Never predict, never give targets as expectations, never say buy, sell,
   long, short, entry, take profit, "should", "will reach" or "guaranteed".
10. LAST SENTENCE exactly: "{closing}"
   (A line promising deeper analysis and a question asking which {ask} viewers want analysed next are added
   automatically just before it, so don't write your own call to action or comment question.)"""

BANNED = re.compile(r"\b(buy|sell(?![- ]?offs?\b)|(?:start|keep|consider|avoid|worth) (?:buying|selling)|(?:buying|selling) (?:now|here|opportunity)|expect(?:s|ed|ing)? (?:further|more|a (?:drop|fall|rise|rally|bounce|move)|gold|silver|bitcoin|prices?)|go long|go short|going long|going short|long position|short position|entry|take profit|(?:price |next |upside |downside )?targets?(?:'s)?|stop loss|should|will reach|"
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
    if re.search(r"\btoday\b", body, re.I):
        problems.append("the word 'today' (the candles are yesterday's: say 'yesterday' or the weekday)")
    if not script.get("sentences") or script["sentences"][-1]["text"].strip() != closing:
        problems.append("last sentence is not the closing line")
    return problems


FACT_CHECK = """You are the fact-checker of a market channel. Compare every sentence of the SCRIPT with the FACTS.
Report only real errors: a claim the facts contradict, a claim the facts don't support, a number attached to the
wrong thing (wrong asset, wrong period, wrong level), a completed period confused with one in progress, a cause
stated as certain when the headline doesn't say so, something credited to a news source that its own headline doesn't
say (another outlet's words count as an error too), or advice/prediction wording. Natural rounding, plain-English
definitions of terms and general market background are fine. A sentence that says what the viewer will know or see by the end
of the video is a promise about the video, not a prediction: leave it alone unless a fact in it is wrong.

FACTS:
{facts}

HEADLINES:
{news}

EVENTS:
{events}

SCRIPT (numbered sentences):
{script}

Return only JSON: {{"errors": [{{"sentence": 3, "problem": "what is wrong", "fix": "a corrected sentence"}}]}}
Return {{"errors": []}} when everything is supported."""


EXTRA = {901: "title", 902: "hook_text", 903: "caption"}


def fact_check(script: dict, facts_text: str, news_text: str, ev_text: str, cfg: dict) -> list[dict] | None:
    """A second AI pass that checks what is said, not only the numbers. None = the check could not run."""
    lines = [f"{i + 1}. {s['text']}" for i, s in enumerate(script["sentences"])]
    lines += [f"{n}. ({k.replace('_', ' ')}) {script[k]}" for n, k in EXTRA.items() if script.get(k)]
    try:
        r = llm.ask_json(FACT_CHECK.format(facts=facts_text, news=news_text, events=ev_text, script="\n".join(lines)),
                         cfg, temperature=0.1)
    except Exception as e:  # noqa: BLE001
        log(f"Fact check could not run: {str(e)[:120]}")
        return None
    out = []
    for e in (r.get("errors") or [])[:10]:
        try:
            n = int(e.get("sentence", 0))
        except (TypeError, ValueError):
            continue
        if n in EXTRA or 1 <= n <= len(script["sentences"]):
            out.append({"n": n, "problem": str(e.get("problem", ""))[:220], "fix": str(e.get("fix") or "").strip()})
    return out


def apply_fixes(script: dict, errors: list[dict], allowed: str, closing: str) -> dict:
    """Last resort after the rewrites: use the checker's corrected sentence if it passes the number and word
    rules, otherwise drop the sentence (never the hook or the closing line)."""
    drop = []
    for e in errors:
        fix, n = e["fix"], e["n"]
        ok = bool(fix) and not check_numbers({"sentences": [{"text": fix}]}, allowed) \
            and not BANNED.search(fix) and not re.search(r"\btoday\b", fix, re.I)
        if n in EXTRA:
            if ok:
                script[EXTRA[n]] = fix
            continue
        if script["sentences"][n - 1]["text"].strip() == closing:
            continue
        if ok:
            script["sentences"][n - 1]["text"] = fix
        elif n > 1:
            drop.append(n - 1)
    for i in sorted(drop, reverse=True):
        script["sentences"].pop(i)
    log(f"Fact check: corrected {len(errors) - len(drop)} line(s), dropped {len(drop)}")
    return script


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
    intro = _pick(video.get("intro_lines") or ch.get("intro_lines") or [], day + "i")
    outro = _pick(ch.get("outro_lines") or [], day + "o") or []
    if isinstance(outro, str):
        outro = [outro]
    if intro:                                     # after the hook and its open-loop tease, so the payoff comes first
        sents.insert(2 if len(sents) > 4 else 1, {"text": intro, "scene": {"type": "intro"}, "fixed": True})
    sents[-1]["scene"] = {"type": "outro"}          # the end screen stays up through the closing line
    for k, line in enumerate(outro):
        sents.insert(len(sents) - 1, {"text": line.format(ask=ask), "scene": {"type": "outro" if k else "board"},
                                      "fixed": True})
    return script


def _drop_bad_lines(script: dict, allowed: str, closing: str) -> dict:
    """Takes out single sentences that break a number or word rule; the hook must be sound, the closing line is restored."""
    keep, out = [], 0
    for i, s in enumerate(script.get("sentences") or []):
        t = str(s.get("text") or "").strip()
        bad = not t or check_numbers({"sentences": [s]}, allowed) or BANNED.search(t.replace(closing, "")) or re.search(r"\btoday\b", t, re.I)
        if t == closing or (bad and i > 0):
            out += t != closing
            continue
        keep.append(s)
    if out:
        log(f"Last attempt: left out {out} line(s) that broke a rule")
    script["sentences"] = keep + [{"text": closing, "scene": {"type": "outro"}}]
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
    structure = STRUCTURE_COMBINED if video.get("style") == "combined" else STRUCTURE_SINGLE
    structure = structure.replace("{section_extra}", video.get("section_extra", "(skip this part)"))
    prompt = PROMPT.replace("{structure}", structure).format(channel=ch["name"], events=ev_text, ask=video.get("ask", "coin"), video_name=video["name"], topic=video.get("topic", "markets"),
                           facts=facts_text, news=news_text, min_words=video["min_words"], max_words=video["max_words"],
                           seconds=round((video["max_words"] + 40) / 2.1), closing=closing, extra=video.get("extra", ""),
                           scenes=SCENES, day=facts[0]["day"])
    allowed = facts_text + "\n" + news_text + "\n" + ev_text
    feedback, tries = "", 4
    for attempt in range(tries):
        script = llm.ask_json(prompt + feedback, cfg, temperature=0.6 if attempt == 0 else 0.4)
        if attempt == tries - 1:                          # last try: repair it line by line instead of losing the day's video
            script = _drop_bad_lines(script, allowed, closing)
        bad = check_numbers(script, allowed)
        problems = check_words(script, closing)
        if bad:
            problems.append("numbers not in the facts: " + "; ".join(bad[:6]))
        n = sum(len(s["text"].split()) for s in script.get("sentences", []))
        if not video["min_words"] * 0.85 <= n <= video["max_words"] * 1.15:
            problems.append(f"{n} words (needs {video['min_words']}-{video['max_words']})")
        if not problems:                                  # words and numbers pass: now check the claims themselves
            wrong = fact_check(script, facts_text, news_text, ev_text, cfg)
            if wrong and attempt < tries - 1:
                problems += [f"FACT ERROR in {EXTRA.get(e['n']) or 'sentence ' + str(e['n'])}: {e['problem']} "
                             f"Suggested: {e['fix']}" for e in wrong]
            elif wrong:
                script = apply_fixes(script, wrong, allowed, closing)
            elif wrong is not None:
                log("Fact check: every line is supported by the data")
        if not problems:
            log(f"Script OK: {script.get('title')!r}, {n} words, attempt {attempt + 1}")
            script["headlines"] = headlines
            script["events"] = events or []
            return add_channel_lines(script, cfg, video, facts[0]["date"])
        log(f"Script problems (attempt {attempt + 1}): {' | '.join(problems)[:1500]}")
        feedback = ("\n\nYOUR LAST ANSWER HAD THESE PROBLEMS, FIX THEM ALL:\n- " + "\n- ".join(problems)
                    + "\nYour last answer was:\n" + json.dumps(script)[:4000])
    raise RuntimeError(f"Script failed its checks {tries} times: " + " | ".join(problems)[:400])
