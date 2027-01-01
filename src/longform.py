"""Long-form YouTube breakdowns (landscape, about 11-13 minutes): gold, silver and Bitcoin.

Only long-form watch time counts towards YouTube's watch-hour threshold, so this is the video that can get the
channel monetised. YouTube refuses to monetise repetitive, template-made or "AI expert" videos, so:
- each weekday has its own format (order, focus and question differ, see FORMATS);
- every video carries original research computed from years of data (src/research.py);
- the narrator never poses as a person or an expert and never gives advice.

Steps: facts -> one question for the day -> a script written part by part, each part checked for numbers, wording and
claims -> voice in a few chunks -> scenes (src/wide.py) -> captions, music, mix -> description with chapters, thumbnail."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

from . import analysis, captions, llm, market, music, news, research, tts, wide, writer
from .common import FONTS_DIR, ROOT, duration, log, run

CLOSING = "This is information, not financial advice. Subscribe to Overnight Charts, and see you in the next breakdown."

# part id -> (default chapter title, words, what it must do, facts it gets, scenes it may use)
PARTS = {
    "open": ("The question", 105, "Open the video. Sentence 1 is the HOOK given above, sentence 2 the TEASE, then 3 to 5 sentences that "
             "set up why this question matters right now, with the one or two numbers that make it urgent, then one sentence on what "
             "the video covers and in what order.", ["gold_top", "silver_top", "btc_top", "events"], ["price", "roadmap", "candles", "event"]),
    "moved": ("What moved, and why", 215, "What happened in gold, silver and Bitcoin in the last session (close, change, range, how it "
              "closed) and the news behind it. Attribute every news claim to its source. If a move has no clear headline, say so. "
              "Connect the three markets instead of listing them.", ["gold_top", "silver_top", "btc_top", "alts", "news"],
              ["price", "news", "board", "candles"]),
    "gold": ("Gold: the chart", 265, "The gold chart, read the way a careful analyst reads it: trend and averages, the weekly picture, "
             "momentum (RSI and MACD together), market structure, the most important setup points in the facts, the confluence zones, "
             "and the signal scorecard. One idea per sentence. Explain each term in a few plain words the first time. Say what "
             "matters most and what is just noise.", ["gold"],
             ["averages", "weekly", "rsi", "macd", "structure", "pattern", "divergence", "candle", "liquidity", "confluence", "levels", "fib", "scorecard"]),
    "silver": ("Silver and the ratio", 190, "Silver: what its chart says, how it behaves compared with gold, and what the gold/silver "
               "ratio shows (explain the ratio simply, and where it sits in its history).", ["silver", "ratio"],
               ["ratio", "averages", "weekly", "levels", "rsi", "macd", "structure", "confluence", "scorecard", "candles"]),
    "history": ("The history check", 215, "The original research of this video. Explain what was counted, how many past cases there are and "
                "since when, what happened 5 and 20 trading days later, and above all compare it with any random day. Be honest: if it is "
                "close to a coin flip, say that plainly, because that is the useful finding. Mention the best and worst case to show how "
                "wide the range is. Say that past behaviour does not tell what happens next.", ["history"], ["history", "weekly"]),
    "record": ("Do these levels hold?", 150, "How often this channel's own support and resistance levels held in the back-test, and what "
               "happened to the levels of the last session. Be candid about the misses: the point is how much weight a level deserves.",
               ["record", "levels"], ["record", "levels"]),
    "macro": ("Yields, the Fed and the dollar", 190, "What drives metals and crypto from outside the chart: the 10-year yield, the real yield, "
              "the Fed rate and the dollar, using only the numbers in the facts, and how each one usually affects gold, silver and "
              "Bitcoin. Explain it for someone who has never traded.", ["macro", "news_macro"], ["macro", "news", "versus"]),
    "events": ("What's coming up", 170, "The scheduled releases ahead: name each one with its weekday, the forecast and the previous value "
               "when the facts give them, what it measures in plain words, and how a higher or a lower reading than forecast has "
               "usually affected yields, the dollar, gold and Bitcoin. Never guess the result.", ["events", "macro"], ["event", "macro", "news"]),
    "bitcoin": ("Bitcoin and the altcoins", 235, "Bitcoin's chart (trend, weekly picture, momentum, structure or setup points, key zones, scorecard), "
                "the Fear and Greed Index and how it changed, then two or three sentences on Ethereum, Solana and XRP with the one level that "
                "matters for each.", ["btc", "alts"], ["averages", "weekly", "rsi", "macd", "structure", "pattern", "divergence", "candle", "liquidity",
                                                       "confluence", "levels", "scorecard", "sentiment", "alts", "candles"]),
    "versus": ("Gold vs silver vs Bitcoin", 130, "How gold, silver and Bitcoin have done against each other over 7 and 30 days, what the correlation "
               "says, and what that means for the idea that they protect against the same things.", ["cross", "gold_top", "silver_top", "btc_top"],
               ["versus", "board", "ratio"]),
    "scenarios": ("The bull case and the bear case", 185, "For gold, then silver, then Bitcoin: the bull case and the bear case as IF-THEN conditions "
                  "from the 'watch' lines (a daily close above one level, a daily close below another, and the next level beyond). Say what "
                  "would prove each case wrong. No predictions.", ["levels", "gold_top", "silver_top", "btc_top"], ["scenario"]),
    "wrap": ("What to remember", 95, "Answer the question of the video as far as the facts allow (often: it is not decided yet, and this is what "
             "would decide it). Then the three things worth remembering, one short sentence each, with their numbers. Do not ask for "
             "comments or subscriptions: that is added automatically.", ["levels", "gold_top", "silver_top", "btc_top", "history", "events"], ["recap", "event"]),
}

# UTC weekday -> how that day's video is built
FORMATS = {
    1: ("The week ahead", "Set up the new trading week: which scheduled releases and which price levels decide it. The last gold and silver session was Friday's.",
        ["open", "events", "moved", "gold", "silver", "history", "bitcoin", "macro", "scenarios", "wrap"]),
    2: ("The level", "Build the whole video around ONE price level in gold, the one closest to the last close (nearest support, nearest resistance or a confluence zone): why it matters, how often such levels hold, and what sits beyond it.",
        ["open", "gold", "record", "moved", "macro", "silver", "bitcoin", "events", "scenarios", "wrap"]),
    3: ("The event", "Build the video around the next big scheduled release and what is at stake for gold, silver and Bitcoin when it lands.",
        ["open", "events", "macro", "gold", "history", "silver", "bitcoin", "moved", "scenarios", "wrap"]),
    4: ("The history check", "Lead with the original research: what happened after earlier days like this one, and what that is and isn't worth.",
        ["open", "moved", "history", "gold", "record", "silver", "bitcoin", "events", "scenarios", "wrap"]),
    5: ("Head to head", "Compare the three markets: which one is strong, which one is weak, what the ratio and correlation say, and what that means going into the weekend.",
        ["open", "versus", "moved", "silver", "gold", "bitcoin", "macro", "record", "scenarios", "wrap"]),
}

BANNED = re.compile(r"\b(you should|you (?:could|can|may|might) (?:buy|sell)|(?:time|good time) to (?:buy|sell)|buying opportunity|buy (?:now|here|the dip)|"
                    r"sell (?:now|here|everything)|expect(?:s|ed|ing)? (?:further|more|a (?:drop|fall|rise|rally|bounce|move)|gold|silver|bitcoin|prices?)|go long|go short|going long|going short|long position|short position|entry point|take profit|"
                    r"stop loss|price targets?|targets? (?:of|at|is|are|near|around)|(?:next|first|upside|downside) targets?|will (?:reach|hit|rise to|fall to|crash|"
                    r"explode|soar|skyrocket)|guarantee\w*|can't lose|risk[- ]free|to the moon|100x|i think|i believe|in my (?:view|opinion|experience)|"
                    r"as (?:a|an) (?:trader|analyst|expert)|trust me|my (?:portfolio|trades?)|i've (?:been|seen|traded))\b", re.I)

RULES = """RULES
- Numbers: only numbers from the facts. Digits with $ and commas. Prices over $1,000 may be rounded the way a presenter speaks as long as
  they stay within 0.5% ("about $3,620"). Never attach a number to the wrong market, period or level.
- The candles are for {day}. People watch this for days, so name the weekday ("Monday's close"); never say "today", "yesterday" or "tomorrow". A
  week or month still in progress is "so far", not finished.
- You are a narrator reading out an analysis computed from data. Never pose as a person, trader or expert, never say "I", never mention
  experience. "We" is only for what the channel counted or calculated.
- Never tell anyone to buy or sell, never predict, never call a level a target. Conditions only ("a daily close below X would...").
- Talk like a calm, clear presenter: contractions, mostly sentences under 20 words, now and then a longer one that explains something. No
  hype, no filler ("let's dive in", "buckle up", "in the world of", "in plain words", "it's worth noting"), no repeating what an earlier part already said.
- It is heard, not read: never number the sentences, no lists of levels one after another, at most two numbers in a sentence, and no stiff news wording
  ("will dictate", "sits ahead on the calendar", "amid", "underscores"). Each sentence must follow from the one before it, so the part tells one small story.
- A support or resistance level that an earlier part already named is only named again when this part needs it.
- Every sentence is shown with a scene. Keep one scene for 1 or 2 sentences (3 at most), then change it, so the picture keeps moving. Never use the same scene and
  market twice in this part.
- "point": for about every second sentence, a short on-screen note of 3 to 7 words that carries the key fact ("Support: $3,571"). Leave it
  out when there is nothing worth writing down."""

ANGLE = """You plan one long-form YouTube video (about 12 minutes) for {channel}, a channel that explains gold, silver and Bitcoin charts to ordinary
people. Format of the day: "{fmt}". {brief}

FACTS (the only numbers you may use):
{facts}

HEADLINES:
{news}

SCHEDULED EVENTS:
{events}

RECENT TITLES OF THIS CHANNEL (be clearly different from these):
{recent}

Find the ONE question this video answers: concrete, about the next days, with a price level or an event in it, and genuinely open.
Return only JSON:
{{"question": "the question, under 70 characters",
 "title": "YouTube title, 45 to 70 characters. Lead with the market and its price or level, then the tension, then the scheduled release that settles it if there is one within two days. Patterns that work for small channels in this niche: 'Gold at $3,750: Tuesday's Two Numbers Decide the Next Move', 'Silver Broke $42.80. Gold Is Next to Its Own Line', 'PCE Wednesday: The Number That Could Decide Gold and Silver', 'Gold, Stocks and Bitcoin Fell Together. The Dollar Didn't', 'Gold Looked Like This 180 Times. Here Is What Came Next'. Copy the pattern, never the numbers. It must read as plain, natural English that a beginner understands at once (support holds or breaks; it doesn't 'hold yields'). True, specific, no clickbait lies, no all-caps words, no emoji",
 "thumb_big": "the 1 or 2 words plus price for the thumbnail, at most 12 characters, e.g. GOLD $3,620",
 "thumb_small": "at most 16 characters that add the tension and don't repeat the title, e.g. PCE DECIDES, LINE BREAKS? or 3-WEEK LOW",
 "thumb_asset": "XAU, XAG or BTC",
 "hook": "first spoken sentence, 8 to 17 words, said the way a friend would tell you: a striking true fact that makes the listener need the next sentence. Good: 'Gold just closed at its lowest price in three weeks, and Wednesday's number could settle the argument.' / 'Everyone draws support lines. We counted how often gold's actually held.' Bad: 'Gold sits at its lowest close as Treasury yields hold above 5%.' (a news headline, no reason to stay). No greeting",
 "tease": "second sentence, 12 to 24 words, starting with 'By the end, you'll know' and naming two concrete things the parts below deliver: a price that matters and why, a count, or what each result would mean. It is a promise about this video, not a forecast",
 "summary": "two plain sentences for the YouTube description with the words people search for (gold price, silver price, Bitcoin analysis)",
 "hashtags": ["3 to 5 hashtags without #"]}}

{closed}The video has these parts in this order: {parts}.
Never use the words "today", "yesterday" or "tomorrow", never advise, never predict, never call a level a target."""

STYLE = """STYLE TO MATCH (from another video, with its numbers taken out; copy the way of talking, not the words):
"Momentum is less one-sided. The RSI measures how hard price has been moving, on a scale from zero to a hundred. It reads [n]. That's soft, but nowhere
near the zone where a market gets called oversold."
"But do lines like these work? We ran our own method back over the last [n] trading days and counted. Gold touched its nearest support on [n] of those
days. It closed back above it on [n]. That's [n]%. Call it a coin flip."
"The numbers fit that story. The 10-year Treasury yield ended Monday at [n]%, up from [n]% a week earlier. Here's the link. Gold pays no interest. So when a
government bond pays more, sitting in gold means giving up that income.\""""

POLISH = """You are the script editor of {channel}, a calm channel that explains gold, silver and Bitcoin charts. Below is the finished script of one video, one numbered
line per sentence. It is read aloud by one narrator. Read it from start to end as a listener would and fix only what sounds wrong:
- the same fact, level or explanation said twice: delete the later one (answer with an empty text) unless it is the wrap-up;
- stiff, written or machine-like wording: say it the way a person explains it to a friend, with contractions;
- a sentence that doesn't follow from the one before it: add the missing link in a few words;
- three sentences in a row built the same way; headline words like "amid" or "underscores"; lines that start with a number or a list marker.
Keep every number, level, weekday, market and source exactly as it is. Add no new facts, no advice, no prediction. Keep the length of each line about the same.
Leave good lines alone: usually 5 to 20 lines need a change. Lines 1 and 2 are fixed.

{script}

Return only JSON: {{"edits": [{{"n": 12, "text": "the new line, or empty to delete it"}}]}}"""

PART = """You write ONE part of a long-form YouTube video for {channel}: "{title}".
The question of the video: {question}
Format: "{fmt}". {brief}
{hooks}
THIS PART: "{name}" (part {i} of {n}). {task}

FACTS FOR THIS PART (the only numbers you may use):
{facts}

THE VIDEO SO FAR (don't repeat it; continue from its last sentence):
{sofar}

Write {lo} to {hi} words.
{rules}

{style}

SCENES you may use here (type / markets it exists for):
{scenes}

Return only JSON: {{"chapter": "chapter title, 2 to 5 words, specific to this video", "sentences": [{{"text": "...", "scene": {{"type": "...", "asset": "XAU"}}, "point": "..."}}]}}"""

SCENE_INFO = {
    "price": "big price card with the day's numbers", "candles": "daily candles", "levels": "support and resistance lines", "averages": "20/50/200-day averages",
    "weekly": "two years of weekly candles", "rsi": "price with RSI below", "macd": "price with MACD below", "fib": "Fibonacci levels of the 90-session swing",
    "structure": "swing highs and lows labelled", "pattern": "chart pattern or trendlines", "divergence": "price and indicator disagreeing",
    "confluence": "zones where several levels stack up", "liquidity": "liquidity sweep or fair value gaps", "candle": "the last candle up close",
    "scorecard": "bullish and bearish signals listed", "scenario": "bull case and bear case cards", "news": "headline cards; give \"headline\": its number",
    "event": "calendar of the scheduled releases", "sentiment": "Fear and Greed gauge", "alts": "Ethereum, Solana and XRP side by side",
    "versus": "gold, silver and Bitcoin rebased to 100", "ratio": "the gold/silver ratio over two years", "history": "every past case as a bar, with the shares",
    "record": "how often the levels held", "macro": "the 10-year yield and the dollar", "board": "day change of every market", "roadmap": "the question and the chapters",
    "recap": "the levels to remember for all three markets"}
NO_ASSET = ("news", "event", "sentiment", "alts", "versus", "ratio", "macro", "board", "roadmap", "recap")


# ---------------------------------------------------------------- facts
def _top(f: dict) -> str:
    keep = ("close ", "open ", "7-day", "30-day", "since", "new ", "nearest support", "nearest resistance", "BREAK", "watch:")
    ls = analysis.facts_text(f).split("\n")
    return "\n".join([ls[0]] + [x for x in ls[1:] if x.startswith(keep) or x.startswith("NOTE")])


_GATHERED: dict = {}


def gather(cfg: dict) -> dict:
    """Everything the videos can talk about, fetched once per run (the long video and the shorts share it)."""
    if "g" not in _GATHERED:
        _GATHERED["g"] = _gather(cfg)
    return _GATHERED["g"]


def _gather(cfg: dict) -> dict:
    """Facts per market, research, macro, news, events."""
    F, src = {}, []
    for sym in ("XAU", "XAG", "BTC", "ETH", "SOL", "XRP"):
        a = dict(cfg["assets"][sym], symbol=sym)
        try:
            rows, s = market.candles(a, days=5000 if sym in ("XAU", "XAG", "BTC") else 400)
        except Exception as e:  # noqa: BLE001
            if sym in ("XAU", "BTC"):
                raise
            log(f"{sym} left out: {str(e)[:140]}")
            continue
        f = analysis.analyse(a, rows[-400:], s)
        f["symbol"], f["_long"] = sym, rows
        F[sym] = f
        src.append(re.sub(r" (?:XA[UG]/?USD|EUR/?USD) spot", "", s))
    fng = news.fear_greed()
    if fng:
        F["BTC"]["_extra"] = [news.fear_greed_text(fng)]
    try:
        eur, _ = market.candles({"name": "Euro/dollar", "symbol": "EUR", "kind": "fx"}, days=400)
    except Exception as e:  # noqa: BLE001
        log(f"Euro/dollar left out: {str(e)[:100]}")
        eur = None
    try:                                        # for one of the shorts (gold in Australian dollars)
        aud, _ = market.candles({"name": "Australian dollar", "symbol": "AUD", "kind": "fx"}, days=500)
    except Exception as e:  # noqa: BLE001
        log(f"Australian dollar left out: {str(e)[:100]}")
        aud = None
    mac = research.macro(eur)
    names = {"XAU": "gold", "XAG": "silver", "BTC": "Bitcoin"}
    hist = {k: h for k, n in names.items() if k in F and (h := research.history_check(n, F[k]["_long"]))}
    rec = {k: h for k, n in names.items() if k in F and (h := research.level_record(n, F[k]["_long"]))}
    rat = research.ratio(F["XAU"]["_long"], F["XAG"]["_long"]) if "XAG" in F else None
    heads, seen = [], set()
    for sym, n in (("XAU", 6), ("XAG", 4), ("BTC", 6)):
        if sym in F:
            for h in news.headlines(dict(cfg["assets"][sym], symbol=sym), hours=int(cfg.get("news_hours", 36)), limit=n):
                if h["title"] not in seen:
                    seen.add(h["title"])
                    heads.append(dict(h, asset=sym))
    for h in news.headlines({"name": "Macro", "symbol": "MACRO", "kind": "macro", "news_query": "Federal Reserve inflation dollar yields",
                             "news_words": ["fed", "federal reserve", "inflation", "dollar", "yields", "treasury", "pce", "cpi", "rate"]}, hours=48, limit=5):
        if h["title"] not in seen:
            seen.add(h["title"])
            heads.append(dict(h, asset="MACRO"))
    events = news.upcoming_events(7, limit=6)
    cross = analysis.cross_facts(F["BTC"], F["XAU"])
    if "XAG" in F:
        cross += [x.replace("Bitcoin", "Silver") for x in analysis.cross_facts(F["XAG"], F["XAU"])]
    nl = lambda flt: "\n".join(f"{i + 1}. [{h['asset']}] {h['title']} ({h['source']})" for i, h in enumerate(heads) if flt(h)) or "(none)"   # noqa: E731
    T = {"gold": analysis.facts_text(F["XAU"]), "gold_top": _top(F["XAU"]), "btc": analysis.facts_text(F["BTC"]), "btc_top": _top(F["BTC"]),
         "silver": analysis.facts_text(F["XAG"]) if "XAG" in F else "", "silver_top": _top(F["XAG"]) if "XAG" in F else "",
         "alts": "\n\n".join(_top(F[k]) for k in ("ETH", "SOL", "XRP") if k in F), "ratio": "\n".join(rat["lines"]) if rat else "",
         "history": "\n".join("\n".join(h["lines"]) for h in hist.values()), "record": "\n".join("\n".join(h["lines"]) for h in rec.values()),
         "macro": "\n".join(mac["lines"]), "cross": "HEAD TO HEAD\n" + "\n".join(cross), "events": "SCHEDULED EVENTS\n" + news.events_text(events),
         "news": "HEADLINES (number, market, title, source)\n" + nl(lambda h: True), "news_macro": "HEADLINES (number, market, title, source)\n" + nl(lambda h: h["asset"] == "MACRO"),
         "levels": "\n".join(f"{F[k]['asset']}: close {F[k]['close']}; support {', '.join(F[k]['support']) or 'none near'}; resistance "
                             f"{', '.join(F[k]['resistance']) or 'none near'}; " + "; ".join(F[k]["watch"]) for k in ("XAU", "XAG", "BTC") if k in F)}
    board = [{"sym": k, "name": f["asset"], "close": f["close"], "change": f["change"]} for k, f in F.items()]
    ctx = {"facts": F, "board": board, "headlines": heads, "events": events, "fng": fng, "ratio": rat, "history": hist, "record": rec, "macro": mac}
    sources = list(dict.fromkeys(src)) + (["New York Fed"] if any(x.startswith("Fed funds") for x in mac["lines"]) else []) + (["alternative.me"] if fng else [])
    return {"F": F, "T": T, "ctx": ctx, "events": events, "heads": heads, "sources": sources, "aud": aud}


# ---------------------------------------------------------------- script
def _problems(sents: list[dict], allowed: str) -> list[str]:
    out = []
    bad = writer.check_numbers({"sentences": sents + [{"text": s["point"]} for s in sents if s.get("point")]}, allowed)
    if bad:
        out.append("numbers not in the facts: " + "; ".join(bad[:6]))
    body = " ".join(s["text"] + " " + str(s.get("point") or "") for s in sents)
    out += [f"forbidden wording '{m.group(0)}'" for m in list(BANNED.finditer(body))[:5]]
    m = re.search(r"\b(today|yesterday|tomorrow)\b", body, re.I)
    if m:
        out.append(f"the word '{m.group(0)}' (name the weekday instead)")
    return out


def _clean(raw: dict, allowed_scenes: list[str], ctx: dict, default: str) -> list[dict]:
    """Keeps only usable sentences and scenes that exist for that market."""
    F, out = ctx["facts"], []
    for s in raw.get("sentences") or []:
        text = re.sub(r"\s+", " ", str(s.get("text") or "")).replace("—", ", ").replace(" ,", ",").strip()
        text = re.sub(r"^(?:\(?\d{1,2}[.)]|[-*•])\s+(?=[A-Z\"'$])", "", text)                       # "1. Gold ..." would be read aloud
        if not text:
            continue
        sc = s.get("scene") if isinstance(s.get("scene"), dict) else {}
        sym = str(sc.get("asset") or "").upper().replace("XAUUSD", "XAU").replace("GOLD", "XAU").replace("SILVER", "XAG").replace("BITCOIN", "BTC")
        sym = sym if sym in F else (out[-1]["scene"]["asset"] if out else default)
        kind = str(sc.get("type") or "")
        if kind not in allowed_scenes or not wide.ok(kind, F[sym], ctx):
            kind = out[-1]["scene"]["type"] if out else next((k for k in allowed_scenes if wide.ok(k, F[sym], ctx)), "candles")
        point = re.sub(r"\s+", " ", str(s.get("point") or "")).strip()
        item = {"text": text, "scene": {"type": kind, "asset": sym}, "point": point if 2 < len(point) <= 70 else ""}
        if kind == "news":
            try:
                item["scene"]["headline"] = int(sc.get("headline") or 0)
            except (TypeError, ValueError):
                pass
        out.append(item)
    return out


LENGTH = 0.8          # scales the word counts in PARTS: about 1,500 words, 11 to 12 minutes (Buffer's limit is 15)


def _fixed_lines(cfg: dict, parts: list[dict], date: str) -> None:
    """Who this is (after hook + tease), then at the end the promise, the comment question and the closing line."""
    first = parts[0]["sentences"]
    first.insert(min(2, len(first)), {"text": "This is Overnight Charts, where the numbers come straight from the data, and every chart gets explained.",
                                      "scene": {"type": "intro", "asset": "XAU"}, "point": ""})
    for line in list(writer._pick(cfg["channel"].get("outro_lines") or [], date + "l") or []) + [CLOSING]:
        parts[-1]["sentences"].append({"text": line.format(ask="market"), "scene": {"type": "outro", "asset": "XAU"}, "point": ""})


LEANS = re.compile(r"(?:(?:and|but|so|yet|also|still|at the same time),? )?(?:it|its|it's|that|that's|this|these|those|they|their|both|the (?:metal|coin|move|rate|ratio|yield|index|pair|range|number|same|other|second|latter))\b", re.I)


def _polish(cfg: dict, parts: list[dict], facts: str, T: dict) -> None:
    """One edit of the whole script for repetition and stiff wording. An edited line may only keep the numbers the line already had."""
    flat = [(p, s) for p in parts for s in p["sentences"]]
    text = "\n".join((f"== {p['chapter']}\n" if s is p["sentences"][0] else "") + f"{i + 1}. {s['text']}" for i, (p, s) in enumerate(flat))
    try:
        edits = llm.ask_json(POLISH.format(channel=cfg["channel"]["name"], script=text), cfg, temperature=0.4).get("edits") or []
    except Exception as e:  # noqa: BLE001
        log(f"Polish skipped: {str(e)[:120]}")
        return
    done, drop = {}, set()
    for e in edits[:40]:
        try:
            n = int(e.get("n", 0)) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        if not 2 <= n < len(flat):                                    # hook and promise stay as they are
            continue
        new, was = re.sub(r"\s+", " ", str(e.get("text") or "")).replace("—", ", ").replace(" ,", ",").strip(), flat[n][1]["text"]
        if not new:
            if n > 1 and len(flat[n][0]["sentences"]) - sum(1 for d in drop if flat[d][0] is flat[n][0]) > 4 and len(drop) < len(flat) // 8:
                drop.add(n)
        elif sorted(writer._nums(new)) == sorted(writer._nums(was)) and not _problems([{"text": new}], facts) and 0.5 < len(new) / len(was) < 1.7:
            done[n] = new
    if done:
        wrong = writer.fact_check({"sentences": [{"text": t} for t in done.values()]}, facts, T["news"], T["events"], cfg)
        keys = list(done)
        for w in wrong or []:
            if 1 <= w["n"] <= len(keys):
                done.pop(keys[w["n"] - 1], None)
    for n, t in done.items():
        flat[n][1]["text"] = t
    for d in sorted(drop, reverse=True):                              # "It was also higher than ..." needs the line that says what "it" is
        nxt = flat[d + 1] if d + 1 < len(flat) else None
        if nxt and nxt[0] is flat[d][0] and d + 1 not in drop and LEANS.match(nxt[1]["text"]):
            drop.discard(d)
    for p in parts:
        p["sentences"] = [s for s in p["sentences"] if not any(flat[d][1] is s for d in drop)]
    log(f"Polish: {len(done)} lines reworded, {len(drop)} repeated lines removed")


READY = ROOT / "state" / "long-script.json"


def ready(cfg: dict, g: dict) -> dict | None:
    """A script written by hand for one day (state/long-script.json). It is used only for the session it was written for, and only if every
    number in it is in the facts that were just downloaded."""
    try:
        plan = json.loads(READY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    F, T, ctx = g["F"], g["T"], g["ctx"]
    if plan.get("date") != dt.datetime.now(dt.timezone.utc).date().isoformat() or plan.get("for_close") != F["XAU"]["date"]:
        return None
    for h in plan.get("news") or []:                                 # the headlines it quotes may have left the feed by now
        if h["title"] not in [x["title"] for x in g["heads"]]:
            g["heads"].append(dict(h, time=dt.datetime.fromisoformat(h["time"])))
    nl = "\n".join(f"{h['title']} ({h['source']})" for h in g["heads"])
    facts = "\n\n".join(v for v in T.values() if v) + "\n" + nl
    for p in plan["parts"]:
        for s in p["sentences"]:
            src = s["scene"].get("headline")
            if src:
                s["scene"]["headline"] = next((i + 1 for i, h in enumerate(g["heads"]) if h["source"] == src or (len(src) > 14 and src.lower() in h["title"].lower())), 0)
        kinds = [s["scene"]["type"] for s in p["sentences"]]
        got = _clean({"sentences": p["sentences"]}, list(dict.fromkeys(kinds)), ctx, "XAU")
        moved = [k for k, s in zip(kinds, got) if k != s["scene"]["type"]]
        if moved:
            log(f"Ready script: no data for scene(s) {', '.join(moved)} in '{p['chapter']}'")
        p["sentences"] = got
    bad = _problems([s for p in plan["parts"] for s in p["sentences"]] + [{"text": str(plan.get(k) or "")} for k in ("title", "question", "summary", "thumb_big")], facts)
    if bad:
        log("Ready script not used: " + " | ".join(bad)[:900])
        return None
    _fixed_lines(cfg, plan["parts"], F["XAU"]["date"])
    plan.setdefault("format", "Written script")
    n = sum(len(s["text"].split()) for p in plan["parts"] for s in p["sentences"])
    log(f"Ready script passed its checks: {n} words in {len(plan['parts'])} parts (about {n / 2.15 / 60:.1f} minutes)")
    return plan


def write(cfg: dict, g: dict, weekday: int, recent: list[str]) -> dict:
    name, brief, order = FORMATS[weekday]
    F, T, ctx = g["F"], g["T"], g["ctx"]
    order = [p for p in order if not (p == "silver" and "XAG" not in F) and not (p == "history" and not T["history"])
             and not (p == "record" and not T["record"]) and not (p == "events" and not g["events"]) and not (p == "macro" and not g["ctx"]["macro"]["lines"])]
    day, ch = F["XAU"]["day"], cfg["channel"]["name"]
    all_facts = "\n\n".join(T[k] for k in ("gold", "silver", "btc", "alts", "ratio", "history", "record", "macro", "cross", "levels", "events", "news") if T[k])
    last = day.split()[0]                                               # "Thursday" after a holiday such as 25 December, not always Friday
    brief = brief.replace("session was Friday's", f"session was {last}'s")
    closed = f"NOTE: the metals markets were closed after their last session, so say \"{last}'s session\" for gold and silver.\n" if F["XAU"].get("stale") else ""
    fb, plan = "", None
    for attempt in range(3):
        plan = llm.ask_json(ANGLE.format(channel=ch, fmt=name, brief=brief, facts="\n\n".join(T[k] for k in ("gold", "silver_top", "btc_top", "ratio", "history", "record",
                            "macro", "levels") if T[k]), news=T["news"], events=T["events"], recent="\n".join(recent[-12:]) or "(none yet)", closed=closed,
                            parts=", ".join(PARTS[p][0] for p in order)) + fb, cfg, temperature=0.8 if attempt == 0 else 0.5)
        texts = [{"text": str(plan.get(k) or "")} for k in ("question", "title", "hook", "tease", "summary", "thumb_big", "thumb_small")]
        pr = _problems(texts, all_facts)
        if not 25 <= len(str(plan.get("title") or "")) <= 90 or not plan.get("hook") or not plan.get("tease"):
            pr.append("title must be 45 to 70 characters, and hook and tease must be filled in")
        if not pr:
            wrong = writer.fact_check({"sentences": texts}, all_facts, T["news"], T["events"], cfg)
            pr = [f"{e['problem']} Suggested: {e['fix']}" for e in wrong or []]
            if not pr:
                break
        log(f"Plan problems (attempt {attempt + 1}): {' | '.join(pr)[:600]}")
        fb = "\n\nYOUR LAST ANSWER HAD THESE PROBLEMS, FIX THEM ALL:\n- " + "\n- ".join(pr) + "\nIt was:\n" + json.dumps(plan)[:1500]
    else:
        raise RuntimeError("No sound plan after 3 attempts: " + " | ".join(pr)[:300])
    log(f"Long-form plan [{name}]: {plan['title']!r} / {plan['question']!r}")

    parts, sofar = [], []
    for i, pid in enumerate(order):
        title, words, task, fkeys, scenes = PARTS[pid]
        words = int(words * LENGTH)
        default = {"silver": "XAG", "bitcoin": "BTC"}.get(pid, "XAU")
        facts = "\n\n".join(T[k] for k in fkeys if T.get(k)) + (("\n" + closed) if closed else "")
        usable = [s for s in scenes if any(wide.ok(s, f, ctx) for f in F.values())]
        info = "\n".join(f'  "{s}": {SCENE_INFO[s]}' + ("" if s in NO_ASSET else " / " + ", ".join(k for k in ("XAU", "XAG", "BTC", "ETH", "SOL", "XRP")
                                                                                                    if k in F and wide.ok(s, F[k], ctx))) for s in usable)
        hooks = f"HOOK: {plan['hook']}\nTEASE: {plan['tease']}\n" if pid == "open" else ""
        base = PART.format(channel=ch, title=plan["title"], question=plan["question"], fmt=name, brief=brief, hooks=hooks, name=title, i=i + 1, n=len(order), task=task,
                           facts=facts, sofar=" ".join(sofar)[-2600:] or "(this is the start)", lo=int(words * 0.88), hi=int(words * 1.15),
                           rules=RULES.format(day=day), style=STYLE, scenes=info)
        allowed, fb, best = facts + "\n" + plan["hook"] + "\n" + plan["tease"] + "\n" + T["levels"], "", None
        for attempt in range(3):
            raw = llm.ask_json(base + fb, cfg, temperature=0.65 if attempt == 0 else 0.4)
            sents = _clean(raw, usable, ctx, default)
            n = sum(len(s["text"].split()) for s in sents)
            pr = _problems(sents, allowed)
            if n < words * 0.7 or n > words * 1.4:
                pr.append(f"{n} words (needs {int(words * 0.88)} to {int(words * 1.15)})")
            sc = {"sentences": sents}
            if not pr:
                wrong = writer.fact_check(sc, facts + "\n\nLEVELS\n" + T["levels"], T["news"], T["events"], cfg)
                if wrong and attempt < 1:
                    pr = [f"FACT ERROR in sentence {e['n']}: {e['problem']} Suggested: {e['fix']}" for e in wrong]
                elif wrong:
                    sents = writer.apply_fixes(sc, wrong, allowed, CLOSING)["sentences"]
            if not pr:
                best = (raw, sents)
                break
            log(f"  {pid} (attempt {attempt + 1}): {' | '.join(pr)[:500]}")
            fb = "\n\nYOUR LAST ANSWER HAD THESE PROBLEMS, FIX THEM ALL:\n- " + "\n- ".join(pr) + "\nIt was:\n" + json.dumps(raw)[:5000]
        if not best:                             # drop the lines that still break a rule rather than the whole video
            keep = [s for s in sents if not _problems([s], allowed)]
            if pid in ("open", "wrap", "gold") and len(keep) < 3:
                raise RuntimeError(f"Part '{pid}' failed its checks: {' | '.join(pr)[:300]}")
            log(f"  {pid}: kept {len(keep)} of {len(sents)} sentences")
            if len(keep) < 3:
                continue
            best = (raw, keep)
        raw, sents = best
        cname = re.sub(r"\s+", " ", str(raw.get("chapter") or title)).strip(" .")
        parts.append({"id": pid, "chapter": cname if 3 < len(cname) <= 42 and not _problems([{"text": cname}], allowed) else title, "sentences": sents})
        if pid == "open" and len(sents) > 2:                          # the first two lines decide who stays: they are kept as planned
            sents[0]["text"], sents[1]["text"] = str(plan["hook"]).strip(), str(plan["tease"]).strip()
        sofar += [s["text"] for s in sents]
        log(f"  part {i + 1}/{len(order)} {pid}: {sum(len(s['text'].split()) for s in sents)} words, chapter {parts[-1]['chapter']!r}")
    _polish(cfg, parts, all_facts, T)
    _fixed_lines(cfg, parts, F["XAU"]["date"])
    plan["format"], plan["parts"] = name, parts
    count = lambda: sum(len(s["text"].split()) for p in parts for s in p["sentences"])   # noqa: E731
    for spare in ("versus", "record", "macro"):
        if count() > 1800 and len(parts) > 7:
            parts[:] = [p for p in parts if p["id"] != spare]
    total = count()
    log(f"Long-form script OK: {total} words in {len(parts)} parts (about {total / 2.15 / 60:.1f} minutes)")
    return plan


# ---------------------------------------------------------------- voice
def voice(plan: dict, cfg: dict, job: Path, per_chunk: int = 290) -> tuple[Path, list[dict]]:
    """Voices the script in a few big chunks (the free voice allows 10 requests a day), split between parts where possible."""
    chunks, cur, n = [], [], 0
    for p in plan["parts"]:
        for k, s in enumerate(p["sentences"]):
            w = len(s["text"].split())
            if cur and (n + w > per_chunk or (k == 0 and n > per_chunk * 0.72)):
                chunks.append(cur)
                cur, n = [], 0
            cur.append(s["text"])
            n += w
    if cur:
        chunks.append(cur)
    log(f"Voice: {len(chunks)} chunks of about {per_chunk} words")
    files, words, at = [], [], 0.0

    spare = [2]                                                      # retakes allowed per video when the voice starts to rush

    def rush(ws: list[dict]) -> float:
        """Words per second in the fastest quarter of a take (a calm presenter stays under 3)."""
        k = max(len(ws) // 4, 12)
        return max((k / max(float(q[-1]["end"]) - float(q[0]["start"]), 0.5) for q in (ws[i:i + k] for i in range(0, max(len(ws) - k, 1), max(k // 2, 1)))
                    if len(q) == k), default=0.0)

    def one(text: str, out: Path, conf: dict = cfg, tries: int = 3) -> list[dict] | None:
        for attempt in range(tries):
            t0 = time.time()
            w = tts._gemini_voice(text, out, conf)
            if w:
                time.sleep(max(0, 22 - (time.time() - t0)))          # 3 requests a minute on the free tier
                first = tts.LAST_VOICE
                if rush(w) > 3.2 and spare[0] > 0:
                    spare[0] -= 1
                    log(f"Voice: this take rushes ({rush(w):.1f} words/s at its fastest), trying another one")
                    alt = out.with_name(out.stem + "_b.mp3")
                    w2 = tts._gemini_voice(text, alt, conf)
                    if w2 and tts.LAST_VOICE == first and rush(w2) < rush(w):
                        alt.replace(out)
                        w = w2
                    tts.LAST_VOICE = first
                    time.sleep(22)
                return w
            time.sleep(45 if attempt + 1 < tries else 0)
        return None

    got, used = [], []
    for i, c in enumerate(chunks):
        got.append(one(" ".join(c), job / f"v{i:02d}.mp3"))
        used.append(tts.LAST_VOICE)
        if got[-1] is None:
            break
    if got[-1] is not None and len(set(used)) > 1:                  # one narrator, not two: redo the odd chunks
        ranked = [m for m in cfg["voice"]["gemini"].get("models") or tts.TTS_MODELS if any(f" {m} " in u for u in used)]
        for model in sorted(ranked, key=lambda m: m in tts._TTS_OUT):       # the best voice that still answers, else the next one
            fix = dict(cfg, voice=dict(cfg["voice"], gemini=dict(cfg["voice"]["gemini"], models=[model])))
            odd = [i for i, u in enumerate(used) if f" {model} " not in u]
            log(f"Voice: redoing {len(odd)} chunk(s) so the whole video has the same voice ({model})")
            for i in odd:
                tmp = job / f"r{i:02d}.mp3"
                w = one(" ".join(chunks[i]), tmp, fix, 1)
                if w is None:
                    break
                tmp.replace(job / f"v{i:02d}.mp3")
                got[i], used[i] = w, tts.LAST_VOICE
            if len(set(used)) == 1:
                break
        else:
            got[-1] = None                                          # no single voice could do all of it
    if any(g is None for g in got):                                  # never switch narrator halfway: redo everything with the backup
        log("The Gemini voice ran out: narrating the whole video with the backup voice")
        plain = dict(cfg, voice=dict(cfg["voice"], gemini={"enabled": False}))
        got = [tts.speak(" ".join(c), job / f"v{i:02d}.mp3", plain) for i, c in enumerate(chunks)]
    gap = 0.55
    for i, w in enumerate(got):
        f = job / f"v{i:02d}.mp3"
        try:
            w = tts.tighten(f, w, 1.0)
        except Exception as e:  # noqa: BLE001
            log(f"Pause tightening skipped: {e}")
        wav = job / f"v{i:02d}.wav"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-af", f"loudnorm=I=-17:TP=-2:LRA=9,apad=pad_dur={gap}", "-ar", "48000", "-ac", "1", str(wav)])
        files.append(wav)
        words += [dict(x, start=float(x["start"]) + at, end=float(x["end"]) + at) for x in w]
        at += duration(wav)
    lst = job / "voice.txt"
    lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    out = job / "voice.wav"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    return out, words


# ---------------------------------------------------------------- captions
def captions_wide(words: list[dict], out: Path) -> Path:
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,42,&H00FFFFFF,&H000000FF,&H00140E0A,&H96000000,1,0,0,0,100,100,0,0,1,4,0,2,60,60,82,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    clean = [dict(w, word=captions._esc(w["word"])) for w in words if captions._esc(w["word"])]
    lines, gs = [], captions._groups(clean, 8)
    for gi, grp in enumerate(gs):
        nxt = gs[gi + 1][0]["start"] if gi + 1 < len(gs) else grp[-1]["end"] + 0.4
        for wi, w in enumerate(grp):
            after = grp[wi + 1]["start"] if wi + 1 < len(grp) else nxt
            end = after if wi + 1 < len(grp) else min(nxt, w["end"] + 0.5)
            if after - w["start"] < 0.04:                              # two captions at once would push one of them up the screen
                continue
            txt = " ".join(r"{\c&H40CDFF&}" + x["word"] + r"{\r}" if wj == wi else x["word"] for wj, x in enumerate(grp))
            lines.append(f"Dialogue: 1,{captions._t(w['start'])},{captions._t(min(max(end, w['start'] + 0.06), after))},Cap,,0,0,0,,{txt}")
    out.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------- build
def thumb_words(plan: dict, f: dict) -> tuple[str, str]:
    return str(plan.get("thumb_big") or f"{f['asset']} {f['close']}")[:18].strip(" ,.;:"), str(plan.get("thumb_small") or "")[:20].strip(" ,.;:")


def _covers(segs: list[dict], card: dict, first: float, total: float, half: float = 1.7) -> list[dict]:
    """Puts the cover card over the first sentence and over 3.4 seconds in the exact middle (YouTube's default thumbnail frame)."""
    for a, b in ((0.0, min(first, 7.0)), (total / 2 - half, total / 2 + half)):
        out = []
        for s in segs:
            e = s["at"] + s["sec"]
            if e <= a or s["at"] >= b:
                out.append(s)
                continue
            if s["at"] < a - 0.05:
                out.append(dict(s, sec=a - s["at"], points=[(q, p) for q, p in s["points"] if q < a - s["at"]]))
            if not any(x["kind"] == "cover" and x["at"] == a for x in out):
                out.append(dict(card, at=a, sec=b - a))
            if e > b + 0.05:
                cut = b - s["at"]
                out.append(dict(s, at=b, sec=e - b, points=[(-9.0 if q <= cut else q - cut, p) for q, p in s["points"]]))
        segs = out
    return segs


def build(cfg: dict, g: dict, plan: dict, job: Path) -> tuple[Path, list[tuple[float, str]]]:
    from .make import _sentence_starts
    job.mkdir(parents=True, exist_ok=True)
    F, fps = g["F"], int(cfg["video"].get("fps", 30))
    vo, words = voice(plan, cfg, job)
    total = duration(vo) + 1.2
    flat = [(pi, s) for pi, p in enumerate(plan["parts"]) for s in p["sentences"]]
    starts = _sentence_starts([s["text"] for _, s in flat], words) + [total]
    spans = []
    for pi, _ in enumerate(plan["parts"]):
        ix = [i for i, (q, _) in enumerate(flat) if q == pi]
        spans.append((starts[ix[0]], starts[ix[-1] + 1]))
    ctx = dict(g["ctx"], question=plan["question"], title=plan["title"], chapters=[p["chapter"] for p in plan["parts"][1:]])
    segs: list[dict] = []
    for i, (pi, s) in enumerate(flat):
        sc, sec = s["scene"], max(starts[i + 1] - starts[i], 0.5)
        key = (pi, sc["type"], sc["asset"] if sc["type"] not in NO_ASSET else "", sc.get("headline") if sc["type"] == "news" else 0)
        if segs and segs[-1]["key"] == key:                          # same picture: keep it running, add the new point
            if s.get("point"):
                segs[-1]["points"].append((segs[-1]["sec"], s["point"]))
            segs[-1]["sec"] += sec
            continue
        c = ctx
        if sc["type"] == "news" and 1 <= int(sc.get("headline") or 0) <= len(g["heads"]):
            c = dict(ctx, headline=g["heads"][int(sc["headline"]) - 1])
        same = segs and segs[-1]["key"][0] == pi
        old = [(-9.0, p) for _, p in segs[-1]["points"]] if same else []         # the chapter's earlier points stay in the list
        segs.append({"key": key, "kind": sc["type"], "f": F[sc["asset"]], "ctx": c, "points": old + ([(0.15, s["point"])] if s.get("point") else []),
                     "chapter": plan["parts"][pi]["chapter"], "sec": sec, "at": starts[i]})
    sym = plan.get("thumb_asset") if plan.get("thumb_asset") in F else "XAU"
    big, small = thumb_words(plan, F[sym])
    segs = _covers(segs, {"key": "cover", "kind": "cover", "f": F[sym], "ctx": ctx, "points": [], "chapter": "", "big": big, "small": small, "fmt": plan.get("format", "")}, starts[1], total)
    glob = {"day": F["XAU"]["day"] if not F["XAU"].get("stale") else F["BTC"]["day"], "ticker": g["ctx"]["board"], "total": total, "spans": spans,
            "foot": f"Data: {', '.join(g['sources'])}  ·  AI narration  ·  Information only, not financial advice"}
    for s in segs:                                                    # whole frames, so picture and voice can't drift apart
        s["sec"] = max(round((s["at"] + s["sec"]) * fps) - round(s["at"] * fps), 1) / fps
    log(f"Long-form: {total / 60:.1f} minutes, {len(segs)} scenes, average {total / len(segs):.1f} s per scene")
    t0 = time.time()
    clips = wide.render_all(segs, glob, job, fps)
    log(f"Scenes drawn in {time.time() - t0:.0f} s")
    (job / "scenes.txt").write_text("".join(f"file '{c.name}'\n" for c in clips))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(job / "scenes.txt"), "-c", "copy", str(job / "video.mp4")])
    ass = captions_wide(words, job / "cap.ass")
    bed = music.make("mystery", 150, job / "bed.mp3")
    out = job / "final.mp4"
    inp = ["-i", str(job / "video.mp4"), "-i", str(vo)] + (["-stream_loop", "-1", "-i", str(bed)] if bed else [])
    mix = (f"[1:a]apad,atrim=0:{total:.2f}[v];[2:a]volume=0.55,atrim=0:{total:.2f},afade=t=out:st={total - 4:.2f}:d=4[m];[v][m]amix=inputs=2:duration=first:normalize=0"
           if bed else f"[1:a]apad,atrim=0:{total:.2f}")
    run(["ffmpeg", "-v", "error", "-y", *inp, "-filter_complex",
         f"[0:v]subtitles={ass}:fontsdir={FONTS_DIR}[vv];{mix},loudnorm=I=-14:TP=-1:LRA=11,aresample=48000[a]", "-map", "[vv]", "-map", "[a]",
         "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-tune", "animation", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
         "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)])
    log(f"Long-form built: {duration(out) / 60:.1f} minutes, {out.stat().st_size / 1e6:.0f} MB, voice {tts.LAST_VOICE}")
    return out, [(a, p["chapter"]) for (a, _), p in zip(spans, plan["parts"])]


def description(plan: dict, chapters: list[tuple[float, str]], g: dict) -> str:
    ts = "\n".join(f"{int(a // 60)}:{int(a % 60):02d} {name}" for a, name in [(0.0, chapters[0][1])] + chapters[1:])
    tags = " ".join("#" + re.sub(r"[^A-Za-z0-9]", "", t) for t in (plan.get("hashtags") or [])[:5])
    return (f"{plan.get('summary', '').strip()}\n\nCHAPTERS\n{ts}\n\n"
            f"HOW THIS VIDEO IS MADE\nEvery price, level and statistic is calculated by our own code from daily market data ({', '.join(g['sources'])}). The history checks and "
            "level tests are original counts made for this video. The narration is an AI voice, and replies to comments are written by AI.\n\n"
            "Information and education only. This is not financial advice, and nothing here takes your situation into account. Past behaviour does not tell what happens next.\n\n"
            f"{tags}").strip()


def show(plan: dict) -> None:
    log("LONG SCRIPT\n" + "\n".join(f"== {p['chapter']}\n" + "\n".join(f"[{s['scene']['type']}/{s['scene']['asset']}] {s['text']}" + (f"  <{s['point']}>" if s.get("point") else "")
                                                                          for s in p["sentences"]) for p in plan["parts"]))


def rehearse(cfg: dict, state) -> None:
    """Writes the next video's script and stops: to judge the writing without using up the voice allowance."""
    wd = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=12)).isoweekday()
    plan = write(cfg, gather(cfg), wd if wd in FORMATS else 4, [p.get("title", "") for p in state.data.get("posts", []) if p.get("title")])
    log("LONG PLAN " + " | ".join(f"{k}: {plan.get(k)}" for k in ("title", "thumb_big", "thumb_small", "question", "summary", "hashtags")))
    show(plan)


def make(cfg: dict, state, job: Path, weekday: int | None = None) -> dict:
    """The whole video. Returns what the publisher needs."""
    wd = weekday or dt.datetime.now(dt.timezone.utc).isoweekday()
    g = gather(cfg)
    trouble = [x for k in ("XAU", "BTC") for x in market.cross_check(k, g["F"][k]["_rows"])]
    for k in ("gold", "silver_top", "btc_top", "ratio", "history", "record", "macro", "cross", "events", "news"):
        if g["T"].get(k):
            log(f"LONG FACTS {k}\n{g['T'][k]}")
    recent = [p.get("title", "") for p in state.data.get("posts", []) if p.get("title")]
    plan = ready(cfg, g) or write(cfg, g, wd if wd in FORMATS else 4, recent)
    show(plan)
    video, chapters = build(cfg, g, plan, job)
    sym = plan.get("thumb_asset") if plan.get("thumb_asset") in g["F"] else "XAU"
    thumb = wide.thumbnail(*thumb_words(plan, g["F"][sym]), g["F"][sym], job / "thumb.jpg", plan.get("format", ""), dict(g["ctx"], title=plan["title"]))
    return {"title": plan["title"][:100], "text": description(plan, chapters, g), "path": video, "thumb": thumb, "format": plan["format"], "facts": g["T"], "trouble": trouble,
            "script": [f"== {p['chapter']}" if s is None else f"[{s['scene']['type']}/{s['scene']['asset']}] {s['text']}" + (f"  <{s['point']}>" if s.get("point") else "")
                       for p in plan["parts"] for s in [None] + p["sentences"]]}
