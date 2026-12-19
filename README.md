# Overnight Charts: Market Recap Autopilot

Every morning this makes and posts short vertical videos (YouTube Shorts, TikTok, Instagram Reels) that recap
**yesterday's** crypto and gold (XAUUSD) markets: what happened, the news behind it, the chart (trend, moving
averages, RSI, support and resistance, any level that broke) and what to watch next. It runs for free on GitHub.

## How it works (one run, about 5 minutes)

1. **Prices**: daily candles from free public feeds (Coinbase, Kraken, CoinGecko for crypto; Twelve Data, Stooq,
   Yahoo for gold). Only finished UTC days are used.
2. **Analysis** (`src/analysis.py`): the day's change, high/low, range vs normal, 7/30-day change, 20/50/200-day
   averages, RSI, trend, golden/death crosses, tight-range squeezes, new highs/lows, support and resistance
   from swing points, levels that broke, and IF-THEN levels to watch. All computed, never guessed.
3. **News** (`src/news.py`): the last 36 hours of headlines from Google News and crypto news sites, plus the
   high-impact US economic events coming up in the next 3 days (CPI, Fed decisions, jobs report), from a free
   public economic calendar.
4. **Script** (`src/writer.py`): Gemini writes a 50-70 second script from those facts and headlines only.
   Every number in the script is checked against the facts; words like buy/sell/target are blocked; it is
   rewritten up to 3 times until it passes.
5. **Voice**: Google's Gemini voice (free), timed word by word for captions. Backup: a free Microsoft voice.
6. **Video** (`src/render.py`, `src/make.py`): animated charts drawn from the real data, one scene per
   sentence (price card, candles, support/resistance, moving averages, RSI gauge, headline card, market board,
   what-to-watch arrows), word-by-word captions and a quiet music bed.
7. **Posting**: the video is hosted on this repo's `media` branch and posted through Buffer
   (YouTube, TikTok, Instagram). With `review_mode: true` they arrive in Buffer as drafts for you to approve.

Schedule (UTC): crypto every day at 00:17, gold Tuesday-Saturday at 00:47 (gold trades Monday-Friday).
That is about 11 am Sydney and 7 pm New York the evening before.

## Setup (about 20 minutes, once)

1. **New Google account** for the channel (keeps everything separate from other projects).
2. **Social accounts** with that email: YouTube channel, TikTok, Instagram (professional/creator account).
3. **Buffer**: new free account, connect YouTube, TikTok and Instagram (3 channels = the free limit).
   Settings > API: create an access token.
4. **Gemini key**: aistudio.google.com > Get API key > create it in a **new project**
   (each project has its own free daily limit).
5. **Twelve Data key** (recommended, free): twelvedata.com > sign up > API key. Gives true spot XAU/USD;
   without it gold comes from Stooq or gold futures.
6. **GitHub**: new account (or your existing one) > new **public** repository (public = free unlimited
   Actions minutes) > upload all of these files.
7. Repository > Settings > Secrets and variables > Actions > New repository secret, add:
   `GEMINI_API_KEY`, `BUFFER_API_KEY`, `TWELVEDATA_API_KEY` (optional: `GROQ_API_KEY`, `OPENROUTER_API_KEY` as
   backup writers).
8. `config.yaml` is already set for Overnight Charts (change anything else you like).
9. Actions tab > Overnight Charts Autopilot > Run workflow > mode **test**. Download the video from the run's
   "Artifacts" and watch it. Then run mode **post** once and check Buffer.
10. After about a week of good drafts, set `review_mode: false` in `config.yaml` to post automatically.

## Every video's structure

1. Hook (the day's most striking fact), then a **channel intro** saying what Overnight Charts covers
   (chart analysis, news impact, what's coming next, key levels): `channel.intro_lines` in `config.yaml`.
2. What happened, the news behind it, the chart, **what's coming up** (the next big scheduled event), what to watch.
3. **Outro**: a line promising deeper analysis to come, then "which coin do you want analysed next? Comment below"
   on an end screen: `channel.outro_lines`. The post caption asks the same question.
4. The closing line: "Not financial advice. Follow Overnight Charts for tomorrow's recap."

The intro and outro lines rotate day by day so regular viewers don't hear the same words every day.

## Pacing (from a study of breakout recap Shorts, Dec 2026)

Three market Shorts that beat their channel's usual views by 3-9x were broken down for pacing only:
- **Hook:** a stake-raising line in the first 2-3 seconds ("If you hold Bitcoin, watch $73,365 now"), with
  bold text on screen. The writer now opens this way, but only with facts that are true.
- **Picture changes every 3-6 seconds:** each sentence is its own scene (sentences kept under 18 words), charts
  push in slowly, and scenes longer than 4.5 s punch in on the latest candles halfway (`camera` in config).
- **Bridge line** around 10-15 s that raises the stakes before the chart part.
- **Voice at about 2.6-3 words a second** (voice speed 1.08), with a quiet music bed and a soft whoosh on each cut
  (`sfx` in config).
- **End on a comment question** rather than a plain "subscribe".

## Changing things

- **Coins**: add to `assets` and to `videos.crypto.assets` (Coinbase symbols, e.g. `DOGE`).
- **Length**: `min_words` / `max_words` per video (about 2.4 words per second).
- **Voice**: `voice.gemini.voice` (Charon, Orus, Kore, Puck...) and its `performance` note.
- **Times**: the two `cron` lines in `.github/workflows/autopilot.yml` (UTC).
- **Look**: colours and layout at the top of `src/render.py`.

## Rules the system keeps (keep them if you edit it)

- Information only: no buy/sell calls, no price targets, no "will reach". What-to-watch is always IF-THEN.
- Every spoken number comes from the data; every news claim from a real headline, attributed.
- "Not financial advice" is spoken at the end and shown on every frame.
- In Australia, ASIC's finfluencer rules apply to anyone giving financial product advice; this channel is built
  to stay factual commentary. If you ever add recommendations, get proper advice first.
