# AI Content Intelligence Agent

Autonomous content-intelligence agent for an AI-focused Instagram page. Studies
the competitive landscape, tracks algorithm shifts, understands the audience,
avoids repeating itself, and outputs a ready-to-shoot Reels plan — with a
human-in-the-loop (you approve before posting).

**Status: Phase 1** — research engine (Reddit + Hacker News), config, storage.

---

## Quick start

```bash
# 1. Create a venv + install
python -m venv .venv
.venv\Scripts\activate               # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Copy .env template + fill in what you have
copy .env.example .env

# 3. Run the research command
python cli.py research
```

Phase 1 only needs Reddit credentials to hit the Reddit adapter. Hacker News
works without any keys. Missing credentials skip the adapter — one dead source
never kills the run.

---

## API keys (only add what you need for the phases you're using)

| Key | Phase | Where to get it |
|---|---|---|
| `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET` + `REDDIT_USER_AGENT` | 1 | https://www.reddit.com/prefs/apps → **create app** → **script** type. Redirect URI can be `http://localhost:8080` (unused for script apps). User-agent should include a contact — e.g. `ai-content-agent/0.1 by u/your_username`. |
| `ANTHROPIC_API_KEY` | 2+ | https://console.anthropic.com |
| `YOUTUBE_API_KEY` | 1+ (optional) | https://console.cloud.google.com → enable **YouTube Data API v3** → create API key. |
| `PRODUCTHUNT_TOKEN` | 1+ (optional) | https://api.producthunt.com/v2/oauth/applications |
| `AIRTABLE_API_KEY` + `AIRTABLE_BASE_ID` | 4 | https://airtable.com/create/tokens (scopes: `data.records:read`, `data.records:write`; add your base). |
| `APIFY_TOKEN` | 5 (optional) | https://console.apify.com/account/integrations |
| `IG_GRAPH_TOKEN` + `IG_ACCOUNT_ID` | 5 (optional) | Requires an IG **Business/Creator** account linked to a Facebook Page → https://developers.facebook.com/apps |

---

## Commands (Phase 1)

```bash
python cli.py research              # poll every enabled source + persist
python cli.py research --dry-run    # fetch + print, don't write to DB
python cli.py research -n 25        # show 25 top signals instead of 15
python cli.py recent -h 12          # show trends captured in last 12h
python cli.py db-stats              # counts + last-capture per source
python cli.py -v research           # verbose logging
```

---

## Project layout

```
ai-content-agent/
├─ agent/
│  ├─ sources/          # pluggable trend adapters (one file each)
│  │  ├─ __init__.py    # Source ABC + registry
│  │  ├─ reddit.py      # praw — per-hour velocity across curated subs
│  │  └─ hackernews.py  # HN Algolia — free, no key
│  ├─ config.py         # config.yaml + .env → Settings singleton
│  ├─ db.py             # SQLite schema + idempotent upserts
│  ├─ models.py         # TrendSignal, ScoredTrend, ReelIdea (Pydantic)
│  └─ __init__.py
├─ data/                # SQLite lives here (agent.sqlite); adapter caches too
├─ reports/             # Markdown reports (Phase 4)
├─ config.yaml          # strategy, weights, subreddit list, LLM cascade config
├─ .env.example         # secret template (see table above)
├─ requirements.txt     # pinned
├─ cli.py               # typer entry point
└─ README.md            # you are here
```

---

## Adding a new source adapter

1. Drop a file in `agent/sources/` — subclass `Source`.
2. Implement `available()` (does it have credentials?) and `fetch()` (return
   `list[TrendSignal]` — normalize velocity + age).
3. Register it in `agent/sources/__init__.py` → `all_sources()`.

Rules:
- Never raise. Catch, log, return `[]`. `safe_fetch()` wraps this but belt-and-braces.
- Every signal needs `velocity` + `age_hours` populated — the scorer relies on both.
- Enrich `meta` with source-specific fields (subreddit, video_id, hn_id…) so the
  planner can reference the original later.

---

## Design decisions (short list, for future-you)

- **Pydantic on every source boundary** so a flaky API can't silently poison the DB.
- **Natural-key dedup** at insert (`source::url`) so running `research` twice in
  the same hour doesn't double-count.
- **WAL SQLite** so the scheduler and CLI can run at the same time.
- **Per-adapter kill-switch** (`safe_fetch`) so one dead source doesn't kill the
  daily run.
- **Log every LLM call** with input/output tokens (Phase 2 fills this in) so the
  cascade's cost is visible.

---

## Roadmap

- **Phase 1** ✅ scaffold + Reddit + HN + `research`
- **Phase 2** LLM cascade (Haiku pre-filter + Sonnet scoring) + embeddings dedup + scoring engine
- **Phase 3** ideation engine (proven-hooks + A/B variants) + brand-safety filter
- **Phase 4** Markdown report + Airtable push + `run-daily` orchestration
- **Phase 5** competitor intelligence + algorithm pulse + saturation + audio
- **Phase 6** planner + community mining + psychographics + retention loop + cron


## Automated daily runs (GitHub Actions)

1. Push this repo to GitHub.
2. Add repo secrets at Settings → Secrets and variables → Actions:
   - `DEEPSEEK_API_KEY` (required)
   - `AIRTABLE_API_KEY`, `AIRTABLE_BASE_ID` (recommended)
   - `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` (optional)
3. The workflow runs at 1pm UTC daily and commits the day's brief back to `reports/`.
