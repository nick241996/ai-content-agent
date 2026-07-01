"""
Algorithm Pulse source — weekly Instagram algorithm digest.

Polls a small set of creator-industry blogs' RSS feeds, filters entries to
those actually about Instagram / Reels / algorithm behavior in the last two
weeks, and asks the cheap-tier LLM to synthesize ONE paragraph describing
what Instagram is currently rewarding. That paragraph becomes the
`algorithm_context` string that ideation later injects into its prompt.

Design notes:
  - Never fabricate. If no matching headlines are found, we return [] and
    ideation runs without algorithm context.
  - One-shot LLM call per day, guarded by a filesystem cache keyed on
    settings.research.cache_hours so retries in a day don't burn tokens.
  - Every feed fetch is isolated — one broken feed cannot poison the digest.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..llm import Cascade, LLMError
from ..models import TrendSignal
from . import Source

log = logging.getLogger(__name__)


FEED_URLS: tuple[str, ...] = (
    "https://www.socialmediatoday.com/rss.xml",
    "https://later.com/blog/rss/",
    "https://buffer.com/library/rss/",
    "https://blog.hootsuite.com/feed/",
)

_KEYWORDS: tuple[str, ...] = (
    "instagram",
    "reels",
    "algorithm",
    "mosseri",
    "engagement",
    "reach",
    "shadow ban",
)

_MAX_ENTRIES = 12
_MAX_ENTRY_AGE_DAYS = 14
_CACHE_FILE = Path("data/cache/algorithm_pulse.json")


class AlgorithmPulseSource(Source):
    name = "algorithm_pulse"

    def available(self) -> bool:
        # RSS is free and the LLM cascade validates its own keys at startup.
        return True

    # ─── Cache helpers ────────────────────────────────────────────────────

    def _cache_path(self) -> Path:
        # Anchor cache under the project root so cwd doesn't matter.
        return self.settings.project_root / _CACHE_FILE

    def _load_cached_signal(self) -> TrendSignal | None:
        path = self._cache_path()
        if not path.exists():
            return None
        max_age_s = self.settings.research.cache_hours * 3600
        if (time.time() - path.stat().st_mtime) > max_age_s:
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return TrendSignal(**raw)
        except Exception as e:  # noqa: BLE001
            log.warning("algorithm_pulse cache unreadable, refetching: %s", e)
            return None

    def _write_cache(self, signal: TrendSignal) -> None:
        path = self._cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                signal.model_dump_json(), encoding="utf-8"
            )
        except Exception as e:  # noqa: BLE001
            log.warning("algorithm_pulse cache write failed: %s", e)

    # ─── Feed polling ─────────────────────────────────────────────────────

    def _poll_feeds(self) -> list[dict[str, Any]]:
        """
        Return up to _MAX_ENTRIES matching entries, newest first. Each entry
        is a small dict with title/summary/link/published (datetime).
        """
        import feedparser

        now = datetime.now(timezone.utc)
        collected: list[dict[str, Any]] = []

        for url in FEED_URLS:
            try:
                parsed = feedparser.parse(url)
            except Exception as e:  # noqa: BLE001 — one bad feed can't kill us
                log.warning("algorithm_pulse feed fetch failed (%s): %s", url, e)
                continue

            for entry in getattr(parsed, "entries", []) or []:
                try:
                    title = (entry.get("title") or "").strip()
                    summary = (entry.get("summary") or entry.get("description") or "").strip()
                    link = entry.get("link") or None

                    hay = f"{title} {summary}".lower()
                    if not any(k in hay for k in _KEYWORDS):
                        continue

                    published_dt = _entry_datetime(entry)
                    if published_dt is None:
                        # Skip entries we can't date — freshness matters here.
                        continue
                    age_days = (now - published_dt).total_seconds() / 86400.0
                    if age_days > _MAX_ENTRY_AGE_DAYS or age_days < 0:
                        continue

                    collected.append(
                        {
                            "title": title,
                            "summary": _truncate(summary, 500),
                            "link": link,
                            "published": published_dt,
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    log.debug("algorithm_pulse entry skipped: %s", e)
                    continue

        collected.sort(key=lambda e: e["published"], reverse=True)
        return collected[:_MAX_ENTRIES]

    # ─── LLM synthesis ────────────────────────────────────────────────────

    def _synthesize(self, entries: list[dict[str, Any]]) -> TrendSignal | None:
        headlines_block = "\n".join(
            f"- {e['title']}\n  {e['summary']}" for e in entries
        )
        prompt = (
            "Given these creator-news headlines + summaries, produce ONE paragraph "
            "(≤120 words) describing what Instagram is currently rewarding for "
            "Reels — recent changes, format preferences, engagement signals. Be "
            "specific. Do not moralize. Do not warn. JSON only: "
            "{\"summary\": \"...\", \"keywords\": [\"...\"]}\n\n"
            f"Headlines:\n{headlines_block}"
        )

        try:
            resp = Cascade(self.settings).run(
                task="first_pass_filter",
                prompt=prompt,
                json_mode=True,
                max_tokens=600,
                temperature=0.3,
            )
        except LLMError as e:
            log.warning("algorithm_pulse LLM call failed: %s", e)
            return None
        except Exception as e:  # noqa: BLE001
            log.warning("algorithm_pulse LLM unexpected error: %s", e)
            return None

        try:
            data = json.loads(resp.text)
            summary = str(data["summary"]).strip()
            keywords_raw = data.get("keywords") or []
            if not summary:
                raise ValueError("empty summary")
            keywords = [str(k).strip() for k in keywords_raw if str(k).strip()][:20]
        except Exception as e:  # noqa: BLE001
            log.warning("algorithm_pulse LLM JSON parse failed: %s", e)
            return None

        digest_urls = [e["link"] for e in entries if e.get("link")]

        return TrendSignal(
            source="algorithm_pulse",
            title=summary[:200],
            url=None,
            raw_score=100.0,
            velocity=1.0,
            age_hours=0.0,
            keywords=keywords,
            meta={"digest_source_urls": digest_urls},
        )

    # ─── Public API ───────────────────────────────────────────────────────

    def fetch(self) -> list[TrendSignal]:
        cached = self._load_cached_signal()
        if cached is not None:
            log.info("algorithm_pulse: using cached digest")
            return [cached]

        entries = self._poll_feeds()
        if not entries:
            log.info("algorithm_pulse: no matching creator-news entries")
            return []

        signal = self._synthesize(entries)
        if signal is None:
            return []

        self._write_cache(signal)
        return [signal]


# ─── Helpers ──────────────────────────────────────────────────────────────


def _entry_datetime(entry: Any) -> datetime | None:
    """Extract a tz-aware UTC datetime from a feedparser entry, or None."""
    for attr in ("published_parsed", "updated_parsed", "created_parsed"):
        tm = entry.get(attr) if isinstance(entry, dict) else getattr(entry, attr, None)
        if tm:
            try:
                return datetime.fromtimestamp(time.mktime(tm), tz=timezone.utc)
            except Exception:  # noqa: BLE001
                continue
    return None


def _truncate(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"
