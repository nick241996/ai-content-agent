"""
Hacker News adapter — uses the public Algolia search endpoint. No key needed.

We query "AI" story-tag results within the lookback window and rank by
points-per-hour (velocity), which surfaces "this story is climbing" over
"this old story has 500 points".
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ..models import TrendSignal
from . import Source

log = logging.getLogger(__name__)

# Algolia HN's `query` field is natural-language matching, NOT a boolean query
# — `OR` is treated as a literal word and multiple terms are AND'd. So the
# search stays broad ("AI") and the interesting narrowing happens via the
# `numericFilters` (age + points) and later via keyword extraction.
_QUERY = "AI"
_ENDPOINT = "https://hn.algolia.com/api/v1/search_by_date"
_TIMEOUT = 15.0


class HackerNewsSource(Source):
    name = "hackernews"

    def available(self) -> bool:
        # HN Algolia search is free / no auth — always available.
        return True

    def fetch(self) -> list[TrendSignal]:
        cfg = self.settings.research
        cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg.lookback_hours)

        params = {
            "query": _QUERY,
            "tags": "story",
            "numericFilters": f"created_at_i>{int(cutoff.timestamp())},points>{cfg.min_hn_points}",
            "hitsPerPage": 50,
        }

        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                resp = client.get(_ENDPOINT, params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as e:
            log.warning("hn algolia request failed: %s", e)
            return []

        signals: list[TrendSignal] = []
        now = datetime.now(timezone.utc)
        for hit in data.get("hits", []):
            title = hit.get("title") or hit.get("story_title") or ""
            if not title:
                continue
            points = float(hit.get("points") or 0)
            created_i = hit.get("created_at_i") or 0
            age_h = (now.timestamp() - created_i) / 3600.0
            if age_h < 0.5:
                age_h = 0.5
            velocity = points / age_h
            signals.append(
                TrendSignal(
                    source="hackernews",
                    title=title,
                    url=hit.get("url")
                    or f"https://news.ycombinator.com/item?id={hit.get('objectID')}",
                    raw_score=points,
                    velocity=velocity,
                    age_hours=age_h,
                    keywords=_hn_keywords(title, hit),
                    meta={
                        "hn_id": hit.get("objectID"),
                        "num_comments": hit.get("num_comments"),
                        "author": hit.get("author"),
                    },
                )
            )

        signals.sort(key=lambda s: s.velocity, reverse=True)
        return signals


def _hn_keywords(title: str, hit: dict[str, Any]) -> list[str]:
    import re

    tags = [t for t in hit.get("_tags", []) if t and not t.startswith("story")][:3]
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", title.lower())[:10]
    # Dedup while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for k in [*tags, *tokens]:
        if k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out
