"""
Reddit adapter.

Polls a curated set of AI subreddits and ranks by "velocity" — score per hour
since posting. Reddit's own hot ranking is time-adjusted but conflates a lot
of things; per-hour score is closer to what we care about (rate of interest
right now, not accumulated score).

Auth: read-only script app. praw handles the OAuth token dance.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from ..models import TrendSignal
from . import Source

log = logging.getLogger(__name__)


class RedditSource(Source):
    name = "reddit"

    def available(self) -> bool:
        return self.settings.has("reddit_client_id", "reddit_client_secret")

    def _client(self) -> Any:
        # Import here so a missing praw doesn't break the whole package.
        import praw

        return praw.Reddit(
            client_id=self.settings.reddit_client_id,
            client_secret=self.settings.reddit_client_secret,
            user_agent=self.settings.reddit_user_agent,
            check_for_async=False,
        )

    def fetch(self) -> list[TrendSignal]:
        cfg = self.settings.research
        client = self._client()
        now = datetime.now(timezone.utc)
        signals: list[TrendSignal] = []

        for name in cfg.subreddits:
            try:
                sub = client.subreddit(name)
                # Poll `new` and re-rank ourselves so we see rising posts that
                # `hot` hasn't caught up to yet.
                for post in sub.new(limit=40):
                    age_h = (now.timestamp() - post.created_utc) / 3600.0
                    if age_h > cfg.lookback_hours:
                        continue
                    if post.score < cfg.min_reddit_upvotes:
                        continue
                    velocity = post.score / max(age_h, 0.5)
                    signals.append(
                        TrendSignal(
                            source="reddit",
                            title=post.title,
                            url=f"https://reddit.com{post.permalink}",
                            raw_score=float(post.score),
                            velocity=velocity,
                            age_hours=age_h,
                            keywords=_extract_keywords(post.title),
                            meta={
                                "subreddit": name,
                                "num_comments": post.num_comments,
                                "upvote_ratio": post.upvote_ratio,
                                "author": str(post.author) if post.author else None,
                                "flair": post.link_flair_text,
                            },
                        )
                    )
            except Exception as e:  # noqa: BLE001
                # Log per-subreddit failures but keep going.
                log.warning("reddit /r/%s failed: %s", name, e)
                continue

        # Sort by velocity so downstream callers see best-first even if we later
        # skip normalization.
        signals.sort(key=lambda s: s.velocity, reverse=True)
        return signals


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "in", "on", "to", "for",
    "is", "are", "was", "were", "be", "been", "being", "with", "as", "by",
    "at", "from", "this", "that", "these", "those", "it", "its", "i",
    "you", "your", "we", "our", "my", "me", "how", "what", "why", "if",
}


def _extract_keywords(text: str) -> list[str]:
    """
    Cheap keyword extraction — lowercase, strip punctuation, drop stopwords,
    keep tokens of length ≥ 3. Good enough for grouping / dedup hints; the
    scorer never relies on this being clever.
    """
    import re

    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS][:12]
