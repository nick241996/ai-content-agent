"""
Domain models — the ONE canonical shape every source normalizes into, plus
downstream shapes (scored trend, idea, plan slot).

Rationale for Pydantic here (vs plain dataclasses): validation on the way IN
from each adapter means garbage from a flaky API can't silently poison the DB.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


SourceName = Literal[
    "reddit",
    "hackernews",
    "youtube",
    "google_trends",
    "producthunt",
    "rss",
    "algorithm_pulse",
    "competitors",
    "audio_trends",
    "manual",
]


class TrendSignal(BaseModel):
    """One raw trend hit from a source. Never persisted directly — normalized first."""

    source: SourceName
    title: str
    url: str | None = None
    raw_score: float = 0.0  # source-native score (upvotes, points, views, ...)
    velocity: float = 0.0  # domain-agnostic rate (score / age_hours, etc.)
    age_hours: float = 0.0
    keywords: list[str] = Field(default_factory=list)
    geo: list[str] = Field(default_factory=list)  # ISO country codes
    captured_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    # Free-form bag for source-specific metadata (subreddit, hn_id, video_id, ...).
    meta: dict = Field(default_factory=dict)

    def natural_key(self) -> str:
        """Stable identity across runs — used for dedup at insert time."""
        return f"{self.source}::{self.url or self.title.lower()[:120]}"


class ScoredTrend(BaseModel):
    """A TrendSignal that survived the scoring engine."""

    signal: TrendSignal
    reel_score: float
    sub_scores: dict[str, float]
    saturation_penalty: float = 0.0
    time_decay: float = 1.0
    rationale: str = ""


class HookVariant(BaseModel):
    text: str
    label: str  # A / B / C


class ReelIdea(BaseModel):
    """The final shipped-to-you idea for a Reel."""

    trend_source: str
    reel_score: float
    sub_scores: dict[str, float]
    hook_variants: list[HookVariant]
    predicted_winner: str  # e.g. "A — pattern-interrupt lands fastest"
    format: Literal[
        "talking-head",
        "screen-recording",
        "text-on-screen",
        "AI-visual",
        "listicle",
        "tier-list",
        "reaction",
    ]
    script_beats: list[str]
    on_screen_text: list[str]
    caption: str
    hashtags: list[str]
    audio_direction: str
    cta: str
    why_it_performs: str
    brand_safety: str  # "pass" | "flag: ..."


class PlannedSlot(BaseModel):
    """One slot on the rolling 7-day calendar."""

    date: str  # YYYY-MM-DD
    slot_index: int  # 0..posting_cadence-1
    kind: Literal["trend", "evergreen", "franchise"]
    idea: ReelIdea
