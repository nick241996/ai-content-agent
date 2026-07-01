"""
Psychographics — audience classification + niche-drift detector.

Purpose:
  When a post is logged with a dump of its top comments, this module asks a
  cheap LLM to classify:
    - overall sentiment
    - the distribution of viewer archetypes it's attracting
      (tech-savvy / beginner / skeptic / buyer)
  Then it compares that distribution against settings.goal to compute a
  drift score — how far off the audience is from the audience we want.

Design:
  - One narrow public surface: classify_post_audience(...) and check_niche_drift(...).
  - Storage is a single append-only table `audience_classifications` created
    idempotently on module import. This avoids touching db.py's schema block
    while still keeping migrations safe (CREATE TABLE IF NOT EXISTS).
  - LLM output is parsed strictly; on any error we fall back to a neutral,
    even-distribution stub so a logging pipeline never crashes on a bad reply.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from .config import Settings
from .db import get_conn
from .llm import Cascade, LLMError

logger = logging.getLogger(__name__)


# ─── Schema bootstrap (idempotent) ───────────────────────────────────────────

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audience_classifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
  classified_at TEXT NOT NULL,
  sentiment TEXT NOT NULL,
  viewer_distribution TEXT NOT NULL,  -- JSON
  drift_score REAL NOT NULL,
  alert TEXT
);
CREATE INDEX IF NOT EXISTS idx_audience_classifications_post_id
  ON audience_classifications (post_id);
CREATE INDEX IF NOT EXISTS idx_audience_classifications_classified_at
  ON audience_classifications (classified_at);
"""


def _ensure_table(settings: Settings) -> None:
    """Create the audience_classifications table if it doesn't exist. Cheap; safe to call anywhere."""
    with get_conn(settings.db_path) as conn:
        conn.executescript(_CREATE_TABLE_SQL)


# ─── Models ──────────────────────────────────────────────────────────────────

Sentiment = Literal["positive", "neutral", "negative", "mixed"]

_VIEWER_KEYS = ("tech-savvy", "beginner", "skeptic", "buyer")


class ViewerDistribution(BaseModel):
    """Percentages summing to 100 (small drift tolerated)."""

    tech_savvy: float = Field(alias="tech-savvy", ge=0.0, le=100.0)
    beginner: float = Field(ge=0.0, le=100.0)
    skeptic: float = Field(ge=0.0, le=100.0)
    buyer: float = Field(ge=0.0, le=100.0)

    model_config = {"populate_by_name": True}

    def as_dict(self) -> dict[str, float]:
        return {
            "tech-savvy": self.tech_savvy,
            "beginner": self.beginner,
            "skeptic": self.skeptic,
            "buyer": self.buyer,
        }


class AudienceClassification(BaseModel):
    post_id: int
    sentiment: Sentiment
    viewer_distribution: dict[str, float]
    drift_score: float = Field(ge=0.0, le=1.0)
    alert: str | None = None


class DriftReport(BaseModel):
    trend: Literal["aligned", "drifting", "drifted"]
    recent_drift_avg: float
    alerts: list[str]


# ─── Prompt ──────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an audience-analysis assistant for an AI-topic Instagram Reel.

Given a raw dump of the top comments on a Reel, produce a strict JSON object with three keys:

{
  "sentiment": "positive" | "neutral" | "negative" | "mixed",
  "viewer_distribution": {
    "tech-savvy": <percent 0..100>,
    "beginner":   <percent 0..100>,
    "skeptic":    <percent 0..100>,
    "buyer":      <percent 0..100>
  },
  "alert": <one short sentence or null>
}

Viewer-type definitions:
- tech-savvy: engineers, ML practitioners, power users. Talk shop, cite models/tools, debate details.
- beginner:   new to AI. Ask basic "how do I start", "what is X" questions. Curious, not technical.
- skeptic:    dismissive, hostile, or doom-y. "AI is a bubble", "this is fake", "won't work", trolling.
- buyer:      commercial intent. Ask about pricing, DMs for services, "how do I hire you", "link please".

Rules:
- viewer_distribution MUST sum to 100 (integers or simple decimals are fine).
- If comments are sparse or ambiguous, distribute evenly and return sentiment "neutral".
- "alert" is optional narrative colour (or null). Do not editorialise beyond one sentence.
- Respond with a SINGLE valid JSON object. No prose, no code fences."""


# ─── Drift math ──────────────────────────────────────────────────────────────

# Goal → (weights for good, weights for bad) over the four viewer types.
# "Good" weight means "we want more of this"; "bad" means "attracting this hurts".
# drift = clamp( sum(bad_i * pct_i / 100) + (1 - sum(good_i * pct_i / 100)) ) / 2
# Both halves are already in [0, 1] because weights are in [0, 1] and pct in [0, 100].
_GOAL_WEIGHTS: dict[str, dict[str, dict[str, float]]] = {
    "follower_growth": {
        "good": {"tech-savvy": 0.5, "beginner": 0.5, "skeptic": 0.0, "buyer": 0.0},
        "bad":  {"tech-savvy": 0.0, "beginner": 0.0, "skeptic": 1.0, "buyer": 0.0},
    },
    "authority_building": {
        "good": {"tech-savvy": 1.0, "beginner": 0.0, "skeptic": 0.0, "buyer": 0.0},
        "bad":  {"tech-savvy": 0.0, "beginner": 1.0, "skeptic": 0.3, "buyer": 0.0},
    },
    "lead_gen": {
        "good": {"tech-savvy": 0.0, "beginner": 0.0, "skeptic": 0.0, "buyer": 1.0},
        "bad":  {"tech-savvy": 0.6, "beginner": 0.2, "skeptic": 0.2, "buyer": 0.0},
    },
}
# Fallback if the config uses a goal name we don't have weights for.
_DEFAULT_GOAL_WEIGHTS = _GOAL_WEIGHTS["follower_growth"]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _compute_drift(goal: str, dist: dict[str, float]) -> float:
    """Return a drift score in [0, 1]. 0 = perfectly aligned, 1 = attracting the wrong audience."""
    weights = _GOAL_WEIGHTS.get(goal, _DEFAULT_GOAL_WEIGHTS)
    good = sum(weights["good"][k] * dist.get(k, 0.0) / 100.0 for k in _VIEWER_KEYS)
    bad = sum(weights["bad"][k] * dist.get(k, 0.0) / 100.0 for k in _VIEWER_KEYS)
    # Average of "how badly we're missing the target" and "how much wrong-audience we're pulling".
    drift = ((1.0 - _clamp01(good)) + _clamp01(bad)) / 2.0
    return round(_clamp01(drift), 3)


def _goal_narrative(goal: str) -> tuple[str, str]:
    """Return (want_phrase, avoid_phrase) for alerts."""
    return {
        "follower_growth":   ("broad reach (tech-savvy + beginners)", "skeptics"),
        "authority_building": ("tech-savvy practitioners",             "shallow-beginner engagement"),
        "lead_gen":          ("buyer intent",                          "tire-kickers"),
    }.get(goal, ("your target audience", "off-goal viewers"))


def _build_alert(goal: str, dist: dict[str, float], drift: float) -> str | None:
    if drift <= 0.6:
        return None
    # Who are we actually attracting most?
    dominant = max(dist.items(), key=lambda kv: kv[1])
    want, _avoid = _goal_narrative(goal)
    return (
        f"You're attracting mostly {dominant[0]} ({dominant[1]:.0f}%), "
        f"but goal='{goal}' wants {want}."
    )


# ─── Parsing ─────────────────────────────────────────────────────────────────

def _normalize_distribution(raw: dict) -> dict[str, float]:
    """Coerce whatever the LLM returned into a strict {tech-savvy,beginner,skeptic,buyer} dict summing to ~100."""
    if not isinstance(raw, dict):
        raise ValueError("viewer_distribution is not an object")

    # Accept both hyphen and underscore keys; case-insensitive.
    lookup = {str(k).lower().replace("_", "-"): float(v) for k, v in raw.items()}
    out: dict[str, float] = {}
    for key in _VIEWER_KEYS:
        v = lookup.get(key, 0.0)
        if v < 0:
            v = 0.0
        out[key] = float(v)

    total = sum(out.values())
    if total <= 0:
        # Nothing usable — return an even split.
        return {k: 25.0 for k in _VIEWER_KEYS}
    # Rescale to exactly 100 (LLM may return 99 / 101 / raw counts).
    return {k: round(v * 100.0 / total, 2) for k, v in out.items()}


def _default_classification(post_id: int) -> AudienceClassification:
    dist = {k: 25.0 for k in _VIEWER_KEYS}
    return AudienceClassification(
        post_id=post_id,
        sentiment="neutral",
        viewer_distribution=dist,
        drift_score=0.0,
        alert=None,
    )


def _parse_llm_json(text: str) -> dict:
    """Tolerant JSON parse — strip fences if the model added them."""
    s = text.strip()
    if s.startswith("```"):
        # Drop the first fence line and any trailing fence.
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[: -3]
        # Also strip a leading "json" language tag if present.
        s = s.strip()
    return json.loads(s)


# ─── Public API ──────────────────────────────────────────────────────────────

def classify_post_audience(
    settings: Settings,
    *,
    post_id: int,
    comments_text: str,
) -> AudienceClassification:
    """
    Classify a post's audience from a raw dump of its top comments.

    - LLM call goes through Cascade (task='sentiment', cheap tier, json_mode).
    - Drift is computed locally against settings.goal so it's cheap + deterministic.
    - Result is persisted to `audience_classifications` and returned.
    """
    _ensure_table(settings)

    goal = settings.goal or "follower_growth"

    if not comments_text or not comments_text.strip():
        result = _default_classification(post_id)
        _persist(settings, result)
        return result

    prompt = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Comments dump (top comments concatenated):\n"
                "---\n"
                f"{comments_text.strip()}\n"
                "---\n\n"
                "Return the JSON object as specified. viewer_distribution values must sum to 100."
            ),
        },
    ]

    sentiment: Sentiment = "neutral"
    dist = {k: 25.0 for k in _VIEWER_KEYS}
    llm_alert: str | None = None

    try:
        cascade = Cascade(settings)
        resp = cascade.run(
            task="sentiment",
            prompt=prompt,
            json_mode=True,
            temperature=0.2,
            max_tokens=512,
        )
        payload = _parse_llm_json(resp.text)

        raw_sent = str(payload.get("sentiment", "neutral")).lower().strip()
        if raw_sent in ("positive", "neutral", "negative", "mixed"):
            sentiment = raw_sent  # type: ignore[assignment]
        else:
            sentiment = "neutral"

        dist = _normalize_distribution(payload.get("viewer_distribution", {}))

        raw_alert = payload.get("alert")
        if isinstance(raw_alert, str) and raw_alert.strip():
            llm_alert = raw_alert.strip()
    except (LLMError, ValueError, KeyError, json.JSONDecodeError, TypeError) as e:
        logger.warning("psychographics: classification fell back to default (%s)", e)
        # Fall through with defaults; still compute drift = 0 and persist.

    drift = _compute_drift(goal, dist)
    # Prefer our computed narrative for high-drift; keep the LLM's colour only when drift is low.
    alert = _build_alert(goal, dist, drift) or llm_alert

    result = AudienceClassification(
        post_id=post_id,
        sentiment=sentiment,
        viewer_distribution=dist,
        drift_score=drift,
        alert=alert,
    )
    _persist(settings, result)
    return result


def check_niche_drift(settings: Settings, window_posts: int = 10) -> DriftReport:
    """
    Look at the most recent `window_posts` audience classifications and decide
    whether the channel is aligned, drifting, or drifted from its goal.

    Thresholds (average drift over the window):
      < 0.4  → aligned
      0.4 – 0.6 → drifting (early warning)
      > 0.6  → drifted (persistent misalignment)
    """
    _ensure_table(settings)

    if window_posts <= 0:
        window_posts = 10

    with get_conn(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT drift_score, alert, viewer_distribution, classified_at
            FROM audience_classifications
            ORDER BY id DESC
            LIMIT ?
            """,
            (window_posts,),
        ).fetchall()

    if not rows:
        return DriftReport(trend="aligned", recent_drift_avg=0.0, alerts=[])

    scores = [float(r["drift_score"]) for r in rows]
    avg = round(sum(scores) / len(scores), 3)

    if avg > 0.6:
        trend: Literal["aligned", "drifting", "drifted"] = "drifted"
    elif avg > 0.4:
        trend = "drifting"
    else:
        trend = "aligned"

    alerts: list[str] = []
    if trend != "aligned":
        for r in rows:
            a = r["alert"]
            if a:
                alerts.append(str(a))
        # De-duplicate while preserving order (most recent first).
        seen: set[str] = set()
        deduped: list[str] = []
        for a in alerts:
            if a not in seen:
                seen.add(a)
                deduped.append(a)
        alerts = deduped[:5]

    return DriftReport(trend=trend, recent_drift_avg=avg, alerts=alerts)


# ─── Persistence ─────────────────────────────────────────────────────────────

def _persist(settings: Settings, result: AudienceClassification) -> None:
    """Insert a classification row. Best-effort — DB failures are logged, not raised."""
    try:
        with get_conn(settings.db_path) as conn:
            conn.execute(
                """
                INSERT INTO audience_classifications
                    (post_id, classified_at, sentiment, viewer_distribution, drift_score, alert)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    result.post_id,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    result.sentiment,
                    json.dumps(result.viewer_distribution),
                    result.drift_score,
                    result.alert,
                ),
            )
    except Exception as e:  # pragma: no cover — defensive
        logger.warning("psychographics: failed to persist classification (%s)", e)


__all__ = [
    "AudienceClassification",
    "DriftReport",
    "ViewerDistribution",
    "classify_post_audience",
    "check_niche_drift",
]
