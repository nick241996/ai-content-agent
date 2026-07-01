"""
Multi-dimensional scoring engine — Phase 2b.

Pipeline:
  1. Pull top-N recent TrendSignals from SQLite (by velocity, within lookback window).
  2. FIRST-PASS FILTER: cheap-tier LLM triages the batch to ~10 survivors.
  3. Per survivor: compute two mechanical sub-scores (velocity, time_decay),
     five subjective ones via a reasoning-tier LLM call in JSON mode
     (novelty, visualability, emotion, shareability, saveability, scroll_stop).
  4. Apply saturation_penalty + geo_weight multipliers (stubbed 1.0 until Phase 5).
  5. Weighted-sum → final reel_score, clamped [0, 1]. Persist to `scored_trends`.
  6. Return list[ScoredTrend], sorted desc by reel_score.

Robustness:
  - Fenced-JSON tolerant parser (strips ```json ... ``` wrappers).
  - Per-trend failure is isolated — one bad LLM response doesn't kill the batch.
  - All LLM calls are already audited via Cascade.run → log_llm_call.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import Settings, get_settings
from .db import get_conn
from .llm import Cascade, LLMError
from .models import ScoredTrend, TrendSignal
from .sources.saturation import estimate_saturation

logger = logging.getLogger(__name__)

# Sub-scores rated by the LLM (the two mechanical ones live outside this list).
_LLM_DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "visualability",
    "emotion",
    "shareability",
    "saveability",
    "scroll_stop",
)

# Which half-life bucket a source maps to, absent URL heuristics.
_NEWSY_SOURCES = {"reddit", "hackernews", "rss", "producthunt"}
_LAUNCH_URL_HINTS = ("launch", "released", "releasing", "announcing", "announced", "unveil")


# ─── JSON parsing helpers ─────────────────────────────────────────────────────


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` fences and surrounding whitespace."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _parse_json_object(text: str) -> dict[str, Any]:
    """
    Parse a JSON object out of LLM output. Tolerates fenced code blocks and
    stray prose surrounding the object.
    """
    candidate = _strip_fences(text)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: grab the outermost {...} substring.
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        obj = json.loads(candidate[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


# ─── Mechanical sub-scores ────────────────────────────────────────────────────


def _pick_half_life(signal: TrendSignal, half_life_hours: dict[str, int]) -> int:
    """
    Pick a half-life bucket per source + URL heuristics.

    Keys we look for in config.scoring.half_life_hours: news, tool_launch, evergreen.
    Default fallback: news (12h) for newsy sources, else evergreen.
    """
    url = (signal.url or "").lower()
    title = signal.title.lower()
    if any(hint in url for hint in _LAUNCH_URL_HINTS) or any(
        hint in title for hint in _LAUNCH_URL_HINTS
    ):
        return int(half_life_hours.get("tool_launch", 72))
    if signal.source in _NEWSY_SOURCES:
        return int(half_life_hours.get("news", 12))
    return int(half_life_hours.get("evergreen", 720))


def _time_decay(age_hours: float, half_life: int) -> float:
    """Half-life decay: 2^(-age/half_life). Guards against 0-hour half-life."""
    if half_life <= 0:
        return 1.0
    return math.exp(-max(age_hours, 0.0) * math.log(2) / half_life)


def _normalize_velocity(signals: list[TrendSignal]) -> dict[str, float]:
    """Min-max normalize raw velocity across the batch. Keyed by natural_key."""
    vels = [s.velocity for s in signals]
    if not vels:
        return {}
    lo, hi = min(vels), max(vels)
    span = hi - lo
    if span <= 0:
        # Every signal ties on velocity; give them all the neutral 0.5.
        return {s.natural_key(): 0.5 for s in signals}
    return {s.natural_key(): (s.velocity - lo) / span for s in signals}


# ─── LLM prompts ──────────────────────────────────────────────────────────────


_SYSTEM_PROMPT = (
    "You are a senior short-form content strategist for an AI-focused Instagram "
    "Reels page. You judge trends the way a top creator does: brutally honest "
    "about what will and won't perform. Every score is anchored to observable "
    "audience behavior on Reels, not vibes."
)


def _first_pass_prompt(signals: list[TrendSignal], keep: int) -> str:
    """Cheap-tier triage: pick indices worth deeper scoring."""
    lines = [
        "TASK: Triage this batch of AI-adjacent trend signals. Pick the "
        f"{keep} MOST worth spending reasoning tokens on — signals with the "
        "strongest combination of freshness, visual potential for Reels, and "
        "clear hook. Reject dupes, low-signal noise, purely academic threads "
        "with no visual angle, and stale meta commentary.",
        "",
        "Return STRICT JSON: {\"keep_indices\": [int, ...]} — 0-indexed into the "
        "list below. Do not include any other keys or prose.",
        "",
        "SIGNALS:",
    ]
    for i, s in enumerate(signals):
        lines.append(
            f"[{i}] src={s.source} vel={s.velocity:.2f} "
            f"age={s.age_hours:.1f}h :: {s.title[:200]}"
        )
    return "\n".join(lines)


def _dimension_prompt(signal: TrendSignal) -> str:
    """
    Reasoning-tier per-trend prompt. Requests all six subjective sub-scores plus
    a one-sentence rationale, as a strict JSON object.
    """
    return (
        "Rate this trend signal for its potential as an Instagram Reel about AI. "
        "Score EACH dimension on a 0.0-1.0 float scale. Be discriminating — most "
        "signals should NOT score above 0.7 on most dimensions. Reserve >0.85 for "
        "signals that are clearly exceptional on that axis.\n\n"
        "DIMENSIONS (with anchors):\n"
        "- novelty:       0.0 = seen a hundred times, 0.5 = fresh angle on known topic, "
        "1.0 = genuinely new development the audience hasn't heard.\n"
        "- visualability: 0.0 = pure text, no visual hook; 0.5 = decent B-roll possible; "
        "1.0 = obvious, striking screen-recording or generated visual.\n"
        "- emotion:       0.0 = flat; 0.5 = mild curiosity/humor; 1.0 = strong reaction "
        "(awe, outrage, laugh-out-loud, disbelief).\n"
        "- shareability:  0.0 = no reason to send to a friend; 1.0 = 'you HAVE to see this' — "
        "either useful, funny, or status-signaling.\n"
        "- saveability:   0.0 = disposable; 1.0 = reference-worthy (a tool, a tutorial, "
        "a checklist, a benchmark).\n"
        "- scroll_stop:   0.0 = generic thumbnail energy; 1.0 = pattern-interrupt — a "
        "hook that visibly stops the thumb in the first 0.5s.\n\n"
        f"SIGNAL:\n"
        f"  source: {signal.source}\n"
        f"  title:  {signal.title}\n"
        f"  url:    {signal.url or '(none)'}\n"
        f"  velocity: {signal.velocity:.3f}    age_hours: {signal.age_hours:.1f}\n"
        f"  keywords: {', '.join(signal.keywords) or '(none)'}\n\n"
        "Return STRICT JSON with EXACTLY these keys and nothing else:\n"
        "{\n"
        '  "novelty": float,\n'
        '  "visualability": float,\n'
        '  "emotion": float,\n'
        '  "shareability": float,\n'
        '  "saveability": float,\n'
        '  "scroll_stop": float,\n'
        '  "rationale": "one sentence, <= 30 words, why this scores this way"\n'
        "}"
    )


# ─── Row loading ──────────────────────────────────────────────────────────────


def _row_to_signal(row: dict) -> tuple[int, TrendSignal]:
    """Rehydrate a TrendSignal from a `trends` row. Returns (trend_id, signal)."""
    return (
        int(row["id"]),
        TrendSignal(
            source=row["source"],
            title=row["title"],
            url=row["url"],
            raw_score=row["raw_score"] or 0.0,
            velocity=row["velocity"] or 0.0,
            age_hours=row["age_hours"] or 0.0,
            keywords=json.loads(row["keywords"] or "[]"),
            geo=json.loads(row["geo"] or "[]"),
            captured_at=datetime.fromisoformat(row["captured_at"]),
            meta=json.loads(row["meta"] or "{}"),
        ),
    )


def _load_recent(
    settings: Settings, since_hours: int, batch_limit: int
) -> list[tuple[int, TrendSignal]]:
    since_iso = (
        datetime.now(timezone.utc) - timedelta(hours=since_hours)
    ).isoformat()
    with get_conn(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, natural_key, source, title, url, raw_score, velocity,
                   age_hours, keywords, geo, captured_at, meta
            FROM trends
            WHERE captured_at >= ?
            ORDER BY velocity DESC
            LIMIT ?
            """,
            (since_iso, batch_limit),
        ).fetchall()
    return [_row_to_signal(dict(r)) for r in rows]


# ─── First-pass filter ────────────────────────────────────────────────────────


def _first_pass(
    cascade: Cascade,
    signals: list[TrendSignal],
    keep: int,
) -> list[int]:
    """
    Ask the cheap tier which indices to keep. On any failure, keep the top-`keep`
    by velocity order (which is already how they arrived).
    """
    if len(signals) <= keep:
        return list(range(len(signals)))

    prompt = _first_pass_prompt(signals, keep)
    try:
        resp = cascade.run(
            "first_pass_filter",
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
            max_tokens=512,
            temperature=0.2,
        )
        obj = _parse_json_object(resp.text)
        raw_indices = obj.get("keep_indices", [])
        if not isinstance(raw_indices, list):
            raise ValueError("keep_indices is not a list")
        indices: list[int] = []
        seen: set[int] = set()
        for x in raw_indices:
            try:
                i = int(x)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(signals) and i not in seen:
                seen.add(i)
                indices.append(i)
        if not indices:
            raise ValueError("filter returned no valid indices")
        return indices[:keep]
    except (LLMError, ValueError, json.JSONDecodeError) as e:
        logger.warning(
            "first_pass_filter failed (%s) — falling back to top-%d by velocity",
            e,
            keep,
        )
        return list(range(min(keep, len(signals))))


# ─── Subjective scoring per trend ─────────────────────────────────────────────


def _score_one(
    cascade: Cascade, signal: TrendSignal
) -> tuple[dict[str, float], str] | None:
    """
    Ask the reasoning tier to rate one trend on the six subjective dimensions.
    Returns (sub_scores_dict, rationale) or None on failure.
    """
    prompt = _dimension_prompt(signal)
    try:
        resp = cascade.run(
            "scoring",
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
            max_tokens=512,
            temperature=0.3,
        )
    except LLMError as e:
        logger.warning("scoring LLM call failed for %r: %s", signal.title[:60], e)
        return None

    try:
        obj = _parse_json_object(resp.text)
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(
            "scoring returned bad JSON for %r: %s — raw: %s",
            signal.title[:60],
            e,
            resp.text[:200],
        )
        return None

    sub: dict[str, float] = {}
    for dim in _LLM_DIMENSIONS:
        v = obj.get(dim)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            logger.warning(
                "scoring missing/invalid %s for %r — skipping",
                dim,
                signal.title[:60],
            )
            return None
        sub[dim] = max(0.0, min(1.0, fv))

    rationale = str(obj.get("rationale", "")).strip()
    return sub, rationale


# ─── Public API ───────────────────────────────────────────────────────────────


def score_trends(
    settings: Settings | None = None,
    since_hours: int = 24,
    batch_limit: int = 25,
) -> list[ScoredTrend]:
    """
    Run the full scoring pipeline on the most recent trends and persist results.

    Returns ScoredTrends sorted by reel_score desc.
    """
    settings = settings or get_settings()
    cascade = Cascade(settings)

    loaded = _load_recent(settings, since_hours=since_hours, batch_limit=batch_limit)
    if not loaded:
        logger.info("score_trends: no recent trends within last %dh", since_hours)
        return []

    trend_ids = [tid for tid, _ in loaded]
    signals = [sig for _, sig in loaded]
    logger.info(
        "score_trends: pulled %d trends from last %dh (limit %d)",
        len(signals),
        since_hours,
        batch_limit,
    )

    # 1. Normalize velocity across the FULL loaded batch — so survivors keep the
    #    same reference frame their peers were judged against.
    velocity_scores = _normalize_velocity(signals)

    # 2. First-pass filter -> survivors.
    keep_n = min(10, len(signals))
    survivor_idx = _first_pass(cascade, signals, keep=keep_n)
    logger.info(
        "score_trends: first-pass kept %d/%d for deep scoring",
        len(survivor_idx),
        len(signals),
    )

    weights = settings.scoring.weights
    half_life_cfg = settings.scoring.half_life_hours

    scored: list[tuple[int, ScoredTrend]] = []
    for idx in survivor_idx:
        trend_id = trend_ids[idx]
        signal = signals[idx]

        result = _score_one(cascade, signal)
        if result is None:
            continue
        sub_llm, rationale = result

        # Assemble the seven sub-scores.
        vel_score = velocity_scores.get(signal.natural_key(), 0.0)
        sub_scores: dict[str, float] = {"velocity": vel_score, **sub_llm}

        weighted = (
            weights.velocity * sub_scores["velocity"]
            + weights.novelty * sub_scores["novelty"]
            + weights.visualability * sub_scores["visualability"]
            + weights.emotion * sub_scores["emotion"]
            + weights.shareability * sub_scores["shareability"]
            + weights.saveability * sub_scores["saveability"]
            + weights.scroll_stop * sub_scores["scroll_stop"]
        )

        # Modifiers.
        half_life = _pick_half_life(signal, half_life_cfg)
        decay = _time_decay(signal.age_hours, half_life)

        # Phase 5: real hashtag saturation via Apify/Google/LLM lanes.
        try:
            saturation_penalty, sat_debug = estimate_saturation(
                settings, signal.title, signal.keywords
            )
        except Exception as e:  # noqa: BLE001 — never let saturation kill scoring
            logger.warning("saturation estimator failed for %r: %s", signal.title[:60], e)
            saturation_penalty, sat_debug = 1.0, {"lane": "error", "error": str(e)}
        # TODO(Phase 5): weight by overlap with settings.target_audience_geo.
        geo_weight = 1.0

        sub_scores["saturation"] = saturation_penalty
        if rationale:
            rationale = f"{rationale} | saturation: {sat_debug}"
        else:
            rationale = f"saturation: {sat_debug}"

        reel_score = max(
            0.0, min(1.0, weighted * decay * saturation_penalty * geo_weight)
        )

        scored.append(
            (
                trend_id,
                ScoredTrend(
                    signal=signal,
                    reel_score=reel_score,
                    sub_scores=sub_scores,
                    saturation_penalty=saturation_penalty,
                    time_decay=decay,
                    rationale=rationale,
                ),
            )
        )

    # 3. Persist.
    now_iso = datetime.now(timezone.utc).isoformat()
    if scored:
        with get_conn(settings.db_path) as conn:
            for trend_id, st in scored:
                conn.execute(
                    """
                    INSERT INTO scored_trends
                        (trend_id, reel_score, sub_scores, saturation,
                         time_decay, rationale, scored_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trend_id,
                        st.reel_score,
                        json.dumps(st.sub_scores),
                        st.saturation_penalty,
                        st.time_decay,
                        st.rationale,
                        now_iso,
                    ),
                )
            conn.commit()

    logger.info("score_trends: persisted %d scored trends", len(scored))
    results = [st for _, st in scored]
    results.sort(key=lambda s: s.reel_score, reverse=True)
    return results


__all__ = ["score_trends"]
