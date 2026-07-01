"""
Planner — Phase 6.

Builds a 7-day rolling content calendar from candidate ReelIdeas, respecting
the configured content mix (trend vs evergreen), posting cadence, and an
optional franchise anchor idea.

Pipeline:
  1. Compute total slots = 7 * posting_cadence.
  2. Split slots by content_mix: trend_slots + evergreen_slots. Reserve 1
     franchise slot (subtracted from evergreen) when franchise_idea is given.
  3. If no candidate_ideas are provided, call generate_ideas() to pull fresh
     ones from the current scored-trends pool.
  4. Keep only ideas whose brand_safety.startswith("pass").
  5. Classify each candidate as trend or evergreen using a cheap heuristic;
     fall back to a single batched LLM classification call for ambiguous ones.
  6. Distribute across the week — alternate trend/evergreen by day parity,
     prefer weekdays for trends when the trend budget is small.
  7. Franchise idea lands on Wednesday, slot_index 0 (mid-week anchor).
  8. Attach recommended_post_local_time (per format) into sub_scores.

Never fails: returns [] and warns if ideation is empty.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta
from typing import Any, Literal

from .config import Settings
from .ideation import generate_ideas
from .models import PlannedSlot, ReelIdea

logger = logging.getLogger(__name__)


# Format -> recommended local posting time.
_POSTING_TIMES: dict[str, str] = {
    "talking-head": "08:00",
    "screen-recording": "12:00",
    "text-on-screen": "12:00",
    "AI-visual": "12:00",
    "listicle": "18:00",
    "tier-list": "18:00",
    "reaction": "12:00",
}
_DEFAULT_POST_TIME = "12:00"

_TREND_HASHTAGS = {"#news", "#breaking"}
_EVERGREEN_HINT_RE = re.compile(
    r"\b(how to|step\s?\d|steps|types of|guide|tutorial|walkthrough|explained)\b",
    re.IGNORECASE,
)


# ─── Classification ───────────────────────────────────────────────────────────


Kind = Literal["trend", "evergreen"]


def _heuristic_kind(idea: ReelIdea) -> Kind | None:
    """Return 'trend' / 'evergreen' if the heuristic is confident, else None."""
    tags_lower = {h.lower() for h in idea.hashtags}
    if idea.format in ("reaction", "text-on-screen") and (tags_lower & _TREND_HASHTAGS):
        return "trend"
    if idea.format in ("listicle", "tier-list", "tutorial", "talking-head"):
        blob = " ".join(idea.script_beats) + " " + idea.caption
        if _EVERGREEN_HINT_RE.search(blob):
            return "evergreen"
    return None


def _fallback_split_by_score(ideas: list[ReelIdea]) -> dict[int, Kind]:
    """Top half by reel_score -> trend, bottom half -> evergreen."""
    ordered = sorted(range(len(ideas)), key=lambda i: ideas[i].reel_score, reverse=True)
    half = len(ordered) // 2
    out: dict[int, Kind] = {}
    for rank, idx in enumerate(ordered):
        out[idx] = "trend" if rank < half else "evergreen"
    return out


def _llm_classify_ambiguous(
    settings: Settings,
    ideas: list[ReelIdea],
    ambiguous_idx: list[int],
) -> dict[int, Kind]:
    """
    Ask the LLM (cheap tier) to classify only the ambiguous ideas in one call.
    Returns a mapping idx -> kind. Falls back to score-split on any failure.
    """
    if not ambiguous_idx:
        return {}

    try:
        from .llm import Cascade, LLMError
    except Exception as e:  # noqa: BLE001
        logger.warning("planner: Cascade unavailable (%s) — using score-split fallback", e)
        return {i: _fallback_split_by_score(ideas)[i] for i in ambiguous_idx}

    payload = [
        {
            "id": i,
            "format": ideas[i].format,
            "caption": ideas[i].caption[:200],
            "hashtags": ideas[i].hashtags,
            "first_beat": ideas[i].script_beats[0] if ideas[i].script_beats else "",
        }
        for i in ambiguous_idx
    ]

    system = (
        "Classify each short-form Reel idea as either 'trend' (tied to a "
        "news cycle / hot moment / this-week relevance) or 'evergreen' "
        "(reusable, timeless, still works next month). Return ONLY valid JSON "
        "of shape {\"classifications\": [{\"id\": int, \"kind\": \"trend\"|\"evergreen\"}, ...]}."
    )
    user = "IDEAS:\n" + json.dumps(payload, ensure_ascii=False)

    try:
        cascade = Cascade(settings)
        resp = cascade.run(
            "first_pass_filter",
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            json_mode=True,
            max_tokens=800,
            temperature=0.0,
        )
    except LLMError as e:
        logger.warning("planner: classification LLM call failed (%s) — score-split fallback", e)
        return {i: _fallback_split_by_score(ideas)[i] for i in ambiguous_idx}
    except Exception as e:  # noqa: BLE001
        logger.warning("planner: classification LLM raised (%s) — score-split fallback", e)
        return {i: _fallback_split_by_score(ideas)[i] for i in ambiguous_idx}

    try:
        text = resp.text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
        obj = json.loads(text)
        cls = obj.get("classifications", [])
    except Exception as e:  # noqa: BLE001
        logger.warning("planner: classification parse failed (%s) — score-split fallback", e)
        return {i: _fallback_split_by_score(ideas)[i] for i in ambiguous_idx}

    fallback = _fallback_split_by_score(ideas)
    out: dict[int, Kind] = {}
    for entry in cls:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("id"))
            kind = entry.get("kind")
        except (TypeError, ValueError):
            continue
        if idx in ambiguous_idx and kind in ("trend", "evergreen"):
            out[idx] = kind  # type: ignore[assignment]
    # Any ambiguous idx the LLM didn't answer → score-split.
    for i in ambiguous_idx:
        out.setdefault(i, fallback[i])
    return out


def _classify_all(
    settings: Settings, ideas: list[ReelIdea]
) -> tuple[list[int], list[int]]:
    """Return (trend_indices, evergreen_indices) preserving reel_score order."""
    kinds: dict[int, Kind] = {}
    ambiguous: list[int] = []
    for i, idea in enumerate(ideas):
        k = _heuristic_kind(idea)
        if k is None:
            ambiguous.append(i)
        else:
            kinds[i] = k

    if ambiguous:
        llm_kinds = _llm_classify_ambiguous(settings, ideas, ambiguous)
        kinds.update(llm_kinds)

    # Order each bucket by reel_score desc so best ideas get placed first.
    trend_idx = sorted(
        [i for i, k in kinds.items() if k == "trend"],
        key=lambda i: ideas[i].reel_score,
        reverse=True,
    )
    evergreen_idx = sorted(
        [i for i, k in kinds.items() if k == "evergreen"],
        key=lambda i: ideas[i].reel_score,
        reverse=True,
    )
    return trend_idx, evergreen_idx


# ─── Slot assembly ────────────────────────────────────────────────────────────


def _post_time_for(fmt: str) -> str:
    return _POSTING_TIMES.get(fmt, _DEFAULT_POST_TIME)


def _annotate_time(idea: ReelIdea) -> ReelIdea:
    """Attach recommended_post_local_time into idea.sub_scores (in-place friendly)."""
    idea.sub_scores["recommended_post_local_time"] = _post_time_for(idea.format)  # type: ignore[assignment]
    return idea


def _day_kind_order(day_idx: int, trend_budget: int, days: int) -> list[Kind]:
    """
    Preferred kind order for the two (or more) slots of one day.
    Alternates by day-index parity so trend-heavy days don't stack back-to-back.
    """
    # Even day → try trend first; odd day → try evergreen first.
    return ["trend", "evergreen"] if day_idx % 2 == 0 else ["evergreen", "trend"]


# ─── Public API ───────────────────────────────────────────────────────────────


def plan_week(
    settings: Settings,
    *,
    start_date: date | None = None,
    candidate_ideas: list[ReelIdea] | None = None,
    franchise_idea: ReelIdea | None = None,
) -> list[PlannedSlot]:
    """
    Build a 7-day rolling content calendar. See module docstring for full spec.
    """
    start = start_date or date.today()
    cadence = max(1, int(getattr(settings, "posting_cadence", 2) or 2))
    days = 7
    total_slots = days * cadence

    mix = getattr(settings, "content_mix", None) or {}
    if hasattr(mix, "model_dump"):
        mix_d = mix.model_dump()
    elif isinstance(mix, dict):
        mix_d = mix
    else:
        mix_d = {"trend": 0.4, "evergreen": 0.6}
    trend_ratio = float(mix_d.get("trend", 0.4))

    trend_slots = round(total_slots * trend_ratio)
    evergreen_slots = total_slots - trend_slots

    if franchise_idea is not None:
        # Subtract 1 from evergreen to make room for the franchise anchor.
        if evergreen_slots > 0:
            evergreen_slots -= 1
        else:
            trend_slots = max(0, trend_slots - 1)

    logger.info(
        "planner: total=%d trend=%d evergreen=%d franchise=%s",
        total_slots,
        trend_slots,
        evergreen_slots,
        "yes" if franchise_idea else "no",
    )

    # 3. Pull ideas if the caller didn't supply any.
    if candidate_ideas is None:
        want = max(trend_slots + evergreen_slots + 2, 8)
        candidate_ideas = generate_ideas(settings, target_ideas=want)

    if not candidate_ideas:
        logger.warning("planner: no candidate ideas available — returning empty calendar")
        return []

    # 4. Only keep brand-safe ideas.
    safe_ideas = [i for i in candidate_ideas if (i.brand_safety or "").lower().startswith("pass")]
    if not safe_ideas:
        logger.warning(
            "planner: 0/%d ideas passed brand_safety — returning empty calendar",
            len(candidate_ideas),
        )
        return []
    logger.info("planner: %d/%d ideas passed brand_safety", len(safe_ideas), len(candidate_ideas))

    # 5. Classify each surviving idea.
    trend_idx, evergreen_idx = _classify_all(settings, safe_ideas)
    logger.info(
        "planner: classification -> trend=%d evergreen=%d",
        len(trend_idx),
        len(evergreen_idx),
    )

    # 6. Distribute across 7 days.
    # Precompute per-day preferred order.
    day_dates = [start + timedelta(days=d) for d in range(days)]
    # Prefer weekdays (Mon-Fri) for trends when trend_slots is small.
    prefer_weekday_for_trend = trend_slots < days

    # Build a day iteration order that puts weekdays first if we want to bias trends to them.
    if prefer_weekday_for_trend:
        weekday_first = sorted(
            range(days),
            key=lambda i: (day_dates[i].weekday() >= 5, i),  # weekdays first, then Sat/Sun
        )
    else:
        weekday_first = list(range(days))

    # slot_assignments[d] = list of (slot_index, kind_or_None); we fill kinds first,
    # then attach ideas.
    slot_kinds: list[list[Kind | None]] = [[None] * cadence for _ in range(days)]

    trend_remaining = trend_slots
    evergreen_remaining = evergreen_slots

    # Pass 1: hand out one slot per day in the preferred kind order.
    for pass_num in range(cadence):
        for d in weekday_first:
            if trend_remaining <= 0 and evergreen_remaining <= 0:
                break
            order = _day_kind_order(d, trend_slots, days)
            # On pass 2+, invert so the second slot of the day is the alternate kind.
            if pass_num % 2 == 1:
                order = list(reversed(order))
            # Find the first empty slot on this day.
            try:
                slot_i = slot_kinds[d].index(None)
            except ValueError:
                continue
            chosen: Kind | None = None
            for k in order:
                if k == "trend" and trend_remaining > 0:
                    chosen = "trend"
                    trend_remaining -= 1
                    break
                if k == "evergreen" and evergreen_remaining > 0:
                    chosen = "evergreen"
                    evergreen_remaining -= 1
                    break
            if chosen is None:
                # Neither budget has room in preferred order — take whichever is left.
                if trend_remaining > 0:
                    chosen = "trend"
                    trend_remaining -= 1
                elif evergreen_remaining > 0:
                    chosen = "evergreen"
                    evergreen_remaining -= 1
            slot_kinds[d][slot_i] = chosen

    # 7. Reserve the franchise slot: Wednesday, slot_index 0.
    # start is day 0; Wednesday = weekday() == 2.
    franchise_day: int | None = None
    if franchise_idea is not None:
        for d in range(days):
            if day_dates[d].weekday() == 2:
                franchise_day = d
                break
        if franchise_day is None:
            franchise_day = min(2, days - 1)  # fallback: 3rd day

        # If slot 0 already had a kind assigned, push it to a later empty slot
        # on the same day; if the day is full, drop it (budget shrinks by 1).
        existing = slot_kinds[franchise_day][0]
        slot_kinds[franchise_day][0] = None  # will hold franchise
        if existing is not None:
            # Find another empty slot on the same day.
            moved = False
            for si in range(1, cadence):
                if slot_kinds[franchise_day][si] is None:
                    slot_kinds[franchise_day][si] = existing
                    moved = True
                    break
            if not moved:
                # Give back the budget so we don't lose an idea silently.
                if existing == "trend":
                    trend_remaining += 1
                else:
                    evergreen_remaining += 1

    # 8. Attach ideas to kinds.
    trend_queue = [safe_ideas[i] for i in trend_idx]
    evergreen_queue = [safe_ideas[i] for i in evergreen_idx]

    planned: list[PlannedSlot] = []
    for d in range(days):
        d_str = day_dates[d].isoformat()
        for si in range(cadence):
            if franchise_idea is not None and d == franchise_day and si == 0:
                idea = _annotate_time(franchise_idea)
                planned.append(
                    PlannedSlot(date=d_str, slot_index=si, kind="franchise", idea=idea)
                )
                continue

            kind = slot_kinds[d][si]
            if kind is None:
                continue

            queue = trend_queue if kind == "trend" else evergreen_queue
            other = evergreen_queue if kind == "trend" else trend_queue
            if not queue:
                # Cross-fill from the other bucket if available.
                if not other:
                    continue
                idea = other.pop(0)
                actual_kind: Literal["trend", "evergreen"] = (
                    "evergreen" if kind == "trend" else "trend"
                )
            else:
                idea = queue.pop(0)
                actual_kind = kind

            planned.append(
                PlannedSlot(
                    date=d_str,
                    slot_index=si,
                    kind=actual_kind,
                    idea=_annotate_time(idea),
                )
            )

    planned.sort(key=lambda p: (p.date, p.slot_index))
    logger.info("planner: produced %d planned slots", len(planned))
    return planned


__all__ = ["plan_week"]
