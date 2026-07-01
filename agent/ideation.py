"""
Ideation engine — Phase 3.

Turns the top scored trends into fully-formed ReelIdeas with A/B (and optionally
C) hook variants, format guidance, script beats, caption, hashtags, audio
direction, CTA, and a self-assessed reel_score.

Pipeline:
  1. Pull the top-N scored trends (last 48h) from SQLite, ordered by reel_score.
  2. Semantic dedup against past posts (Memory.is_duplicate, threshold=0.82).
     Skip duplicates; log which trends were dropped. Never fail on dedup.
  3. Load data/proven_hooks.json (sibling agent writes it; may be absent — degrade).
  4. Build ONE ideation LLM call that returns `target_ideas` ideas together —
     cheaper AND yields better cross-idea variety than N separate calls.
  5. Parse the JSON envelope tolerantly. Skip individual malformed ideas.
  6. Run every surviving idea through compliance.check_batch to populate
     brand_safety.
  7. Return ReelIdeas sorted by reel_score desc.

Robustness:
  - Strips ```json ... ``` fences from LLM output before parsing.
  - Extracts the outermost { ... } if the model wraps its object in prose.
  - Per-idea validation failures are isolated: bad idea skipped, others survive.
  - If the whole response can't be parsed, log a truncated preview and return [].
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .db import get_conn
from .llm import Cascade, LLMError
from .memory import Memory
from .models import HookVariant, ReelIdea

logger = logging.getLogger(__name__)


# ─── JSON parsing helpers ─────────────────────────────────────────────────────


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` fences and surrounding whitespace."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object out of LLM output — fence-tolerant, prose-tolerant."""
    candidate = _strip_fences(text)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        obj = json.loads(candidate[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


# ─── Data loading ─────────────────────────────────────────────────────────────


def _load_top_scored(
    settings: Settings, top_n: int, within_hours: int = 48
) -> list[dict[str, Any]]:
    """
    Pull the top `top_n` scored trends from the last `within_hours` hours,
    ordered by reel_score DESC. Joins scored_trends -> trends so we get titles,
    URLs, and sources in one go. Each row is a dict with keys:
      trend_id, title, source, url, reel_score, sub_scores (dict), rationale.
    """
    since_iso = (
        datetime.now(timezone.utc) - timedelta(hours=within_hours)
    ).isoformat()

    with get_conn(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT t.id           AS trend_id,
                   t.title        AS title,
                   t.source       AS source,
                   t.url          AS url,
                   s.reel_score   AS reel_score,
                   s.sub_scores   AS sub_scores,
                   s.rationale    AS rationale,
                   s.scored_at    AS scored_at
            FROM scored_trends s
            JOIN trends t ON t.id = s.trend_id
            WHERE s.scored_at >= ?
            ORDER BY s.reel_score DESC
            LIMIT ?
            """,
            (since_iso, top_n),
        ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["sub_scores"] = json.loads(d.get("sub_scores") or "{}")
        except (TypeError, json.JSONDecodeError):
            d["sub_scores"] = {}
        out.append(d)
    return out


def _load_algorithm_context(settings: Settings) -> str | None:
    """Latest algorithm_pulse digest paragraph, or None if the table has none."""
    try:
        with get_conn(settings.db_path) as conn:
            row = conn.execute(
                """
                SELECT title, meta FROM trends
                WHERE source = 'algorithm_pulse'
                ORDER BY captured_at DESC LIMIT 1
                """
            ).fetchone()
    except Exception as e:  # noqa: BLE001
        logger.warning("could not load algorithm_pulse context: %s", e)
        return None
    if not row:
        return None
    title = (row["title"] or "").strip()
    return title or None


def _load_overperforming_formats(settings: Settings) -> str | None:
    """
    Top-10 competitor signals by velocity, formatted as
    `- caption + url + owner + likes/plays` bullets.
    """
    try:
        with get_conn(settings.db_path) as conn:
            rows = conn.execute(
                """
                SELECT title, url, meta, raw_score FROM trends
                WHERE source = 'competitors'
                ORDER BY velocity DESC LIMIT 10
                """
            ).fetchall()
    except Exception as e:  # noqa: BLE001
        logger.warning("could not load competitor formats: %s", e)
        return None
    if not rows:
        return None
    lines: list[str] = []
    for r in rows:
        try:
            meta = json.loads(r["meta"] or "{}")
        except (TypeError, json.JSONDecodeError):
            meta = {}
        caption = (r["title"] or "").strip()
        url = (r["url"] or "").strip() or "(no url)"
        owner = meta.get("owner") or "unknown"
        likes = meta.get("likes")
        plays = r["raw_score"] or 0
        likes_plays = f"{likes if likes is not None else '?'} likes / {int(plays)} plays"
        lines.append(f"- {caption} | {url} | @{owner} | {likes_plays}")
    return "\n".join(lines) if lines else None


def _load_proven_hooks(settings: Settings) -> list[dict[str, Any]] | dict[str, Any]:
    """
    Read data/proven_hooks.json. Returns whatever shape is on disk (list or dict)
    or [] if the file is missing / unparseable — a sibling agent may still be
    writing it while this one runs.
    """
    path = Path(settings.data_dir) / "proven_hooks.json"
    if not path.exists():
        logger.warning("proven_hooks.json missing at %s — using empty template set", path)
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("failed to load proven_hooks.json (%s) — using empty set", e)
        return []


# ─── Prompt construction ──────────────────────────────────────────────────────


_SYSTEM_PROMPT = """You are a viral short-form strategist for an AI Instagram page. Turn a trending topic into a Reel that stops the scroll and earns comments, saves, and shares.

RULES:
- Hook in the first 2 seconds (pattern interrupt / bold claim / curiosity gap — never "Hey guys" / "In this video" / "Today I'll show you").
- A new beat every 3-5 seconds. Show don't tell.
- Engineer comments (opinion / mild controversy / "which would you use?").
- Engineer saves & shares ("save this," "send to someone who...", tier-lists).
- Caption = 1 scroll-stopping first line + value + clear CTA.
- 8-12 mixed hashtags: 2-3 large (#ai, #chatgpt), 3-4 medium, 3-4 niche.
- Confident, no-fluff voice. No emoji spam.
- Every idea MUST reuse (mutated) a hook template from the PROVEN_HOOKS below — do not invent hook shapes from scratch. Cite the template id in your reasoning if it helps.
- Honor the ALGORITHM CONTEXT and OVERPERFORMING FORMATS blocks when provided.
- For each idea, produce 2-3 hook variants (label them A, B, [C]) and pick a predicted winner + one-line reason.
- Return ONLY valid JSON matching the schema below. No prose, no markdown fences."""


_OUTPUT_SCHEMA_BLOCK = """OUTPUT SCHEMA:
Return a single JSON object of the form:

{
  "ideas": [
    {
      "trend_source": "string — the parent trend title + url (e.g. 'GPT-5 leaked benchmarks - https://...')",
      "reel_score": 0.0-1.0 float — your own confidence this reel will pop,
      "sub_scores": {
        "scroll_stop": 0.0-1.0,
        "shareability": 0.0-1.0,
        "saveability": 0.0-1.0
      },
      "hook_variants": [
        {"label": "A", "text": "hook string, <= 12 words, must be first-2-seconds-worthy"},
        {"label": "B", "text": "alternative hook, distinct angle from A"},
        {"label": "C", "text": "optional third hook"}
      ],
      "predicted_winner": "A — one-line reason (e.g. 'A - pattern interrupt lands fastest')",
      "format": "one of: talking-head | screen-recording | text-on-screen | AI-visual | listicle | tier-list | reaction",
      "script_beats": ["beat 1 (0-3s)", "beat 2 (3-6s)", "..."],
      "on_screen_text": ["overlay line 1", "overlay line 2", "..."],
      "caption": "1 scroll-stopping first line + value + clear CTA",
      "hashtags": ["#ai", "#chatgpt", "..."],  // 8-12 total, mixed sizes
      "audio_direction": "trending audio style / voiceover cadence / SFX cue",
      "cta": "one clear call-to-action verb-phrase",
      "why_it_performs": "one paragraph — what human behavior this hits"
    }
  ]
}

HARD CONSTRAINTS:
- Return EXACTLY the number of ideas requested. No fewer, no more.
- Each idea's `format` MUST be one of the seven allowed values, spelled exactly.
- hashtags MUST have 8-12 items.
- hook_variants MUST have 2 or 3 entries with labels drawn from A, B, C in order."""


def _format_trend_block(candidates: list[dict[str, Any]]) -> str:
    """Numbered list of surviving trends with score, top-3 sub-scores, url, rationale."""
    if not candidates:
        return "(no trends)"
    lines: list[str] = []
    for i, c in enumerate(candidates, start=1):
        sub = c.get("sub_scores") or {}
        # Top 3 sub-scores by value.
        top3 = sorted(sub.items(), key=lambda kv: kv[1], reverse=True)[:3]
        sub_str = ", ".join(f"{k}={v:.2f}" for k, v in top3) or "(none)"
        lines.append(
            f"[{i}] title: {c.get('title', '')}\n"
            f"    source: {c.get('source', '')}\n"
            f"    reel_score: {float(c.get('reel_score') or 0.0):.3f}\n"
            f"    top_sub_scores: {sub_str}\n"
            f"    url: {c.get('url') or '(none)'}\n"
            f"    why_it_scored: {c.get('rationale') or '(no rationale)'}"
        )
    return "\n\n".join(lines)


def _build_user_prompt(
    candidates: list[dict[str, Any]],
    proven_hooks: list[dict[str, Any]] | dict[str, Any],
    target_ideas: int,
    algorithm_context: str | None,
    overperforming_formats: str | None,
) -> str:
    trend_block = _format_trend_block(candidates)
    hooks_block = json.dumps(proven_hooks, indent=2, ensure_ascii=False)
    algo_block = (
        algorithm_context
        if algorithm_context and algorithm_context.strip()
        else "None available yet - use general best practices"
    )
    formats_block = (
        overperforming_formats
        if overperforming_formats and overperforming_formats.strip()
        else "None available yet - use general best practices"
    )

    return (
        f"Generate EXACTLY {target_ideas} distinct Reel ideas. Each idea should "
        f"draw from one of the trends below (you can spread across multiple trends "
        f"or double-dip on the strongest one with different angles — variety is a "
        f"virtue).\n\n"
        f"TRENDS:\n{trend_block}\n\n"
        f"PROVEN_HOOKS (reuse and mutate; do not invent hook shapes from scratch):\n"
        f"{hooks_block}\n\n"
        f"ALGORITHM_CONTEXT:\n{algo_block}\n\n"
        f"OVERPERFORMING_FORMATS:\n{formats_block}\n\n"
        f"{_OUTPUT_SCHEMA_BLOCK}"
    )


# ─── Idea validation ──────────────────────────────────────────────────────────


_REQUIRED_IDEA_FIELDS = (
    "trend_source",
    "hook_variants",
    "predicted_winner",
    "format",
    "script_beats",
    "on_screen_text",
    "caption",
    "hashtags",
    "audio_direction",
    "cta",
    "why_it_performs",
)


def _coerce_hook_variants(raw: Any) -> list[HookVariant]:
    if not isinstance(raw, list):
        raise ValueError("hook_variants is not a list")
    out: list[HookVariant] = []
    for hv in raw:
        if not isinstance(hv, dict):
            continue
        text = str(hv.get("text", "")).strip()
        label = str(hv.get("label", "")).strip().upper()
        if not text or label not in {"A", "B", "C"}:
            continue
        out.append(HookVariant(text=text, label=label))
    if len(out) < 2:
        raise ValueError(f"hook_variants must have >=2 valid entries, got {len(out)}")
    return out


def _coerce_idea(
    raw: dict[str, Any],
    parent_lookup: dict[str, float],
) -> ReelIdea:
    """
    Turn one LLM idea dict into a ReelIdea. Raises ValueError on missing
    required fields so the caller can log & skip.
    """
    missing = [k for k in _REQUIRED_IDEA_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"missing required fields: {missing}")

    hooks = _coerce_hook_variants(raw["hook_variants"])

    # reel_score: prefer LLM value if present and parseable, else parent trend's score.
    llm_score = raw.get("reel_score")
    reel_score: float
    if isinstance(llm_score, (int, float)):
        reel_score = max(0.0, min(1.0, float(llm_score)))
    else:
        # Look up parent trend by title match — best-effort.
        trend_source = str(raw.get("trend_source", ""))
        reel_score = 0.0
        for key, val in parent_lookup.items():
            if key and key in trend_source:
                reel_score = val
                break

    sub_scores_raw = raw.get("sub_scores") or {}
    sub_scores: dict[str, float] = {}
    if isinstance(sub_scores_raw, dict):
        for k, v in sub_scores_raw.items():
            try:
                sub_scores[str(k)] = max(0.0, min(1.0, float(v)))
            except (TypeError, ValueError):
                continue

    hashtags_raw = raw.get("hashtags") or []
    if not isinstance(hashtags_raw, list):
        raise ValueError("hashtags is not a list")
    hashtags = [str(h).strip() for h in hashtags_raw if str(h).strip()]
    if not (8 <= len(hashtags) <= 12):
        raise ValueError(f"hashtags must have 8-12 items, got {len(hashtags)}")

    script_beats = [str(b).strip() for b in raw.get("script_beats", []) if str(b).strip()]
    on_screen_text = [str(t).strip() for t in raw.get("on_screen_text", []) if str(t).strip()]

    # ReelIdea validates `format` against the Literal; a bad value raises here.
    return ReelIdea(
        trend_source=str(raw["trend_source"]),
        reel_score=reel_score,
        sub_scores=sub_scores,
        hook_variants=hooks,
        predicted_winner=str(raw["predicted_winner"]),
        format=str(raw["format"]),  # type: ignore[arg-type]
        script_beats=script_beats,
        on_screen_text=on_screen_text,
        caption=str(raw["caption"]),
        hashtags=hashtags,
        audio_direction=str(raw["audio_direction"]),
        cta=str(raw["cta"]),
        why_it_performs=str(raw["why_it_performs"]),
        brand_safety="pending",  # filled in by compliance step
    )


# ─── Compliance shim ──────────────────────────────────────────────────────────


def _run_compliance(ideas: list[ReelIdea], settings: Settings) -> list[ReelIdea]:
    """
    Call compliance.check_batch to populate brand_safety on each idea.
    If the compliance module isn't available yet (sibling still writing it),
    default every idea's brand_safety to "pending" and log a warning.
    """
    try:
        from .compliance import check_batch  # local import — sibling may write it in parallel
    except ImportError:
        logger.warning(
            "agent.compliance not importable — leaving brand_safety='pending' on %d ideas",
            len(ideas),
        )
        return ideas

    try:
        checked = check_batch(ideas, settings)
    except TypeError:
        # Alternate signature: check_batch(ideas)
        try:
            checked = check_batch(ideas)  # type: ignore[call-arg]
        except Exception as e:
            logger.warning("compliance.check_batch failed (%s) — leaving brand_safety='pending'", e)
            return ideas
    except Exception as e:
        logger.warning("compliance.check_batch failed (%s) — leaving brand_safety='pending'", e)
        return ideas

    if isinstance(checked, list) and all(isinstance(x, ReelIdea) for x in checked):
        return checked
    logger.warning("compliance.check_batch returned unexpected shape — keeping originals")
    return ideas


# ─── Public API ───────────────────────────────────────────────────────────────


def generate_ideas(
    settings: Settings | None = None,
    *,
    top_n_trends: int = 5,
    target_ideas: int = 6,
    algorithm_context: str | None = None,
    overperforming_formats: str | None = None,
) -> list[ReelIdea]:
    """
    Turn the top scored trends into ReelIdeas with A/B (and optionally C) hooks.

    - Pulls top `top_n_trends` scored trends from the last 48h.
    - Skips any trend that semantically duplicates a past post.
    - Asks the reasoning-tier LLM to produce ALL `target_ideas` ideas in one call.
    - Validates each idea via Pydantic; malformed ones are dropped, not fatal.
    - Runs compliance.check_batch to fill brand_safety.
    - Returns ideas sorted by reel_score desc.
    """
    settings = settings or get_settings()
    cascade = Cascade(settings)

    # 1. Pull top scored trends.
    candidates = _load_top_scored(settings, top_n=top_n_trends, within_hours=48)
    if not candidates:
        logger.info("generate_ideas: no scored trends in the last 48h")
        return []
    logger.info("generate_ideas: pulled %d top scored trends", len(candidates))

    # 2. Dedup against past posts.
    memory = Memory(settings)
    survivors: list[dict[str, Any]] = []
    for c in candidates:
        title = str(c.get("title") or "")
        try:
            is_dup, matches = memory.is_duplicate(title, threshold=0.82)
        except Exception as e:
            # Never fail the run because of the dedup layer.
            logger.warning("dedup failed for %r (%s) — treating as non-duplicate", title[:60], e)
            is_dup, matches = False, []
        if is_dup:
            top = matches[0] if matches else None
            logger.info(
                "generate_ideas: SKIP duplicate trend %r (matches post %s @ score=%.3f)",
                title[:80],
                top.title[:60] if top else "?",
                top.score if top else 0.0,
            )
            continue
        survivors.append(c)

    if not survivors:
        logger.info("generate_ideas: every candidate was a duplicate — nothing to ideate on")
        return []
    logger.info(
        "generate_ideas: %d/%d trends survived dedup",
        len(survivors),
        len(candidates),
    )

    # 3. Load proven hook templates.
    proven_hooks = _load_proven_hooks(settings)

    # 3b. Load Phase 5 context blocks — only if caller didn't pass explicit values.
    if algorithm_context is None:
        algorithm_context = _load_algorithm_context(settings)
    if overperforming_formats is None:
        overperforming_formats = _load_overperforming_formats(settings)

    # 4. One-shot LLM call for ALL ideas at once.
    user_prompt = _build_user_prompt(
        survivors,
        proven_hooks,
        target_ideas=target_ideas,
        algorithm_context=algorithm_context,
        overperforming_formats=overperforming_formats,
    )

    try:
        resp = cascade.run(
            "ideation",
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            json_mode=True,
            max_tokens=6000,
            temperature=0.75,
        )
    except LLMError as e:
        logger.error("generate_ideas: ideation LLM call failed: %s", e)
        return []

    # 5. Parse the envelope.
    try:
        envelope = _parse_json_object(resp.text)
    except (json.JSONDecodeError, ValueError) as e:
        logger.error(
            "generate_ideas: could not parse LLM output as JSON (%s) — first 500 chars: %s",
            e,
            resp.text[:500],
        )
        return []

    raw_ideas = envelope.get("ideas")
    if not isinstance(raw_ideas, list) or not raw_ideas:
        logger.error(
            "generate_ideas: envelope missing 'ideas' list — first 500 chars: %s",
            resp.text[:500],
        )
        return []

    # 6. Coerce + validate each idea individually. Track parent scores for fallback.
    parent_lookup: dict[str, float] = {
        str(c.get("title") or ""): float(c.get("reel_score") or 0.0)
        for c in survivors
    }

    ideas: list[ReelIdea] = []
    for i, raw in enumerate(raw_ideas):
        if not isinstance(raw, dict):
            logger.warning("generate_ideas: idea[%d] is not an object — skipping", i)
            continue
        try:
            idea = _coerce_idea(raw, parent_lookup)
        except Exception as e:
            logger.warning(
                "generate_ideas: idea[%d] failed validation (%s) — skipping. keys=%s",
                i,
                e,
                sorted(raw.keys()) if isinstance(raw, dict) else "?",
            )
            continue
        ideas.append(idea)

    if not ideas:
        logger.error("generate_ideas: 0 ideas survived validation")
        return []

    logger.info(
        "generate_ideas: %d/%d ideas passed validation",
        len(ideas),
        len(raw_ideas),
    )

    # 7. Compliance check populates brand_safety.
    ideas = _run_compliance(ideas, settings)

    # 8. Sort by reel_score desc and return.
    ideas.sort(key=lambda x: x.reel_score, reverse=True)
    return ideas


__all__ = ["generate_ideas"]
