"""
Community mining — turn pasted DMs/comments into ReelIdeas.

The user pastes the week's top comments/DMs/questions into
`data/community_input.md`. This module reads those bullets and asks the
ideation-tier LLM to produce ReelIdeas that DIRECTLY ANSWER the audience —
Q&A talking-heads for one-off questions and listicles for recurring themes.

Public API:
    mine_community_ideas(settings, *, target_ideas=5, input_path=None)
        -> list[ReelIdea]

Resilience:
- Missing / empty input file  -> return [].
- Unparseable LLM output      -> return [], warn.
- Per-idea validation errors  -> skip that idea, keep the rest.
- Compliance always runs; flagged ideas are still returned so the user can
  see the reason.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .compliance import check_batch
from .config import Settings
from .llm import Cascade, LLMError
from .models import HookVariant, ReelIdea

logger = logging.getLogger(__name__)


# ─── Input parsing ────────────────────────────────────────────────────────────


_SECTIONS = (
    ("comments", re.compile(r"^##\s*Top\s+comments", re.IGNORECASE)),
    ("dms", re.compile(r"^##\s*Top\s+DMs", re.IGNORECASE)),
    ("themes", re.compile(r"^##\s*Recurring\s+themes", re.IGNORECASE)),
)

_BULLET_RE = re.compile(r"^\s*[-*]\s+(.+?)\s*$")
_HEADING_RE = re.compile(r"^\s*#")


def _default_input_path(settings: Settings) -> Path:
    return Path(settings.data_dir) / "community_input.md"


def _parse_input(md_text: str) -> dict[str, list[str]]:
    """
    Return {"comments": [...], "dms": [...], "themes": [...]} with the bullet
    text from each of the three known sections. Bullets outside any known
    section are ignored.
    """
    buckets: dict[str, list[str]] = {"comments": [], "dms": [], "themes": []}
    current: str | None = None

    for line in md_text.splitlines():
        # Section switch?
        matched_section = False
        for name, pattern in _SECTIONS:
            if pattern.match(line):
                current = name
                matched_section = True
                break
        if matched_section:
            continue
        # Unknown heading resets the section.
        if _HEADING_RE.match(line) and not any(p.match(line) for _, p in _SECTIONS):
            current = None
            continue
        if current is None:
            continue
        m = _BULLET_RE.match(line)
        if not m:
            continue
        text = m.group(1).strip()
        # Skip placeholder bullets like "[bullet each]" or empty ones.
        if not text or (text.startswith("[") and text.endswith("]")):
            continue
        buckets[current].append(text)
    return buckets


def _load_proven_hooks(settings: Settings) -> list[dict[str, Any]] | dict[str, Any]:
    path = Path(settings.data_dir) / "proven_hooks.json"
    if not path.exists():
        logger.warning("proven_hooks.json missing at %s — using empty set", path)
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("failed to load proven_hooks.json (%s) — using empty set", e)
        return []


# ─── JSON parsing helpers (mirrors ideation.py) ───────────────────────────────


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _parse_json_object(text: str) -> dict[str, Any]:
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


# ─── Prompt construction ──────────────────────────────────────────────────────


_SYSTEM_PROMPT = """You are a viral short-form strategist for an AI Instagram page. You are given real audience questions, comments, and DMs. Turn them into Reels that DIRECTLY ANSWER what the audience is asking — this is the highest-signal source of ideas we have.

RULES:
- Every idea must answer a specific comment/DM/theme the audience actually raised. Do not invent audience concerns.
- Prefer format "talking-head" for direct Q&A energy (one question, one confident answer).
- Prefer format "listicle" when the idea addresses a RECURRING theme (multiple people asking the same thing) — pack the answer with 3-5 points.
- Hook in the first 2 seconds. Pattern interrupt / bold claim / curiosity gap. Never "Hey guys" / "Today I'll show you".
- Every idea MUST reuse (mutated) a hook template from PROVEN_HOOKS below — do not invent hook shapes from scratch.
- 2-3 hook variants labeled A, B, [C]. Pick a predicted winner + one-line reason.
- Caption = 1 scroll-stopping first line + value + clear CTA.
- 8-12 mixed hashtags: 2-3 large (#ai, #chatgpt), 3-4 medium, 3-4 niche.
- Confident, no-fluff voice. No emoji spam.
- Return ONLY valid JSON matching the schema below. No prose, no markdown fences."""


_OUTPUT_SCHEMA_BLOCK = """OUTPUT SCHEMA:
Return a single JSON object of the form:

{
  "ideas": [
    {
      "trend_source": "string — quote or paraphrase the audience question/comment/theme this reel answers (prefix with 'community: ')",
      "reel_score": 0.0-1.0 float — your own confidence this reel will pop,
      "sub_scores": {
        "scroll_stop": 0.0-1.0,
        "shareability": 0.0-1.0,
        "saveability": 0.0-1.0
      },
      "hook_variants": [
        {"label": "A", "text": "hook string, <= 12 words"},
        {"label": "B", "text": "alternative hook, distinct angle from A"},
        {"label": "C", "text": "optional third hook"}
      ],
      "predicted_winner": "A — one-line reason",
      "format": "one of: talking-head | screen-recording | text-on-screen | AI-visual | listicle | tier-list | reaction",
      "script_beats": ["beat 1 (0-3s)", "beat 2 (3-6s)", "..."],
      "on_screen_text": ["overlay line 1", "overlay line 2", "..."],
      "caption": "1 scroll-stopping first line + value + clear CTA",
      "hashtags": ["#ai", "#chatgpt", "..."],
      "audio_direction": "trending audio style / voiceover cadence / SFX cue",
      "cta": "one clear call-to-action verb-phrase",
      "why_it_performs": "one paragraph — what human behavior this hits AND which audience question it answers"
    }
  ]
}

HARD CONSTRAINTS:
- Return EXACTLY the number of ideas requested. No fewer, no more.
- Each idea's `format` MUST be one of the seven allowed values, spelled exactly.
- Prefer "talking-head" and "listicle" — other formats only if clearly better for the specific question.
- hashtags MUST have 8-12 items.
- hook_variants MUST have 2 or 3 entries with labels drawn from A, B, C in order."""


def _format_community_block(buckets: dict[str, list[str]]) -> str:
    parts: list[str] = []
    labels = [
        ("comments", "TOP COMMENTS"),
        ("dms", "TOP DMs / QUESTIONS"),
        ("themes", "RECURRING THEMES / FRUSTRATIONS"),
    ]
    for key, header in labels:
        items = buckets.get(key) or []
        if not items:
            continue
        parts.append(header + ":")
        for item in items:
            parts.append(f"- {item}")
        parts.append("")
    return "\n".join(parts).rstrip() or "(none)"


def _build_user_prompt(
    buckets: dict[str, list[str]],
    proven_hooks: list[dict[str, Any]] | dict[str, Any],
    target_ideas: int,
) -> str:
    community_block = _format_community_block(buckets)
    hooks_block = json.dumps(proven_hooks, indent=2, ensure_ascii=False)
    return (
        f"Generate EXACTLY {target_ideas} distinct Reel ideas that DIRECTLY ANSWER "
        f"the audience questions/comments below. Cover as many distinct questions "
        f"or themes as you can — variety is a virtue, but recurring themes deserve "
        f"a dedicated listicle idea.\n\n"
        f"COMMUNITY INPUT:\n{community_block}\n\n"
        f"PROVEN_HOOKS (reuse and mutate; do not invent hook shapes from scratch):\n"
        f"{hooks_block}\n\n"
        f"{_OUTPUT_SCHEMA_BLOCK}"
    )


# ─── Idea validation (mirrors ideation.py) ────────────────────────────────────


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


def _coerce_idea(raw: dict[str, Any]) -> ReelIdea:
    missing = [k for k in _REQUIRED_IDEA_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"missing required fields: {missing}")

    hooks = _coerce_hook_variants(raw["hook_variants"])

    llm_score = raw.get("reel_score")
    if isinstance(llm_score, (int, float)):
        reel_score = max(0.0, min(1.0, float(llm_score)))
    else:
        reel_score = 0.6  # sensible default — audience-direct ideas start strong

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
        brand_safety="pending",
    )


# ─── Public API ───────────────────────────────────────────────────────────────


def mine_community_ideas(
    settings: Settings,
    *,
    target_ideas: int = 5,
    input_path: Path | None = None,
) -> list[ReelIdea]:
    """
    Read pasted community input and produce ReelIdeas that directly answer it.

    Returns [] if the input file is missing or has no bullets in any known
    section. Malformed ideas are dropped; the rest survive. Compliance is
    always run; flagged ideas are still returned with their flag reason.
    """
    path = input_path or _default_input_path(settings)
    if not path.exists():
        logger.info("mine_community_ideas: %s not found — nothing to mine", path)
        return []

    try:
        md_text = path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("mine_community_ideas: could not read %s (%s)", path, e)
        return []

    buckets = _parse_input(md_text)
    total = sum(len(v) for v in buckets.values())
    if total == 0:
        logger.info("mine_community_ideas: %s has no bullets yet — nothing to mine", path)
        return []
    logger.info(
        "mine_community_ideas: parsed %d bullets (comments=%d, dms=%d, themes=%d)",
        total,
        len(buckets["comments"]),
        len(buckets["dms"]),
        len(buckets["themes"]),
    )

    proven_hooks = _load_proven_hooks(settings)
    user_prompt = _build_user_prompt(buckets, proven_hooks, target_ideas=target_ideas)

    cascade = Cascade(settings)
    try:
        resp = cascade.run(
            "ideation",
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            json_mode=True,
            max_tokens=6000,
            temperature=0.7,
        )
    except LLMError as e:
        logger.error("mine_community_ideas: LLM call failed: %s", e)
        return []

    try:
        envelope = _parse_json_object(resp.text)
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(
            "mine_community_ideas: could not parse LLM output as JSON (%s) — first 500 chars: %s",
            e,
            resp.text[:500],
        )
        return []

    raw_ideas = envelope.get("ideas")
    if not isinstance(raw_ideas, list) or not raw_ideas:
        logger.warning(
            "mine_community_ideas: envelope missing 'ideas' list — first 500 chars: %s",
            resp.text[:500],
        )
        return []

    ideas: list[ReelIdea] = []
    for i, raw in enumerate(raw_ideas):
        if not isinstance(raw, dict):
            logger.warning("mine_community_ideas: idea[%d] is not an object — skipping", i)
            continue
        try:
            ideas.append(_coerce_idea(raw))
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "mine_community_ideas: idea[%d] failed validation (%s) — skipping",
                i,
                e,
            )
            continue

    if not ideas:
        logger.warning("mine_community_ideas: 0 ideas survived validation")
        return []

    logger.info(
        "mine_community_ideas: %d/%d ideas passed validation",
        len(ideas),
        len(raw_ideas),
    )

    # Compliance always runs; flagged ideas still returned so the user sees why.
    try:
        ideas = check_batch(ideas, settings)
    except Exception as e:  # noqa: BLE001
        logger.warning("mine_community_ideas: compliance step failed (%s) — leaving pending", e)

    ideas.sort(key=lambda x: x.reel_score, reverse=True)
    return ideas


__all__ = ["mine_community_ideas"]
