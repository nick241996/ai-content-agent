"""
Scene splitter — turn a winning hook + caption into a shot-by-shot scene plan
for a vertical short-form Reel.

Routes through the shared Cascade on the cheap tier (task="first_pass_filter" —
DeepSeek chat) so we don't burn reasoning tokens on a lightweight structuring
job. Output is strict JSON parsed into a list of `Scene` models.
"""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field, ValidationError

from ..config import Settings
from ..llm import Cascade, LLMError

log = logging.getLogger(__name__)


# ─── Model ────────────────────────────────────────────────────────────────────


class Scene(BaseModel):
    scene: int = Field(..., ge=1, description="1-indexed scene number")
    narration: str = Field(..., min_length=1)
    visual_query: str = Field(..., min_length=1)
    on_screen_text: str = Field(..., min_length=1)
    duration_sec: float = Field(..., gt=0.0)


class SceneError(RuntimeError):
    """Raised when the LLM output cannot be coerced into a usable scene plan."""


# ─── Prompt ───────────────────────────────────────────────────────────────────

_SYSTEM = (
    "You are a short-form video director for AI Instagram Reels. Turn a hook + "
    "caption into a shot-by-shot scene plan optimized for retention. The first "
    "2 seconds MUST land the hook; middle scenes escalate curiosity or stakes; "
    "the final scene has a CTA baked in."
)

_RULES = """RULES:
- Produce 4 to 7 scenes total.
- Sum of durations should equal the target total (in seconds), within +/- 3s.
- Each scene duration is between 3 and 7 seconds.
- narration: under 15 words, spoken punchy VO copy (no stage directions).
- on_screen_text: 3 to 6 words max, hook-energy overlay copy.
- visual_query: a Pexels-friendly VERTICAL b-roll search phrase. Describe the
  concrete VISUAL, not the abstract concept.
    BAD: "the concept of AI thinking"
    GOOD: "close up hands typing on laptop"
- Scene 1 must deliver the hook in the first 2 seconds.
- Final scene must contain a CTA (follow, save, comment, etc.).
"""

_USER_TEMPLATE = """Format: {fmt}
Total target duration: {total:.1f} seconds

WINNING HOOK:
{hook}

CAPTION:
{caption}

{rules}

Return STRICT JSON in this exact shape and nothing else:
{{
  "scenes": [
    {{
      "scene": 1,
      "narration": "...",
      "visual_query": "...",
      "on_screen_text": "...",
      "duration_sec": 3.5
    }}
  ]
}}
"""


# ─── JSON extraction ──────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _extract_json_object(text: str) -> dict:
    """Strip code fences and extract the first balanced {...} object."""
    stripped = _FENCE_RE.sub("", text).strip()

    start = stripped.find("{")
    if start == -1:
        raise SceneError("no JSON object found in LLM response")

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = stripped[start : i + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError as e:
                    raise SceneError(f"invalid JSON in LLM response: {e}") from e
    raise SceneError("unbalanced JSON object in LLM response")


# ─── Public API ───────────────────────────────────────────────────────────────


def split_into_scenes(
    settings: Settings,
    *,
    winning_hook: str,
    caption: str,
    format: str,
    total_target_sec: float = 28.0,
) -> list[Scene]:
    """
    Ask the cheap-tier LLM to break a hook+caption into 4-7 timed scenes.

    Returns a validated list of Scene objects. Durations are proportionally
    rescaled if the total is off by more than 5s from `total_target_sec`.
    """
    cascade = Cascade(settings)

    user_prompt = _USER_TEMPLATE.format(
        fmt=format,
        total=total_target_sec,
        hook=winning_hook.strip(),
        caption=caption.strip(),
        rules=_RULES,
    )

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    try:
        resp = cascade.run(
            task="first_pass_filter",
            prompt=messages,
            json_mode=True,
            max_tokens=1500,
            temperature=0.6,
        )
    except LLMError as e:
        raise SceneError(f"LLM call failed: {e}") from e

    data = _extract_json_object(resp.text)
    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list):
        raise SceneError("LLM response missing 'scenes' array")

    scenes: list[Scene] = []
    for idx, raw in enumerate(raw_scenes, start=1):
        if not isinstance(raw, dict):
            log.warning("scene_split: skipping non-object scene at index %d", idx)
            continue
        try:
            scene = Scene.model_validate(raw)
        except ValidationError as e:
            log.warning("scene_split: skipping invalid scene at index %d: %s", idx, e)
            continue
        scenes.append(scene)

    if len(scenes) < 3:
        raise SceneError(
            f"only {len(scenes)} valid scenes produced (need at least 3)"
        )

    # Renumber sequentially in case any were dropped.
    for i, s in enumerate(scenes, start=1):
        s.scene = i

    total = sum(s.duration_sec for s in scenes)
    if total <= 0:
        raise SceneError("total scene duration is zero")

    if abs(total - total_target_sec) > 5.0:
        factor = total_target_sec / total
        log.info(
            "scene_split: rescaling durations by %.3f (was %.1fs, target %.1fs)",
            factor,
            total,
            total_target_sec,
        )
        for s in scenes:
            s.duration_sec = round(s.duration_sec * factor, 2)

    return scenes


__all__ = ["Scene", "SceneError", "split_into_scenes"]
