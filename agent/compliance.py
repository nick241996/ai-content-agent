"""Brand safety + IG policy compliance check for generated ReelIdeas."""
from __future__ import annotations

import json
import logging
import re

from .config import Settings
from .llm import Cascade
from .models import ReelIdea

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a strict brand safety and Instagram policy reviewer for an AI-focused Instagram Reels page.

Flag content that involves any of the following:
- Misinformation or unverified factual claims
- Financial advice, stock/crypto manipulation, "get rich" promises
- Instagram community guideline / policy risk
- Medical, health, or psychological claims
- Hateful, harassing, discriminatory, or demeaning content
- Misleading before/after comparisons
- Undisclosed AI-generated photorealistic content that could deceive
- Prohibited categories: weapons, illegal drugs, gambling, adult content
- Benchmark or performance claims without attribution
- Deepfake concerns or non-consensual likeness use
- Copyright / trademark infringement risk

Respond with STRICT JSON only, no prose, no code fences:
{"verdict": "pass" | "flag", "reason": "<short reason, <=120 chars>"}

If the content is clean and safe, use verdict "pass" with reason "clean".
"""


def _build_prompt(idea: ReelIdea) -> str:
    hooks = "\n".join(f"  [{h.label}] {h.text}" for h in idea.hook_variants)
    on_screen = "\n".join(f"  - {t}" for t in idea.on_screen_text)
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"REVIEW THIS REEL:\n\n"
        f"Hooks:\n{hooks}\n\n"
        f"On-screen text:\n{on_screen}\n\n"
        f"Caption:\n{idea.caption}\n\n"
        f"CTA: {idea.cta}\n\n"
        f"Return JSON now."
    )


def _extract_json(text: str) -> dict:
    """
    Best-effort extraction of the first parseable JSON object in `text`.
    Tolerates code fences and pre-JSON reasoning tokens (e.g. deepseek-reasoner's
    chain-of-thought) by scanning every {...} candidate until one parses.
    """
    text = text.strip()
    # 1. Direct parse — cleanest case.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2. Strip a ```json ... ``` fence, if present.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    # 3. Scan every balanced-looking {...} block and try each one.
    #    Non-greedy so we start with the smallest candidates first.
    for match in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
    # 4. Last resort — a greedy grab in case the object has nested braces.
    greedy = re.search(r"\{.*\}", text, re.DOTALL)
    if greedy:
        return json.loads(greedy.group(0))
    raise ValueError("no JSON object found in response")


def check_brand_safety(idea: ReelIdea, settings: Settings) -> str:
    """Run a single cheap brand-safety check. Returns 'pass' or 'flag: <reason>'."""
    try:
        cascade = Cascade(settings)
        prompt = _build_prompt(idea)
        resp = cascade.run(
            task="brand_safety",
            prompt=prompt,
            json_mode=True,
            max_tokens=200,
            temperature=0.0,
        )
        data = _extract_json(resp.text)
        verdict = str(data.get("verdict", "")).strip().lower()
        reason = str(data.get("reason", "")).strip() or "no reason provided"

        if verdict == "pass":
            return "pass"
        if verdict == "flag":
            # Clamp reason length for storage sanity.
            reason = reason[:200]
            return f"flag: {reason}"
        # Unknown verdict -> err safe.
        logger.warning("brand_safety: unknown verdict %r", verdict)
        return "flag: safety check failed - review manually"
    except Exception as e:  # noqa: BLE001 - err on the side of caution
        logger.exception("brand_safety check failed: %s", e)
        return "flag: safety check failed - review manually"


def check_batch(ideas: list[ReelIdea], settings: Settings) -> list[ReelIdea]:
    """Run brand safety on each idea, mutating idea.brand_safety in place."""
    for idea in ideas:
        idea.brand_safety = check_brand_safety(idea, settings)
    return ideas
