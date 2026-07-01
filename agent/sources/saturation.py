"""
Instagram hashtag saturation estimator.

NOT a Source subclass. This is a utility the scorer calls to gauge how
crowded a trend already is on Instagram Reels. High saturation ⇒ score
penalty ⇒ the agent skips ideas everyone else is already flooding.

Public API:
    estimate_saturation(settings, trend_title, trend_keywords)
        -> (penalty_multiplier: float, debug: dict)

Three lanes, tried in order of preference based on available credentials:
    1. Apify actor `apify/instagram-hashtag-scraper` — cleanest.
    2. Google SERP `site:instagram.com/reel ...` scrape — no auth, brittle.
    3. LLM educated guess via the cheap Cascade tier — last resort.

Results are cached on disk keyed by the sorted-keyword tuple hash for
`settings.research.cache_hours` so re-scoring the same trend does not
re-hit paid APIs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx

from ..config import Settings

logger = logging.getLogger(__name__)


# ─── Penalty mapping ──────────────────────────────────────────────────────────

# Log-scale bands: (upper_exclusive_bound, penalty).
# < 10k posts: fresh — full score. 10M+ posts: extreme saturation.
_BANDS: list[tuple[float, float]] = [
    (10_000, 1.00),
    (100_000, 0.85),
    (1_000_000, 0.65),
    (10_000_000, 0.45),
    (float("inf"), 0.25),
]


def _posts_to_penalty(total_posts: int) -> float:
    for bound, penalty in _BANDS:
        if total_posts < bound:
            return penalty
    return 0.25  # unreachable, defensive


# ─── Cache ────────────────────────────────────────────────────────────────────


def _cache_path(settings: Settings) -> Path:
    p = settings.data_dir / "cache" / "saturation.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _cache_key(trend_keywords: list[str]) -> str:
    norm = sorted({k.strip().lower().lstrip("#") for k in trend_keywords if k.strip()})
    raw = "|".join(norm).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _load_cache(settings: Settings) -> dict[str, Any]:
    path = _cache_path(settings)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("saturation cache unreadable; starting fresh")
        return {}


def _save_cache(settings: Settings, cache: dict[str, Any]) -> None:
    path = _cache_path(settings)
    try:
        path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning("failed to write saturation cache: %s", e)


def _cache_get(settings: Settings, key: str) -> tuple[float, dict] | None:
    cache = _load_cache(settings)
    entry = cache.get(key)
    if not entry:
        return None
    age = time.time() - entry.get("ts", 0)
    if age > settings.research.cache_hours * 3600:
        return None
    return float(entry["penalty"]), dict(entry["debug"])


def _cache_put(settings: Settings, key: str, penalty: float, debug: dict) -> None:
    cache = _load_cache(settings)
    cache[key] = {"ts": time.time(), "penalty": penalty, "debug": debug}
    _save_cache(settings, cache)


# ─── Lane 1: Apify ────────────────────────────────────────────────────────────


def _lane_apify(
    settings: Settings, hashtags: list[str]
) -> tuple[float, dict] | None:
    if not settings.apify_token or not hashtags:
        return None
    url = (
        "https://api.apify.com/v2/acts/apify~instagram-hashtag-scraper/"
        f"run-sync-get-dataset-items?token={settings.apify_token}"
    )
    body = {"hashtags": hashtags[:3], "resultsLimit": 5}
    try:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, json=body)
            r.raise_for_status()
            items = r.json()
    except Exception as e:
        logger.warning("saturation lane=apify failed: %s", e)
        return None

    per_tag: dict[str, int] = {}
    for item in items if isinstance(items, list) else []:
        tag = str(item.get("hashtag") or item.get("name") or "").lower().lstrip("#")
        count = item.get("postsCount") or item.get("posts_count") or 0
        try:
            count = int(count)
        except (TypeError, ValueError):
            count = 0
        if tag and count > per_tag.get(tag, 0):
            per_tag[tag] = count

    total = sum(per_tag.values())
    penalty = _posts_to_penalty(total)
    debug = {
        "lane": "apify",
        "status": "ok",
        "hashtags": hashtags[:3],
        "per_hashtag_posts": per_tag,
        "total_posts": total,
    }
    logger.info(
        "saturation lane=apify hashtags=%s total=%d penalty=%.2f",
        hashtags[:3],
        total,
        penalty,
    )
    return penalty, debug


# ─── Lane 2: Google SERP fallback ─────────────────────────────────────────────

_RESULTS_RE = re.compile(r"About ([\d,]+) results", re.IGNORECASE)


def _lane_google(
    settings: Settings, trend_keywords: list[str]
) -> tuple[float, dict] | None:
    if not trend_keywords:
        return None
    terms = [k for k in trend_keywords[:2] if k]
    if not terms:
        return None
    query = f"site:instagram.com/reel {' '.join(terms)}"
    url = "https://www.google.com/search"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        )
    }
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            r = client.get(url, params={"q": query}, headers=headers)
            r.raise_for_status()
            html = r.text
        m = _RESULTS_RE.search(html)
        if not m:
            logger.info("saturation lane=google blocked or no results")
            return 1.0, {"lane": "google", "status": "blocked", "query": query}
        total = int(m.group(1).replace(",", ""))
    except Exception as e:
        logger.warning("saturation lane=google failed: %s", e)
        return 1.0, {"lane": "google", "status": "blocked", "error": str(e)}

    penalty = _posts_to_penalty(total)
    debug = {
        "lane": "google",
        "status": "ok",
        "query": query,
        "total_results": total,
    }
    logger.info(
        "saturation lane=google query=%r total=%d penalty=%.2f",
        query,
        total,
        penalty,
    )
    return penalty, debug


# ─── Lane 3: LLM educated guess ───────────────────────────────────────────────


def _lane_llm(
    settings: Settings, trend_title: str
) -> tuple[float, dict]:
    from ..llm import Cascade  # local import to avoid cycles at import time

    prompt = (
        "How saturated on Instagram Reels is a topic about "
        f"`{trend_title}`? Return strict JSON: "
        '{"penalty": <float 0.0-1.0>, "reasoning": "<short>"}. '
        "1.0 = totally fresh, 0.2 = extremely oversaturated."
    )
    try:
        cascade = Cascade(settings)
        resp = cascade.run(
            "first_pass_filter",
            prompt,
            json_mode=True,
            max_tokens=200,
            temperature=0.2,
        )
        data = json.loads(resp.text)
        penalty = float(data.get("penalty", 1.0))
        penalty = max(0.2, min(1.0, penalty))
        debug = {
            "lane": "llm",
            "status": "ok",
            "model": resp.model,
            "reasoning": data.get("reasoning", ""),
            "penalty_raw": data.get("penalty"),
        }
        logger.info(
            "saturation lane=llm title=%r penalty=%.2f", trend_title, penalty
        )
        return penalty, debug
    except Exception as e:
        logger.warning("saturation lane=llm failed: %s", e)
        return 1.0, {"lane": "llm", "status": "error", "error": str(e)}


# ─── Public API ───────────────────────────────────────────────────────────────


def estimate_saturation(
    settings: Settings,
    trend_title: str,
    trend_keywords: list[str],
) -> tuple[float, dict]:
    """
    Return (penalty_multiplier, debug_dict).

    - penalty in [0.2, 1.0]; 1.0 = no penalty.
    - debug_dict is safe to persist into scored_trends.rationale.

    Lane selection:
      Apify if apify_token set; else Google SERP; else LLM guess.
    """
    key = _cache_key(trend_keywords or [trend_title])
    cached = _cache_get(settings, key)
    if cached is not None:
        penalty, debug = cached
        debug = {**debug, "cache": "hit"}
        logger.info(
            "saturation cache hit key=%s penalty=%.2f", key[:8], penalty
        )
        return penalty, debug

    hashtags = [
        k.strip().lower().lstrip("#")
        for k in (trend_keywords or [])
        if k and k.strip()
    ][:3]

    result: tuple[float, dict] | None = None

    if settings.apify_token:
        result = _lane_apify(settings, hashtags)

    if result is None and not settings.apify_token:
        result = _lane_google(settings, trend_keywords or [trend_title])

    if result is None:
        # Either apify failed OR google was skipped-and-failed; fall to LLM.
        result = _lane_llm(settings, trend_title)

    penalty, debug = result
    debug = {**debug, "cache": "miss"}
    _cache_put(settings, key, penalty, debug)
    return penalty, debug
