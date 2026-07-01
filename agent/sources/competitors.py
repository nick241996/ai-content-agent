"""
Competitor Reels intelligence.

Reads competitor IG handles from data/competitors.yaml and surfaces their
OVERPERFORMING recent Reels — the ones that beat their own author's median
plays. Downstream, `overperforming_formats` in ideation gets fed from these.

Three fetch lanes, priority order:
  1. Apify actor `apify/instagram-reel-scraper` — requires APIFY_TOKEN.
  2. Manual weekly notes at data/weekly_manual_input.md, section
     "## Competitor Reels" (case-insensitive). Each bullet = one Reel.
  3. Nothing — return [] silently.

Cache: data/cache/competitors.json, honoring settings.research.cache_hours.
Resilience: per-handle try/except, one dead call never fails the run.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from ..models import TrendSignal
from . import Source

log = logging.getLogger(__name__)

_APIFY_ENDPOINT = (
    "https://api.apify.com/v2/acts/apify~instagram-reel-scraper"
    "/run-sync-get-dataset-items"
)
_APIFY_TIMEOUT = 120.0  # actor is synchronous, needs headroom
_MAX_HANDLES = 15
_RESULTS_PER_HANDLE = 5
_OVERPERFORMANCE_THRESHOLD = 1.5


class CompetitorSource(Source):
    name = "competitors"

    # ---- lifecycle -------------------------------------------------------

    def _config_path(self) -> Path:
        return self.settings.data_dir / "competitors.yaml"

    def _cache_path(self) -> Path:
        return self.settings.data_dir / "cache" / "competitors.json"

    def _manual_path(self) -> Path:
        return self.settings.data_dir / "weekly_manual_input.md"

    def _load_handles(self) -> list[str]:
        path = self._config_path()
        if not path.exists():
            return []
        try:
            import yaml

            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001
            log.warning("competitors.yaml unreadable: %s", e)
            return []
        raw = data.get("handles") or []
        out: list[str] = []
        for h in raw:
            if not isinstance(h, str):
                continue
            h = h.strip().lstrip("@")
            if h:
                out.append(h)
        return out

    def available(self) -> bool:
        return len(self._load_handles()) > 0

    # ---- cache -----------------------------------------------------------

    def _read_cache(self) -> list[TrendSignal] | None:
        path = self._cache_path()
        if not path.exists():
            return None
        max_age_s = self.settings.research.cache_hours * 3600
        try:
            mtime = path.stat().st_mtime
            if (time.time() - mtime) > max_age_s:
                return None
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            return [TrendSignal(**row) for row in raw]
        except Exception as e:  # noqa: BLE001
            log.warning("competitors cache unreadable: %s", e)
            return None

    def _write_cache(self, signals: list[TrendSignal]) -> None:
        path = self._cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = [s.model_dump(mode="json") for s in signals]
            with path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:  # noqa: BLE001
            log.warning("competitors cache write failed: %s", e)

    # ---- main ------------------------------------------------------------

    def fetch(self) -> list[TrendSignal]:
        cached = self._read_cache()
        if cached is not None:
            log.info("competitors: cache hit (%d signals)", len(cached))
            return cached

        handles = self._load_handles()
        if not handles:
            return []

        signals: list[TrendSignal]
        if self.settings.apify_token:
            signals = self._fetch_apify(handles)
        else:
            signals = self._fetch_manual()

        if signals:
            self._write_cache(signals)
        return signals

    # ---- lane 1: Apify ---------------------------------------------------

    def _fetch_apify(self, handles: list[str]) -> list[TrendSignal]:
        if len(handles) > _MAX_HANDLES:
            log.warning(
                "competitors: %d handles configured, truncating to %d to cap Apify spend",
                len(handles),
                _MAX_HANDLES,
            )
            handles = handles[:_MAX_HANDLES]

        params = {"token": self.settings.apify_token}
        body = {"usernames": handles, "resultsLimit": _RESULTS_PER_HANDLE}

        try:
            with httpx.Client(timeout=_APIFY_TIMEOUT) as client:
                resp = client.post(_APIFY_ENDPOINT, params=params, json=body)
                resp.raise_for_status()
                items = resp.json()
        except Exception as e:  # noqa: BLE001
            log.warning("competitors: apify call failed: %s", e)
            return []

        if not isinstance(items, list) or not items:
            return []

        # Overperformance = plays / batch median plays. We do this over the
        # full batch (all authors) rather than per-author because most authors
        # only return 5 reels — median-of-5 is noisy. Batch-relative is a
        # good-enough "beats the pack" signal.
        plays_list = [
            _to_float(item.get("playsCount") or item.get("videoViewCount") or 0)
            for item in items
            if isinstance(item, dict)
        ]
        plays_list = [p for p in plays_list if p > 0]
        if not plays_list:
            return []
        median_plays = statistics.median(plays_list) or 1.0

        signals: list[TrendSignal] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                signal = self._apify_item_to_signal(item, median_plays)
            except Exception as e:  # noqa: BLE001
                log.warning("competitors: skipping malformed apify item: %s", e)
                continue
            if signal is not None:
                signals.append(signal)

        signals.sort(key=lambda s: s.velocity, reverse=True)
        return signals

    def _apify_item_to_signal(
        self, item: dict[str, Any], median_plays: float
    ) -> TrendSignal | None:
        plays = _to_float(item.get("playsCount") or item.get("videoViewCount") or 0)
        if plays <= 0:
            return None
        overperformance = plays / max(median_plays, 1.0)
        if overperformance < _OVERPERFORMANCE_THRESHOLD:
            return None

        caption = (item.get("caption") or "").strip()
        owner = item.get("ownerUsername") or item.get("ownerFullName") or "unknown"
        title = caption[:200] if caption else f"Reel by @{owner}"

        hashtags_raw = item.get("hashtags") or []
        if isinstance(hashtags_raw, list):
            hashtags = [
                str(h).lstrip("#").strip()
                for h in hashtags_raw
                if isinstance(h, (str, int))
            ][:15]
        else:
            hashtags = []

        return TrendSignal(
            source="competitors",
            title=title,
            url=item.get("url") or item.get("shortCode"),
            raw_score=plays,
            velocity=overperformance,
            age_hours=0.0,  # Apify doesn't reliably expose post age
            keywords=hashtags,
            meta={
                "owner": owner,
                "likes": _to_int(item.get("likesCount")),
                "comments": _to_int(item.get("commentsCount")),
                "duration": _to_float(item.get("videoDuration") or 0),
            },
        )

    # ---- lane 2: manual weekly notes ------------------------------------

    def _fetch_manual(self) -> list[TrendSignal]:
        path = self._manual_path()
        if not path.exists():
            return []
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log.warning("competitors: weekly_manual_input.md unreadable: %s", e)
            return []

        bullets = _extract_section_bullets(text, "competitor reels")
        if not bullets:
            return []

        signals: list[TrendSignal] = []
        for line in bullets:
            title = line.strip()
            if not title:
                continue
            signals.append(
                TrendSignal(
                    source="competitors",
                    title=title[:200],
                    url=_first_url(title),
                    raw_score=0.0,
                    velocity=1.0,  # unknown — treat as baseline overperformance
                    age_hours=0.0,
                    keywords=_extract_hashtags(title),
                    meta={"origin": "manual"},
                )
            )
        return signals


# ---- helpers -------------------------------------------------------------


def _to_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _to_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _extract_section_bullets(text: str, heading: str) -> list[str]:
    """
    Pull bullet lines under a markdown `## {heading}` section (case-insensitive).
    Stops at the next `##` heading or EOF. A "bullet" is any line starting with
    `-`, `*`, or `+` after leading whitespace.
    """
    lines = text.splitlines()
    in_section = False
    out: list[str] = []
    heading_re = re.compile(r"^\s*##\s+(.+?)\s*$")
    bullet_re = re.compile(r"^\s*[-*+]\s+(.*)$")
    for line in lines:
        m = heading_re.match(line)
        if m:
            if in_section:
                # Next `##` heading — stop.
                break
            if m.group(1).strip().lower() == heading.lower():
                in_section = True
            continue
        if in_section:
            bm = bullet_re.match(line)
            if bm:
                out.append(bm.group(1))
    return out


_URL_RE = re.compile(r"https?://\S+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")


def _first_url(text: str) -> str | None:
    m = _URL_RE.search(text)
    return m.group(0) if m else None


def _extract_hashtags(text: str) -> list[str]:
    return _HASHTAG_RE.findall(text)[:15]
