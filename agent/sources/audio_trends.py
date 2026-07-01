"""
Audio trends source.

Instagram's trending-audio catalog has no stable public API for personal
accounts, so this adapter runs two lanes:

  1. Graph API lane — only if `ig_graph_token` AND `ig_account_id` are set.
     Most personal accounts will 400 here; that's expected. We swallow every
     exception and fall through to the manual lane.
  2. Manual lane — read `data/weekly_manual_input.md`, parse the
     "## Trending Audio" section, produce one TrendSignal per bullet.

The manual lane is the primary one in practice.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from ..models import TrendSignal
from . import Source

log = logging.getLogger(__name__)

MANUAL_FILE = Path("data/weekly_manual_input.md")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")
_HEADER_RE = re.compile(r"^\s*##\s+(.+?)\s*$")


class AudioTrendsSource(Source):
    name = "audio_trends"

    def available(self) -> bool:
        # Manual lane always works (empty file / missing file just returns []).
        return True

    def fetch(self) -> list[TrendSignal]:
        signals = self._fetch_graph()
        if signals:
            return signals
        return self._fetch_manual()

    # ------------------------------------------------------------------ Graph
    def _fetch_graph(self) -> list[TrendSignal]:
        token = getattr(self.settings, "ig_graph_token", None)
        account_id = getattr(self.settings, "ig_account_id", None)
        if not token or not account_id:
            return []
        try:
            import httpx  # local import — optional dep

            url = f"https://graph.facebook.com/v18.0/{account_id}/insights"
            params = {"metric": "trending_audio", "access_token": token}
            with httpx.Client(timeout=10.0) as client:
                r = client.get(url, params=params)
                r.raise_for_status()
                data = r.json()
            out: list[TrendSignal] = []
            for item in (data.get("data") or []):
                title = str(item.get("name") or item.get("title") or "").strip()
                if not title:
                    continue
                out.append(
                    TrendSignal(
                        source="audio_trends",
                        title=title[:200],
                        url=item.get("url"),
                        raw_score=float(item.get("value", 50) or 50),
                        velocity=1.0,
                        age_hours=0.0,
                        keywords=_keywords(title),
                        meta={"lane": "graph"},
                    )
                )
            return out
        except Exception as e:  # noqa: BLE001 — expected on personal accounts
            log.info("IG audio API unavailable — using manual input (%s)", e)
            return []

    # ----------------------------------------------------------------- Manual
    def _fetch_manual(self) -> list[TrendSignal]:
        if not MANUAL_FILE.exists():
            return []
        try:
            text = MANUAL_FILE.read_text(encoding="utf-8")
        except OSError as e:
            log.warning("could not read %s: %s", MANUAL_FILE, e)
            return []

        bullets: list[str] = []
        in_section = False
        for line in text.splitlines():
            header = _HEADER_RE.match(line)
            if header:
                in_section = header.group(1).strip().lower() == "trending audio"
                continue
            if not in_section:
                continue
            m = _BULLET_RE.match(line)
            if not m:
                continue
            body = m.group(1).strip()
            # Skip commented-out example bullets like <!-- - "espresso" ... -->
            if body.startswith("<!--") or body.endswith("-->"):
                continue
            bullets.append(body)

        signals: list[TrendSignal] = []
        for b in bullets:
            signals.append(
                TrendSignal(
                    source="audio_trends",
                    title=b[:200],
                    url=None,
                    raw_score=50,
                    velocity=1.0,
                    age_hours=0.0,
                    keywords=_keywords(b),
                    meta={"lane": "manual"},
                )
            )
        return signals


def _keywords(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())[:5]
