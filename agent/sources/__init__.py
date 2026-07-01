"""
Source adapter registry.

Every source implements the same shape:
    class MySource(Source):
        name: SourceName = "..."
        def fetch(self) -> list[TrendSignal]: ...

Rules that make the run robust:
  1. Adapters MUST NOT raise on transient errors — catch, log, return [].
     One dead source never fails the whole run.
  2. Adapters MUST honor Settings.research.lookback_hours + cache_hours.
  3. Adapters MUST enrich each signal with everything the scorer needs
     (velocity, age_hours, geo). The scorer does not re-fetch.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from ..config import Settings
from ..models import SourceName, TrendSignal

log = logging.getLogger(__name__)


class Source(ABC):
    name: SourceName

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def available(self) -> bool:
        """True if this adapter has the credentials/config to run."""

    @abstractmethod
    def fetch(self) -> list[TrendSignal]:
        """Return normalized signals. Never raise — return [] on failure."""

    def safe_fetch(self) -> list[TrendSignal]:
        """Wrapper that guarantees the run continues even if this source dies."""
        if not self.available():
            log.info("skip %s: credentials/config missing", self.name)
            return []
        try:
            signals = self.fetch()
            log.info("fetched %d signals from %s", len(signals), self.name)
            return signals
        except Exception as e:  # noqa: BLE001 — deliberate: never poison the run
            log.warning("%s adapter failed: %s", self.name, e, exc_info=True)
            return []


def all_sources(settings: Settings) -> list[Source]:
    """Instantiate every enabled source. Phase 1 = Reddit + HN only."""
    # Local imports so a missing dep (e.g. praw) doesn't break `python -c "import agent"`.
    from .hackernews import HackerNewsSource
    from .reddit import RedditSource

    sources: list[Source] = [
        RedditSource(settings),
        HackerNewsSource(settings),
    ]

    # Phase 5 sources — local imports so a missing dep doesn't break the module.
    try:
        from .algorithm_pulse import AlgorithmPulseSource

        sources.append(AlgorithmPulseSource(settings))
    except Exception as e:  # noqa: BLE001
        log.warning("algorithm_pulse source unavailable: %s", e)

    try:
        from .competitors import CompetitorSource

        sources.append(CompetitorSource(settings))
    except Exception as e:  # noqa: BLE001
        log.warning("competitors source unavailable: %s", e)

    try:
        from .audio_trends import AudioTrendsSource

        sources.append(AudioTrendsSource(settings))
    except Exception as e:  # noqa: BLE001
        log.warning("audio_trends source unavailable: %s", e)

    return sources
