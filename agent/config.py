"""
Config loader — merges config.yaml + .env into typed settings.

Two knobs:
- config.yaml — user-facing strategy (goal, mix, weights, subreddits, ...).
- .env       — secrets (API keys). Never commit.

Design choice: strict validation via Pydantic so an incomplete config fails at
startup with a readable message rather than deep inside an adapter later.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ResearchCfg(BaseModel):
    lookback_hours: int = 24
    min_reddit_upvotes: int = 25
    min_hn_points: int = 30
    subreddits: list[str] = Field(default_factory=list)
    cache_hours: int = 6


class ScoringWeights(BaseModel):
    velocity: float
    novelty: float
    visualability: float
    emotion: float
    shareability: float
    saveability: float
    scroll_stop: float

    @field_validator("scroll_stop")
    @classmethod
    def _sums_to_one(cls, v: float, info: Any) -> float:
        total = sum(info.data.values()) + v
        # Allow small float drift.
        if abs(total - 1.0) > 0.005:
            raise ValueError(
                f"scoring.weights must sum to 1.0 (got {total:.3f})"
            )
        return v


class ScoringCfg(BaseModel):
    weights: ScoringWeights
    half_life_hours: dict[str, int]


class ContentMix(BaseModel):
    trend: float
    evergreen: float

    @field_validator("evergreen")
    @classmethod
    def _sums_to_one(cls, v: float, info: Any) -> float:
        total = info.data.get("trend", 0.0) + v
        if abs(total - 1.0) > 0.005:
            raise ValueError(f"content_mix must sum to 1.0 (got {total:.3f})")
        return v


class ProviderCfg(BaseModel):
    base_url: str | None = None
    cheap_model: str
    reasoning_model: str


class LLMCfg(BaseModel):
    haiku_model: str
    sonnet_model: str
    max_tokens_per_run: int = 200_000
    providers: dict[str, ProviderCfg] = Field(default_factory=dict)
    routing: dict[str, str] = Field(default_factory=dict)


class VideoCfg(BaseModel):
    music_mode: str = "hybrid"
    tts_provider: str = "edge"
    tts_voice: str = "en-US-GuyNeural"
    visual_lane: str = "pexels"
    resolution: str = "1080x1920"
    fps: int = 30
    max_runtime_sec: int = 35


class Settings(BaseModel):
    # Strategy
    goal: str = "follower_growth"
    target_audience_geo: list[str] = Field(default_factory=lambda: ["US"])
    content_mix: ContentMix
    content_pillars: list[str] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)
    posting_cadence: int = 2

    # Nested
    research: ResearchCfg
    scoring: ScoringCfg
    llm: LLMCfg
    video: VideoCfg = Field(default_factory=VideoCfg)

    # Secrets (never printed via __str__)
    anthropic_api_key: str | None = None
    deepseek_api_key: str | None = None
    reddit_client_id: str | None = None
    reddit_client_secret: str | None = None
    reddit_user_agent: str = "ai-content-agent/0.1"
    youtube_api_key: str | None = None
    producthunt_token: str | None = None
    airtable_api_key: str | None = None
    airtable_base_id: str | None = None
    airtable_table_name: str = "Content Pipeline"
    apify_token: str | None = None
    ig_graph_token: str | None = None
    ig_account_id: str | None = None
    pexels_api_key: str | None = None

    # Object storage (S3-compatible: R2 / S3 / B2 / MinIO) — for IG public URL
    storage_provider: str | None = None  # "r2" | "s3" | "b2" | "minio"
    storage_endpoint: str | None = None
    storage_region: str = "auto"
    storage_access_key_id: str | None = None
    storage_secret_access_key: str | None = None
    storage_bucket: str | None = None
    storage_public_base: str | None = None

    # Paths (derived, not user-facing)
    project_root: Path = PROJECT_ROOT
    db_path: Path = PROJECT_ROOT / "data" / "agent.sqlite"
    reports_dir: Path = PROJECT_ROOT / "reports"
    data_dir: Path = PROJECT_ROOT / "data"

    def has(self, *keys: str) -> bool:
        """True if every named secret is set. Use to guard adapters."""
        return all(bool(getattr(self, k, None)) for k in keys)


def _load_yaml() -> dict[str, Any]:
    path = PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"config.yaml missing at {path} — copy from the template shipped with the repo."
        )
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the global Settings singleton. First call parses config + .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    raw = _load_yaml()

    # Ensure derived paths exist so downstream code never has to check.
    (PROJECT_ROOT / "data").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "reports").mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        **raw,
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY") or None,
        "deepseek_api_key": os.getenv("DEEPSEEK_API_KEY") or None,
        "reddit_client_id": os.getenv("REDDIT_CLIENT_ID") or None,
        "reddit_client_secret": os.getenv("REDDIT_CLIENT_SECRET") or None,
        "reddit_user_agent": os.getenv("REDDIT_USER_AGENT")
        or "ai-content-agent/0.1",
        "youtube_api_key": os.getenv("YOUTUBE_API_KEY") or None,
        "producthunt_token": os.getenv("PRODUCTHUNT_TOKEN") or None,
        "airtable_api_key": os.getenv("AIRTABLE_API_KEY") or None,
        "airtable_base_id": os.getenv("AIRTABLE_BASE_ID") or None,
        "airtable_table_name": os.getenv("AIRTABLE_TABLE_NAME")
        or "Content Pipeline",
        "apify_token": os.getenv("APIFY_TOKEN") or None,
        "ig_graph_token": os.getenv("IG_GRAPH_TOKEN") or None,
        "ig_account_id": os.getenv("IG_ACCOUNT_ID") or None,
        "pexels_api_key": os.getenv("PEXELS_API_KEY") or None,
        "storage_provider": os.getenv("STORAGE_PROVIDER") or None,
        "storage_endpoint": os.getenv("STORAGE_ENDPOINT") or None,
        "storage_region": os.getenv("STORAGE_REGION") or "auto",
        "storage_access_key_id": os.getenv("STORAGE_ACCESS_KEY_ID") or None,
        "storage_secret_access_key": os.getenv("STORAGE_SECRET_ACCESS_KEY")
        or None,
        "storage_bucket": os.getenv("STORAGE_BUCKET") or None,
        "storage_public_base": os.getenv("STORAGE_PUBLIC_BASE") or None,
    }

    try:
        return Settings(**payload)
    except ValidationError as e:
        # Reformat pydantic error into a single readable block for the CLI.
        lines = ["config.yaml is invalid:"]
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            lines.append(f"  - {loc}: {err['msg']}")
        raise RuntimeError("\n".join(lines)) from e
