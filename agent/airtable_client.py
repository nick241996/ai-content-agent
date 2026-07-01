"""
Airtable Content Pipeline uploader.

Design contract:
- Missing creds  -> log INFO, return AirtableResult(enabled=False). Never raise.
- Bad creds (401/403/404) -> log WARNING, return without raising.
- Valid creds -> POST records in batches of 10 with typecast=true.

We use httpx directly (no pyairtable) to keep the dep surface small — the REST
shape we need is trivial and pinning a client library is more risk than reward.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote as _url_quote

import httpx
from pydantic import BaseModel, Field

from .config import Settings
from .models import ReelIdea

logger = logging.getLogger(__name__)

_AIRTABLE_BATCH_LIMIT = 10
_URL_RE = re.compile(r"https?://[^\s)>\]]+")
_WINNER_LETTER_RE = re.compile(r"\b([A-Z])\b")


class AirtableResult(BaseModel):
    enabled: bool
    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)


def _extract_winning_hook(idea: ReelIdea) -> str:
    """Pick the hook variant labeled by idea.predicted_winner ('A - reason' -> 'A')."""
    if not idea.hook_variants:
        return ""
    letter_match = _WINNER_LETTER_RE.search(idea.predicted_winner or "")
    if letter_match:
        want = letter_match.group(1)
        for hv in idea.hook_variants:
            if (hv.label or "").strip().upper() == want:
                return hv.text
    # Fallback: first variant.
    return idea.hook_variants[0].text


def _extract_source_url(trend_source: str) -> str | None:
    if not trend_source:
        return None
    m = _URL_RE.search(trend_source)
    return m.group(0) if m else None


def _idea_to_fields(idea: ReelIdea, date_iso: str, index: int) -> dict[str, Any]:
    winning_hook = _extract_winning_hook(idea)
    name = (winning_hook[:60].strip() if winning_hook else "") or f"Idea {index:02d}"
    fields: dict[str, Any] = {
        "Name": name,
        "Date": date_iso,
        "Format": idea.format,
        "Winning Hook": winning_hook,
        "Caption": idea.caption,
        "Hashtags": " ".join(idea.hashtags or []),
        "Reel Score": idea.reel_score,
        "Brand Safety": idea.brand_safety,
        "Status": "Draft",
    }
    src = _extract_source_url(idea.trend_source or "")
    if src:
        fields["Source URL"] = src
    return fields


def _endpoint(base_id: str, table_name: str) -> str:
    return f"https://api.airtable.com/v0/{base_id}/{_url_quote(table_name, safe='')}"


def push_ideas_to_airtable(
    settings: Settings,
    ideas: list[ReelIdea],
    *,
    date_iso: str,
) -> AirtableResult:
    """Push ideas to the configured Airtable Content Pipeline table.

    Returns an AirtableResult describing what happened. Never raises for
    credential/API problems — callers should treat Airtable as best-effort.
    """
    api_key = settings.airtable_api_key
    base_id = settings.airtable_base_id
    table_name = settings.airtable_table_name

    if not api_key or not base_id:
        logger.info("Airtable disabled - set creds in .env to enable")
        return AirtableResult(enabled=False)

    if not ideas:
        logger.info("Airtable: no ideas to push")
        return AirtableResult(enabled=True)

    url = _endpoint(base_id, table_name)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    result = AirtableResult(enabled=True)
    result.attempted = len(ideas)

    # Build records once, then batch.
    records = [
        {"fields": _idea_to_fields(idea, date_iso, i + 1)}
        for i, idea in enumerate(ideas)
    ]

    try:
        with httpx.Client(timeout=20.0) as client:
            for start in range(0, len(records), _AIRTABLE_BATCH_LIMIT):
                chunk = records[start : start + _AIRTABLE_BATCH_LIMIT]
                body = {"records": chunk, "typecast": True}
                logger.info(
                    "Airtable POST %s (%d records, batch %d)",
                    table_name,
                    len(chunk),
                    start // _AIRTABLE_BATCH_LIMIT + 1,
                )
                try:
                    resp = client.post(url, headers=headers, json=body)
                except httpx.HTTPError as e:
                    msg = f"Airtable network error: {e!r}"
                    logger.warning(msg)
                    result.failed += len(chunk)
                    result.errors.append(msg)
                    continue

                if resp.status_code in (401, 403, 404):
                    preview = (resp.text or "")[:300]
                    msg = (
                        f"Airtable auth/route error {resp.status_code}: {preview}"
                    )
                    logger.warning(msg)
                    # These are terminal for the whole run — stop hammering.
                    result.failed += len(records) - result.succeeded
                    result.errors.append(msg)
                    return result

                if resp.status_code >= 400:
                    preview = (resp.text or "")[:300]
                    msg = f"Airtable {resp.status_code}: {preview}"
                    logger.warning(msg)
                    result.failed += len(chunk)
                    result.errors.append(msg)
                    continue

                try:
                    created = resp.json().get("records", [])
                except ValueError:
                    created = []
                result.succeeded += len(created) if created else len(chunk)
                logger.info(
                    "Airtable created %d/%d in batch",
                    len(created) if created else len(chunk),
                    len(chunk),
                )
    except Exception as e:  # noqa: BLE001 - final safety net; never crash the run
        msg = f"Airtable unexpected error: {e!r}"
        logger.warning(msg)
        result.errors.append(msg)

    return result
