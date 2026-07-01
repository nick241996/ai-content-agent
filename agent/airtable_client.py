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


# ---------------------------------------------------------------------------
# Phase A: Reel Generator support — read one row + best-effort status updates.
# ---------------------------------------------------------------------------


class AirtableConfigError(RuntimeError):
    """Raised when required Airtable credentials are missing."""


class AirtableNotFound(RuntimeError):
    """Raised when a requested Airtable record does not exist."""


class AirtableRow(BaseModel):
    record_id: str
    name: str
    status: str
    format: str
    winning_hook: str
    caption: str
    hashtags: str
    reel_score: float
    brand_safety: str
    source_url: str
    date: str


def _record_endpoint(base_id: str, table_name: str, record_id: str) -> str:
    return (
        f"https://api.airtable.com/v0/{base_id}/"
        f"{_url_quote(table_name, safe='')}/{_url_quote(record_id, safe='')}"
    )


def _select_option_name(value: Any) -> str:
    """Airtable single-select fields may serialize as {'name': '...'} or a bare str."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return str(value.get("name") or "")
    return str(value)


def _as_float(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def get_airtable_row(settings: Settings, record_id: str) -> AirtableRow:
    """Fetch a single Content Pipeline row by record id.

    Raises:
        AirtableConfigError: creds missing.
        AirtableNotFound: record does not exist (HTTP 404).
    """
    api_key = settings.airtable_api_key
    base_id = settings.airtable_base_id
    table_name = settings.airtable_table_name

    if not api_key or not base_id:
        raise AirtableConfigError(
            "Airtable credentials missing (airtable_api_key / airtable_base_id)"
        )

    url = _record_endpoint(base_id, table_name, record_id)
    headers = {"Authorization": f"Bearer {api_key}"}

    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, headers=headers)

    if resp.status_code == 404:
        logger.warning("Airtable record %s not found", record_id)
        raise AirtableNotFound(f"Airtable record not found: {record_id}")
    if resp.status_code >= 400:
        preview = (resp.text or "")[:300]
        logger.warning(
            "Airtable GET %s failed: %s %s", record_id, resp.status_code, preview
        )
        resp.raise_for_status()

    payload = resp.json()
    fields: dict[str, Any] = payload.get("fields") or {}

    row = AirtableRow(
        record_id=payload.get("id", record_id),
        name=str(fields.get("Name") or ""),
        status=_select_option_name(fields.get("Status")),
        format=_select_option_name(fields.get("Format")),
        winning_hook=str(fields.get("Winning Hook") or ""),
        caption=str(fields.get("Caption") or ""),
        hashtags=str(fields.get("Hashtags") or ""),
        reel_score=_as_float(fields.get("Reel Score")),
        brand_safety=_select_option_name(fields.get("Brand Safety"))
        or str(fields.get("Brand Safety") or ""),
        source_url=str(fields.get("Source URL") or ""),
        date=str(fields.get("Date") or ""),
    )
    logger.info("Airtable GET %s ok (status=%s)", record_id, row.status)
    return row


def list_approved_rows(settings: Settings) -> list[AirtableRow]:
    """List Content Pipeline rows with Status == "Approved" (up to 100).

    Raises:
        AirtableConfigError: creds missing.
    """
    api_key = settings.airtable_api_key
    base_id = settings.airtable_base_id
    table_name = settings.airtable_table_name

    if not api_key or not base_id:
        raise AirtableConfigError(
            "Airtable credentials missing (airtable_api_key / airtable_base_id)"
        )

    url = _endpoint(base_id, table_name)
    headers = {"Authorization": f"Bearer {api_key}"}
    params = {
        "filterByFormula": '({Status}="Approved")',
        "maxRecords": 100,
    }

    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, headers=headers, params=params)

    if resp.status_code >= 400:
        preview = (resp.text or "")[:300]
        logger.warning(
            "Airtable list_approved_rows failed: %s %s", resp.status_code, preview
        )
        resp.raise_for_status()

    payload = resp.json() or {}
    records = payload.get("records") or []
    rows: list[AirtableRow] = []
    for rec in records:
        fields: dict[str, Any] = rec.get("fields") or {}
        rows.append(
            AirtableRow(
                record_id=rec.get("id", ""),
                name=str(fields.get("Name") or ""),
                status=_select_option_name(fields.get("Status")),
                format=_select_option_name(fields.get("Format")),
                winning_hook=str(fields.get("Winning Hook") or ""),
                caption=str(fields.get("Caption") or ""),
                hashtags=str(fields.get("Hashtags") or ""),
                reel_score=_as_float(fields.get("Reel Score")),
                brand_safety=_select_option_name(fields.get("Brand Safety"))
                or str(fields.get("Brand Safety") or ""),
                source_url=str(fields.get("Source URL") or ""),
                date=str(fields.get("Date") or ""),
            )
        )
    logger.info("Airtable list_approved_rows -> %d row(s)", len(rows))
    return rows


def update_row_status(
    settings: Settings, record_id: str, *, new_status: str
) -> None:
    """Best-effort PATCH of the Status field. Never raises."""
    api_key = settings.airtable_api_key
    base_id = settings.airtable_base_id
    table_name = settings.airtable_table_name

    if not api_key or not base_id:
        logger.warning(
            "Airtable status update skipped for %s: creds missing", record_id
        )
        return

    url = _record_endpoint(base_id, table_name, record_id)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {"fields": {"Status": new_status}, "typecast": True}

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.patch(url, headers=headers, json=body)
        if resp.status_code >= 400:
            preview = (resp.text or "")[:300]
            logger.warning(
                "Airtable PATCH %s -> %s failed: %s %s",
                record_id,
                new_status,
                resp.status_code,
                preview,
            )
            return
        logger.info("Airtable PATCH %s Status=%s ok", record_id, new_status)
    except httpx.HTTPError as e:
        logger.warning("Airtable PATCH %s network error: %r", record_id, e)
    except Exception as e:  # noqa: BLE001 - best-effort; never crash caller
        logger.warning("Airtable PATCH %s unexpected error: %r", record_id, e)
