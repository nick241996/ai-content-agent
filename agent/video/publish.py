"""
Reel publisher — moves an Airtable row to "Ready to Review" and reports next steps.

Design contract:
- If the mp4 doesn't exist, return a well-formed dict and do NOT touch Airtable.
- The Airtable status update is best-effort (update_row_status never raises anyway).
- next_steps depends on music_mode: hybrid = manual post + trending audio in-app;
  anything else = ready for a future auto-post adapter (Phase D).
- Phase D: optional post_to_ig kwarg triggers the IG Graph adapter. IG failures
  are logged and returned in the result dict — they never crash the publisher.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..airtable_client import get_airtable_row, update_row_status
from ..config import Settings
from .instagram import InstagramResult, post_reel_to_instagram

logger = logging.getLogger(__name__)


def publish_reel(
    settings: Settings,
    *,
    record_id: str,
    mp4_path: Path,
    music_mode: str,
    post_to_ig: bool = False,
) -> dict:
    """Publish a rendered reel — flip Airtable status and return a summary dict."""
    mp4_path = Path(mp4_path)

    if not mp4_path.exists():
        logger.warning(
            "publish_reel: mp4 missing at %s (record_id=%s)", mp4_path, record_id
        )
        return {
            "status": "mp4_missing",
            "next_steps": "Render failed; nothing to publish.",
            "mp4_size_kb": 0,
        }

    # Best-effort status flip. update_row_status swallows its own errors.
    try:
        update_row_status(settings, record_id, new_status="Ready to Review")
    except Exception as e:  # noqa: BLE001 - defensive; never crash the publisher
        logger.warning(
            "publish_reel: Airtable status update raised unexpectedly: %r", e
        )

    size_kb = mp4_path.stat().st_size // 1024

    if music_mode == "hybrid":
        next_steps = (
            "Airtable row moved to Ready to Review. Post from your phone and "
            "add trending audio in-app before publishing."
        )
    else:
        next_steps = (
            "Ready for auto-post — Phase D IG Graph adapter can pick this up."
        )

    result: dict = {
        "status": "ready_to_review",
        "next_steps": next_steps,
        "mp4_size_kb": int(size_kb),
    }

    if post_to_ig:
        ig_result = _try_post_to_ig(settings, record_id=record_id, mp4_path=mp4_path)
        result["instagram"] = ig_result.model_dump()

    return result


def _try_post_to_ig(
    settings: Settings, *, record_id: str, mp4_path: Path
) -> InstagramResult:
    """Wrap the IG adapter so any failure becomes a structured result, never a raise."""
    caption = ""
    try:
        row = get_airtable_row(settings, record_id)
        caption = row.caption or ""
    except Exception as e:  # noqa: BLE001 - Airtable lookup is best-effort
        logger.warning(
            "publish_reel: Airtable caption lookup failed for %s: %r — "
            "posting with empty caption",
            record_id,
            e,
        )

    try:
        return post_reel_to_instagram(
            settings,
            mp4_path=mp4_path,
            caption=caption,
            record_id=record_id,
        )
    except Exception as e:  # noqa: BLE001 - IG must never crash publish
        logger.warning("publish_reel: IG adapter raised unexpectedly: %r", e)
        return InstagramResult(
            enabled=False, posted=False, error=f"adapter_raised: {e!r}"
        )
