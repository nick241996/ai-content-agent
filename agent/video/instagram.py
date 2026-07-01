"""
Instagram Graph API auto-post adapter — completes the Reels publish flow.

Design contract:
- No-op gracefully when IG creds are missing (the common dev case). This path
  is PRESERVED verbatim from the previous version so tests keep passing.
- When IG creds AND storage creds are present, do the full flow:
    1) upload the MP4 to public HTTPS via storage adapter
    2) POST /media?media_type=REELS with the public video_url
    3) POLL GET /{creation_id}?fields=status_code until FINISHED (5s * 60 = 5min cap)
    4) POST /media_publish?creation_id=...
- Never raise. Every failure path returns a structured InstagramResult so the
  publish pipeline keeps going.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

from ..config import Settings
from .storage import upload_mp4

logger = logging.getLogger(__name__)

_GRAPH_API_BASE = "https://graph.facebook.com/v21.0"
_POLL_INTERVAL_SEC = 5
_POLL_MAX_ITERATIONS = 60  # 60 * 5s = 5 minutes
_HTTP_TIMEOUT = 30.0


class InstagramResult(BaseModel):
    enabled: bool
    posted: bool
    ig_media_id: str | None = None
    creation_id: str | None = None
    public_url: str | None = None
    error: str | None = None


def post_reel_to_instagram(
    settings: Settings,
    *,
    mp4_path: Path,
    caption: str,
    record_id: str,
    thumbnail_path: Path | None = None,
) -> InstagramResult:
    """Post a rendered reel to Instagram via the Graph API.

    Behaviour:
    - Missing IG creds → no-op, enabled=False.
    - IG creds present but no storage configured → enabled=True, posted=False,
      error="no_public_upload_configured".
    - Storage upload failed → enabled=True, posted=False,
      error=f"upload_failed: {...}".
    - Any HTTP / timeout / IG error → enabled=True, posted=False, error=...
    """
    if not settings.ig_graph_token or not settings.ig_account_id:
        logger.info(
            "Instagram auto-post disabled — set IG_GRAPH_TOKEN and "
            "IG_ACCOUNT_ID in .env to enable"
        )
        return InstagramResult(enabled=False, posted=False)

    # --- 1. Upload MP4 to public storage ---------------------------------
    try:
        upload = upload_mp4(settings, mp4_path, record_id=record_id)
    except Exception as e:  # noqa: BLE001 - storage must never crash IG flow
        logger.warning("IG post: storage.upload_mp4 raised: %r", e)
        return InstagramResult(
            enabled=True, posted=False, error=f"upload_raised: {e!r}"
        )

    if not getattr(upload, "enabled", False):
        logger.info(
            "IG post: storage adapter disabled — set storage creds in .env"
        )
        return InstagramResult(
            enabled=True, posted=False, error="no_public_upload_configured"
        )

    if getattr(upload, "error", None):
        logger.warning("IG post: storage upload failed: %s", upload.error)
        return InstagramResult(
            enabled=True, posted=False, error=f"upload_failed: {upload.error}"
        )

    public_url = getattr(upload, "public_url", None)
    if not public_url:
        logger.warning("IG post: storage upload returned no public_url")
        return InstagramResult(
            enabled=True,
            posted=False,
            error="upload_failed: missing public_url",
        )

    token = settings.ig_graph_token
    account_id = settings.ig_account_id
    base = f"{_GRAPH_API_BASE}/{account_id}"

    # --- 2. Create media container ---------------------------------------
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT) as client:
            create_params = {
                "media_type": "REELS",
                "video_url": public_url,
                "caption": caption,
                "share_to_feed": "true",
                "access_token": token,
            }
            r = client.post(f"{base}/media", params=create_params)
            r.raise_for_status()
            create_body = r.json()
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else "?"
        body = e.response.text[:200] if e.response is not None else ""
        logger.warning("IG post: /media failed http_%s: %s", status, body)
        return InstagramResult(
            enabled=True,
            posted=False,
            public_url=public_url,
            error=f"http_{status}: {body}",
        )
    except httpx.TimeoutException:
        logger.warning("IG post: /media timed out")
        return InstagramResult(
            enabled=True, posted=False, public_url=public_url, error="timeout"
        )
    except httpx.HTTPError as e:
        logger.warning("IG post: /media network error: %r", e)
        return InstagramResult(
            enabled=True,
            posted=False,
            public_url=public_url,
            error=f"network_error: {e!r}",
        )

    creation_id = create_body.get("id")
    if not creation_id:
        logger.warning("IG post: /media response missing id: %s", create_body)
        return InstagramResult(
            enabled=True,
            posted=False,
            public_url=public_url,
            error=f"missing_creation_id: {str(create_body)[:200]}",
        )

    # --- 3. Poll status until FINISHED / ERROR / timeout -----------------
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT) as client:
            status_code: str | None = None
            for _ in range(_POLL_MAX_ITERATIONS):
                time.sleep(_POLL_INTERVAL_SEC)
                sr = client.get(
                    f"{base}/{creation_id}",
                    params={
                        "fields": "status_code",
                        "access_token": token,
                    },
                )
                sr.raise_for_status()
                status_code = sr.json().get("status_code")
                logger.debug(
                    "IG post: creation_id=%s status_code=%s",
                    creation_id,
                    status_code,
                )
                if status_code == "FINISHED":
                    break
                if status_code == "ERROR":
                    return InstagramResult(
                        enabled=True,
                        posted=False,
                        creation_id=creation_id,
                        public_url=public_url,
                        error="ig_status_error",
                    )
            else:
                return InstagramResult(
                    enabled=True,
                    posted=False,
                    creation_id=creation_id,
                    public_url=public_url,
                    error=f"poll_timeout: last_status={status_code}",
                )
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else "?"
        body = e.response.text[:200] if e.response is not None else ""
        logger.warning("IG post: poll failed http_%s: %s", status, body)
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error=f"http_{status}: {body}",
        )
    except httpx.TimeoutException:
        logger.warning("IG post: poll timed out")
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error="timeout",
        )
    except httpx.HTTPError as e:
        logger.warning("IG post: poll network error: %r", e)
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error=f"network_error: {e!r}",
        )

    # --- 4. Publish the container ----------------------------------------
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT) as client:
            pr = client.post(
                f"{base}/media_publish",
                params={"creation_id": creation_id, "access_token": token},
            )
            pr.raise_for_status()
            publish_body = pr.json()
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else "?"
        body = e.response.text[:200] if e.response is not None else ""
        logger.warning("IG post: /media_publish failed http_%s: %s", status, body)
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error=f"http_{status}: {body}",
        )
    except httpx.TimeoutException:
        logger.warning("IG post: /media_publish timed out")
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error="timeout",
        )
    except httpx.HTTPError as e:
        logger.warning("IG post: /media_publish network error: %r", e)
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error=f"network_error: {e!r}",
        )

    ig_media_id = publish_body.get("id")
    if not ig_media_id:
        logger.warning(
            "IG post: /media_publish response missing id: %s", publish_body
        )
        return InstagramResult(
            enabled=True,
            posted=False,
            creation_id=creation_id,
            public_url=public_url,
            error=f"missing_media_id: {str(publish_body)[:200]}",
        )

    logger.info(
        "IG post: published record_id=%s ig_media_id=%s", record_id, ig_media_id
    )
    return InstagramResult(
        enabled=True,
        posted=True,
        ig_media_id=ig_media_id,
        creation_id=creation_id,
        public_url=public_url,
    )
