"""
S3-compatible object storage adapter.

Uploads finished MP4 reels to a public bucket so the Instagram Graph API
(which requires a publicly reachable video URL) can pull them for publishing.

Supports four providers behind the same S3 API — the only differences are
the endpoint URL and, for R2, the ACL quirk (R2 rejects `public-read` ACLs
because visibility is controlled at the bucket level, not per-object):

  - r2    Cloudflare R2 (recommended: 10GB free tier, zero egress fees)
  - s3    AWS S3
  - b2    Backblaze B2 (S3 interop endpoint)
  - minio Self-hosted MinIO

Behavior is deliberately gentle — if any credential is missing, the adapter
returns `enabled=False` and the caller continues without a public URL.
Failures inside a real upload attempt are caught and returned as an `error`
string; this module never raises to the pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel

from ..config import Settings

log = logging.getLogger(__name__)


class UploadResult(BaseModel):
    enabled: bool
    public_url: str | None = None
    provider: str | None = None
    bucket: str | None = None
    key: str | None = None
    error: str | None = None


_REQUIRED_FIELDS = (
    "storage_provider",
    "storage_endpoint",
    "storage_access_key_id",
    "storage_secret_access_key",
    "storage_bucket",
)


def _derive_public_url(settings: Settings, key: str) -> str | None:
    """Build the public URL for a freshly-uploaded key."""
    if settings.storage_public_base:
        return f"{settings.storage_public_base.rstrip('/')}/{key}"

    provider = (settings.storage_provider or "").lower()
    bucket = settings.storage_bucket
    endpoint = (settings.storage_endpoint or "").rstrip("/")

    if provider == "s3":
        region = settings.storage_region or "us-east-1"
        return f"https://{bucket}.s3.{region}.amazonaws.com/{key}"
    if provider == "r2":
        # Fallback only — works only if the bucket is public.
        return f"{endpoint}/{bucket}/{key}"
    if provider == "b2":
        return f"{endpoint}/file/{bucket}/{key}"
    if provider == "minio":
        return f"{endpoint}/{bucket}/{key}"
    return None


def upload_mp4(
    settings: Settings,
    mp4_path: Path,
    *,
    record_id: str,
) -> UploadResult:
    """Upload a rendered MP4 to the configured S3-compatible bucket.

    Returns an `UploadResult` describing what happened. Never raises.
    """
    # Guard: any missing credential disables the adapter cleanly.
    missing = [f for f in _REQUIRED_FIELDS if not getattr(settings, f, None)]
    if missing:
        log.info(
            "Storage upload disabled — set STORAGE_* env vars to enable "
            "(missing: %s)",
            ", ".join(missing),
        )
        return UploadResult(enabled=False)

    provider = (settings.storage_provider or "").lower()
    bucket = settings.storage_bucket
    key = f"reels/{record_id}.mp4"

    try:
        import boto3
        from botocore.client import Config as BotoConfig
        from botocore.exceptions import ClientError
    except ImportError as e:
        return UploadResult(
            enabled=True,
            provider=provider,
            bucket=bucket,
            key=key,
            error=f"boto3 not installed: {e}",
        )

    try:
        client = boto3.client(
            "s3",
            endpoint_url=settings.storage_endpoint,
            region_name=settings.storage_region or "auto",
            aws_access_key_id=settings.storage_access_key_id,
            aws_secret_access_key=settings.storage_secret_access_key,
            config=BotoConfig(signature_version="s3v4"),
        )

        extra_args: dict[str, str] = {"ContentType": "video/mp4"}
        # AWS S3 supports per-object ACLs; R2 rejects them with 400 InvalidRequest.
        # We try ACL first (works for S3/B2/MinIO), then retry without on failure.
        if provider != "r2":
            extra_args["ACL"] = "public-read"

        try:
            client.upload_file(
                Filename=str(mp4_path),
                Bucket=bucket,
                Key=key,
                ExtraArgs=extra_args,
            )
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            # R2 quirk: retry without ACL if we hit InvalidRequest / NotImplemented.
            if "ACL" in extra_args and code in {
                "InvalidRequest",
                "NotImplemented",
                "AccessControlListNotSupported",
            }:
                extra_args.pop("ACL", None)
                client.upload_file(
                    Filename=str(mp4_path),
                    Bucket=bucket,
                    Key=key,
                    ExtraArgs=extra_args,
                )
            else:
                raise

        public_url = _derive_public_url(settings, key)
        log.info(
            "Storage upload OK (provider=%s bucket=%s key=%s) -> %s",
            provider,
            bucket,
            key,
            public_url,
        )
        return UploadResult(
            enabled=True,
            public_url=public_url,
            provider=provider,
            bucket=bucket,
            key=key,
        )
    except Exception as e:  # noqa: BLE001 — pipeline-safe boundary
        msg = f"{type(e).__name__}: {e}".splitlines()[0]
        log.warning("Storage upload failed: %s", msg)
        return UploadResult(
            enabled=True,
            provider=provider,
            bucket=bucket,
            key=key,
            error=msg,
        )
