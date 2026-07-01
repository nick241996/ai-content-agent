"""Posts persistence + retention-loop helpers.

Write-only API to the posts table. After insert, the post's title+caption is
embedded into the Memory store so future ideation dedupes against shipped work.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .config import Settings
from .db import get_conn
from .memory import Memory


def log_post(
    settings: Settings,
    *,
    title: str,
    caption: str = "",
    hashtags: list[str] | None = None,
    format: str | None = None,
    ig_url: str | None = None,
    views: int | None = None,
    likes: int | None = None,
    comments: int | None = None,
    saves: int | None = None,
    shares: int | None = None,
    retention_samples: list[float] | None = None,
    posted_at: str | None = None,
) -> int:
    """Insert a shipped post + embed it into semantic memory. Returns row id."""
    when = posted_at or datetime.now(timezone.utc).isoformat()
    hashtags_json = json.dumps(hashtags) if hashtags is not None else None
    retention_json = (
        json.dumps(retention_samples) if retention_samples is not None else None
    )

    with get_conn(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO posts (
                posted_at, title, caption, hashtags, format, ig_url,
                views, likes, comments, saves, shares, retention_json, meta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                when,
                title,
                caption or None,
                hashtags_json,
                format,
                ig_url,
                views,
                likes,
                comments,
                saves,
                shares,
                retention_json,
                None,
            ),
        )
        row_id = int(cur.lastrowid)
        conn.commit()

    try:
        Memory(settings).remember_post(row_id, title, caption or "")
    except Exception:
        # Memory embedding is best-effort; the row is already persisted.
        pass

    return row_id


def list_recent_posts(settings: Settings, limit: int = 20) -> list[dict]:
    """Return most recently posted rows as dicts, newest first."""
    with get_conn(settings.db_path) as conn:
        conn.row_factory = __import__("sqlite3").Row
        rows = conn.execute(
            """
            SELECT id, posted_at, title, caption, hashtags, format, ig_url,
                   views, likes, comments, saves, shares, retention_json
            FROM posts
            ORDER BY datetime(posted_at) DESC, id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

    out: list[dict] = []
    for r in rows:
        d = dict(r)
        if d.get("hashtags"):
            try:
                d["hashtags"] = json.loads(d["hashtags"])
            except Exception:
                pass
        if d.get("retention_json"):
            try:
                d["retention_samples"] = json.loads(d["retention_json"])
            except Exception:
                d["retention_samples"] = None
        else:
            d["retention_samples"] = None
        out.append(d)
    return out
