"""
SQLite storage. Two roles:
  1. Persistent memory (trends captured, posts published, embeddings) — survives across runs.
  2. Audit trail — every scored trend keeps its sub-scores + rationale so we can
     ask "why did this rank so high last Tuesday" later.

Design:
  - One connection factory (get_conn), not a global — so tests can point at :memory:.
  - Schema versioning via user_version pragma so future migrations are safe.
  - Idempotent inserts (INSERT OR IGNORE by natural key) — running research
    twice in the same hour must not double-count a signal.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .models import TrendSignal

SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trends (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    natural_key    TEXT    NOT NULL UNIQUE,
    source         TEXT    NOT NULL,
    title          TEXT    NOT NULL,
    url            TEXT,
    raw_score      REAL    NOT NULL DEFAULT 0,
    velocity       REAL    NOT NULL DEFAULT 0,
    age_hours      REAL    NOT NULL DEFAULT 0,
    keywords       TEXT,      -- JSON array
    geo            TEXT,      -- JSON array
    captured_at    TEXT    NOT NULL,
    meta           TEXT       -- JSON object
);
CREATE INDEX IF NOT EXISTS idx_trends_source_captured
    ON trends (source, captured_at);
CREATE INDEX IF NOT EXISTS idx_trends_captured
    ON trends (captured_at);

CREATE TABLE IF NOT EXISTS scored_trends (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    trend_id       INTEGER NOT NULL REFERENCES trends(id) ON DELETE CASCADE,
    reel_score     REAL    NOT NULL,
    sub_scores     TEXT    NOT NULL,           -- JSON
    saturation     REAL    NOT NULL DEFAULT 0,
    time_decay     REAL    NOT NULL DEFAULT 1,
    rationale      TEXT,
    scored_at      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scored_trends_scored_at
    ON scored_trends (scored_at);

-- Everything I've actually posted. Semantic dedup (Phase 2) reads this.
CREATE TABLE IF NOT EXISTS posts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    posted_at      TEXT    NOT NULL,
    title          TEXT    NOT NULL,
    caption        TEXT,
    hashtags       TEXT,                       -- JSON array
    format         TEXT,
    ig_url         TEXT,
    views          INTEGER,
    likes          INTEGER,
    comments       INTEGER,
    saves          INTEGER,
    shares         INTEGER,
    retention_json TEXT,                       -- JSON of drop-off samples
    meta           TEXT                        -- JSON
);

-- Local embeddings for semantic dedup (Phase 2 fills these).
CREATE TABLE IF NOT EXISTS embeddings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kind           TEXT    NOT NULL,           -- 'post' | 'idea' | 'trend'
    ref_id         INTEGER NOT NULL,           -- FK depending on kind
    vector         BLOB    NOT NULL,
    dim            INTEGER NOT NULL,
    model          TEXT    NOT NULL,
    created_at     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_kind ON embeddings (kind);

-- Every LLM call — for cost auditing.
CREATE TABLE IF NOT EXISTS llm_calls (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    called_at      TEXT    NOT NULL,
    model          TEXT    NOT NULL,
    task           TEXT    NOT NULL,            -- 'dedup' | 'score' | 'ideate' | ...
    input_tokens   INTEGER NOT NULL,
    output_tokens  INTEGER NOT NULL,
    est_cost_usd   REAL    NOT NULL DEFAULT 0
);
"""


def _ensure_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(_SCHEMA_SQL)
    current = cur.execute("PRAGMA user_version;").fetchone()[0]
    if current < SCHEMA_VERSION:
        cur.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
    conn.commit()


@contextmanager
def get_conn(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """
    Yield a SQLite connection with foreign keys + WAL enabled. WAL trades a tiny
    disk-space cost for real concurrent reads while a write is in flight — the
    scheduler + CLI can run at the same time without locking each other out.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.row_factory = sqlite3.Row
        _ensure_schema(conn)
        yield conn
    finally:
        conn.close()


def upsert_trends(
    conn: sqlite3.Connection, signals: list[TrendSignal]
) -> tuple[int, int]:
    """
    Insert a batch of TrendSignals, ignoring rows whose natural_key already exists
    (same source + URL within the day). Returns (inserted, ignored).
    """
    inserted = 0
    ignored = 0
    for s in signals:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO trends
                (natural_key, source, title, url, raw_score, velocity,
                 age_hours, keywords, geo, captured_at, meta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s.natural_key(),
                s.source,
                s.title,
                s.url,
                s.raw_score,
                s.velocity,
                s.age_hours,
                json.dumps(s.keywords),
                json.dumps(s.geo),
                s.captured_at.isoformat(),
                json.dumps(s.meta),
            ),
        )
        if cur.rowcount == 1:
            inserted += 1
        else:
            ignored += 1
    conn.commit()
    return inserted, ignored


def recent_trends(
    conn: sqlite3.Connection, since_iso: str, limit: int = 200
) -> list[dict]:
    """Return trends captured on or after `since_iso`, newest first."""
    rows = conn.execute(
        """
        SELECT id, natural_key, source, title, url, raw_score, velocity,
               age_hours, keywords, geo, captured_at, meta
        FROM trends
        WHERE captured_at >= ?
        ORDER BY captured_at DESC
        LIMIT ?
        """,
        (since_iso, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def count_trends(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM trends").fetchone()[0]


def log_llm_call(
    conn: sqlite3.Connection,
    *,
    model: str,
    task: str,
    input_tokens: int,
    output_tokens: int,
    est_cost_usd: float,
) -> None:
    conn.execute(
        """
        INSERT INTO llm_calls
            (called_at, model, task, input_tokens, output_tokens, est_cost_usd)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.utcnow().isoformat(),
            model,
            task,
            input_tokens,
            output_tokens,
            est_cost_usd,
        ),
    )
    conn.commit()
