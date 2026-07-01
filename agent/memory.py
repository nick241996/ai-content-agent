"""
Semantic memory + dedup.

Uses sentence-transformers ("all-MiniLM-L6-v2", 384-dim) to embed posts and
trends, stored as float32 blobs in the `embeddings` SQLite table. Cosine
similarity is done in numpy — with normalized vectors it's just a dot product.

The SentenceTransformer is heavy (~90 MB) so it's lazy-loaded and cached on
this module — the first embed() call downloads it, every subsequent call reuses
the singleton.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
from pydantic import BaseModel

from .config import Settings
from .db import get_conn

_MODEL_NAME = "all-MiniLM-L6-v2"
_DIM = 384

# Module-level cache for the SentenceTransformer instance. First embed() call
# pays the download/load cost; every subsequent call reuses this.
_model = None  # type: ignore[var-annotated]


def _get_model():
    """Lazy singleton loader for the sentence-transformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_MODEL_NAME)
    return _model


class SimResult(BaseModel):
    """One row of a similarity lookup — the referenced post/trend id, its
    title (for human-readable output), and cosine similarity score in [-1, 1]."""

    ref_id: int
    title: str
    score: float


class Memory:
    """Semantic memory layer over the `embeddings` table.

    Instantiated with the app Settings so it knows which SQLite db to talk to.
    Embeddings are always L2-normalized on write, so cosine similarity reduces
    to a dot product at read time.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.db_path if hasattr(settings, "db_path") else None
        # Fall back to a common attribute name if db_path isn't directly on Settings.
        if self.db_path is None:
            # Try a few known shapes without assuming.
            for attr in ("database_path", "sqlite_path", "db"):
                if hasattr(settings, attr):
                    self.db_path = getattr(settings, attr)
                    break

    # ------------------------------------------------------------------ embed
    def embed(self, text: str | list[str]) -> np.ndarray:
        """Encode `text` into a normalized (N, 384) float32 array.

        A single string yields shape (1, 384); a list yields (len(list), 384).
        Empty inputs produce an empty (0, 384) array — never raises.
        """
        if isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)

        # Filter out empties but preserve caller's expectation of a 2-D result.
        texts = [t for t in texts if t and t.strip()]
        if not texts:
            return np.zeros((0, _DIM), dtype=np.float32)

        model = _get_model()
        vecs = model.encode(texts, normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        return vecs

    # ---------------------------------------------------------------- writers
    def remember_post(self, post_id: int, title: str, caption: str = "") -> None:
        """Embed a post's (title + caption) and store the vector."""
        text = (title + " " + (caption or "")).strip()
        if not text:
            return
        self._store(kind="post", ref_id=post_id, text=text)

    def remember_trend(self, trend_id: int, title: str) -> None:
        """Embed a trend title and store the vector."""
        if not title or not title.strip():
            return
        self._store(kind="trend", ref_id=trend_id, text=title)

    def _store(self, *, kind: str, ref_id: int, text: str) -> None:
        vec = self.embed(text)
        if vec.shape[0] == 0:
            return
        blob = vec[0].astype(np.float32).tobytes()
        with get_conn(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO embeddings (kind, ref_id, vector, dim, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    ref_id,
                    blob,
                    _DIM,
                    _MODEL_NAME,
                    datetime.utcnow().isoformat(),
                ),
            )
            conn.commit()

    # ---------------------------------------------------------------- readers
    def _load_post_embeddings(
        self, conn
    ) -> tuple[np.ndarray, list[int], dict[int, str]]:
        """Load all post embeddings + titles. Returns (matrix, ref_ids, id->title)."""
        rows = conn.execute(
            """
            SELECT e.ref_id, e.vector, e.dim, p.title
            FROM embeddings e
            LEFT JOIN posts p ON p.id = e.ref_id
            WHERE e.kind = 'post'
            """
        ).fetchall()
        if not rows:
            return np.zeros((0, _DIM), dtype=np.float32), [], {}

        vectors = []
        ref_ids: list[int] = []
        titles: dict[int, str] = {}
        for r in rows:
            dim = r["dim"]
            v = np.frombuffer(r["vector"], dtype=np.float32).reshape(dim)
            # Skip any mismatched-dim rows defensively.
            if dim != _DIM:
                continue
            vectors.append(v)
            ref_ids.append(int(r["ref_id"]))
            titles[int(r["ref_id"])] = r["title"] or ""
        if not vectors:
            return np.zeros((0, _DIM), dtype=np.float32), [], {}
        matrix = np.vstack(vectors).astype(np.float32)
        return matrix, ref_ids, titles

    def similar_posts(
        self,
        text: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[SimResult]:
        """Return up to `top_k` posts most cosine-similar to `text`.

        Returns [] on empty input or when no post embeddings exist yet.
        Results with score < `min_similarity` are filtered out.
        """
        if not text or not text.strip():
            return []

        with get_conn(self.db_path) as conn:
            matrix, ref_ids, titles = self._load_post_embeddings(conn)

        if matrix.shape[0] == 0:
            return []

        q = self.embed(text)
        if q.shape[0] == 0:
            return []
        q_vec = q[0]  # already normalized

        # Cosine sim = dot product (both sides are L2-normalized).
        sims = matrix @ q_vec  # shape (N,)

        # Rank descending, take top_k above threshold.
        order = np.argsort(-sims)
        results: list[SimResult] = []
        for idx in order:
            score = float(sims[idx])
            if score < min_similarity:
                break  # sorted descending — nothing further will qualify
            ref_id = ref_ids[idx]
            results.append(
                SimResult(
                    ref_id=ref_id,
                    title=titles.get(ref_id, ""),
                    score=score,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def is_duplicate(
        self, text: str, threshold: float = 0.82
    ) -> tuple[bool, list[SimResult]]:
        """Check whether `text` is a near-duplicate of any stored post.

        Returns (is_dup, top_matches) — top_matches is the top-5 by score
        regardless of the duplicate verdict, so callers can show context.
        """
        if not text or not text.strip():
            return False, []
        top = self.similar_posts(text, top_k=5, min_similarity=0.0)
        if not top:
            return False, []
        is_dup = top[0].score >= threshold
        return is_dup, top


__all__ = ["Memory", "SimResult"]
