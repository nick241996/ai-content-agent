"""
Visual asset fetcher — one asset per scene.

Two lanes:
- LANE A (Pexels): portrait video b-roll matched to scene.visual_query.
- LANE B (fallback): 1080x1920 brand-palette solid PNG, one per scene.

Cached per record_id so re-runs never re-download. Every network path is wrapped
so a single-scene failure downgrades that scene to fallback rather than crashing
the whole render.
"""

from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path

import httpx
from PIL import Image
from pydantic import BaseModel

from ..config import Settings
from .scene_split import Scene

log = logging.getLogger(__name__)


# ─── Model ────────────────────────────────────────────────────────────────────


class VisualAsset(BaseModel):
    scene: int
    path: Path
    kind: str  # "pexels_video" | "pexels_still" | "fallback_solid" | "screen_recording"
    duration_sec: float


# ─── Constants ────────────────────────────────────────────────────────────────

_PEXELS_VIDEO_URL = "https://api.pexels.com/videos/search"
_TARGET_W, _TARGET_H = 1080, 1920

# Deep navy / navy / gold rotation.
_BRAND_PALETTE: list[tuple[int, int, int]] = [
    (11, 26, 46),
    (30, 58, 95),
    (246, 185, 53),
    (30, 58, 95),
    (11, 26, 46),
    (246, 185, 53),
]


# ─── Fallback lane ────────────────────────────────────────────────────────────


def _make_fallback(
    scene_idx: int,
    out_dir: Path,
    duration_sec: float,
) -> VisualAsset:
    """Generate a 1080x1920 solid-color PNG for one scene (idempotent)."""
    color = _BRAND_PALETTE[(scene_idx - 1) % len(_BRAND_PALETTE)]
    path = out_dir / f"scene_{scene_idx}_fallback.png"
    if not path.exists():
        img = Image.new("RGB", (_TARGET_W, _TARGET_H), color)
        img.save(path, format="PNG")
        log.info(
            "visuals: scene %d — fallback solid %s saved (%s)",
            scene_idx,
            color,
            path.name,
        )
    else:
        log.info("visuals: scene %d — fallback solid cached (%s)", scene_idx, path.name)
    return VisualAsset(
        scene=scene_idx,
        path=path,
        kind="fallback_solid",
        duration_sec=duration_sec,
    )


# ─── Pexels lane ──────────────────────────────────────────────────────────────


def _pick_portrait_file(video_entry: dict) -> dict | None:
    """From a Pexels video entry, pick the mp4 file closest to 1080x1920 (portrait)."""
    files = video_entry.get("video_files") or []
    portrait = [f for f in files if (f.get("height") or 0) > (f.get("width") or 0)]
    if not portrait:
        return None

    def _score(f: dict) -> tuple[int, int]:
        w = f.get("width") or 0
        h = f.get("height") or 0
        dist = abs(w - _TARGET_W) + abs(h - _TARGET_H)
        # Prefer mp4 (lower type_rank sorts first).
        type_rank = 0 if (f.get("file_type") or "").lower() == "video/mp4" else 1
        return (type_rank, dist)

    portrait.sort(key=_score)
    return portrait[0]


def _search_pexels(
    client: httpx.Client,
    api_key: str,
    query: str,
) -> dict | None:
    """Search Pexels videos; return the first portrait entry or None. Handles one 429 retry."""
    headers = {"Authorization": api_key}
    params = {"query": query, "orientation": "portrait", "per_page": 5}

    for attempt in (1, 2):
        try:
            r = client.get(
                _PEXELS_VIDEO_URL,
                headers=headers,
                params=params,
                timeout=15.0,
            )
        except httpx.HTTPError as e:
            log.warning("visuals: Pexels search error for %r: %s", query, e)
            return None

        if r.status_code == 429 and attempt == 1:
            log.warning("visuals: Pexels 429 for %r — retrying in 2s", query)
            time.sleep(2)
            continue
        if r.status_code != 200:
            log.warning(
                "visuals: Pexels non-200 (%d) for %r", r.status_code, query
            )
            return None

        try:
            payload = r.json()
        except ValueError:
            log.warning("visuals: Pexels non-JSON response for %r", query)
            return None

        for entry in payload.get("videos") or []:
            if _pick_portrait_file(entry) is not None:
                return entry
        return None

    return None


def _download(
    client: httpx.Client,
    url: str,
    dest: Path,
) -> bool:
    """Stream-download a URL to dest. Return True on success."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with client.stream("GET", url, timeout=60.0) as r:
            if r.status_code != 200:
                log.warning("visuals: download non-200 (%d) for %s", r.status_code, url)
                return False
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(chunk_size=1 << 16):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dest)
        return True
    except httpx.HTTPError as e:
        log.warning("visuals: download error for %s: %s", url, e)
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


def _fetch_pexels_scene(
    client: httpx.Client,
    api_key: str,
    scene: Scene,
    out_dir: Path,
    duration_sec: float,
) -> VisualAsset | None:
    """Try to fetch one Pexels video for a scene. Returns None on any failure."""
    dest = out_dir / f"scene_{scene.scene}.mp4"

    if dest.exists() and dest.stat().st_size > 0:
        log.info(
            "visuals: scene %d — Pexels video cached (%s)", scene.scene, dest.name
        )
        return VisualAsset(
            scene=scene.scene,
            path=dest,
            kind="pexels_video",
            duration_sec=duration_sec,
        )

    entry = _search_pexels(client, api_key, scene.visual_query)
    if entry is None:
        log.info(
            "visuals: scene %d — no Pexels portrait match for %r",
            scene.scene,
            scene.visual_query,
        )
        return None

    file_pick = _pick_portrait_file(entry)
    if file_pick is None:
        return None

    link = file_pick.get("link")
    if not link:
        return None

    if not _download(client, link, dest):
        return None

    log.info(
        "visuals: scene %d — Pexels video WON for %r (%dx%d)",
        scene.scene,
        scene.visual_query,
        file_pick.get("width") or 0,
        file_pick.get("height") or 0,
    )
    return VisualAsset(
        scene=scene.scene,
        path=dest,
        kind="pexels_video",
        duration_sec=duration_sec,
    )


# ─── Screen-recording lane ────────────────────────────────────────────────────


def _natural_sort_key(p: Path) -> tuple:
    """Numeric-friendly sort: 01.mp4, 2.mp4, 10.mp4 all order correctly."""
    parts = re.split(r"(\d+)", p.name.lower())
    return tuple(int(x) if x.isdigit() else x for x in parts)


def _collect_screen_clips(settings: Settings, record_id: str) -> list[Path]:
    """Return sorted list of .mp4 files in input_clips/<record_id>/, or []."""
    folder = settings.project_root / "input_clips" / record_id
    if not folder.is_dir():
        return []
    clips = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
    clips.sort(key=_natural_sort_key)
    return clips


def _stage_screen_clip(
    src: Path,
    scene_idx: int,
    out_dir: Path,
    duration_sec: float,
) -> VisualAsset:
    """Copy source .mp4 into cache as screen_<N>.mp4 (idempotent)."""
    dest = out_dir / f"screen_{scene_idx}.mp4"
    if not (dest.exists() and dest.stat().st_size > 0):
        try:
            shutil.copy2(src, dest)
            log.info(
                "visuals: scene %d — screen recording staged from %s",
                scene_idx,
                src.name,
            )
        except OSError as e:
            log.warning(
                "visuals: scene %d — failed to stage %s: %s", scene_idx, src.name, e
            )
            raise
    else:
        log.info(
            "visuals: scene %d — screen recording cached (%s)", scene_idx, dest.name
        )
    return VisualAsset(
        scene=scene_idx,
        path=dest,
        kind="screen_recording",
        duration_sec=duration_sec,
    )


# ─── Public API ───────────────────────────────────────────────────────────────


def fetch_visuals(
    settings: Settings,
    scenes: list[Scene],
    record_id: str,
    voice_durations: list[float],
) -> list[VisualAsset]:
    """
    Return one VisualAsset per scene. Never raises: any per-scene failure
    downgrades to the fallback solid.
    """
    if len(voice_durations) != len(scenes):
        raise ValueError(
            f"voice_durations length ({len(voice_durations)}) "
            f"!= scenes length ({len(scenes)})"
        )

    out_dir = settings.data_dir / "cache" / "pexels" / record_id
    out_dir.mkdir(parents=True, exist_ok=True)

    lane = settings.video.visual_lane

    # Lane 1: screen_recording (folder-driven, highest priority).
    screen_clips = _collect_screen_clips(settings, record_id)

    if lane == "screen_recording" and not screen_clips:
        log.warning(
            "visuals: screen_recording lane selected but no clips found in "
            "input_clips/%s/ — falling back to Pexels",
            record_id,
        )

    use_pexels = bool(settings.pexels_api_key) and lane != "fallback"
    # When lane == "screen_recording" we still allow Pexels fallback for uncovered scenes.

    if screen_clips:
        log.info(
            "visuals: screen_recording lane — found %d clip(s) in input_clips/%s/",
            len(screen_clips),
            record_id,
        )

    assets: list[VisualAsset] = []
    client: httpx.Client | None = None
    try:
        for i, scene in enumerate(scenes):
            dur = voice_durations[i]
            asset: VisualAsset | None = None

            # Lane 1: screen recording for this scene index.
            if i < len(screen_clips):
                try:
                    asset = _stage_screen_clip(
                        screen_clips[i], scene.scene, out_dir, dur
                    )
                except Exception as e:  # noqa: BLE001
                    log.warning(
                        "visuals: scene %d — screen recording failed: %s",
                        scene.scene,
                        e,
                    )
                    asset = None

            # Lane 2: Pexels.
            if asset is None and use_pexels:
                if client is None:
                    client = httpx.Client()
                try:
                    asset = _fetch_pexels_scene(
                        client,
                        settings.pexels_api_key,  # type: ignore[arg-type]
                        scene,
                        out_dir,
                        dur,
                    )
                except Exception as e:  # noqa: BLE001 — never crash the render
                    log.warning(
                        "visuals: scene %d — unexpected Pexels error: %s",
                        scene.scene,
                        e,
                    )
                    asset = None

            # Lane 3: fallback solid.
            if asset is None:
                asset = _make_fallback(scene.scene, out_dir, dur)
            assets.append(asset)
    finally:
        if client is not None:
            client.close()

    return assets


__all__ = ["VisualAsset", "fetch_visuals"]
