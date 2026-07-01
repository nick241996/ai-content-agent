"""
Single-row Reel generation pipeline.

Extracted from the `generate-reel` CLI so the batch command (`render-approved`)
and the single-row command share one implementation.

Design contract:
- Never raises. On any per-stage failure the traceback is logged at WARNING and
  a PipelineResult(ok=False, error=<one-line>) is returned.
- Progress is logged at INFO. No rich tables — presentation belongs to the CLI.
- On success the row Status is flipped to "Ready to Review" via publish_reel.
"""

from __future__ import annotations

import logging
import shutil
import traceback
from pathlib import Path

from pydantic import BaseModel

from ..airtable_client import (
    AirtableConfigError,
    AirtableNotFound,
    get_airtable_row,
)
from ..config import Settings

logger = logging.getLogger(__name__)

# Same fallback path the CLI used (winget install Gyan.FFmpeg).
_FFMPEG_FALLBACK = (
    "C:/Users/Nitin/AppData/Local/Microsoft/WinGet/Packages/"
    "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/"
    "ffmpeg-8.1.2-full_build/bin/ffmpeg.exe"
)


class PipelineResult(BaseModel):
    record_id: str
    name: str
    ok: bool
    mp4_path: Path | None = None
    mp4_size_kb: int = 0
    error: str | None = None

    model_config = {"arbitrary_types_allowed": True}


def _one_line(exc: BaseException) -> str:
    msg = str(exc).strip().splitlines()
    return (msg[0] if msg else exc.__class__.__name__)[:300]


def run_reel_pipeline(
    settings: Settings,
    *,
    record_id: str,
    total_sec: float = 28.0,
    out_dir: Path | None = None,
    post_to_ig: bool = False,
) -> PipelineResult:
    """Run the full Phase-A+B pipeline for a single Airtable row.

    Returns a PipelineResult. Never raises — a bad row must not kill a batch.
    """
    # Imports pulled in-function so this module is cheap to import for tests.
    from .captions import CaptionError, build_captions
    from .publish import publish_reel
    from .render import RenderError, render_reel, select_bgm_track
    from .scene_split import SceneError, split_into_scenes
    from .tts import TTSError, generate_voiceovers
    from .visuals import fetch_visuals

    # ---- Fetch row --------------------------------------------------------
    try:
        at_row = get_airtable_row(settings, record_id)
    except AirtableConfigError as e:
        logger.warning("pipeline[%s] airtable config error: %s", record_id, e)
        return PipelineResult(
            record_id=record_id, name="", ok=False, error=f"airtable config: {e}"
        )
    except AirtableNotFound as e:
        logger.warning("pipeline[%s] not found: %s", record_id, e)
        return PipelineResult(
            record_id=record_id, name="", ok=False, error=f"not found: {e}"
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] fetch failed:\n%s", record_id, traceback.format_exc())
        return PipelineResult(
            record_id=record_id, name="", ok=False, error=f"fetch: {_one_line(e)}"
        )

    name = at_row.name or ""
    logger.info(
        "pipeline[%s] start (name=%r status=%s format=%s)",
        at_row.record_id, name, at_row.status, at_row.format,
    )

    if out_dir is None:
        out_dir = settings.project_root / "output" / at_row.record_id
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning("pipeline[%s] out_dir failed: %s", at_row.record_id, e)
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"out_dir: {_one_line(e)}",
        )

    # ---- Scene split ------------------------------------------------------
    try:
        scenes = split_into_scenes(
            settings,
            winning_hook=at_row.winning_hook,
            caption=at_row.caption,
            format=at_row.format,
            total_target_sec=total_sec,
        )
    except SceneError as e:
        logger.warning("pipeline[%s] scene split failed:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"scene split: {_one_line(e)}",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] scene split crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"scene split: {_one_line(e)}",
        )
    logger.info("pipeline[%s] scenes=%d", at_row.record_id, len(scenes))

    # ---- TTS --------------------------------------------------------------
    try:
        clips = generate_voiceovers(scenes, out_dir)
    except TTSError as e:
        logger.warning("pipeline[%s] TTS failed:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"tts: {_one_line(e)}",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] TTS crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"tts: {_one_line(e)}",
        )
    total_audio = sum(c.duration_sec for c in clips)
    logger.info("pipeline[%s] voiced=%d total_audio=%.2fs", at_row.record_id, len(clips), total_audio)

    # ---- Visuals ----------------------------------------------------------
    try:
        voice_durations = [c.duration_sec for c in clips]
        visuals = fetch_visuals(settings, scenes, at_row.record_id, voice_durations)
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] visuals crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"visuals: {_one_line(e)}",
        )
    logger.info("pipeline[%s] visuals=%d", at_row.record_id, len(visuals))

    # ---- ffmpeg -----------------------------------------------------------
    ffmpeg_path = shutil.which("ffmpeg") or _FFMPEG_FALLBACK

    # ---- Captions ---------------------------------------------------------
    try:
        ass_path = build_captions(clips, out_dir / "captions.ass", ffmpeg_path)
    except CaptionError as e:
        logger.warning("pipeline[%s] captions failed:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"captions: {_one_line(e)}",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] captions crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"captions: {_one_line(e)}",
        )
    logger.info("pipeline[%s] captions=%s", at_row.record_id, ass_path)

    # ---- BGM selection (music_mode=auto only) ----------------------------
    bgm_path = None
    if (settings.video.music_mode or "").strip().lower() == "auto":
        bgm_path = select_bgm_track(settings)
        if bgm_path is None:
            logger.info(
                "pipeline[%s] music_mode=auto but data/bgm/ is empty — "
                "rendering without BGM",
                at_row.record_id,
            )
        else:
            logger.info(
                "pipeline[%s] bgm=%s", at_row.record_id, bgm_path
            )

    # ---- Render -----------------------------------------------------------
    mp4_path = out_dir / f"{at_row.record_id}.mp4"
    try:
        mp4_path = render_reel(
            scenes=scenes,
            voice_clips=clips,
            visuals=visuals,
            ass_captions=ass_path,
            output_path=mp4_path,
            ffmpeg_path=ffmpeg_path,
            resolution=settings.video.resolution,
            fps=settings.video.fps,
            bgm_path=bgm_path,
        )
    except RenderError as e:
        logger.warning("pipeline[%s] render failed:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"render: {_one_line(e)}",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline[%s] render crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            error=f"render: {_one_line(e)}",
        )

    try:
        size_kb = int(mp4_path.stat().st_size / 1024)
    except OSError:
        size_kb = 0
    logger.info(
        "pipeline[%s] rendered=%s size_kb=%d", at_row.record_id, mp4_path, size_kb
    )

    # ---- Publish (flips Airtable Status -> Ready to Review) --------------
    try:
        publish_reel(
            settings,
            record_id=at_row.record_id,
            mp4_path=mp4_path,
            music_mode=settings.video.music_mode,
            post_to_ig=post_to_ig,
        )
    except Exception as e:  # noqa: BLE001
        # publish_reel already best-effort; still guard here so a raise doesn't
        # invalidate an otherwise-successful render.
        logger.warning("pipeline[%s] publish crash:\n%s", at_row.record_id, traceback.format_exc())
        return PipelineResult(
            record_id=at_row.record_id, name=name, ok=False,
            mp4_path=mp4_path, mp4_size_kb=size_kb,
            error=f"publish: {_one_line(e)}",
        )

    logger.info("pipeline[%s] ok", at_row.record_id)
    return PipelineResult(
        record_id=at_row.record_id,
        name=name,
        ok=True,
        mp4_path=mp4_path,
        mp4_size_kb=size_kb,
    )
