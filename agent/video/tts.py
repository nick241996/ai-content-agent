"""Voiceover generation for reel scenes.

Pluggable TTS provider adapters. Default provider is Microsoft Edge TTS
(free, high-quality neural voices). Users can swap in ElevenLabs or another
adapter by passing a custom `provider` to `generate_voiceovers`.

Phase A: no ffmpeg. Duration is measured via mutagen.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class TTSError(RuntimeError):
    """Raised when a TTS provider fails or is not installed."""


class VoiceClip(BaseModel):
    scene: int
    audio_path: Path
    duration_sec: float
    text: str


class TTSProvider(Protocol):
    async def synth(self, text: str, out_path: Path) -> float:
        """Synthesize `text` to mp3 at `out_path`. Returns duration in seconds."""
        ...


class EdgeTTSProvider:
    """Microsoft Edge TTS adapter. Free, high-quality neural voices.

    Default voice `en-US-GuyNeural` is a male mid-range voice chosen for
    AI-focused content (authoritative, clear, engaging).
    """

    def __init__(self, voice: str = "en-US-GuyNeural") -> None:
        self.voice = voice

    async def synth(self, text: str, out_path: Path) -> float:
        try:
            from edge_tts import Communicate  # type: ignore
        except ImportError as e:
            raise TTSError(
                "edge-tts is not installed. Install it with: "
                "pip install edge-tts==7.2.0"
            ) from e

        try:
            from mutagen.mp3 import MP3  # type: ignore
        except ImportError as e:
            raise TTSError(
                "mutagen is not installed. Install it with: "
                "pip install mutagen==1.47.0"
            ) from e

        out_path.parent.mkdir(parents=True, exist_ok=True)
        communicate = Communicate(text, self.voice)
        await communicate.save(str(out_path))

        try:
            duration = float(MP3(str(out_path)).info.length)
        except Exception as e:
            raise TTSError(f"Failed to measure mp3 duration for {out_path}: {e}") from e

        return duration


def generate_voiceovers(
    scenes: list,
    out_dir: Path,
    provider: TTSProvider | None = None,
) -> list[VoiceClip]:
    """Generate one mp3 per scene under `out_dir`. Returns list of VoiceClip.

    `scenes` should be a list of `agent.video.scene_split.Scene` objects — imported
    lazily below so that a broken scene_split import doesn't break this module.
    """
    # Lazy import to avoid coupling this module's importability to scene_split.
    try:
        from .scene_split import Scene  # noqa: F401
    except Exception:  # pragma: no cover - defensive
        logger.debug("scene_split import unavailable at generate_voiceovers time; continuing")

    if provider is None:
        provider = EdgeTTSProvider(voice="en-US-GuyNeural")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(scenes)
    clips: list[VoiceClip] = []

    async def _run_all() -> None:
        for idx, scene in enumerate(scenes, start=1):
            scene_num = getattr(scene, "index", None)
            if scene_num is None:
                scene_num = getattr(scene, "scene", idx)
            text = getattr(scene, "text", None) or getattr(scene, "narration", "") or str(scene)

            audio_path = out_dir / f"scene_{scene_num}.mp3"
            logger.info("Voicing scene %s/%s -> %s", idx, total, audio_path.name)

            duration = await provider.synth(text, audio_path)

            clips.append(
                VoiceClip(
                    scene=scene_num,
                    audio_path=audio_path,
                    duration_sec=duration,
                    text=text,
                )
            )
            print(f"  {idx}/{total} scenes voiced ({duration:.2f}s)")

    asyncio.run(_run_all())
    return clips
