"""Word-level caption generation for reels.

Concatenates the per-scene voiceover mp3s into a single wav, transcribes it
with faster-whisper (tiny.en, int8 on CPU) to get word-level timestamps,
chunks the words into groups of three, and writes a burn-ready ASS subtitle
file styled for 1080x1920 vertical reels.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class CaptionError(RuntimeError):
    """Raised when caption generation fails."""


_ASS_HEADER = """[Script Info]
Title: reel-captions
PlayResX: 1080
PlayResY: 1920
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial Black,80,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,6,0,2,60,60,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _fmt_time(t: float) -> str:
    """Format seconds as ASS time: H:MM:SS.CS (centiseconds)."""
    if t < 0:
        t = 0.0
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = int(t % 60)
    centis = int(round((t - int(t)) * 100))
    # Guard against rounding to 100 centiseconds.
    if centis >= 100:
        centis = 0
        seconds += 1
        if seconds >= 60:
            seconds = 0
            minutes += 1
            if minutes >= 60:
                minutes = 0
                hours += 1
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def _concat_audio(
    voice_clips: list,
    combined_wav: Path,
    ffmpeg_path: str,
    workdir: Path,
) -> None:
    """Concat the scene mp3s into a single 16kHz mono pcm_s16le wav."""
    input_list = workdir / "inputs.txt"
    lines = []
    for clip in voice_clips:
        audio_path = Path(getattr(clip, "audio_path")).resolve()
        # ffmpeg concat demuxer wants forward slashes and single-quoted paths.
        posix = str(audio_path).replace("\\", "/")
        lines.append(f"file '{posix}'")
    input_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    argv = [
        ffmpeg_path,
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(input_list),
        "-c:a", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(combined_wav),
    ]
    logger.info("Concatenating %d clip(s) -> %s", len(voice_clips), combined_wav.name)
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        stderr = (proc.stderr or "").splitlines()
        tail = "\n".join(stderr[-20:])
        raise CaptionError(
            f"ffmpeg concat failed (exit {proc.returncode}):\n{tail}"
        )


def build_captions(
    voice_clips: list,
    out_ass_path: Path,
    ffmpeg_path: str,
) -> Path:
    """Build an ASS subtitle file with word-level timings for `voice_clips`.

    `voice_clips` is a list of Phase-A VoiceClip objects (each with
    `.audio_path` and `.duration_sec`). The clips are concatenated in the
    order given; timings in the returned ASS file are relative to the start
    of that concatenation.

    Returns `out_ass_path`.
    """
    if not voice_clips:
        raise CaptionError("build_captions requires at least one voice clip")

    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as e:
        raise CaptionError(
            "faster-whisper is not installed. Install it with: "
            "pip install faster-whisper==1.1.1"
        ) from e

    out_ass_path = Path(out_ass_path)
    out_ass_path.parent.mkdir(parents=True, exist_ok=True)

    total_duration = float(sum(getattr(c, "duration_sec", 0.0) or 0.0 for c in voice_clips))

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        combined_wav = workdir / "combined.wav"
        _concat_audio(voice_clips, combined_wav, ffmpeg_path, workdir)

        logger.info("transcribing (tiny.en may download on first use)")
        model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        segments, _info = model.transcribe(
            str(combined_wav),
            word_timestamps=True,
            language="en",
        )

        words: list[dict] = []
        for seg in segments:
            seg_words = getattr(seg, "words", None) or []
            for w in seg_words:
                text = (w.word or "").strip()
                if not text:
                    continue
                words.append({"text": text, "start": float(w.start), "end": float(w.end)})

    # Chunk into groups of 3 words.
    chunks: list[tuple[float, float, str]] = []
    for i in range(0, len(words), 3):
        group = words[i : i + 3]
        if not group:
            continue
        start = group[0]["start"]
        end = group[-1]["end"]
        text = " ".join(w["text"] for w in group).upper()
        chunks.append((start, end, text))

    lines: list[str] = [_ASS_HEADER]

    if not chunks:
        # No words detected — write a single placeholder for the full audio.
        end_time = total_duration if total_duration > 0 else 1.0
        lines.append(
            f"Dialogue: 0,{_fmt_time(0.0)},{_fmt_time(end_time)},Caption,,0,0,0,,[music]"
        )
    else:
        for start, end, text in chunks:
            # ASS delimits fields with commas; strip commas from caption text.
            safe = text.replace(",", "")
            lines.append(
                f"Dialogue: 0,{_fmt_time(start)},{_fmt_time(end)},Caption,,0,0,0,,{safe}"
            )

    out_ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(
        "Wrote %d caption chunk(s) to %s", max(len(chunks), 1), out_ass_path
    )
    return out_ass_path
