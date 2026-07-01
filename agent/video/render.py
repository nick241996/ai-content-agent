"""
Reel renderer — assembles per-scene mp4s, concatenates, and burns captions.

Design contract:
- Voice clip duration ALWAYS wins over any other estimate — audio is the timing spine.
- Each scene is encoded to its own intermediate mp4 in a TemporaryDirectory.
- Concat is a RE-ENCODE (not -c copy) to sidestep timebase drift.
- Captions are burned in a final pass via the libass filter.
- On any ffmpeg nonzero exit, we raise RenderError with the tail of stderr AND
  persist the full stderr to <output>.ffmpeg.log for post-mortem debugging.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class RenderError(RuntimeError):
    """Raised when an ffmpeg subprocess exits with a nonzero status."""


def _escape_ass_path(path: Path) -> str:
    """Escape a Windows path for the ffmpeg ass= filter.

    The colon in a drive letter must be escaped ("C\\:/...") because ffmpeg
    parses ':' as a filter option separator. Backslashes are normalized to
    forward slashes first.
    """
    s = str(path).replace("\\", "/")
    # Escape drive-letter colon: "C:/foo" -> "C\\:/foo"
    if len(s) >= 2 and s[1] == ":":
        s = s[0] + "\\:" + s[2:]
    # Escape any remaining colons defensively.
    # (Only drive-letter colons are expected on Windows absolute paths.)
    # Also escape spaces via backslash — libavfilter tolerates this.
    s = s.replace(" ", "\\ ")
    return s


def _write_log(output_path: Path, stderr_text: str) -> Path:
    log_path = output_path.with_suffix(output_path.suffix + ".ffmpeg.log")
    try:
        log_path.write_text(stderr_text, encoding="utf-8", errors="replace")
    except OSError as e:  # noqa: BLE001 - logging must never crash caller
        logger.warning("Could not write ffmpeg log %s: %r", log_path, e)
    return log_path


def _run_ffmpeg(
    cmd: list[str], *, output_path: Path, step: str, cwd: Path | None = None
) -> None:
    """Run an ffmpeg command, raising RenderError on nonzero exit."""
    logger.info("ffmpeg %s: %s", step, " ".join(cmd))
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        check=False,
        cwd=str(cwd) if cwd is not None else None,
    )
    if proc.returncode != 0:
        stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace")
        log_path = _write_log(output_path, stderr_text)
        tail = "\n".join(stderr_text.splitlines()[-25:])
        raise RenderError(
            f"ffmpeg {step} failed (exit {proc.returncode}). "
            f"Full log: {log_path}\n--- stderr tail ---\n{tail}"
        )


def _is_video_file(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}


def _build_scene_cmd(
    *,
    ffmpeg_path: str,
    visual_path: Path,
    voice_path: Path,
    duration_sec: float,
    is_still: bool,
    fps: int,
    out_path: Path,
) -> list[str]:
    """Build the ffmpeg command for a single scene mp4."""
    # Common trailing args.
    common_tail = [
        "-t", f"{duration_sec:.3f}",
        "-r", str(fps),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",
        "-c:a", "aac",
        "-b:a", "128k",
        "-af", "aresample=async=1:first_pts=0",
        "-shortest",
        str(out_path),
    ]

    if is_still:
        # Slow Ken Burns zoom to 1.12 over the full duration.
        total_frames = max(1, int(round(duration_sec * fps)))
        # zoompan wants integer frame indices; ramp z from 1.0 -> ~1.12.
        # zoom expression: 1 + 0.12 * (on/total)
        zoompan = (
            f"zoompan=z='min(zoom+{0.12 / total_frames:.6f},1.12)'"
            f":d={total_frames}:s=1080x1920:fps={fps}"
        )
        vf = (
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            f"{zoompan}"
        )
        return [
            ffmpeg_path, "-y",
            "-loop", "1", "-i", str(visual_path),
            "-i", str(voice_path),
            "-vf", vf,
            *common_tail,
        ]

    # Video: loop the clip to cover audio duration; no zoompan.
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    return [
        ffmpeg_path, "-y",
        "-stream_loop", "-1", "-i", str(visual_path),
        "-i", str(voice_path),
        "-vf", vf,
        *common_tail,
    ]


def select_bgm_track(settings) -> Path | None:
    """Return the alphabetical-first BGM track under data/bgm/, or None.

    Deterministic (no randomness): sorted by filename. Only .mp3 and .m4a
    files are considered. Returns None when the folder is missing or empty.
    The caller decides whether music_mode warrants using the result.
    """
    # Try to derive project root from settings; fall back to CWD.
    bgm_dir: Path | None = None
    for attr_chain in (
        ("paths", "data_dir"),
        ("data_dir",),
        ("project_root",),
    ):
        obj = settings
        ok = True
        for a in attr_chain:
            obj = getattr(obj, a, None)
            if obj is None:
                ok = False
                break
        if ok:
            base = Path(obj)
            candidate = base / "bgm" if base.name != "bgm" else base
            if attr_chain == ("project_root",):
                candidate = base / "data" / "bgm"
            bgm_dir = candidate
            break
    if bgm_dir is None:
        bgm_dir = Path("data/bgm")

    if not bgm_dir.exists() or not bgm_dir.is_dir():
        return None

    tracks = sorted(
        [p for p in bgm_dir.iterdir()
         if p.is_file() and p.suffix.lower() in {".mp3", ".m4a"}],
        key=lambda p: p.name.lower(),
    )
    if not tracks:
        return None
    return tracks[0]


def render_reel(
    *,
    scenes: list,
    voice_clips: list,
    visuals: list,
    ass_captions: Path,
    output_path: Path,
    ffmpeg_path: str = "ffmpeg",
    resolution: str = "1080x1920",
    fps: int = 30,
    bgm_path: Path | None = None,
) -> Path:
    """Render a vertical reel from scenes + voice clips + visuals + captions.

    Returns the output_path on success. Raises RenderError on any ffmpeg failure.
    """
    if not voice_clips:
        raise RenderError("render_reel: no voice clips provided")
    if not visuals:
        raise RenderError("render_reel: no visuals provided")
    if len(voice_clips) != len(visuals):
        raise RenderError(
            f"render_reel: voice/visual count mismatch "
            f"({len(voice_clips)} voice, {len(visuals)} visuals)"
        )

    # Resolve ffmpeg binary — prefer the caller's arg, fall back to PATH.
    resolved = shutil.which(ffmpeg_path) or ffmpeg_path
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="reel_render_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        scene_mp4s: list[Path] = []

        for i, (voice, visual) in enumerate(zip(voice_clips, visuals), start=1):
            voice_path = Path(voice.audio_path)
            visual_path = Path(visual.path)
            duration = float(voice.duration_sec)

            visual_kind = getattr(visual, "kind", "")
            is_still = (
                visual_kind == "fallback_solid"
                or not _is_video_file(visual_path)
            )

            scene_out = tmpdir / f"scene_{i}.mp4"
            cmd = _build_scene_cmd(
                ffmpeg_path=resolved,
                visual_path=visual_path,
                voice_path=voice_path,
                duration_sec=duration,
                is_still=is_still,
                fps=fps,
                out_path=scene_out,
            )
            _run_ffmpeg(cmd, output_path=output_path, step=f"scene_{i}")
            scene_mp4s.append(scene_out)

        # ---- CONCAT ----
        concat_list = tmpdir / "concat_list.txt"
        # Use forward slashes; ffmpeg concat demuxer is picky about backslashes.
        lines = [
            f"file '{p.resolve().as_posix()}'" for p in scene_mp4s
        ]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        combined = tmpdir / "combined.mp4"
        concat_cmd = [
            resolved, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(combined),
        ]
        _run_ffmpeg(concat_cmd, output_path=output_path, step="concat")

        # ---- BURN CAPTIONS ----
        # Copy the ASS file into tmpdir and use its basename so we don't have to
        # escape Windows drive-letter colons in the filtergraph (that path is
        # brittle: libavfilter re-parses filter args and eats the ':').
        ass_src = Path(ass_captions)
        ass_local = tmpdir / "captions.ass"
        shutil.copyfile(ass_src, ass_local)

        # If BGM is requested, burn captions to an intermediate file first,
        # then run a final mix pass. Otherwise burn straight to output.
        captions_target = (
            tmpdir / "with_captions.mp4" if bgm_path is not None else output_path
        )
        burn_cmd = [
            resolved, "-y",
            "-i", str(combined),
            "-vf", "ass=captions.ass",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-c:a", "copy",
            str(captions_target),
        ]
        _run_ffmpeg(
            burn_cmd, output_path=output_path, step="captions", cwd=tmpdir
        )

        # ---- BGM MIX (optional) ----
        if bgm_path is not None:
            bgm_resolved = Path(bgm_path)
            if not bgm_resolved.exists():
                raise RenderError(
                    f"render_reel: bgm_path does not exist: {bgm_resolved}"
                )
            bgm_cmd = [
                resolved, "-y",
                "-i", str(captions_target),
                "-stream_loop", "-1", "-i", str(bgm_resolved),
                "-filter_complex",
                (
                    "[1:a]volume=-18dB,aloop=loop=-1:size=2e+09[music];"
                    "[0:a][music]amix=inputs=2:duration=first:"
                    "dropout_transition=2[audio_out]"
                ),
                "-map", "0:v",
                "-map", "[audio_out]",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "128k",
                str(output_path),
            ]
            _run_ffmpeg(bgm_cmd, output_path=output_path, step="bgm_mix")

    logger.info("Render complete: %s", output_path)
    return output_path
