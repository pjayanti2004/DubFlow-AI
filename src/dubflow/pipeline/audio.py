"""Streaming FFmpeg audio extraction and validation for DubFlow AI."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dubflow.config import CachePaths, get_cache_paths
from dubflow.pipeline.metadata import (
    ExtractedAudioMetadata,
    MediaProbeError,
    atomic_install_file,
    parse_extracted_audio_metadata,
    probe_media,
    resolve_binary,
    same_filesystem,
    summarize_probe_streams,
)
from dubflow.utils.storage import require_free_space

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
DEFAULT_AUDIO_CODEC = "pcm_s16le"


class AudioExtractionError(RuntimeError):
    """Raised when extracting or validating audio from a video fails."""


@dataclass(frozen=True)
class ExtractionProgress:
    """Progress snapshot emitted during FFmpeg audio extraction."""

    processed_seconds: float
    total_seconds: float | None
    percent: float | None


ExtractionProgressCallback = Callable[[ExtractionProgress], None]


def resolve_unique_audio_path(audio_dir: Path, stem: str, suffix: str = ".wav") -> Path:
    """Return a non-colliding output path inside ``audio_dir``."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    candidate = audio_dir / f"{stem}{suffix}"
    counter = 1
    while candidate.exists():
        candidate = audio_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def build_ffmpeg_extract_command(
    video_path: Path,
    output_audio_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> list[str]:
    """Construct the streaming FFmpeg command to extract 16 kHz mono WAV PCM audio."""
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        DEFAULT_AUDIO_CODEC,
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        "wav",
        "-progress",
        "pipe:1",
        "-loglevel",
        "error",
        str(output_audio_path),
    ]


def _parse_out_time_us(line: str) -> float | None:
    if not line.startswith("out_time_us="):
        return None
    raw = line.split("=", 1)[1].strip()
    if not raw or raw == "N/A":
        return None
    try:
        return max(0.0, int(raw) / 1_000_000.0)
    except ValueError:
        return None


def estimate_extracted_audio_bytes(
    *,
    video_path: Path,
    expected_duration_seconds: float | None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    ffprobe_bin: str | None = None,
) -> int:
    """Compute exact PCM WAV bytes from expected or probed duration, failing closed if unknown.

    Avoids redundant ``probe_media`` calls when a finite positive ``expected_duration_seconds``
    is provided. When absent or non-positive, probes ``video_path`` with ``ffprobe``. If neither
    source yields a valid positive duration, raises ``AudioExtractionError`` instead of using an
    unbounded fallback heuristic.
    """
    duration: float | None = None
    if (
        expected_duration_seconds is not None
        and math.isfinite(expected_duration_seconds)
        and expected_duration_seconds > 0
    ):
        duration = float(expected_duration_seconds)
    else:
        try:
            probe_data = probe_media(video_path, ffprobe_bin=ffprobe_bin)
            _, _, probed_dur, _ = summarize_probe_streams(probe_data)
            if probed_dur is not None and math.isfinite(probed_dur) and probed_dur > 0:
                duration = float(probed_dur)
        except MediaProbeError as exc:
            raise AudioExtractionError(
                f"Cannot preflight audio extraction disk space for '{video_path.name}': "
                f"expected duration is unavailable/invalid ({expected_duration_seconds!r}) and "
                f"ffprobe inspection failed ({exc}). Refusing to proceed with unbounded PCM output."
            ) from exc

    if duration is None or duration <= 0:
        raise AudioExtractionError(
            f"Cannot preflight audio extraction disk space for '{video_path.name}': "
            "neither caller metadata nor ffprobe reported a valid positive source duration. "
            "Refusing to proceed with unbounded PCM output."
        )

    return int(math.ceil(duration * sample_rate * channels * 2)) + 4096


def extract_audio(
    video_path: Path,
    cache_paths: CachePaths | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    expected_duration_seconds: float | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: ExtractionProgressCallback | None = None,
) -> ExtractedAudioMetadata:
    """Stream-extract mono 16 kHz WAV audio from ``video_path`` and validate with ffprobe."""
    if not video_path.exists() or not video_path.is_file():
        raise AudioExtractionError(f"Source video does not exist: {video_path}")

    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    try:
        ffmpeg_exec = resolve_binary("ffmpeg", ffmpeg_bin)
        ffprobe_exec = resolve_binary("ffprobe", ffprobe_bin)
    except MediaProbeError as exc:
        raise AudioExtractionError(str(exc)) from exc

    final_audio_path = resolve_unique_audio_path(paths.audio, video_path.stem, suffix=".wav")
    estimated_wav_bytes = estimate_extracted_audio_bytes(
        video_path=video_path,
        expected_duration_seconds=expected_duration_seconds,
        sample_rate=sample_rate,
        channels=channels,
        ffprobe_bin=ffprobe_exec,
    )
    if same_filesystem(paths.temp, paths.audio):
        require_free_space(paths.audio, estimated_wav_bytes, safety_margin_ratio=0.15)
    else:
        require_free_space(paths.temp, estimated_wav_bytes, safety_margin_ratio=0.15)
        require_free_space(paths.audio, estimated_wav_bytes, safety_margin_ratio=0.15)

    temp_audio_path = paths.temp / f"{final_audio_path.stem}.part.wav"
    if temp_audio_path.exists():
        temp_audio_path.unlink()

    cmd = build_ffmpeg_extract_command(
        video_path=video_path,
        output_audio_path=temp_audio_path,
        ffmpeg_bin=ffmpeg_exec,
        sample_rate=sample_rate,
        channels=channels,
    )

    stderr_output = ""
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise AudioExtractionError(f"Failed to start FFmpeg audio extraction: {exc}") from exc

    try:
        if process.stdout is not None:
            for line in process.stdout:
                stripped = line.strip()
                processed_s = _parse_out_time_us(stripped)
                if processed_s is not None and progress_callback is not None:
                    percent: float | None = None
                    if expected_duration_seconds and expected_duration_seconds > 0:
                        percent = min(100.0, (processed_s / expected_duration_seconds) * 100.0)
                    progress_callback(
                        ExtractionProgress(
                            processed_seconds=processed_s,
                            total_seconds=expected_duration_seconds,
                            percent=percent,
                        )
                    )
                elif stripped == "progress=end" and progress_callback is not None:
                    total_s = expected_duration_seconds
                    progress_callback(
                        ExtractionProgress(
                            processed_seconds=total_s or 0.0,
                            total_seconds=total_s,
                            percent=100.0 if total_s else None,
                        )
                    )

        _, stderr_output = process.communicate()
    except Exception:
        process.kill()
        process.wait()
        if temp_audio_path.exists():
            temp_audio_path.unlink()
        raise

    if process.returncode != 0:
        if temp_audio_path.exists():
            temp_audio_path.unlink()
        detail = (stderr_output or "").strip() or f"exit code {process.returncode}"
        if "does not contain any stream" in detail.lower() or "no audio" in detail.lower():
            raise AudioExtractionError(f"Input video contains no audio stream: {video_path.name}")
        raise AudioExtractionError(f"FFmpeg audio extraction failed for '{video_path.name}': {detail}")

    if not temp_audio_path.exists() or temp_audio_path.stat().st_size == 0:
        if temp_audio_path.exists():
            temp_audio_path.unlink()
        raise AudioExtractionError("FFmpeg finished without producing a non-empty WAV file.")

    try:
        probe_data = probe_media(temp_audio_path, ffprobe_bin=ffprobe_exec)
        probed_meta = parse_extracted_audio_metadata(temp_audio_path, probe_data)
        atomic_install_file(temp_audio_path, final_audio_path)
    except (OSError, MediaProbeError) as exc:
        if temp_audio_path.exists():
            temp_audio_path.unlink()
        raise AudioExtractionError(f"Extracted audio validation failed: {exc}") from exc

    return ExtractedAudioMetadata(
        audio_path=final_audio_path,
        duration_seconds=probed_meta.duration_seconds,
        sample_rate=probed_meta.sample_rate,
        channels=probed_meta.channels,
        codec=probed_meta.codec,
    )
