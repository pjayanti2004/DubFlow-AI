"""Typed data structures and report persistence for Phase 6 MP4 muxing and export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dubflow.utils.storage import atomic_write_json

if TYPE_CHECKING:
    from dubflow.config import CachePaths


class ExportInputError(ValueError):
    """Raised when source video, dubbed WAV, or sync report inputs are invalid."""


class DurationMismatchError(RuntimeError):
    """Raised when dubbed audio exceeds source container duration beyond tolerance."""


class ExportError(RuntimeError):
    """Raised when FFmpeg muxing or post-export ffprobe validation fails."""


@dataclass(frozen=True)
class ExportValidationReport:
    """ffprobe-verified stream and timing metrics of the exported MP4."""

    original_container_duration_seconds: float
    original_video_stream_duration_seconds: float | None
    dubbed_audio_duration_seconds: float
    final_mp4_duration_seconds: float
    video_stream_count: int
    audio_stream_count: int
    video_codec: str
    video_resolution: str
    video_fps: str
    video_start_time: float
    video_rotation: int | None
    audio_codec: str
    audio_sample_rate: int
    audio_channels: int
    audio_start_time: float
    file_size_bytes: int
    playable: bool


@dataclass(frozen=True)
class ExportResult:
    """Complete Phase 6 export result, fallback record, and validation report."""

    sync_report_path: Path | None
    source_video_path: Path
    dubbed_audio_path: Path
    output_video_path: Path
    export_report_path: Path
    video_mode: str
    fallback_used: bool
    fallback_reason: str | None
    validation: ExportValidationReport
    processing_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize export result and validation report into JSON-safe primitives."""
        payload = asdict(self)
        for key in (
            "sync_report_path",
            "source_video_path",
            "dubbed_audio_path",
            "output_video_path",
            "export_report_path",
        ):
            payload[key] = str(payload[key]) if payload[key] else None
        return payload


def derive_sync_stem(sync_report_path: Path) -> str:
    """Extract base stem from ``<name>.sync.json`` or ``<name>.json``."""
    stem = sync_report_path.stem
    if stem.endswith(".sync"):
        stem = stem[: -len(".sync")]
    return stem or "dubbed"


def resolve_unique_export_paths(output_dir: Path, base_stem: str, force: bool = False) -> tuple[Path, Path]:
    """Return ``(dubbed_mp4_path, export_report_json_path)`` without overwriting unless forced."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        return (
            output_dir / f"{base_stem}_dubbed.mp4",
            output_dir / f"{base_stem}_dubbed.export.json",
        )

    candidate_stem = f"{base_stem}_dubbed"
    counter = 1
    while (
        (output_dir / f"{candidate_stem}.mp4").exists()
        or (output_dir / f"{candidate_stem}.export.json").exists()
    ):
        candidate_stem = f"{base_stem}_dubbed_{counter}"
        counter += 1
    return (
        output_dir / f"{candidate_stem}.mp4",
        output_dir / f"{candidate_stem}.export.json",
    )


def export_report_protected_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Protect unrelated cache directories while permitting writes in ``Output``."""
    return (
        cache_paths.downloads,
        cache_paths.audio,
        cache_paths.transcripts,
        cache_paths.models,
        cache_paths.chunks,
        cache_paths.temp,
    )


def save_export_report(
    result: ExportResult,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically persist structured Phase 6 export report JSON to ``result.export_report_path``."""
    return atomic_write_json(
        result.export_report_path,
        result.to_dict(),
        protected_dirs=protected_dirs,
    )
