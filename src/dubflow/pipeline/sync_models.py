"""Typed data structures and report persistence for Phase 5 audio synchronization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dubflow.utils.storage import atomic_write_json

if TYPE_CHECKING:
    from dubflow.config import CachePaths


class SyncInputError(ValueError):
    """Raised when sync input manifests, durations, or segment timelines are invalid."""


@dataclass(frozen=True)
class SyncSegmentReport:
    """Detailed synchronization record for a single segment."""

    segment_index: int
    status: str
    action: str
    original_start: float
    original_end: float
    placement_start: float
    placement_end: float
    target_start_sample: int
    actual_start_sample: int
    actual_end_sample: int
    tts_duration_seconds: float
    synchronized_duration_seconds: float
    applied_tempo: float
    tempo_capped: bool
    shifted: bool
    shift_seconds: float
    overlap_adjusted: bool
    sample_shift_samples: int
    source_audio_path: Path | None
    stretch_filter: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class SyncResult:
    """Complete synchronization output, timing metrics, and warnings."""

    tts_manifest_path: Path | None
    transcript_path: Path | None
    source_media_path: Path | None
    output_audio_path: Path
    report_path: Path
    status: str
    sample_rate: int
    channels: int
    codec: str
    original_duration_seconds: float
    assembled_duration_seconds: float
    tail_overflow_seconds: float
    max_tempo: float
    naturally_placed_count: int
    time_stretched_count: int
    tempo_capped_count: int
    shifted_count: int
    skipped_empty_count: int
    failed_count: int
    segments: list[SyncSegmentReport]
    warnings: list[str] = field(default_factory=list)
    processing_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize synchronization report into JSON-compatible primitives."""
        payload = asdict(self)
        for key in (
            "tts_manifest_path",
            "transcript_path",
            "source_media_path",
            "output_audio_path",
            "report_path",
        ):
            payload[key] = str(payload[key]) if payload[key] else None
        for seg in payload["segments"]:
            seg["source_audio_path"] = (
                str(seg["source_audio_path"]) if seg["source_audio_path"] else None
            )
        payload["summary"] = {
            "status": self.status,
            "original_duration_seconds": self.original_duration_seconds,
            "assembled_duration_seconds": self.assembled_duration_seconds,
            "tail_overflow_seconds": self.tail_overflow_seconds,
            "total_segments": len(self.segments),
            "naturally_placed": self.naturally_placed_count,
            "time_stretched": self.time_stretched_count,
            "tempo_capped": self.tempo_capped_count,
            "shifted": self.shifted_count,
            "skipped_empty": self.skipped_empty_count,
            "failed": self.failed_count,
        }
        return payload


def derive_tts_stem(tts_manifest_path: Path) -> str:
    """Extract base stem from ``<name>.tts.json`` or ``<name>.json``."""
    stem = tts_manifest_path.stem
    if stem.endswith(".tts"):
        stem = stem[: -len(".tts")]
    return stem or "dubbed"


def resolve_unique_sync_paths(output_dir: Path, base_stem: str, force: bool = False) -> tuple[Path, Path]:
    """Return ``(dubbed_wav_path, sync_report_path)`` without overwriting unless forced."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        return output_dir / f"{base_stem}.dubbed.wav", output_dir / f"{base_stem}.sync.json"

    candidate_stem = base_stem
    counter = 1
    while (
        (output_dir / f"{candidate_stem}.dubbed.wav").exists()
        or (output_dir / f"{candidate_stem}.sync.json").exists()
    ):
        candidate_stem = f"{base_stem}_{counter}"
        counter += 1
    return (
        output_dir / f"{candidate_stem}.dubbed.wav",
        output_dir / f"{candidate_stem}.sync.json",
    )


def sync_report_protected_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Protect unrelated cache directories while permitting writes in ``Audio/synced``."""
    return (
        cache_paths.downloads,
        cache_paths.output,
        cache_paths.transcripts,
        cache_paths.models,
        cache_paths.chunks,
        cache_paths.temp,
        cache_paths.audio / "tts",
    )


def save_sync_report(
    result: SyncResult,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically persist structured synchronization metadata to ``result.report_path``."""
    return atomic_write_json(
        result.report_path,
        result.to_dict(),
        protected_dirs=protected_dirs,
    )
