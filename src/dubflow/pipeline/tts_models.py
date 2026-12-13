"""Typed data structures and manifest I/O for Phase 4 segment-based TTS."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dubflow.config import CachePaths
from dubflow.pipeline.transcription_models import TranscriptSegment
from dubflow.utils.storage import atomic_write_json


class TTSInputError(ValueError):
    """Raised when TTS input JSON, segments, or configuration are invalid."""


@dataclass(frozen=True)
class TTSSegmentResult:
    """Synthesis metadata for a single translated segment."""

    segment_index: int
    source_text: str
    voice: str
    audio_path: Path | None
    duration_seconds: float
    original_start: float
    original_end: float
    status: str
    cache_key: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    codec: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class TTSResult:
    """Complete Phase 4 TTS synthesis result and manifest metadata."""

    transcript_path: Path | None
    output_dir: Path
    manifest_path: Path
    voice: str
    rate: str
    volume: str
    pitch: str
    sample_rate: int
    channels: int
    codec: str
    segments: list[TTSSegmentResult]
    processing_seconds: float

    @property
    def generated_count(self) -> int:
        return sum(1 for seg in self.segments if seg.status == "generated")

    @property
    def cached_count(self) -> int:
        return sum(1 for seg in self.segments if seg.status == "cached")

    @property
    def skipped_count(self) -> int:
        return sum(1 for seg in self.segments if seg.status == "skipped_empty")

    @property
    def failed_count(self) -> int:
        return sum(1 for seg in self.segments if seg.status == "failed")

    @property
    def total_audio_duration_seconds(self) -> float:
        return round(sum(seg.duration_seconds for seg in self.segments), 3)

    def to_dict(self) -> dict[str, Any]:
        """Serialize TTS results and summary counts into JSON-safe primitives."""
        payload = asdict(self)
        payload["transcript_path"] = str(self.transcript_path) if self.transcript_path else None
        payload["output_dir"] = str(self.output_dir)
        payload["manifest_path"] = str(self.manifest_path)
        for seg in payload["segments"]:
            seg["audio_path"] = str(seg["audio_path"]) if seg["audio_path"] else None
        payload["summary"] = {
            "total_segments": len(self.segments),
            "generated": self.generated_count,
            "cached": self.cached_count,
            "skipped_empty": self.skipped_count,
            "failed": self.failed_count,
            "total_audio_duration_seconds": self.total_audio_duration_seconds,
        }
        return payload


def derive_transcript_stem(transcript_json_path: Path) -> str:
    """Extract base stem from ``<name>.transcript.json`` or ``<name>.json``."""
    stem = transcript_json_path.stem
    if stem.endswith(".transcript"):
        stem = stem[: -len(".transcript")]
    return stem or "transcript"


def load_segments_from_transcript_json(transcript_json_path: Path) -> tuple[str, list[TranscriptSegment]]:
    """Load Phase 3 ``TranscriptSegment`` records from a saved ``.transcript.json`` file."""
    if not transcript_json_path.exists() or not transcript_json_path.is_file():
        raise TTSInputError(f"Transcript JSON file does not exist: {transcript_json_path}")

    try:
        payload = json.loads(transcript_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TTSInputError(f"Failed to read transcript JSON '{transcript_json_path.name}': {exc}") from exc

    if not isinstance(payload, dict):
        raise TTSInputError("Transcript JSON root must be an object.")

    transcription = payload.get("transcription")
    if not isinstance(transcription, dict) or not isinstance(transcription.get("segments"), list):
        raise TTSInputError("Transcript JSON is missing 'transcription.segments' list.")

    segments: list[TranscriptSegment] = []
    for raw in transcription["segments"]:
        if not isinstance(raw, dict):
            raise TTSInputError("Each segment entry in transcript JSON must be an object.")
        try:
            segments.append(
                TranscriptSegment(
                    index=int(raw["index"]),
                    start=float(raw["start"]),
                    end=float(raw["end"]),
                    original_text=str(raw.get("original_text", "")),
                    english_text=str(raw.get("english_text", "")),
                    translation_status=str(raw.get("translation_status", "pending")),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TTSInputError(f"Invalid segment record in transcript JSON: {exc}") from exc

    return derive_transcript_stem(transcript_json_path), segments


def tts_manifest_protected_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Protect unrelated cache directories while permitting writes in ``Audio/tts``."""
    return (
        cache_paths.downloads,
        cache_paths.output,
        cache_paths.transcripts,
        cache_paths.models,
        cache_paths.chunks,
        cache_paths.audio / "synced",
    )


def save_tts_manifest(
    result: TTSResult,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically persist the structured TTS manifest JSON to ``result.manifest_path``."""
    return atomic_write_json(
        result.manifest_path,
        result.to_dict(),
        protected_dirs=protected_dirs,
    )
