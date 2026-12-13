"""Typed data structures and export formatters for speech transcription and translation."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dubflow.utils.storage import AtomicWriteError, StorageSafetyError, atomic_write_json

if TYPE_CHECKING:
    from dubflow.config import CachePaths


@dataclass(frozen=True)
class WordTimestamp:
    """Word-level timing and probability metadata from Whisper."""

    start: float
    end: float
    word: str
    probability: float | None = None


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Detected source spoken language and model confidence metadata."""

    language: str
    language_probability: float | None = None
    all_language_probs: list[tuple[str, float]] | None = None


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timed speech segment with original and English-translated text."""

    index: int
    start: float
    end: float
    original_text: str
    english_text: str = ""
    words: list[WordTimestamp] | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    temperature: float | None = None
    translation_status: str = "pending"


@dataclass(frozen=True)
class TranscriptionResult:
    """Complete original-language transcription output and runtime metadata."""

    audio_path: Path
    duration_seconds: float
    model_size: str
    device: str
    compute_type: str
    language_detection: LanguageDetectionResult
    segments: list[TranscriptSegment]
    processing_seconds: float
    vad_enabled: bool = True


@dataclass(frozen=True)
class TranslationSegment:
    """Timed segment produced directly by the English translation pass."""

    index: int
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass(frozen=True)
class TranslationResult:
    """Complete English translation output and documented strategy metadata."""

    source_language: str
    target_language: str
    strategy: str
    segments: list[TranslationSegment]
    processing_seconds: float
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SpeechProcessingResult:
    """Combined Phase 3 result and exported artifact paths for TTS/sync stages."""

    transcription: TranscriptionResult
    translation: TranslationResult
    json_path: Path | None = None
    original_txt_path: Path | None = None
    english_txt_path: Path | None = None
    original_srt_path: Path | None = None
    english_srt_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize transcription and translation results into JSON-ready primitives."""
        payload = asdict(self)
        payload["transcription"]["audio_path"] = str(self.transcription.audio_path)
        for field_name in (
            "json_path",
            "original_txt_path",
            "english_txt_path",
            "original_srt_path",
            "english_srt_path",
        ):
            value = payload.get(field_name)
            payload[field_name] = str(value) if value else None
        return payload


def format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, millis = divmod(rem_ms, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def render_txt(segments: list[TranscriptSegment], use_english: bool = False) -> str:
    """Render plain-text transcript preserving segment order."""
    lines: list[str] = []
    for seg in segments:
        text = (seg.english_text if use_english else seg.original_text).strip()
        if text:
            lines.append(text)
    return "\n".join(lines) + ("\n" if lines else "")


def render_srt(segments: list[TranscriptSegment], use_english: bool = False) -> str:
    """Render SubRip (.srt) subtitle file from timed segments."""
    blocks: list[str] = []
    cue_num = 1
    for seg in segments:
        text = (seg.english_text if use_english else seg.original_text).strip()
        if not text:
            continue
        start_ts = format_srt_timestamp(seg.start)
        end_ts = format_srt_timestamp(max(seg.end, seg.start))
        blocks.append(f"{cue_num}\n{start_ts} --> {end_ts}\n{text}")
        cue_num += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def resolve_unique_transcript_stem(output_dir: Path, base_stem: str) -> str:
    """Return a non-colliding file stem inside ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = base_stem
    counter = 1
    while any(output_dir.glob(f"{candidate}.*")):
        candidate = f"{base_stem}_{counter}"
        counter += 1
    return candidate


def speech_output_protected_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Protect unrelated cache directories while permitting writes in ``Transcripts``."""
    return (
        cache_paths.downloads,
        cache_paths.audio,
        cache_paths.output,
        cache_paths.models,
        cache_paths.chunks,
        cache_paths.temp,
    )


def _assert_not_protected_target(target_path: Path, protected_dirs: tuple[Path, ...]) -> None:
    resolved_target = target_path.resolve()
    for protected in protected_dirs:
        resolved_protected = protected.resolve()
        if resolved_target == resolved_protected or resolved_protected in resolved_target.parents:
            raise StorageSafetyError(
                f"Refusing to modify protected path '{target_path}' inside '{protected}'."
            )


def _atomic_write_text(
    target_path: Path,
    content: str,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically write UTF-8 text via a same-directory temp file and ``os.replace``."""
    if protected_dirs:
        _assert_not_protected_target(target_path, protected_dirs)

    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent_dir),
            prefix=f".{target_path.stem}.",
            suffix=f"{target_path.suffix}.tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temp_path), str(target_path))
        temp_path = None
        return target_path
    except Exception as exc:  # noqa: BLE001
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise AtomicWriteError(f"Atomic text write failed for '{target_path}': {exc}") from exc


def save_speech_outputs(
    result: SpeechProcessingResult,
    output_dir: Path,
    base_stem: str,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> SpeechProcessingResult:
    """Atomically persist structured JSON, TXT, and SRT exports inside ``output_dir``."""
    unique_stem = resolve_unique_transcript_stem(output_dir, base_stem)
    json_path = output_dir / f"{unique_stem}.transcript.json"
    orig_txt_path = output_dir / f"{unique_stem}.original.txt"
    en_txt_path = output_dir / f"{unique_stem}.english.txt"
    orig_srt_path = output_dir / f"{unique_stem}.original.srt"
    en_srt_path = output_dir / f"{unique_stem}.english.srt"

    updated = SpeechProcessingResult(
        transcription=result.transcription,
        translation=result.translation,
        json_path=json_path,
        original_txt_path=orig_txt_path,
        english_txt_path=en_txt_path,
        original_srt_path=orig_srt_path,
        english_srt_path=en_srt_path,
    )

    atomic_write_json(json_path, updated.to_dict(), protected_dirs=protected_dirs)
    _atomic_write_text(
        orig_txt_path,
        render_txt(updated.transcription.segments, use_english=False),
        protected_dirs=protected_dirs,
    )
    _atomic_write_text(
        en_txt_path,
        render_txt(updated.transcription.segments, use_english=True),
        protected_dirs=protected_dirs,
    )
    _atomic_write_text(
        orig_srt_path,
        render_srt(updated.transcription.segments, use_english=False),
        protected_dirs=protected_dirs,
    )
    _atomic_write_text(
        en_srt_path,
        render_srt(updated.transcription.segments, use_english=True),
        protected_dirs=protected_dirs,
    )
    return updated
