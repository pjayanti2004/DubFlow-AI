"""Unified resumable 5-stage pipeline runner for DubFlow AI."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.audio import DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE
from dubflow.pipeline.checkpoint import (
    CheckpointCorruptedError,
    CheckpointError,
    CheckpointNotFoundError,
    CheckpointValidationError,
    JobCheckpoint,
    SourceIdentity,
    StageState,
    build_source_identity,
    compute_config_fingerprint,
    compute_file_sha256,
    derive_stable_job_id,
    job_checkpoint_path,
    load_job_checkpoint,
    resolve_job_dir,
    save_job_checkpoint,
    utc_now_iso,
    validate_job_id,
)
from dubflow.pipeline.downloader import DownloadProgress, validate_youtube_url
from dubflow.pipeline.audio import ExtractionProgress
from dubflow.pipeline.export_models import (
    ExportError,
    ExportInputError,
    ExportResult,
    ExportValidationReport,
)
from dubflow.pipeline.exporter import (
    ExportProgress,
    export_from_sync_report,
    inspect_dubbed_audio,
    inspect_source_video,
    validate_exported_mp4,
)
from dubflow.pipeline.ingest import ingest_youtube_video
from dubflow.pipeline.metadata import (
    ExtractedAudioMetadata,
    IngestResult,
    MediaProbeError,
    VideoDownloadMetadata,
    resolve_binary,
)
from dubflow.pipeline.speech import process_audio_speech
from dubflow.pipeline.translator import ALIGNMENT_STRATEGY_VERSION
from dubflow.pipeline.sync import SyncProgress, synchronize_from_tts_manifest
from dubflow.pipeline.sync_models import SyncResult, SyncSegmentReport
from dubflow.pipeline.transcriber import (
    DEFAULT_MIN_LANGUAGE_PROBABILITY,
    SpeechProgress,
    WhisperConfigError,
    validate_whisper_decoder_options,
)
from dubflow.pipeline.transcription_models import (
    LanguageDetectionResult,
    SpeechProcessingResult,
    TranscriptionResult,
    TranscriptSegment,
    TranslationResult,
    TranslationSegment,
    WordTimestamp,
)
from dubflow.pipeline.tts import (
    TTS_AUDIO_CODEC,
    TTS_ENGINE_NAME,
    TTSProgress,
    compute_tts_cache_key,
    synthesize_from_transcript_json,
    validate_normalized_wav,
)
from dubflow.pipeline.tts_models import TTSInputError, TTSResult, TTSSegmentResult, load_segments_from_transcript_json
from dubflow.utils.storage import ensure_within_directory

_LOGGER = logging.getLogger(__name__)
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LOCK_REGISTRY_MUTEX = threading.Lock()
_ACTIVE_JOB_LOCKS: set[str] = set()

STAGE_INGEST = "ingest"
STAGE_SPEECH = "speech"
STAGE_TTS = "tts"
STAGE_SYNC = "sync"
STAGE_EXPORT = "export"

PIPELINE_STAGES: tuple[str, ...] = (
    STAGE_INGEST,
    STAGE_SPEECH,
    STAGE_TTS,
    STAGE_SYNC,
    STAGE_EXPORT,
)


class JobLockError(CheckpointValidationError):
    """Raised when an exclusive execution lock cannot be acquired for an active job ID."""


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration values forwarded across the five dubbing stages."""

    whisper_model_size: str = RuntimeSettings.whisper_model_size
    whisper_device: str = RuntimeSettings.whisper_device
    whisper_compute_type: str = RuntimeSettings.whisper_compute_type
    whisper_cpu_threads: int = RuntimeSettings.whisper_cpu_threads
    whisper_beam_size: int = RuntimeSettings.whisper_beam_size
    max_chunk_seconds: int = RuntimeSettings.max_chunk_seconds
    vad_filter: bool = True
    word_timestamps: bool = RuntimeSettings.whisper_word_timestamps
    condition_on_previous_text: bool = RuntimeSettings.whisper_condition_on_previous_text
    no_repeat_ngram_size: int = RuntimeSettings.whisper_no_repeat_ngram_size
    repetition_penalty: float = RuntimeSettings.whisper_repetition_penalty
    hallucination_silence_threshold: float | None = RuntimeSettings.whisper_hallucination_silence_threshold
    initial_prompt: str | None = RuntimeSettings.whisper_initial_prompt
    vad_parameters: dict[str, Any] | None = RuntimeSettings.whisper_vad_parameters
    local_files_only: bool = False
    source_language: str | None = None
    min_language_probability: float = DEFAULT_MIN_LANGUAGE_PROBABILITY
    strict_language_detection: bool = False
    tts_voice: str = RuntimeSettings.tts_voice
    tts_rate: str = RuntimeSettings.tts_rate
    tts_volume: str = RuntimeSettings.tts_volume
    tts_pitch: str = RuntimeSettings.tts_pitch
    sync_max_tempo: float = RuntimeSettings.sync_max_tempo
    sync_use_rubberband: bool = RuntimeSettings.sync_use_rubberband
    force: bool = False
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None

    def __post_init__(self) -> None:
        validated = validate_whisper_decoder_options(
            condition_on_previous_text=self.condition_on_previous_text,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            repetition_penalty=self.repetition_penalty,
            hallucination_silence_threshold=self.hallucination_silence_threshold,
            initial_prompt=self.initial_prompt,
            vad_parameters=self.vad_parameters,
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
        )
        object.__setattr__(self, "condition_on_previous_text", validated.condition_on_previous_text)
        object.__setattr__(self, "no_repeat_ngram_size", validated.no_repeat_ngram_size)
        object.__setattr__(self, "repetition_penalty", validated.repetition_penalty)
        object.__setattr__(self, "hallucination_silence_threshold", validated.hallucination_silence_threshold)
        object.__setattr__(self, "initial_prompt", validated.initial_prompt)
        object.__setattr__(self, "vad_parameters", validated.vad_parameters)


@dataclass(frozen=True)
class PipelineProgress:
    """Progress snapshot emitted across unified pipeline execution."""

    job_id: str
    stage: str
    stage_index: int
    total_stages: int
    stage_status: str
    stage_percent: float
    overall_percent: float
    message: str = ""
    detail_event: Any = None


PipelineProgressCallback = Callable[[PipelineProgress], None]


@dataclass(frozen=True)
class PipelineResult:
    """Complete end-to-end result of the unified DubFlow AI pipeline."""

    job_id: str
    source_url: str
    output_video_path: Path
    export_report_path: Path
    checkpoint_path: Path
    status: str
    stage_states: dict[str, StageState]
    reused_stages: tuple[str, ...]
    executed_stages: tuple[str, ...]
    ingest_result: IngestResult
    speech_result: SpeechProcessingResult
    tts_result: TTSResult
    sync_result: SyncResult
    export_result: ExportResult
    processing_seconds: float


def _extract_youtube_video_id(canonical_url: str) -> str:
    parsed = urlparse(canonical_url)
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    if host in {"youtu.be", "www.youtu.be"} and parts:
        return parts[0]
    if parsed.path == "/watch":
        v_list = parse_qs(parsed.query).get("v", [])
        if v_list and v_list[0].strip():
            return v_list[0].strip()
    if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
        return parts[1]
    return "video"


def derive_youtube_job_id(url: str) -> str:
    """Validate a YouTube URL and derive a deterministic, path-safe job ID."""
    canonical_url = validate_youtube_url(url)
    video_id = re.sub(r"[^A-Za-z0-9_-]+", "_", _extract_youtube_video_id(canonical_url))
    prefix = f"yt_{video_id[:20]}" if video_id else "yt"
    return derive_stable_job_id(canonical_url, prefix=prefix)


def compute_pipeline_config_fingerprint(config: PipelineConfig) -> str:
    """Compute a deterministic SHA-256 fingerprint covering all output-affecting config settings."""
    validated_decoder = validate_whisper_decoder_options(
        condition_on_previous_text=config.condition_on_previous_text,
        no_repeat_ngram_size=config.no_repeat_ngram_size,
        repetition_penalty=config.repetition_penalty,
        hallucination_silence_threshold=config.hallucination_silence_threshold,
        initial_prompt=config.initial_prompt,
        vad_parameters=config.vad_parameters,
        word_timestamps=config.word_timestamps,
        vad_filter=config.vad_filter,
    )
    return compute_config_fingerprint(
        model_name=config.whisper_model_size,
        device=config.whisper_device,
        compute_type=config.whisper_compute_type,
        vad_filter=config.vad_filter,
        word_timestamps=config.word_timestamps,
        beam_size=config.whisper_beam_size,
        max_chunk_seconds=config.max_chunk_seconds,
        source_language=config.source_language,
        target_language="en",
        tts_voice=config.tts_voice,
        tts_rate=config.tts_rate,
        tts_pitch=config.tts_pitch,
        tts_sample_rate=RuntimeSettings.tts_sample_rate,
        sync_max_tempo=config.sync_max_tempo,
        extra={
            "min_language_probability": round(float(config.min_language_probability), 6),
            "strict_language_detection": bool(config.strict_language_detection),
            "condition_on_previous_text": validated_decoder.condition_on_previous_text,
            "no_repeat_ngram_size": validated_decoder.no_repeat_ngram_size,
            "repetition_penalty": round(float(validated_decoder.repetition_penalty), 6),
            "hallucination_silence_threshold": (
                round(float(validated_decoder.hallucination_silence_threshold), 6)
                if config.word_timestamps and validated_decoder.hallucination_silence_threshold is not None
                else None
            ),
            "initial_prompt": validated_decoder.initial_prompt,
            "vad_parameters": validated_decoder.vad_parameters,
            "alignment_version": ALIGNMENT_STRATEGY_VERSION,
            "tts_volume": config.tts_volume,
            "tts_channels": RuntimeSettings.tts_channels,
            "sync_use_rubberband": config.sync_use_rubberband,
            "sync_min_gap_seconds": RuntimeSettings.sync_min_gap_seconds,
            "export_audio_codec": RuntimeSettings.export_audio_codec,
            "export_audio_bitrate": RuntimeSettings.export_audio_bitrate,
            "export_audio_sample_rate": RuntimeSettings.export_audio_sample_rate,
            "export_audio_channels": RuntimeSettings.export_audio_channels,
            "export_duration_tolerance_seconds": RuntimeSettings.export_duration_tolerance_seconds,
        },
    )


def _build_tts_stage_fingerprint(config: PipelineConfig) -> str:
    return compute_config_fingerprint(
        model_name=config.tts_voice,
        tts_voice=config.tts_voice,
        tts_rate=config.tts_rate,
        tts_pitch=config.tts_pitch,
        tts_sample_rate=RuntimeSettings.tts_sample_rate,
        extra={
            "stage": "tts",
            "engine": TTS_ENGINE_NAME,
            "codec": TTS_AUDIO_CODEC,
            "tts_volume": config.tts_volume,
            "tts_channels": RuntimeSettings.tts_channels,
        },
    )


def _emit_stage_progress(
    callback: PipelineProgressCallback | None,
    *,
    job_id: str,
    stage: str,
    stage_status: str,
    stage_percent: float,
    message: str = "",
    detail_event: Any = None,
) -> None:
    """Emit a bounded progress snapshot; callback exceptions are logged and isolated."""
    if callback is None:
        return
    stage_idx = PIPELINE_STAGES.index(stage) + 1
    total_stages = len(PIPELINE_STAGES)
    clamped_stage = max(0.0, min(100.0, float(stage_percent)))
    overall = ((stage_idx - 1) + (clamped_stage / 100.0)) / total_stages * 100.0
    event = PipelineProgress(
        job_id=job_id,
        stage=stage,
        stage_index=stage_idx,
        total_stages=total_stages,
        stage_status=stage_status,
        stage_percent=round(clamped_stage, 2),
        overall_percent=round(max(0.0, min(100.0, overall)), 2),
        message=message,
        detail_event=detail_event,
    )
    try:
        callback(event)
    except Exception as exc:  # noqa: BLE001
        # Progress UI errors must never abort stages, skip failure checkpoints,
        # falsely alter completion state, or mask an underlying stage exception.
        _LOGGER.warning(
            "Pipeline progress callback failed during %s (%s) for job '%s': %s",
            stage,
            stage_status,
            job_id,
            exc,
        )


def _non_empty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not _non_empty_file(path):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _paths_equal(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a) == str(b)


def _verify_recorded_sha256(job_cp: JobCheckpoint, key: str, file_path: Path) -> bool:
    """Strictly validate recorded 64-hex SHA-256 digest and recompute from ``file_path``."""
    digests = job_cp.extra.get("artifact_sha256")
    if not isinstance(digests, dict):
        return False
    expected = digests.get(key)
    if not isinstance(expected, str):
        return False
    normalized = expected.strip().lower()
    if not _HEX_SHA256_RE.match(normalized):
        return False
    try:
        return compute_file_sha256(file_path).lower() == normalized
    except CheckpointError:
        return False


def _read_lock_holder_hint(lock_path: Path) -> str:
    """Best-effort diagnostic read of lock metadata starting past the locked byte 0."""
    fd: int | None = None
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
        os.lseek(fd, 1, os.SEEK_SET)
        raw = os.read(fd, 512).decode("utf-8", errors="replace").strip()
        if not raw:
            return ""
        info = json.loads(raw)
        if isinstance(info, dict):
            pid = info.get("pid")
            acquired_at = info.get("acquired_at")
            parts = []
            if pid is not None:
                parts.append(f"pid={pid}")
            if acquired_at:
                parts.append(f"acquired_at={acquired_at}")
            if parts:
                return f" ({', '.join(parts)})"
    except (OSError, ValueError):
        return ""
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    return ""


def _acquire_os_file_lock(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_os_file_lock(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def acquire_job_lock(cache_paths: CachePaths, job_id: str) -> Iterator[Path]:
    """Acquire an exclusive per-job filesystem lock across threads and processes.

    Locking policy & crash safety:
    - Acquires an OS-level non-blocking kernel lock on ``<chunks>/<job_id>/job.lock``
      (byte 0 via ``msvcrt.LK_NBLCK`` on Windows; ``fcntl.flock`` on POSIX) in addition
      to an in-process registry set so concurrent threads and separate processes cannot
      race on the same ``job_id``.
    - Never deletes another process's lock file: OS kernel locks are automatically
      released immediately upon normal exit OR abrupt process termination/crash,
      eliminating stale-lock deletion hazards without misidentifying active holders.
    """
    job_dir = resolve_job_dir(cache_paths, job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    lock_path = ensure_within_directory(job_dir / "job.lock", job_dir)
    lock_key = str(lock_path.resolve())

    with _LOCK_REGISTRY_MUTEX:
        if lock_key in _ACTIVE_JOB_LOCKS:
            raise JobLockError(
                f"Job '{job_id}' is already running concurrently in this process (lock: {lock_path})."
            )
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                _acquire_os_file_lock(fd)
            except OSError as exc:
                hint = _read_lock_holder_hint(lock_path)
                raise JobLockError(
                    f"Job '{job_id}' is currently locked by another active execution{hint} "
                    f"(lock: {lock_path})."
                ) from exc

            # Write diagnostic metadata after byte 0 so non-holders can inspect without
            # colliding with Windows mandatory locking on byte 0.
            meta_bytes = json.dumps(
                {"job_id": job_id, "pid": os.getpid(), "acquired_at": utc_now_iso()},
                ensure_ascii=False,
            ).encode("utf-8")
            try:
                os.ftruncate(fd, 1)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, b" " + meta_bytes)
            except OSError:
                pass
            _ACTIVE_JOB_LOCKS.add(lock_key)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    try:
        yield lock_path
    finally:
        with _LOCK_REGISTRY_MUTEX:
            _ACTIVE_JOB_LOCKS.discard(lock_key)
        try:
            _release_os_file_lock(fd)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _initial_stage_states() -> dict[str, StageState]:
    return {stage: StageState(stage_name=stage, status="pending") for stage in PIPELINE_STAGES}


def _update_job_for_stage_start(job_cp: JobCheckpoint, stage: str) -> JobCheckpoint:
    prior = job_cp.stages.get(stage) or StageState(stage_name=stage)
    now = utc_now_iso()
    updated_stage = StageState(
        stage_name=stage,
        status="in_progress",
        completed_units=0,
        total_units=1,
        output_paths=dict(prior.output_paths),
        error=None,
        retry_count=prior.retry_count,
        started_at=now,
        updated_at=now,
    )
    stages = dict(job_cp.stages)
    stages[stage] = updated_stage
    return replace(
        job_cp,
        status="in_progress",
        stages=stages,
        last_error=None,
        updated_at=now,
    )


def _update_job_for_stage_complete(
    job_cp: JobCheckpoint,
    *,
    stage: str,
    output_paths: dict[str, str],
    artifact_digests: dict[str, str],
    source_language: str | None = None,
    job_status: str = "in_progress",
    completed_units: int = 1,
    total_units: int = 1,
) -> JobCheckpoint:
    prior = job_cp.stages.get(stage) or StageState(stage_name=stage)
    now = utc_now_iso()
    updated_stage = StageState(
        stage_name=stage,
        status="completed",
        completed_units=completed_units,
        total_units=total_units,
        output_paths=output_paths,
        error=None,
        retry_count=prior.retry_count,
        started_at=prior.started_at or now,
        updated_at=now,
    )
    stages = dict(job_cp.stages)
    stages[stage] = updated_stage

    extra = dict(job_cp.extra)
    merged_digests = dict(extra.get("artifact_sha256") or {})
    merged_digests.update(artifact_digests)
    extra["artifact_sha256"] = merged_digests

    return replace(
        job_cp,
        status=job_status,
        source_language=source_language if source_language is not None else job_cp.source_language,
        stages=stages,
        last_error=None,
        updated_at=now,
        extra=extra,
    )


def _update_job_for_stage_failure(
    job_cp: JobCheckpoint,
    *,
    stage: str,
    exc: BaseException,
) -> JobCheckpoint:
    prior = job_cp.stages.get(stage) or StageState(stage_name=stage)
    now = utc_now_iso()
    error_text = f"{type(exc).__name__}: {exc}"
    updated_stage = StageState(
        stage_name=stage,
        status="failed",
        completed_units=prior.completed_units,
        total_units=prior.total_units or 1,
        output_paths=dict(prior.output_paths),
        error=error_text,
        retry_count=prior.retry_count + 1,
        started_at=prior.started_at or now,
        updated_at=now,
    )
    stages = dict(job_cp.stages)
    stages[stage] = updated_stage
    return replace(
        job_cp,
        status="failed",
        stages=stages,
        retry_count=job_cp.retry_count + 1,
        last_error=f"[{stage}] {error_text}",
        updated_at=now,
    )


def _record_failure_best_effort(
    job_cp: JobCheckpoint,
    *,
    stage: str,
    exc: BaseException,
    paths: CachePaths,
) -> None:
    try:
        failed_cp = _update_job_for_stage_failure(job_cp, stage=stage, exc=exc)
        save_job_checkpoint(failed_cp, paths)
    except (CheckpointError, OSError):
        pass


def _validate_and_load_ingest(
    job_cp: JobCheckpoint,
    *,
    canonical_url: str,
    ffprobe_exec: str,
) -> IngestResult | None:
    stage_state = job_cp.stages.get(STAGE_INGEST)
    if stage_state is None or stage_state.status != "completed":
        return None

    paths_map = stage_state.output_paths
    raw_video = paths_map.get("video_path")
    raw_audio = paths_map.get("audio_path")
    raw_meta = paths_map.get("metadata_path")
    if not raw_video or not raw_audio or not raw_meta:
        return None

    video_path = Path(raw_video)
    audio_path = Path(raw_audio)
    metadata_path = Path(raw_meta)
    if not (_non_empty_file(video_path) and _non_empty_file(audio_path) and _non_empty_file(metadata_path)):
        return None

    if not (
        _verify_recorded_sha256(job_cp, "ingest_video", video_path)
        and _verify_recorded_sha256(job_cp, "ingest_audio", audio_path)
        and _verify_recorded_sha256(job_cp, "ingest_metadata", metadata_path)
    ):
        return None

    meta_payload = _read_json_object(metadata_path)
    if meta_payload is None:
        return None
    video_raw = meta_payload.get("video")
    audio_raw = meta_payload.get("audio")
    if not isinstance(video_raw, dict) or not isinstance(audio_raw, dict):
        return None

    recorded_video_raw = str(video_raw.get("video_path") or "").strip()
    recorded_audio_raw = str(audio_raw.get("audio_path") or "").strip()
    recorded_url_raw = str(video_raw.get("source_url") or "").strip()
    if not recorded_video_raw or not recorded_audio_raw or not recorded_url_raw:
        return None
    if not (_paths_equal(Path(recorded_video_raw), video_path) and _paths_equal(Path(recorded_audio_raw), audio_path)):
        return None
    try:
        if validate_youtube_url(recorded_url_raw) != canonical_url:
            return None
    except ValueError:
        return None

    try:
        inspect_source_video(video_path, ffprobe_bin=ffprobe_exec)
        audio_meta = validate_normalized_wav(
            audio_path,
            expected_sample_rate=DEFAULT_SAMPLE_RATE,
            expected_channels=DEFAULT_CHANNELS,
            ffprobe_bin=ffprobe_exec,
        )
    except (ExportInputError, MediaProbeError):
        return None

    try:
        video_meta = VideoDownloadMetadata(
            title=str(video_raw["title"]),
            source_url=recorded_url_raw,
            video_id=str(video_raw["video_id"]),
            duration_seconds=(
                float(video_raw["duration_seconds"])
                if video_raw.get("duration_seconds") is not None
                else None
            ),
            resolution=str(video_raw["resolution"]) if video_raw.get("resolution") is not None else None,
            original_audio_info=(
                str(video_raw["original_audio_info"])
                if video_raw.get("original_audio_info") is not None
                else None
            ),
            video_path=video_path,
        )
    except (KeyError, TypeError, ValueError):
        return None

    return IngestResult(
        video=video_meta,
        audio=audio_meta,
        metadata_path=metadata_path,
    )


def _parse_finite_range(start_raw: Any, end_raw: Any) -> tuple[float, float]:
    start = float(start_raw)
    end = float(end_raw)
    if not (math.isfinite(start) and math.isfinite(end) and 0.0 <= start <= end):
        raise ValueError(f"Invalid timestamps ({start}, {end}): expected 0 <= start <= end and finite.")
    return start, end


def _validate_and_load_speech(
    job_cp: JobCheckpoint,
    *,
    expected_audio_path: Path,
    config: PipelineConfig,
) -> SpeechProcessingResult | None:
    stage_state = job_cp.stages.get(STAGE_SPEECH)
    if stage_state is None or stage_state.status != "completed":
        return None

    paths_map = stage_state.output_paths
    raw_json = paths_map.get("json_path")
    if not raw_json:
        return None
    json_path = Path(raw_json)
    if not _non_empty_file(json_path):
        return None
    if not _verify_recorded_sha256(job_cp, "speech_json", json_path):
        return None

    def _optional_verified_path(path_key: str, digest_key: str) -> tuple[bool, Path | None]:
        raw = paths_map.get(path_key)
        if not raw:
            return True, None
        candidate = Path(raw)
        if not candidate.exists() or not candidate.is_file():
            return False, None
        if not _verify_recorded_sha256(job_cp, digest_key, candidate):
            return False, None
        return True, candidate

    orig_txt_ok, orig_txt_path = _optional_verified_path("original_txt_path", "speech_original_txt")
    en_txt_ok, en_txt_path = _optional_verified_path("english_txt_path", "speech_english_txt")
    orig_srt_ok, orig_srt_path = _optional_verified_path("original_srt_path", "speech_original_srt")
    en_srt_ok, en_srt_path = _optional_verified_path("english_srt_path", "speech_english_srt")
    if not (orig_txt_ok and en_txt_ok and orig_srt_ok and en_srt_ok):
        return None

    payload = _read_json_object(json_path)
    if payload is None:
        return None
    tr_raw = payload.get("transcription")
    tl_raw = payload.get("translation")
    if not isinstance(tr_raw, dict) or not isinstance(tl_raw, dict):
        return None

    recorded_audio = str(tr_raw.get("audio_path") or "").strip()
    if not recorded_audio or not _paths_equal(Path(recorded_audio), expected_audio_path):
        return None
    if (
        str(tr_raw.get("model_size") or "") != config.whisper_model_size
        or str(tr_raw.get("device") or "") != config.whisper_device
        or str(tr_raw.get("compute_type") or "") != config.whisper_compute_type
        or bool(tr_raw.get("vad_enabled", True)) != bool(config.vad_filter)
    ):
        return None

    try:
        load_segments_from_transcript_json(json_path)
        lang_raw = tr_raw["language_detection"]
        if not isinstance(lang_raw, dict):
            return None
        detected_lang = str(lang_raw["language"]).strip()
        if not detected_lang:
            return None
        all_probs_raw = lang_raw.get("all_language_probs")
        all_probs = (
            [(str(item[0]), float(item[1])) for item in all_probs_raw]
            if isinstance(all_probs_raw, list)
            else None
        )
        lang_prob = (
            float(lang_raw["language_probability"])
            if lang_raw.get("language_probability") is not None
            else None
        )
        if lang_prob is not None and not math.isfinite(lang_prob):
            return None
        lang_det = LanguageDetectionResult(
            language=detected_lang,
            language_probability=lang_prob,
            all_language_probs=all_probs,
        )
        duration_sec = float(tr_raw["duration_seconds"])
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            return None

        segments: list[TranscriptSegment] = []
        raw_seg_list = tr_raw.get("segments")
        if not isinstance(raw_seg_list, list):
            return None
        for raw_seg in raw_seg_list:
            if not isinstance(raw_seg, dict):
                return None
            seg_index = int(raw_seg["index"])
            if seg_index < 0:
                return None
            seg_start, seg_end = _parse_finite_range(raw_seg["start"], raw_seg["end"])

            raw_words = raw_seg.get("words")
            words: list[WordTimestamp] | None = None
            if raw_words is not None:
                if not isinstance(raw_words, list):
                    return None
                words = []
                for w in raw_words:
                    if not isinstance(w, dict):
                        return None
                    w_start, w_end = _parse_finite_range(w["start"], w["end"])
                    words.append(
                        WordTimestamp(
                            start=w_start,
                            end=w_end,
                            word=str(w["word"]),
                            probability=float(w["probability"]) if w.get("probability") is not None else None,
                        )
                    )

            segments.append(
                TranscriptSegment(
                    index=seg_index,
                    start=seg_start,
                    end=seg_end,
                    original_text=str(raw_seg.get("original_text", "")),
                    english_text=str(raw_seg.get("english_text", "")),
                    words=words,
                    avg_logprob=float(raw_seg["avg_logprob"]) if raw_seg.get("avg_logprob") is not None else None,
                    no_speech_prob=(
                        float(raw_seg["no_speech_prob"]) if raw_seg.get("no_speech_prob") is not None else None
                    ),
                    compression_ratio=(
                        float(raw_seg["compression_ratio"])
                        if raw_seg.get("compression_ratio") is not None
                        else None
                    ),
                    temperature=float(raw_seg["temperature"]) if raw_seg.get("temperature") is not None else None,
                    translation_status=str(raw_seg.get("translation_status", "pending")),
                )
            )

        raw_tl_list = tl_raw.get("segments")
        if raw_tl_list is not None and not isinstance(raw_tl_list, list):
            return None
        tl_segments: list[TranslationSegment] = []
        for item in raw_tl_list or []:
            if not isinstance(item, dict):
                return None
            tl_idx = int(item["index"])
            if tl_idx < 0:
                return None
            tl_start, tl_end = _parse_finite_range(item["start"], item["end"])
            tl_segments.append(
                TranslationSegment(
                    index=tl_idx,
                    start=tl_start,
                    end=tl_end,
                    text=str(item["text"]),
                    avg_logprob=float(item["avg_logprob"]) if item.get("avg_logprob") is not None else None,
                    no_speech_prob=float(item["no_speech_prob"]) if item.get("no_speech_prob") is not None else None,
                )
            )

        tl_source_lang = str(tl_raw["source_language"]).strip()
        tl_target_lang = str(tl_raw["target_language"]).strip().lower()
        tl_strategy = str(tl_raw["strategy"]).strip()
        if not tl_source_lang or tl_target_lang != "en" or not tl_strategy:
            return None

        transcription = TranscriptionResult(
            audio_path=expected_audio_path,
            duration_seconds=duration_sec,
            model_size=str(tr_raw["model_size"]),
            device=str(tr_raw["device"]),
            compute_type=str(tr_raw["compute_type"]),
            language_detection=lang_det,
            segments=segments,
            processing_seconds=float(tr_raw.get("processing_seconds", 0.0)),
            vad_enabled=bool(tr_raw.get("vad_enabled", True)),
        )
        translation = TranslationResult(
            source_language=tl_source_lang,
            target_language=tl_target_lang,
            strategy=tl_strategy,
            segments=tl_segments,
            processing_seconds=float(tl_raw.get("processing_seconds", 0.0)),
            limitations=[str(x) for x in (tl_raw.get("limitations") or [])],
        )
    except (TTSInputError, KeyError, TypeError, ValueError):
        return None

    return SpeechProcessingResult(
        transcription=transcription,
        translation=translation,
        json_path=json_path,
        original_txt_path=orig_txt_path,
        english_txt_path=en_txt_path,
        original_srt_path=orig_srt_path,
        english_srt_path=en_srt_path,
    )


def _validate_and_load_tts(
    job_cp: JobCheckpoint,
    *,
    job_dir: Path,
    expected_transcript_path: Path,
    transcript_segments: list[TranscriptSegment],
    config: PipelineConfig,
    ffprobe_exec: str,
) -> TTSResult | None:
    stage_state = job_cp.stages.get(STAGE_TTS)
    if stage_state is None or stage_state.status != "completed":
        return None

    paths_map = stage_state.output_paths
    raw_manifest = paths_map.get("manifest_path")
    if not raw_manifest:
        return None
    manifest_path = Path(raw_manifest)
    if not _non_empty_file(manifest_path):
        return None
    if not _verify_recorded_sha256(job_cp, "tts_manifest", manifest_path):
        return None

    payload = _read_json_object(manifest_path)
    if payload is None:
        return None

    raw_tp = str(payload.get("transcript_path") or "").strip()
    if not raw_tp or not _paths_equal(Path(raw_tp), expected_transcript_path):
        return None

    if (
        str(payload.get("voice") or "") != config.tts_voice
        or str(payload.get("rate") or "") != config.tts_rate
        or str(payload.get("volume") or "") != config.tts_volume
        or str(payload.get("pitch") or "") != config.tts_pitch
        or int(payload.get("sample_rate") or 0) != RuntimeSettings.tts_sample_rate
        or int(payload.get("channels") or 0) != RuntimeSettings.tts_channels
        or str(payload.get("codec") or "") != TTS_AUDIO_CODEC
    ):
        return None

    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list) or len(raw_segments) != len(transcript_segments):
        return None

    raw_out_dir = str(payload.get("output_dir") or "").strip()
    if not raw_out_dir:
        return None
    output_dir = Path(raw_out_dir)

    parsed_segments: list[TTSSegmentResult] = []
    for raw_seg, tr_seg in zip(raw_segments, transcript_segments):
        if not isinstance(raw_seg, dict):
            return None
        try:
            seg_idx = int(raw_seg["segment_index"])
            status = str(raw_seg["status"])
            src_text = str(raw_seg.get("source_text", ""))
            orig_start = float(raw_seg["original_start"])
            orig_end = float(raw_seg["original_end"])
        except (KeyError, TypeError, ValueError):
            return None

        if seg_idx != tr_seg.index or status not in {"generated", "cached", "skipped_empty"}:
            return None
        expected_text = tr_seg.english_text.strip()
        if abs(orig_start - tr_seg.start) > 0.01 or abs(orig_end - tr_seg.end) > 0.01:
            return None

        if status == "skipped_empty":
            if expected_text:
                return None
            parsed_segments.append(
                TTSSegmentResult(
                    segment_index=seg_idx,
                    source_text="",
                    voice=config.tts_voice,
                    audio_path=None,
                    duration_seconds=0.0,
                    original_start=orig_start,
                    original_end=orig_end,
                    status="skipped_empty",
                )
            )
            continue

        if not expected_text or src_text.strip() != expected_text:
            return None

        expected_key = compute_tts_cache_key(
            expected_text,
            voice=config.tts_voice,
            rate=config.tts_rate,
            volume=config.tts_volume,
            pitch=config.tts_pitch,
            sample_rate=RuntimeSettings.tts_sample_rate,
            channels=RuntimeSettings.tts_channels,
            codec=TTS_AUDIO_CODEC,
        )
        if str(raw_seg.get("cache_key") or "") != expected_key:
            return None

        raw_audio = str(raw_seg.get("audio_path") or "").strip()
        if not raw_audio:
            return None
        wav_path = Path(raw_audio)
        seg_cp_path = job_dir / f"tts_seg_{seg_idx:04d}.json"
        if seg_cp_path.exists():
            seg_cp_payload = _read_json_object(seg_cp_path)
            if seg_cp_payload is None or seg_cp_payload.get("status") != "completed":
                return None
            seg_entries = seg_cp_payload.get("segments")
            if not isinstance(seg_entries, list) or len(seg_entries) != 1 or not isinstance(seg_entries[0], dict):
                return None
            recorded_wav_sha = seg_entries[0].get("wav_sha256")
            if not isinstance(recorded_wav_sha, str) or len(recorded_wav_sha) != 64:
                return None
            if not _non_empty_file(wav_path) or compute_file_sha256(wav_path) != recorded_wav_sha:
                return None
        try:
            wav_meta = validate_normalized_wav(
                wav_path,
                expected_sample_rate=RuntimeSettings.tts_sample_rate,
                expected_channels=RuntimeSettings.tts_channels,
                ffprobe_bin=ffprobe_exec,
            )
        except MediaProbeError:
            return None

        parsed_segments.append(
            TTSSegmentResult(
                segment_index=seg_idx,
                source_text=src_text,
                voice=str(raw_seg.get("voice") or config.tts_voice),
                audio_path=wav_path,
                duration_seconds=wav_meta.duration_seconds,
                original_start=orig_start,
                original_end=orig_end,
                status=status,
                cache_key=expected_key,
                sample_rate=wav_meta.sample_rate,
                channels=wav_meta.channels,
                codec=wav_meta.codec,
                error=str(raw_seg["error"]) if raw_seg.get("error") is not None else None,
            )
        )

    return TTSResult(
        transcript_path=expected_transcript_path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        voice=str(payload["voice"]),
        rate=str(payload["rate"]),
        volume=str(payload["volume"]),
        pitch=str(payload["pitch"]),
        sample_rate=int(payload["sample_rate"]),
        channels=int(payload["channels"]),
        codec=str(payload["codec"]),
        segments=parsed_segments,
        processing_seconds=float(payload.get("processing_seconds", 0.0)),
    )


def _validate_and_load_sync(
    job_cp: JobCheckpoint,
    *,
    expected_tts_manifest_path: Path,
    expected_source_video_path: Path,
    expected_sample_rate: int,
    expected_channels: int,
    config: PipelineConfig,
    ffprobe_exec: str,
) -> SyncResult | None:
    stage_state = job_cp.stages.get(STAGE_SYNC)
    if stage_state is None or stage_state.status != "completed":
        return None

    paths_map = stage_state.output_paths
    raw_audio = paths_map.get("output_audio_path")
    raw_report = paths_map.get("report_path")
    if not raw_audio or not raw_report:
        return None

    output_audio_path = Path(raw_audio)
    report_path = Path(raw_report)
    if not (_non_empty_file(output_audio_path) and _non_empty_file(report_path)):
        return None
    if not (
        _verify_recorded_sha256(job_cp, "sync_audio", output_audio_path)
        and _verify_recorded_sha256(job_cp, "sync_report", report_path)
    ):
        return None

    payload = _read_json_object(report_path)
    if payload is None:
        return None

    raw_manifest = str(payload.get("tts_manifest_path") or "").strip()
    raw_source = str(payload.get("source_media_path") or "").strip()
    raw_out = str(payload.get("output_audio_path") or "").strip()
    if not raw_manifest or not raw_source or not raw_out:
        return None
    if not (
        _paths_equal(Path(raw_manifest), expected_tts_manifest_path)
        and _paths_equal(Path(raw_source), expected_source_video_path)
        and _paths_equal(Path(raw_out), output_audio_path)
    ):
        return None

    if abs(float(payload.get("max_tempo") or 0.0) - float(config.sync_max_tempo)) > 1e-6:
        return None
    if int(payload.get("failed_count") or 0) > 0:
        return None
    status = str(payload.get("status") or "")
    if status not in {"ok", "completed_with_warnings"}:
        return None

    try:
        audio_meta = validate_normalized_wav(
            output_audio_path,
            expected_sample_rate=expected_sample_rate,
            expected_channels=expected_channels,
            ffprobe_bin=ffprobe_exec,
        )
    except MediaProbeError:
        return None

    try:
        seg_reports = [
            SyncSegmentReport(
                segment_index=int(item["segment_index"]),
                status=str(item["status"]),
                action=str(item["action"]),
                original_start=float(item["original_start"]),
                original_end=float(item["original_end"]),
                placement_start=float(item["placement_start"]),
                placement_end=float(item["placement_end"]),
                target_start_sample=int(item["target_start_sample"]),
                actual_start_sample=int(item["actual_start_sample"]),
                actual_end_sample=int(item["actual_end_sample"]),
                tts_duration_seconds=float(item["tts_duration_seconds"]),
                synchronized_duration_seconds=float(item["synchronized_duration_seconds"]),
                applied_tempo=float(item["applied_tempo"]),
                tempo_capped=bool(item["tempo_capped"]),
                shifted=bool(item["shifted"]),
                shift_seconds=float(item["shift_seconds"]),
                overlap_adjusted=bool(item["overlap_adjusted"]),
                sample_shift_samples=int(item["sample_shift_samples"]),
                source_audio_path=Path(item["source_audio_path"]) if item.get("source_audio_path") else None,
                stretch_filter=str(item["stretch_filter"]) if item.get("stretch_filter") is not None else None,
                note=str(item["note"]) if item.get("note") is not None else None,
            )
            for item in (payload.get("segments") or [])
        ]
        raw_transcript = payload.get("transcript_path")
        return SyncResult(
            tts_manifest_path=expected_tts_manifest_path,
            transcript_path=Path(str(raw_transcript)) if raw_transcript else None,
            source_media_path=expected_source_video_path,
            output_audio_path=output_audio_path,
            report_path=report_path,
            status=status,
            sample_rate=audio_meta.sample_rate,
            channels=audio_meta.channels,
            codec=audio_meta.codec,
            original_duration_seconds=float(payload["original_duration_seconds"]),
            assembled_duration_seconds=audio_meta.duration_seconds,
            tail_overflow_seconds=float(payload.get("tail_overflow_seconds") or 0.0),
            max_tempo=float(payload["max_tempo"]),
            naturally_placed_count=int(payload["naturally_placed_count"]),
            time_stretched_count=int(payload["time_stretched_count"]),
            tempo_capped_count=int(payload["tempo_capped_count"]),
            shifted_count=int(payload["shifted_count"]),
            skipped_empty_count=int(payload["skipped_empty_count"]),
            failed_count=int(payload["failed_count"]),
            segments=seg_reports,
            warnings=[str(w) for w in (payload.get("warnings") or [])],
            processing_seconds=float(payload.get("processing_seconds") or 0.0),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _validate_and_load_export(
    job_cp: JobCheckpoint,
    *,
    expected_sync_report_path: Path,
    expected_source_video_path: Path,
    expected_dubbed_audio_path: Path,
    ffprobe_exec: str,
) -> ExportResult | None:
    stage_state = job_cp.stages.get(STAGE_EXPORT)
    if stage_state is None or stage_state.status != "completed":
        return None

    paths_map = stage_state.output_paths
    raw_video = paths_map.get("output_video_path")
    raw_report = paths_map.get("export_report_path")
    if not raw_video or not raw_report:
        return None

    output_video_path = Path(raw_video)
    export_report_path = Path(raw_report)
    if not (_non_empty_file(output_video_path) and _non_empty_file(export_report_path)):
        return None
    if not (
        _verify_recorded_sha256(job_cp, "export_video", output_video_path)
        and _verify_recorded_sha256(job_cp, "export_report", export_report_path)
    ):
        return None

    payload = _read_json_object(export_report_path)
    if payload is None:
        return None

    raw_sync = str(payload.get("sync_report_path") or "").strip()
    raw_src = str(payload.get("source_video_path") or "").strip()
    raw_aud = str(payload.get("dubbed_audio_path") or "").strip()
    raw_out = str(payload.get("output_video_path") or "").strip()
    if not raw_sync or not raw_src or not raw_aud or not raw_out:
        return None
    if not (
        _paths_equal(Path(raw_sync), expected_sync_report_path)
        and _paths_equal(Path(raw_src), expected_source_video_path)
        and _paths_equal(Path(raw_aud), expected_dubbed_audio_path)
        and _paths_equal(Path(raw_out), output_video_path)
    ):
        return None

    video_mode = str(payload.get("video_mode") or "")
    if video_mode not in {"stream_copy", "transcoded_libx264"}:
        return None
    val_raw = payload.get("validation")
    if not isinstance(val_raw, dict) or not bool(val_raw.get("playable")):
        return None

    try:
        source_info = inspect_source_video(expected_source_video_path, ffprobe_bin=ffprobe_exec)
        dubbed_info = inspect_dubbed_audio(expected_dubbed_audio_path, ffprobe_bin=ffprobe_exec)
        expected_v_codec = source_info.video_codec if video_mode == "stream_copy" else "h264"
        validation: ExportValidationReport = validate_exported_mp4(
            output_video_path,
            source_video=source_info,
            dubbed_audio=dubbed_info,
            expected_video_codec=expected_v_codec,
            expected_audio_codec=RuntimeSettings.export_audio_codec,
            expected_sample_rate=RuntimeSettings.export_audio_sample_rate,
            expected_channels=RuntimeSettings.export_audio_channels,
            ffprobe_bin=ffprobe_exec,
        )
    except (ExportInputError, ExportError, MediaProbeError):
        return None

    return ExportResult(
        sync_report_path=expected_sync_report_path,
        source_video_path=expected_source_video_path,
        dubbed_audio_path=expected_dubbed_audio_path,
        output_video_path=output_video_path,
        export_report_path=export_report_path,
        video_mode=video_mode,
        fallback_used=bool(payload.get("fallback_used", False)),
        fallback_reason=str(payload["fallback_reason"]) if payload.get("fallback_reason") is not None else None,
        validation=validation,
        processing_seconds=float(payload.get("processing_seconds") or 0.0),
    )


def _compute_existing_digests(entries: dict[str, Path | None]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for key, path in entries.items():
        if path is not None and path.exists() and path.is_file():
            digests[key] = compute_file_sha256(path)
    return digests


def _execute_pipeline(
    *,
    canonical_url: str,
    paths: CachePaths,
    config: PipelineConfig,
    job_id: str,
    job_cp: JobCheckpoint,
    resume_stages: bool,
    progress_callback: PipelineProgressCallback | None,
) -> PipelineResult:
    started = time.perf_counter()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    job_dir = resolve_job_dir(paths, job_id)
    cp_file_path = job_checkpoint_path(paths, job_id)
    current_cp = job_cp
    reused_stages: list[str] = []
    executed_stages: list[str] = []
    upstream_reexecuted = False
    cached_ffprobe: str | None = None

    def _get_ffprobe() -> str:
        nonlocal cached_ffprobe
        if cached_ffprobe is None:
            cached_ffprobe = resolve_binary("ffprobe", config.ffprobe_bin)
        return cached_ffprobe

    # ------------------------------------------------------------------
    # Stage 1: Ingest (YouTube download + mono 16 kHz WAV extraction)
    # ------------------------------------------------------------------
    ingest_result: IngestResult | None = None
    if resume_stages:
        try:
            ffprobe_exec = _get_ffprobe()
            ingest_result = _validate_and_load_ingest(
                current_cp,
                canonical_url=canonical_url,
                ffprobe_exec=ffprobe_exec,
            )
        except MediaProbeError:
            ingest_result = None

    if ingest_result is not None:
        reused_stages.append(STAGE_INGEST)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_INGEST,
            stage_status="cached",
            stage_percent=100.0,
            message="Reused validated ingest video and extracted audio.",
        )
    else:
        upstream_reexecuted = True
        in_prog = _update_job_for_stage_start(current_cp, STAGE_INGEST)
        save_job_checkpoint(in_prog, paths)
        current_cp = in_prog
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_INGEST,
            stage_status="started",
            stage_percent=0.0,
            message="Downloading video and extracting mono 16 kHz audio.",
        )

        def on_dl(event: DownloadProgress) -> None:
            pct = 0.0
            if event.total_bytes and event.total_bytes > 0:
                pct = min(100.0, (event.downloaded_bytes / event.total_bytes) * 100.0) * 0.5
            elif event.status == "finished":
                pct = 50.0
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_INGEST,
                stage_status="in_progress",
                stage_percent=pct,
                message="Downloading source video.",
                detail_event=event,
            )

        def on_extract(event: ExtractionProgress) -> None:
            pct = 50.0 + ((event.percent or 0.0) * 0.5)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_INGEST,
                stage_status="in_progress",
                stage_percent=pct,
                message="Extracting 16 kHz mono PCM audio.",
                detail_event=event,
            )

        try:
            ingest_result = ingest_youtube_video(
                url=canonical_url,
                cache_paths=paths,
                download_progress_callback=on_dl,
                extraction_progress_callback=on_extract,
                ffmpeg_bin=config.ffmpeg_bin,
                ffprobe_bin=config.ffprobe_bin,
            )
            if (
                not _non_empty_file(ingest_result.video.video_path)
                or not _non_empty_file(ingest_result.audio.audio_path)
                or ingest_result.metadata_path is None
                or not _non_empty_file(ingest_result.metadata_path)
            ):
                raise RuntimeError("Ingest stage did not persist required video, audio, and metadata files.")
        except Exception as exc:
            _record_failure_best_effort(current_cp, stage=STAGE_INGEST, exc=exc, paths=paths)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_INGEST,
                stage_status="failed",
                stage_percent=0.0,
                message=str(exc),
            )
            raise

        completed_cp = _update_job_for_stage_complete(
            current_cp,
            stage=STAGE_INGEST,
            output_paths={
                "video_path": str(ingest_result.video.video_path),
                "audio_path": str(ingest_result.audio.audio_path),
                "metadata_path": str(ingest_result.metadata_path),
            },
            artifact_digests=_compute_existing_digests(
                {
                    "ingest_video": ingest_result.video.video_path,
                    "ingest_audio": ingest_result.audio.audio_path,
                    "ingest_metadata": ingest_result.metadata_path,
                }
            ),
        )
        save_job_checkpoint(completed_cp, paths)
        current_cp = completed_cp
        executed_stages.append(STAGE_INGEST)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_INGEST,
            stage_status="completed",
            stage_percent=100.0,
            message="Ingest stage completed.",
        )

    # ------------------------------------------------------------------
    # Stage 2: Speech Transcription & English Translation
    # ------------------------------------------------------------------
    speech_result: SpeechProcessingResult | None = None
    if resume_stages and not upstream_reexecuted:
        speech_result = _validate_and_load_speech(
            current_cp,
            expected_audio_path=ingest_result.audio.audio_path,
            config=config,
        )

    if speech_result is not None:
        reused_stages.append(STAGE_SPEECH)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SPEECH,
            stage_status="cached",
            stage_percent=100.0,
            message="Reused validated transcription and English translation outputs.",
        )
    else:
        upstream_reexecuted = True
        in_prog = _update_job_for_stage_start(current_cp, STAGE_SPEECH)
        save_job_checkpoint(in_prog, paths)
        current_cp = in_prog
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SPEECH,
            stage_status="started",
            stage_percent=0.0,
            message="Transcribing and translating speech.",
        )

        def on_speech(event: SpeechProgress) -> None:
            pct = (event.percent * 0.5) if event.stage == "transcribe" else (50.0 + event.percent * 0.5)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_SPEECH,
                stage_status="in_progress",
                stage_percent=pct,
                message=f"Speech stage: {event.stage} ({event.completed_chunks}/{event.total_chunks}).",
                detail_event=event,
            )

        try:
            speech_result = process_audio_speech(
                audio_path=ingest_result.audio.audio_path,
                cache_paths=paths,
                model_size=config.whisper_model_size,
                device=config.whisper_device,
                compute_type=config.whisper_compute_type,
                cpu_threads=config.whisper_cpu_threads,
                beam_size=config.whisper_beam_size,
                max_chunk_seconds=config.max_chunk_seconds,
                vad_filter=config.vad_filter,
                word_timestamps=config.word_timestamps,
                condition_on_previous_text=config.condition_on_previous_text,
                no_repeat_ngram_size=config.no_repeat_ngram_size,
                repetition_penalty=config.repetition_penalty,
                hallucination_silence_threshold=config.hallucination_silence_threshold,
                initial_prompt=config.initial_prompt,
                vad_parameters=config.vad_parameters,
                local_files_only=config.local_files_only,
                language=config.source_language,
                min_language_probability=config.min_language_probability,
                strict_language_detection=config.strict_language_detection,
                chunk_checkpoint_dir=job_dir,
                job_id=job_id,
                ffmpeg_bin=config.ffmpeg_bin,
                progress_callback=on_speech,
            )
            if speech_result.json_path is None or not _non_empty_file(speech_result.json_path):
                raise RuntimeError("Speech stage did not persist a valid transcript JSON file.")
        except Exception as exc:
            _record_failure_best_effort(current_cp, stage=STAGE_SPEECH, exc=exc, paths=paths)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_SPEECH,
                stage_status="failed",
                stage_percent=0.0,
                message=str(exc),
            )
            raise

        speech_outputs = {"json_path": str(speech_result.json_path)}
        speech_digest_targets: dict[str, Path | None] = {"speech_json": speech_result.json_path}
        for attr, digest_key in (
            ("original_txt_path", "speech_original_txt"),
            ("english_txt_path", "speech_english_txt"),
            ("original_srt_path", "speech_original_srt"),
            ("english_srt_path", "speech_english_srt"),
        ):
            val = getattr(speech_result, attr)
            if val is not None:
                if not val.exists() or not val.is_file():
                    raise RuntimeError(f"Speech stage recorded missing optional artifact: {val}")
                speech_outputs[attr] = str(val)
                speech_digest_targets[digest_key] = val

        completed_cp = _update_job_for_stage_complete(
            current_cp,
            stage=STAGE_SPEECH,
            output_paths=speech_outputs,
            artifact_digests=_compute_existing_digests(speech_digest_targets),
            source_language=speech_result.transcription.language_detection.language,
            completed_units=len(speech_result.transcription.segments),
            total_units=len(speech_result.transcription.segments),
        )
        save_job_checkpoint(completed_cp, paths)
        current_cp = completed_cp
        executed_stages.append(STAGE_SPEECH)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SPEECH,
            stage_status="completed",
            stage_percent=100.0,
            message="Transcription and English translation completed.",
        )

    assert speech_result.json_path is not None

    # ------------------------------------------------------------------
    # Stage 3: Text-to-Speech (TTS)
    # ------------------------------------------------------------------
    tts_result: TTSResult | None = None
    if resume_stages and not upstream_reexecuted:
        try:
            ffprobe_exec = _get_ffprobe()
            tts_result = _validate_and_load_tts(
                current_cp,
                job_dir=job_dir,
                expected_transcript_path=speech_result.json_path,
                transcript_segments=speech_result.transcription.segments,
                config=config,
                ffprobe_exec=ffprobe_exec,
            )
        except MediaProbeError:
            tts_result = None

    if tts_result is not None:
        reused_stages.append(STAGE_TTS)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_TTS,
            stage_status="cached",
            stage_percent=100.0,
            message="Reused validated TTS manifest and segment WAVs.",
        )
    else:
        upstream_reexecuted = True
        in_prog = _update_job_for_stage_start(current_cp, STAGE_TTS)
        save_job_checkpoint(in_prog, paths)
        current_cp = in_prog
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_TTS,
            stage_status="started",
            stage_percent=0.0,
            message="Generating English TTS audio segments.",
        )

        def on_tts(event: TTSProgress) -> None:
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_TTS,
                stage_status="in_progress",
                stage_percent=event.percent,
                message=f"TTS segment {event.segment_index} ({event.completed_count}/{event.total_segments}).",
                detail_event=event,
            )

        tts_source = build_source_identity(
            str(speech_result.json_path),
            source_type="transcript_json",
            file_path=speech_result.json_path,
            include_sha256=True,
        )
        tts_fingerprint = _build_tts_stage_fingerprint(config)

        try:
            tts_result = synthesize_from_transcript_json(
                transcript_json_path=speech_result.json_path,
                cache_paths=paths,
                voice=config.tts_voice,
                rate=config.tts_rate,
                volume=config.tts_volume,
                pitch=config.tts_pitch,
                force=config.force,
                chunk_checkpoint_dir=job_dir,
                job_id=job_id,
                source_identity=tts_source,
                config_fingerprint=tts_fingerprint,
                ffmpeg_bin=config.ffmpeg_bin,
                ffprobe_bin=config.ffprobe_bin,
                progress_callback=on_tts,
            )
            if not _non_empty_file(tts_result.manifest_path):
                raise RuntimeError("TTS stage did not persist a valid manifest JSON file.")
            if tts_result.failed_count > 0:
                raise RuntimeError(f"TTS stage returned {tts_result.failed_count} failed segment(s).")
        except Exception as exc:
            _record_failure_best_effort(current_cp, stage=STAGE_TTS, exc=exc, paths=paths)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_TTS,
                stage_status="failed",
                stage_percent=0.0,
                message=str(exc),
            )
            raise

        completed_cp = _update_job_for_stage_complete(
            current_cp,
            stage=STAGE_TTS,
            output_paths={
                "manifest_path": str(tts_result.manifest_path),
                "output_dir": str(tts_result.output_dir),
            },
            artifact_digests=_compute_existing_digests({"tts_manifest": tts_result.manifest_path}),
            completed_units=len(tts_result.segments),
            total_units=len(tts_result.segments),
        )
        save_job_checkpoint(completed_cp, paths)
        current_cp = completed_cp
        executed_stages.append(STAGE_TTS)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_TTS,
            stage_status="completed",
            stage_percent=100.0,
            message="TTS synthesis completed.",
        )

    # ------------------------------------------------------------------
    # Stage 4: Audio Synchronization
    # ------------------------------------------------------------------
    sync_result: SyncResult | None = None
    if resume_stages and not upstream_reexecuted:
        try:
            ffprobe_exec = _get_ffprobe()
            sync_result = _validate_and_load_sync(
                current_cp,
                expected_tts_manifest_path=tts_result.manifest_path,
                expected_source_video_path=ingest_result.video.video_path,
                expected_sample_rate=tts_result.sample_rate,
                expected_channels=tts_result.channels,
                config=config,
                ffprobe_exec=ffprobe_exec,
            )
        except MediaProbeError:
            sync_result = None

    if sync_result is not None:
        reused_stages.append(STAGE_SYNC)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SYNC,
            stage_status="cached",
            stage_percent=100.0,
            message="Reused validated synchronized dubbed WAV and sync report.",
        )
    else:
        upstream_reexecuted = True
        in_prog = _update_job_for_stage_start(current_cp, STAGE_SYNC)
        save_job_checkpoint(in_prog, paths)
        current_cp = in_prog
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SYNC,
            stage_status="started",
            stage_percent=0.0,
            message="Synchronizing TTS audio segments onto video timeline.",
        )

        def on_sync(event: SyncProgress) -> None:
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_SYNC,
                stage_status="in_progress",
                stage_percent=event.percent,
                message=f"Sync segment {event.segment_index} ({event.completed_count}/{event.total_segments}).",
                detail_event=event,
            )

        try:
            sync_result = synchronize_from_tts_manifest(
                tts_manifest_path=tts_result.manifest_path,
                transcript_path=speech_result.json_path,
                source_media_path=ingest_result.video.video_path,
                cache_paths=paths,
                max_tempo=config.sync_max_tempo,
                use_rubberband=config.sync_use_rubberband,
                force=config.force,
                ffmpeg_bin=config.ffmpeg_bin,
                ffprobe_bin=config.ffprobe_bin,
                progress_callback=on_sync,
            )
            if not _non_empty_file(sync_result.output_audio_path) or not _non_empty_file(sync_result.report_path):
                raise RuntimeError("Sync stage did not persist required dubbed WAV and report JSON files.")
            if sync_result.failed_count > 0:
                raise RuntimeError(f"Sync stage reported {sync_result.failed_count} failed segment(s).")
        except Exception as exc:
            _record_failure_best_effort(current_cp, stage=STAGE_SYNC, exc=exc, paths=paths)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_SYNC,
                stage_status="failed",
                stage_percent=0.0,
                message=str(exc),
            )
            raise

        completed_cp = _update_job_for_stage_complete(
            current_cp,
            stage=STAGE_SYNC,
            output_paths={
                "output_audio_path": str(sync_result.output_audio_path),
                "report_path": str(sync_result.report_path),
            },
            artifact_digests=_compute_existing_digests(
                {
                    "sync_audio": sync_result.output_audio_path,
                    "sync_report": sync_result.report_path,
                }
            ),
            completed_units=len(sync_result.segments),
            total_units=len(sync_result.segments),
        )
        save_job_checkpoint(completed_cp, paths)
        current_cp = completed_cp
        executed_stages.append(STAGE_SYNC)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_SYNC,
            stage_status="completed",
            stage_percent=100.0,
            message="Audio synchronization completed.",
        )

    # ------------------------------------------------------------------
    # Stage 5: Final Video Muxing & Export
    # ------------------------------------------------------------------
    export_result: ExportResult | None = None
    if resume_stages and not upstream_reexecuted:
        try:
            ffprobe_exec = _get_ffprobe()
            export_result = _validate_and_load_export(
                current_cp,
                expected_sync_report_path=sync_result.report_path,
                expected_source_video_path=ingest_result.video.video_path,
                expected_dubbed_audio_path=sync_result.output_audio_path,
                ffprobe_exec=ffprobe_exec,
            )
        except MediaProbeError:
            export_result = None

    if export_result is not None:
        reused_stages.append(STAGE_EXPORT)
        if current_cp.status != "completed":
            final_cp = _update_job_for_stage_complete(
                current_cp,
                stage=STAGE_EXPORT,
                output_paths={
                    "output_video_path": str(export_result.output_video_path),
                    "export_report_path": str(export_result.export_report_path),
                },
                artifact_digests=_compute_existing_digests(
                    {
                        "export_video": export_result.output_video_path,
                        "export_report": export_result.export_report_path,
                    }
                ),
                job_status="completed",
            )
            save_job_checkpoint(final_cp, paths)
            current_cp = final_cp
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_EXPORT,
            stage_status="cached",
            stage_percent=100.0,
            message="Reused validated final dubbed MP4 and export report.",
        )
    else:
        in_prog = _update_job_for_stage_start(current_cp, STAGE_EXPORT)
        save_job_checkpoint(in_prog, paths)
        current_cp = in_prog
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_EXPORT,
            stage_status="started",
            stage_percent=0.0,
            message="Muxing final dubbed MP4 video.",
        )

        def on_export(event: ExportProgress) -> None:
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_EXPORT,
                stage_status="in_progress",
                stage_percent=event.percent,
                message=f"Exporting MP4 ({event.video_mode}).",
                detail_event=event,
            )

        try:
            export_result = export_from_sync_report(
                sync_report_path=sync_result.report_path,
                video_path=ingest_result.video.video_path,
                audio_path=sync_result.output_audio_path,
                cache_paths=paths,
                force=config.force,
                ffmpeg_bin=config.ffmpeg_bin,
                ffprobe_bin=config.ffprobe_bin,
                progress_callback=on_export,
            )
            if (
                not _non_empty_file(export_result.output_video_path)
                or not _non_empty_file(export_result.export_report_path)
                or not export_result.validation.playable
            ):
                raise RuntimeError("Export stage did not produce a valid playable MP4 and export report.")
        except Exception as exc:
            _record_failure_best_effort(current_cp, stage=STAGE_EXPORT, exc=exc, paths=paths)
            _emit_stage_progress(
                progress_callback,
                job_id=job_id,
                stage=STAGE_EXPORT,
                stage_status="failed",
                stage_percent=0.0,
                message=str(exc),
            )
            raise

        final_cp = _update_job_for_stage_complete(
            current_cp,
            stage=STAGE_EXPORT,
            output_paths={
                "output_video_path": str(export_result.output_video_path),
                "export_report_path": str(export_result.export_report_path),
            },
            artifact_digests=_compute_existing_digests(
                {
                    "export_video": export_result.output_video_path,
                    "export_report": export_result.export_report_path,
                }
            ),
            job_status="completed",
        )
        save_job_checkpoint(final_cp, paths)
        current_cp = final_cp
        executed_stages.append(STAGE_EXPORT)
        _emit_stage_progress(
            progress_callback,
            job_id=job_id,
            stage=STAGE_EXPORT,
            stage_status="completed",
            stage_percent=100.0,
            message="Final dubbed MP4 export completed.",
        )

    elapsed = round(time.perf_counter() - started, 3)
    return PipelineResult(
        job_id=job_id,
        source_url=canonical_url,
        output_video_path=export_result.output_video_path,
        export_report_path=export_result.export_report_path,
        checkpoint_path=cp_file_path,
        status=current_cp.status,
        stage_states=dict(current_cp.stages),
        reused_stages=tuple(reused_stages),
        executed_stages=tuple(executed_stages),
        ingest_result=ingest_result,
        speech_result=speech_result,
        tts_result=tts_result,
        sync_result=sync_result,
        export_result=export_result,
        processing_seconds=elapsed,
    )


def run_dubbing_pipeline(
    url: str,
    *,
    cache_paths: CachePaths | None = None,
    config: PipelineConfig | None = None,
    job_id: str | None = None,
    resume: bool = True,
    progress_callback: PipelineProgressCallback | None = None,
) -> PipelineResult:
    """Execute or safely resume the full 5-stage DubFlow AI YouTube dubbing pipeline."""
    canonical_url = validate_youtube_url(url)
    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    cfg = config or PipelineConfig()

    base_job_id = validate_job_id(job_id) if job_id is not None else derive_youtube_job_id(canonical_url)
    expected_source = build_source_identity(canonical_url, source_type="youtube_url")
    expected_fp = compute_pipeline_config_fingerprint(cfg)

    def _run_locked(active_job_id: str) -> PipelineResult:
        cp_path = job_checkpoint_path(paths, active_job_id)
        if resume and cp_path.exists():
            job_cp = load_job_checkpoint(
                active_job_id,
                paths,
                expected_source=expected_source,
                expected_config_fingerprint=expected_fp,
            )
        else:
            if not resume and cp_path.exists() and not cfg.force:
                raise CheckpointValidationError(
                    f"Checkpoint already exists for job '{active_job_id}'. "
                    "Use resume=True to resume or pass force=True to start fresh."
                )
            job_cp = JobCheckpoint(
                job_id=active_job_id,
                source_identity=expected_source,
                config_fingerprint=expected_fp,
                model_name=cfg.whisper_model_size,
                source_language=cfg.source_language,
                target_language="en",
                status="in_progress",
                stages=_initial_stage_states(),
            )
            save_job_checkpoint(job_cp, paths)

        return _execute_pipeline(
            canonical_url=canonical_url,
            paths=paths,
            config=cfg,
            job_id=active_job_id,
            job_cp=job_cp,
            resume_stages=resume,
            progress_callback=progress_callback,
        )

    if not resume and not cfg.force and job_id is None:
        counter = 0
        while True:
            candidate = (
                validate_job_id(base_job_id)
                if counter == 0
                else validate_job_id(f"{base_job_id[:80]}_{counter}")
            )
            counter += 1
            if job_checkpoint_path(paths, candidate).exists():
                continue
            try:
                with acquire_job_lock(paths, candidate):
                    if job_checkpoint_path(paths, candidate).exists():
                        continue
                    return _run_locked(candidate)
            except JobLockError:
                continue

    with acquire_job_lock(paths, base_job_id):
        return _run_locked(base_job_id)


def resume_dubbing_pipeline(
    job_id: str,
    *,
    cache_paths: CachePaths | None = None,
    config: PipelineConfig | None = None,
    source_url: str | None = None,
    progress_callback: PipelineProgressCallback | None = None,
) -> PipelineResult:
    """Resume a previously checkpointed DubFlow AI job conservatively from disk."""
    safe_job_id = validate_job_id(job_id)
    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    cfg = config or PipelineConfig()

    expected_fp = compute_pipeline_config_fingerprint(cfg)
    expected_source: SourceIdentity | None = None
    if source_url is not None:
        canonical_override = validate_youtube_url(source_url)
        expected_source = build_source_identity(canonical_override, source_type="youtube_url")

    with acquire_job_lock(paths, safe_job_id):
        job_cp = load_job_checkpoint(
            safe_job_id,
            paths,
            expected_source=expected_source,
            expected_config_fingerprint=expected_fp,
        )
        if job_cp.source_identity.source_type != "youtube_url":
            raise CheckpointValidationError(
                f"Unsupported source_type '{job_cp.source_identity.source_type}' for job '{safe_job_id}'."
            )
        canonical_url = validate_youtube_url(job_cp.source_identity.source_uri)

        return _execute_pipeline(
            canonical_url=canonical_url,
            paths=paths,
            config=cfg,
            job_id=safe_job_id,
            job_cp=job_cp,
            resume_stages=True,
            progress_callback=progress_callback,
        )
