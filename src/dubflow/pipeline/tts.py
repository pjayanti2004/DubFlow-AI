"""Segment-based Edge TTS synthesis with single-layer retries, breaker, and atomic manifests."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import math
import os
import random
import socket
import ssl
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import edge_tts
from edge_tts.exceptions import (
    ConnectionClosedBeforeAudio,
    EdgeTTSException,
    IncompleteAudio,
    NoAudioReceived,
    WebSocketError,
)

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointValidationError,
    ChunkCheckpoint,
    SourceIdentity,
    build_source_identity,
    compute_config_fingerprint,
    compute_file_sha256,
    derive_stable_job_id,
    protected_cache_dirs,
    validate_job_id,
    verify_source_identity,
)
from dubflow.pipeline.metadata import (
    ExtractedAudioMetadata,
    MediaProbeError,
    parse_extracted_audio_metadata,
    probe_media,
    resolve_binary,
)
from dubflow.pipeline.transcription_models import TranscriptSegment
from dubflow.pipeline.tts_models import (
    TTSInputError,
    TTSResult,
    TTSSegmentResult,
    load_segments_from_transcript_json,
    save_tts_manifest,
    tts_manifest_protected_dirs,
)
from dubflow.utils.storage import (
    atomic_write_json,
    ensure_within_directory,
    require_free_space,
    unlink_if_exists,
)

TTS_AUDIO_CODEC = "pcm_s16le"
TTS_ENGINE_NAME = "edge-tts"
DEFAULT_MANIFEST_FLUSH_INTERVAL = 25

_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_NETWORK_OS_ERRNOS = frozenset(
    err
    for err in (
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
        errno.ENETDOWN,
        errno.EPIPE,
        getattr(errno, "ENONET", None),
        getattr(errno, "WSAETIMEDOUT", None),
        getattr(errno, "WSAECONNRESET", None),
        getattr(errno, "WSAECONNREFUSED", None),
        getattr(errno, "WSAECONNABORTED", None),
        getattr(errno, "WSAENETUNREACH", None),
        getattr(errno, "WSAEHOSTUNREACH", None),
        getattr(errno, "WSAENETDOWN", None),
        getattr(socket, "EAI_AGAIN", None),
        getattr(socket, "EAI_NONAME", None),
        getattr(socket, "EAI_FAIL", None),
        getattr(socket, "EAI_NODATA", None),
    )
    if err is not None
)
_PERMANENT_OS_ERRNOS = frozenset(
    err
    for err in (
        errno.ENOSPC,
        errno.EACCES,
        errno.EPERM,
        errno.ENOENT,
        errno.EROFS,
    )
    if err is not None
)


class TTSSynthesisError(RuntimeError):
    """Raised when one or more TTS segments fail to synthesize or validate."""

    def __init__(self, message: str, result: TTSResult | None = None) -> None:
        super().__init__(message)
        self.result = result


class _EmptyAudioStreamError(TTSSynthesisError):
    """Transient synthesis failure when Edge TTS yields an empty audio file."""


class _FFmpegNormalizationError(TTSSynthesisError):
    """Deterministic FFmpeg conversion failure that must fail fast without retrying."""


@dataclass(frozen=True)
class TTSProgress:
    """Progress snapshot emitted after each segment during TTS processing."""

    segment_index: int
    completed_count: int
    total_segments: int
    status: str
    percent: float


TTSProgressCallback = Callable[[TTSProgress], None]
VoiceLister = Callable[[], Awaitable[list[dict[str, Any]]]]
SynthesizerFn = Callable[[str, str, str, str, str, Path], Awaitable[None]]
JitterFn = Callable[[float, float], float]


def compute_tts_cache_key(
    text: str,
    *,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    sample_rate: int,
    channels: int,
    codec: str = TTS_AUDIO_CODEC,
    engine: str = TTS_ENGINE_NAME,
) -> str:
    """Compute a deterministic cache key covering text, voice, prosody, and output format."""
    canonical = json.dumps(
        {
            "engine": engine,
            "voice": voice,
            "rate": rate,
            "volume": volume,
            "pitch": pitch,
            "sample_rate": sample_rate,
            "channels": channels,
            "codec": codec,
            "text": text.strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def build_tts_normalize_command(
    input_audio_path: Path,
    output_wav_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    sample_rate: int = RuntimeSettings.tts_sample_rate,
    channels: int = RuntimeSettings.tts_channels,
) -> list[str]:
    """Construct the FFmpeg command to normalize synthesized speech to PCM WAV."""
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(input_audio_path),
        "-vn",
        "-acodec",
        TTS_AUDIO_CODEC,
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        "wav",
        "-loglevel",
        "error",
        str(output_wav_path),
    ]


def validate_normalized_wav(
    wav_path: Path,
    *,
    expected_sample_rate: int,
    expected_channels: int,
    ffprobe_bin: str,
) -> ExtractedAudioMetadata:
    """Validate that a generated or cached WAV matches the required PCM format and duration."""
    if not wav_path.exists() or not wav_path.is_file() or wav_path.stat().st_size == 0:
        raise MediaProbeError(f"WAV file is missing or empty: {wav_path}")

    probe_data = probe_media(wav_path, ffprobe_bin=ffprobe_bin)
    meta = parse_extracted_audio_metadata(wav_path, probe_data)
    if meta.codec != TTS_AUDIO_CODEC:
        raise MediaProbeError(
            f"Unexpected WAV codec '{meta.codec}' (expected '{TTS_AUDIO_CODEC}') in '{wav_path.name}'."
        )
    if meta.sample_rate != expected_sample_rate:
        raise MediaProbeError(
            f"Unexpected WAV sample rate {meta.sample_rate} Hz "
            f"(expected {expected_sample_rate} Hz) in '{wav_path.name}'."
        )
    if meta.channels != expected_channels:
        raise MediaProbeError(
            f"Unexpected WAV channel count {meta.channels} "
            f"(expected {expected_channels}) in '{wav_path.name}'."
        )
    if meta.duration_seconds <= 0:
        raise MediaProbeError(
            f"Unexpected WAV duration {meta.duration_seconds}s (must be > 0) in '{wav_path.name}'."
        )
    return meta


async def _default_edge_synthesize(
    text: str,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    output_mp3_path: Path,
) -> None:
    # Set max_retries=0 so DubFlow's outer retry loop is the sole retry controller.
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        volume=volume,
        pitch=pitch,
        connect_timeout=10,
        receive_timeout=30,
        max_retries=0,
    )
    await communicate.save(str(output_mp3_path))


def _is_retryable_exception(exc: Exception) -> bool:
    """Classify transient network/service exceptions vs deterministic permanent failures."""
    if isinstance(
        exc,
        (
            TTSInputError,
            MediaProbeError,
            _FFmpegNormalizationError,
            ValueError,
            TypeError,
            PermissionError,
            FileNotFoundError,
            IsADirectoryError,
            NotADirectoryError,
        ),
    ):
        return False

    if isinstance(exc, aiohttp.ClientResponseError):
        return exc.status in _RETRYABLE_HTTP_STATUSES

    if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror, ssl.SSLError)):
        return True

    # Check aiohttp transport/DNS exceptions BEFORE generic OSError because
    # ClientConnectorError/ClientConnectorDNSError subclass OSError (often with
    # errno=None or non-standard errno while wrapping the real cause in os_error).
    if isinstance(exc, aiohttp.ClientConnectorDNSError):
        return True

    if isinstance(exc, aiohttp.ClientError):
        os_err = getattr(exc, "os_error", None)
        if isinstance(os_err, Exception):
            if isinstance(
                os_err,
                (
                    PermissionError,
                    FileNotFoundError,
                    IsADirectoryError,
                    NotADirectoryError,
                ),
            ):
                return False
            if isinstance(os_err, (ConnectionError, TimeoutError, socket.gaierror, ssl.SSLError)):
                return True
            if isinstance(os_err, OSError):
                if os_err.errno in _PERMANENT_OS_ERRNOS:
                    return False
                if os_err.errno in _NETWORK_OS_ERRNOS:
                    return True
                if os_err.errno is not None:
                    return False
        if isinstance(exc, OSError) and exc.errno in _PERMANENT_OS_ERRNOS:
            return False
        return True

    if isinstance(exc, OSError):
        return exc.errno in _NETWORK_OS_ERRNOS

    if isinstance(
        exc,
        (ConnectionClosedBeforeAudio, NoAudioReceived, IncompleteAudio, WebSocketError),
    ):
        return True

    if isinstance(exc, EdgeTTSException):
        return False

    if isinstance(exc, _EmptyAudioStreamError):
        return True

    return False


def _compute_retry_delay(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    jitter_fn: JitterFn,
) -> float:
    """Compute bounded exponential backoff with jitter capped at ``max_delay``."""
    if base_delay <= 0 or max_delay <= 0:
        return 0.0
    capped = min(float(max_delay), float(base_delay) * (2**attempt))
    delay = float(jitter_fn(capped * 0.5, capped))
    return max(0.0, min(float(max_delay), delay))


def verify_edge_voice(
    voice: str,
    *,
    voice_lister: VoiceLister | None = None,
    max_retries: int = RuntimeSettings.tts_max_retries,
    retry_base_delay: float = RuntimeSettings.tts_retry_base_delay,
    retry_max_delay: float = RuntimeSettings.tts_retry_max_delay,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: JitterFn = random.uniform,
) -> None:
    """Verify through ``edge_tts`` that ``voice`` is available before synthesis."""
    if max_retries < 0:
        raise TTSInputError("max_retries must be non-negative.")

    lister = voice_lister or edge_tts.list_voices
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            voices = asyncio.run(lister())
            available = {str(v.get("ShortName", "")) for v in voices if isinstance(v, dict)}
            if voice not in available:
                raise TTSInputError(
                    f"Selected Edge TTS voice '{voice}' was not found in available Edge TTS voices."
                )
            return
        except TTSInputError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_exception(exc):
                break
            delay = _compute_retry_delay(
                attempt,
                base_delay=retry_base_delay,
                max_delay=retry_max_delay,
                jitter_fn=jitter_fn,
            )
            sleep_fn(delay)

    raise TTSSynthesisError(
        f"Failed to verify Edge TTS voice '{voice}' after {max_retries + 1} attempt(s): {last_exc}"
    )


def estimate_tts_required_bytes(
    segments: list[TranscriptSegment],
    *,
    sample_rate: int,
    channels: int,
    cached_indices: set[int] | None = None,
    manifest_bytes_estimate: int = 8192,
) -> int:
    """Estimate normalized PCM WAV bytes needed for uncached non-empty segments.

    For each uncached non-empty segment, duration is estimated conservatively as
    ``max(slot_duration, char_estimate, word_estimate, 0.5)`` seconds, assuming
    ~12 chars/sec or ~2.2 words/sec for English speech when exact TTS duration
    is not yet known. Valid cached segments are excluded.
    """
    bytes_per_second = sample_rate * channels * 2  # pcm_s16le = 2 bytes/sample
    cached_set = cached_indices or set()
    audio_bytes = 0

    for seg in segments:
        text = seg.english_text.strip()
        if not text or seg.index in cached_set:
            continue
        slot_seconds = max(0.0, seg.end - seg.start)
        word_count = len(text.split())
        text_seconds = max(len(text) / 12.0, word_count / 2.2, 0.5)
        est_seconds = max(slot_seconds, text_seconds)
        audio_bytes += int(math.ceil(est_seconds * bytes_per_second)) + 44

    if audio_bytes == 0:
        return manifest_bytes_estimate if segments else 0
    return audio_bytes + (256 * 1024) + manifest_bytes_estimate


def _synthesize_and_normalize_segment(
    *,
    segment: TranscriptSegment,
    text: str,
    cache_key: str,
    final_wav: Path,
    temp_dir: Path,
    transcript_stem: str,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    sample_rate: int,
    channels: int,
    ffmpeg_exec: str,
    ffprobe_exec: str,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    synthesizer: SynthesizerFn,
    sleep_fn: Callable[[float], None],
    jitter_fn: JitterFn,
) -> ExtractedAudioMetadata:
    ensure_within_directory(final_wav, final_wav.parent)
    temp_mp3 = temp_dir / f"{transcript_stem}_seg_{segment.index:04d}_{cache_key}.part.mp3"
    temp_wav = ensure_within_directory(
        final_wav.parent / f".{final_wav.stem}.part.wav",
        final_wav.parent,
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    final_wav.parent.mkdir(parents=True, exist_ok=True)

    try:
        last_exc: Exception | None = None
        synthesized = False
        attempts_used = 0

        for attempt in range(max_retries + 1):
            attempts_used = attempt + 1
            unlink_if_exists(temp_mp3)
            try:
                asyncio.run(synthesizer(text, voice, rate, volume, pitch, temp_mp3))
                if not temp_mp3.exists() or temp_mp3.stat().st_size == 0:
                    raise _EmptyAudioStreamError("Edge TTS produced an empty audio stream.")
                synthesized = True
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                unlink_if_exists(temp_mp3)
                if attempt >= max_retries or not _is_retryable_exception(exc):
                    break
                delay = _compute_retry_delay(
                    attempt,
                    base_delay=retry_base_delay,
                    max_delay=retry_max_delay,
                    jitter_fn=jitter_fn,
                )
                sleep_fn(delay)

        if not synthesized:
            assert last_exc is not None
            msg = (
                f"Edge TTS failed for segment {segment.index} after "
                f"{attempts_used} attempt(s): {last_exc}"
            )
            if _is_retryable_exception(last_exc):
                raise TTSSynthesisError(msg) from last_exc
            raise TTSInputError(msg) if isinstance(last_exc, TTSInputError) else _FFmpegNormalizationError(msg) from last_exc

        unlink_if_exists(temp_wav)
        cmd = build_tts_normalize_command(
            input_audio_path=temp_mp3,
            output_wav_path=temp_wav,
            ffmpeg_bin=ffmpeg_exec,
            sample_rate=sample_rate,
            channels=channels,
        )
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not temp_wav.exists():
            detail = completed.stderr.strip() or f"exit code {completed.returncode}"
            raise _FFmpegNormalizationError(
                f"FFmpeg normalization failed for segment {segment.index}: {detail}"
            )

        validate_normalized_wav(
            temp_wav,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            ffprobe_bin=ffprobe_exec,
        )
        os.replace(str(temp_wav), str(final_wav))
        return validate_normalized_wav(
            final_wav,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            ffprobe_bin=ffprobe_exec,
        )
    finally:
        unlink_if_exists(temp_mp3)
        unlink_if_exists(temp_wav)


def _cached_segment_result(
    seg: TranscriptSegment,
    *,
    text: str,
    voice: str,
    final_wav: Path,
    cache_key: str,
    meta: ExtractedAudioMetadata,
) -> TTSSegmentResult:
    return TTSSegmentResult(
        segment_index=seg.index,
        source_text=text,
        voice=voice,
        audio_path=final_wav,
        duration_seconds=meta.duration_seconds,
        original_start=seg.start,
        original_end=seg.end,
        status="cached",
        cache_key=cache_key,
        sample_rate=meta.sample_rate,
        channels=meta.channels,
        codec=meta.codec,
    )


def _skipped_segment_result(seg: TranscriptSegment, *, voice: str) -> TTSSegmentResult:
    return TTSSegmentResult(
        segment_index=seg.index,
        source_text="",
        voice=voice,
        audio_path=None,
        duration_seconds=0.0,
        original_start=seg.start,
        original_end=seg.end,
        status="skipped_empty",
    )


def _failed_segment_result(
    seg: TranscriptSegment,
    *,
    text: str,
    voice: str,
    cache_key: str,
    error: str,
) -> TTSSegmentResult:
    return TTSSegmentResult(
        segment_index=seg.index,
        source_text=text,
        voice=voice,
        audio_path=None,
        duration_seconds=0.0,
        original_start=seg.start,
        original_end=seg.end,
        status="failed",
        cache_key=cache_key,
        error=error,
    )


def _emit_progress(
    callback: TTSProgressCallback | None,
    *,
    segment_index: int,
    completed_count: int,
    total_segments: int,
    status: str,
) -> None:
    if callback is None:
        return
    callback(
        TTSProgress(
            segment_index=segment_index,
            completed_count=completed_count,
            total_segments=total_segments,
            status=status,
            percent=(completed_count / total_segments) * 100.0 if total_segments else 100.0,
        )
    )


def _build_tts_result(
    *,
    transcript_path: Path | None,
    output_dir: Path,
    manifest_path: Path,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    sample_rate: int,
    channels: int,
    segments: list[TTSSegmentResult],
    started: float,
) -> TTSResult:
    return TTSResult(
        transcript_path=transcript_path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        voice=voice,
        rate=rate,
        volume=volume,
        pitch=pitch,
        sample_rate=sample_rate,
        channels=channels,
        codec=TTS_AUDIO_CODEC,
        segments=segments,
        processing_seconds=round(time.perf_counter() - started, 3),
    )


def _complete_unattempted_segments(
    results: list[TTSSegmentResult],
    remaining_segments: list[TranscriptSegment],
    *,
    cached_entries: dict[int, tuple[Path, str, ExtractedAudioMetadata]],
    voice: str,
    reason: str,
    progress_callback: TTSProgressCallback | None,
    total: int,
) -> None:
    """Finalize unattempted segments into ``results`` preserving cached & empty items."""
    for seg in remaining_segments:
        text = seg.english_text.strip()
        if not text:
            seg_res = _skipped_segment_result(seg, voice=voice)
        elif seg.index in cached_entries:
            final_wav, cache_key, cached_meta = cached_entries[seg.index]
            seg_res = _cached_segment_result(
                seg,
                text=text,
                voice=voice,
                final_wav=final_wav,
                cache_key=cache_key,
                meta=cached_meta,
            )
        else:
            seg_res = _failed_segment_result(
                seg,
                text=text,
                voice=voice,
                cache_key="",
                error=reason,
            )
        results.append(seg_res)
        _emit_progress(
            progress_callback,
            segment_index=seg.index,
            completed_count=len(results),
            total_segments=total,
            status=seg_res.status,
        )


def _snapshot_manifest_segments(
    results: list[TTSSegmentResult],
    remaining_segments: list[TranscriptSegment],
    *,
    cached_entries: dict[int, tuple[Path, str, ExtractedAudioMetadata]],
    voice: str,
) -> list[TTSSegmentResult]:
    """Build a complete manifest snapshot marking unreached uncached items as failed/in-progress."""
    snapshot = list(results)
    _complete_unattempted_segments(
        snapshot,
        remaining_segments,
        cached_entries=cached_entries,
        voice=voice,
        reason="TTS synthesis interrupted before segment completion.",
        progress_callback=None,
        total=len(results) + len(remaining_segments),
    )
    return snapshot


def _compute_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_tts_job_id(
    chunk_checkpoint_dir: Path,
    *,
    transcript_stem: str,
    transcript_path: Path | None,
    job_id: str | None,
) -> str:
    if job_id is not None:
        return validate_job_id(job_id)
    try:
        return validate_job_id(chunk_checkpoint_dir.name)
    except CheckpointValidationError:
        uri = str(transcript_path) if transcript_path is not None else transcript_stem
        return derive_stable_job_id(uri, prefix="tts")


def _resolve_tts_source_identity(
    segments: list[TranscriptSegment],
    *,
    transcript_stem: str,
    transcript_path: Path | None,
    source_identity: SourceIdentity | None,
) -> SourceIdentity:
    if source_identity is not None:
        return source_identity
    if transcript_path is not None:
        if transcript_path.exists() and transcript_path.is_file():
            return build_source_identity(
                str(transcript_path),
                source_type="transcript_json",
                file_path=transcript_path,
                include_sha256=True,
            )
        return build_source_identity(str(transcript_path), source_type="transcript_json")

    canonical_segments = [
        {
            "index": seg.index,
            "start": seg.start,
            "end": seg.end,
            "text": seg.english_text.strip(),
        }
        for seg in segments
    ]
    digest = hashlib.sha256(
        json.dumps(canonical_segments, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    return build_source_identity(
        f"segments://{transcript_stem}/{digest}",
        source_type="transcript_segments",
    )


def build_tts_config_fingerprint(
    *,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    sample_rate: int,
    channels: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for TTS voice, prosody, and WAV format."""
    return compute_config_fingerprint(
        model_name=voice,
        tts_voice=voice,
        tts_rate=rate,
        tts_pitch=pitch,
        tts_sample_rate=sample_rate,
        extra={
            "stage": "tts",
            "engine": TTS_ENGINE_NAME,
            "codec": TTS_AUDIO_CODEC,
            "tts_volume": volume,
            "tts_channels": channels,
        },
    )


_build_tts_config_fingerprint = build_tts_config_fingerprint


def _tts_checkpoint_path(chunk_checkpoint_dir: Path, segment_index: int) -> Path:
    return ensure_within_directory(
        chunk_checkpoint_dir / f"tts_seg_{segment_index:04d}.json",
        chunk_checkpoint_dir,
    )


def _save_tts_segment_checkpoint(
    *,
    cp_path: Path,
    job_id: str,
    seg: TranscriptSegment,
    text: str,
    voice: str,
    config_fingerprint: str,
    source_identity: SourceIdentity,
    checkpoint_status: str,
    seg_status: str,
    cache_key: str,
    audio_path: Path | None,
    audio_meta: ExtractedAudioMetadata | None,
    error: str | None,
    protected_dirs: tuple[Path, ...],
) -> None:
    start_sec = round(max(0.0, seg.start), 3)
    end_sec = round(max(start_sec, seg.end), 3)
    file_size = (
        int(audio_path.stat().st_size)
        if audio_path is not None and audio_path.exists()
        else None
    )
    wav_sha256 = (
        compute_file_sha256(audio_path)
        if audio_path is not None and audio_path.exists()
        else None
    )
    payload_segment = {
        "segment_index": seg.index,
        "text_sha256": _compute_text_sha256(text),
        "cache_key": cache_key,
        "audio_path": str(audio_path) if audio_path is not None else None,
        "duration_seconds": audio_meta.duration_seconds if audio_meta is not None else 0.0,
        "original_start": seg.start,
        "original_end": seg.end,
        "sample_rate": audio_meta.sample_rate if audio_meta is not None else None,
        "channels": audio_meta.channels if audio_meta is not None else None,
        "codec": audio_meta.codec if audio_meta is not None else None,
        "file_size_bytes": file_size,
        "wav_sha256": wav_sha256,
        "status": seg_status,
    }
    cp = ChunkCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        job_id=job_id,
        stage="tts",
        chunk_index=seg.index,
        start_seconds=start_sec,
        end_seconds=end_sec,
        status=checkpoint_status,
        model_name=voice,
        config_fingerprint=config_fingerprint,
        source_identity=source_identity,
        target_language="en",
        segments=[payload_segment],
        error=error,
    )
    atomic_write_json(cp_path, cp.to_dict(), protected_dirs=protected_dirs)


def _load_valid_tts_checkpoint(
    cp_path: Path,
    *,
    chunk_checkpoint_dir: Path,
    seg: TranscriptSegment,
    text: str,
    cache_key: str,
    expected_wav: Path,
    expected_job_id: str,
    expected_source: SourceIdentity,
    expected_fingerprint: str,
    sample_rate: int,
    channels: int,
) -> dict[str, Any] | None:
    if not cp_path.exists():
        return None
    try:
        ensure_within_directory(cp_path, chunk_checkpoint_dir)
        data = json.loads(cp_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        cp = ChunkCheckpoint.from_dict(data)
        if cp.status != "completed" or cp.stage != "tts":
            return None
        if cp.job_id != expected_job_id or cp.chunk_index != seg.index:
            return None
        verify_source_identity(expected_source, cp.source_identity)
        if cp.config_fingerprint != expected_fingerprint:
            return None
        if len(cp.segments) != 1 or not isinstance(cp.segments[0], dict):
            return None

        meta = cp.segments[0]
        if int(meta.get("segment_index", -1)) != seg.index:
            return None
        if meta.get("text_sha256") != _compute_text_sha256(text):
            return None
        if meta.get("cache_key") != cache_key:
            return None

        raw_audio = meta.get("audio_path")
        if not raw_audio:
            return None
        if Path(str(raw_audio)).resolve() != expected_wav.resolve():
            return None
        if meta.get("sample_rate") != sample_rate or meta.get("channels") != channels:
            return None
        if meta.get("codec") != TTS_AUDIO_CODEC:
            return None
        if float(meta.get("duration_seconds") or 0.0) <= 0.0:
            return None
        file_size = meta.get("file_size_bytes")
        if file_size is None or int(file_size) <= 0:
            return None
        wav_sha256 = meta.get("wav_sha256")
        if not isinstance(wav_sha256, str) or len(wav_sha256) != 64:
            return None
        return meta
    except Exception:  # noqa: BLE001
        return None


def _validate_reusable_segment_audio(
    seg: TranscriptSegment,
    *,
    text: str,
    cache_key: str,
    final_wav: Path,
    ffprobe_exec: str,
    sample_rate: int,
    channels: int,
    chunk_checkpoint_dir: Path | None,
    resolved_job_id: str | None,
    resolved_source: SourceIdentity | None,
    resolved_fingerprint: str | None,
) -> tuple[ExtractedAudioMetadata | None, bool]:
    """Validate whether ``final_wav`` (and optional checkpoint) can safely be reused.

    Returns ``(validated_metadata_or_none, needs_checkpoint_backfill)``.
    """
    if chunk_checkpoint_dir is not None and resolved_job_id and resolved_source and resolved_fingerprint:
        cp_path = _tts_checkpoint_path(chunk_checkpoint_dir, seg.index)
        if cp_path.exists():
            cp_meta = _load_valid_tts_checkpoint(
                cp_path,
                chunk_checkpoint_dir=chunk_checkpoint_dir,
                seg=seg,
                text=text,
                cache_key=cache_key,
                expected_wav=final_wav,
                expected_job_id=resolved_job_id,
                expected_source=resolved_source,
                expected_fingerprint=resolved_fingerprint,
                sample_rate=sample_rate,
                channels=channels,
            )
            if cp_meta is None:
                # Existing checkpoint failed validation (status/hash/source/config/metadata mismatch).
                # Do not silently fall back to unvalidated cache reuse; regenerate safely.
                if final_wav.exists():
                    try:
                        validate_normalized_wav(
                            final_wav,
                            expected_sample_rate=sample_rate,
                            expected_channels=channels,
                            ffprobe_bin=ffprobe_exec,
                        )
                    except MediaProbeError:
                        unlink_if_exists(final_wav)
                return None, False

            if not final_wav.exists():
                return None, False
            try:
                wav_meta = validate_normalized_wav(
                    final_wav,
                    expected_sample_rate=sample_rate,
                    expected_channels=channels,
                    ffprobe_bin=ffprobe_exec,
                )
            except MediaProbeError:
                unlink_if_exists(final_wav)
                return None, False

            expected_size = cp_meta.get("file_size_bytes")
            if expected_size is None or final_wav.stat().st_size != int(expected_size):
                # Reject stale/mismatched checkpoint without deleting valid WAV until replacement.
                return None, False

            recorded_sha256 = cp_meta.get("wav_sha256")
            if not isinstance(recorded_sha256, str) or compute_file_sha256(final_wav) != recorded_sha256:
                # Reject stale checkpoint (e.g. failed checkpoint update after same-size force replacement)
                # while keeping the validated WAV on disk until os.replace installs a regenerated file.
                return None, False
            return wav_meta, False

    if not final_wav.exists():
        return None, False

    try:
        wav_meta = validate_normalized_wav(
            final_wav,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            ffprobe_bin=ffprobe_exec,
        )
    except MediaProbeError:
        # Never reuse invalid or incomplete cached WAVs; remove only that corrupt file.
        unlink_if_exists(final_wav)
        return None, False

    needs_backfill = chunk_checkpoint_dir is not None
    return wav_meta, needs_backfill


def _record_failed_checkpoint_best_effort(
    *,
    chunk_checkpoint_dir: Path | None,
    resolved_job_id: str | None,
    resolved_source: SourceIdentity | None,
    resolved_fingerprint: str | None,
    seg: TranscriptSegment,
    text: str,
    voice: str,
    cache_key: str,
    error: str,
    protected_dirs: tuple[Path, ...],
) -> None:
    if chunk_checkpoint_dir is None or not resolved_job_id or not resolved_source or not resolved_fingerprint:
        return
    try:
        cp_path = _tts_checkpoint_path(chunk_checkpoint_dir, seg.index)
        _save_tts_segment_checkpoint(
            cp_path=cp_path,
            job_id=resolved_job_id,
            seg=seg,
            text=text,
            voice=voice,
            config_fingerprint=resolved_fingerprint,
            source_identity=resolved_source,
            checkpoint_status="failed",
            seg_status="failed",
            cache_key=cache_key,
            audio_path=None,
            audio_meta=None,
            error=error,
            protected_dirs=protected_dirs,
        )
    except Exception:  # noqa: BLE001
        pass


def synthesize_segments(
    segments: list[TranscriptSegment],
    *,
    transcript_stem: str,
    transcript_path: Path | None = None,
    cache_paths: CachePaths | None = None,
    voice: str = RuntimeSettings.tts_voice,
    rate: str = RuntimeSettings.tts_rate,
    volume: str = RuntimeSettings.tts_volume,
    pitch: str = RuntimeSettings.tts_pitch,
    sample_rate: int = RuntimeSettings.tts_sample_rate,
    channels: int = RuntimeSettings.tts_channels,
    max_retries: int = RuntimeSettings.tts_max_retries,
    retry_base_delay: float = RuntimeSettings.tts_retry_base_delay,
    retry_max_delay: float = RuntimeSettings.tts_retry_max_delay,
    circuit_breaker_threshold: int = RuntimeSettings.tts_circuit_breaker_threshold,
    manifest_flush_interval: int = DEFAULT_MANIFEST_FLUSH_INTERVAL,
    force: bool = False,
    chunk_checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    source_identity: SourceIdentity | None = None,
    config_fingerprint: str | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    voice_lister: VoiceLister | None = None,
    synthesizer: SynthesizerFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: JitterFn = random.uniform,
    progress_callback: TTSProgressCallback | None = None,
) -> TTSResult:
    """Synthesize normalized English WAV files for non-empty translated segments.

    Circuit-breaker policy:
        ``transient_failure_streak`` counts retryable network/service failures across
        synthesized segments without counting or resetting on permanent non-network
        failures; any generated or valid cached segment resets the streak to zero.
    """
    if sample_rate <= 0 or channels <= 0:
        raise TTSInputError("TTS sample_rate and channels must be positive integers.")
    if not voice or not voice.strip():
        raise TTSInputError("TTS voice cannot be empty.")
    if max_retries < 0:
        raise TTSInputError("TTS max_retries must be non-negative.")
    if circuit_breaker_threshold < 1:
        raise TTSInputError("TTS circuit_breaker_threshold must be >= 1.")

    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    try:
        ffmpeg_exec = resolve_binary("ffmpeg", ffmpeg_bin)
        ffprobe_exec = resolve_binary("ffprobe", ffprobe_bin)
    except MediaProbeError as exc:
        raise TTSSynthesisError(str(exc)) from exc

    output_dir = paths.audio / "tts" / transcript_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"{transcript_stem}.tts.json"
    manifest_protected = tts_manifest_protected_dirs(paths)
    checkpoint_protected = protected_cache_dirs(paths)

    resolved_job_id: str | None = None
    resolved_source: SourceIdentity | None = None
    resolved_fingerprint: str | None = None
    if chunk_checkpoint_dir is not None:
        chunk_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        resolved_job_id = _resolve_tts_job_id(
            chunk_checkpoint_dir,
            transcript_stem=transcript_stem,
            transcript_path=transcript_path,
            job_id=job_id,
        )
        resolved_source = _resolve_tts_source_identity(
            segments,
            transcript_stem=transcript_stem,
            transcript_path=transcript_path,
            source_identity=source_identity,
        )
        resolved_fingerprint = config_fingerprint or build_tts_config_fingerprint(
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
            sample_rate=sample_rate,
            channels=channels,
        )

    # Pre-validate any existing cached WAVs (and optional checkpoints) so disk preflight
    # excludes valid reusable audio while rejecting mismatched or corrupt entries.
    cached_entries: dict[int, tuple[Path, str, ExtractedAudioMetadata]] = {}
    backfill_indices: set[int] = set()
    segment_keys: dict[int, tuple[Path, str]] = {}
    for seg in segments:
        text = seg.english_text.strip()
        if not text:
            continue
        cache_key = compute_tts_cache_key(
            text,
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
            sample_rate=sample_rate,
            channels=channels,
            codec=TTS_AUDIO_CODEC,
        )
        final_wav = output_dir / f"seg_{seg.index:04d}_{cache_key}.wav"
        segment_keys[seg.index] = (final_wav, cache_key)
        if not force:
            cached_meta, needs_backfill = _validate_reusable_segment_audio(
                seg,
                text=text,
                cache_key=cache_key,
                final_wav=final_wav,
                ffprobe_exec=ffprobe_exec,
                sample_rate=sample_rate,
                channels=channels,
                chunk_checkpoint_dir=chunk_checkpoint_dir,
                resolved_job_id=resolved_job_id,
                resolved_source=resolved_source,
                resolved_fingerprint=resolved_fingerprint,
            )
            if cached_meta is not None:
                cached_entries[seg.index] = (final_wav, cache_key, cached_meta)
                if needs_backfill:
                    backfill_indices.add(seg.index)

    estimated_bytes = estimate_tts_required_bytes(
        segments,
        sample_rate=sample_rate,
        channels=channels,
        cached_indices=set(cached_entries),
    )
    if estimated_bytes > 0:
        require_free_space(output_dir, estimated_bytes, safety_margin_ratio=0.15)

    synth_fn = synthesizer or _default_edge_synthesize
    started = time.perf_counter()
    results: list[TTSSegmentResult] = []
    voice_verified = False
    transient_failure_streak = 0
    breaker_reason: str | None = None
    total = len(segments)
    processed_since_flush = 0

    for idx_in_list, seg in enumerate(segments):
        pos = idx_in_list + 1
        text = seg.english_text.strip()
        if not text:
            seg_result = _skipped_segment_result(seg, voice=voice)
            results.append(seg_result)
            _emit_progress(
                progress_callback,
                segment_index=seg.index,
                completed_count=pos,
                total_segments=total,
                status=seg_result.status,
            )
            continue

        final_wav, cache_key = segment_keys[seg.index]

        if seg.index in cached_entries:
            _, _, cached_meta = cached_entries[seg.index]
            try:
                if (
                    seg.index in backfill_indices
                    and chunk_checkpoint_dir is not None
                    and resolved_job_id
                    and resolved_source
                    and resolved_fingerprint
                ):
                    cp_path = _tts_checkpoint_path(chunk_checkpoint_dir, seg.index)
                    _save_tts_segment_checkpoint(
                        cp_path=cp_path,
                        job_id=resolved_job_id,
                        seg=seg,
                        text=text,
                        voice=voice,
                        config_fingerprint=resolved_fingerprint,
                        source_identity=resolved_source,
                        checkpoint_status="completed",
                        seg_status="cached",
                        cache_key=cache_key,
                        audio_path=final_wav,
                        audio_meta=cached_meta,
                        error=None,
                        protected_dirs=checkpoint_protected,
                    )
                seg_result = _cached_segment_result(
                    seg,
                    text=text,
                    voice=voice,
                    final_wav=final_wav,
                    cache_key=cache_key,
                    meta=cached_meta,
                )
                transient_failure_streak = 0
            except Exception as exc:  # noqa: BLE001
                # Keep valid cached WAV untouched, but do not silently swallow checkpoint failure.
                seg_result = _failed_segment_result(
                    seg,
                    text=text,
                    voice=voice,
                    cache_key=cache_key,
                    error=f"Checkpoint backfill failed for valid cached WAV '{final_wav.name}': {exc}",
                )
            results.append(seg_result)
            _emit_progress(
                progress_callback,
                segment_index=seg.index,
                completed_count=pos,
                total_segments=total,
                status=seg_result.status,
            )
            continue

        if not voice_verified:
            try:
                verify_edge_voice(
                    voice,
                    voice_lister=voice_lister,
                    max_retries=max_retries,
                    retry_base_delay=retry_base_delay,
                    retry_max_delay=retry_max_delay,
                    sleep_fn=sleep_fn,
                    jitter_fn=jitter_fn,
                )
                voice_verified = True
            except (TTSInputError, TTSSynthesisError) as exc:
                remaining = segments[idx_in_list:]
                _complete_unattempted_segments(
                    results,
                    remaining,
                    cached_entries=cached_entries,
                    voice=voice,
                    reason=str(exc),
                    progress_callback=progress_callback,
                    total=total,
                )
                partial_result = _build_tts_result(
                    transcript_path=transcript_path,
                    output_dir=output_dir,
                    manifest_path=manifest_path,
                    voice=voice,
                    rate=rate,
                    volume=volume,
                    pitch=pitch,
                    sample_rate=sample_rate,
                    channels=channels,
                    segments=results,
                    started=started,
                )
                save_tts_manifest(partial_result, protected_dirs=manifest_protected)
                if isinstance(exc, TTSInputError):
                    raise
                raise TTSSynthesisError(str(exc), result=partial_result) from exc

        try:
            audio_meta = _synthesize_and_normalize_segment(
                segment=seg,
                text=text,
                cache_key=cache_key,
                final_wav=final_wav,
                temp_dir=paths.temp,
                transcript_stem=transcript_stem,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
                sample_rate=sample_rate,
                channels=channels,
                ffmpeg_exec=ffmpeg_exec,
                ffprobe_exec=ffprobe_exec,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
                synthesizer=synth_fn,
                sleep_fn=sleep_fn,
                jitter_fn=jitter_fn,
            )
        except Exception as exc:  # noqa: BLE001
            # Never delete an existing final WAV on synthesis/FFmpeg/temp-validation failure;
            # temp .part files are cleaned in _synthesize_and_normalize_segment.finally.
            _record_failed_checkpoint_best_effort(
                chunk_checkpoint_dir=chunk_checkpoint_dir,
                resolved_job_id=resolved_job_id,
                resolved_source=resolved_source,
                resolved_fingerprint=resolved_fingerprint,
                seg=seg,
                text=text,
                voice=voice,
                cache_key=cache_key,
                error=str(exc),
                protected_dirs=checkpoint_protected,
            )
            seg_result = _failed_segment_result(
                seg,
                text=text,
                voice=voice,
                cache_key=cache_key,
                error=str(exc),
            )
            # Only transient service/network failures increment the streak; permanent errors
            # neither increment nor reset it (only generated or valid cached segments reset).
            cause = exc.__cause__ if isinstance(exc.__cause__, Exception) else exc
            if _is_retryable_exception(cause) or _is_retryable_exception(exc):
                transient_failure_streak += 1
                if transient_failure_streak >= circuit_breaker_threshold:
                    breaker_reason = (
                        f"TTS circuit breaker opened after {transient_failure_streak} transient synthesis "
                        f"failure(s) without an intervening success or valid cache hit (last error: {exc}). "
                        "Valid existing audio files are preserved; rerun to resume safely."
                    )
        else:
            checkpoint_error: Exception | None = None
            if (
                chunk_checkpoint_dir is not None
                and resolved_job_id
                and resolved_source
                and resolved_fingerprint
            ):
                try:
                    cp_path = _tts_checkpoint_path(chunk_checkpoint_dir, seg.index)
                    _save_tts_segment_checkpoint(
                        cp_path=cp_path,
                        job_id=resolved_job_id,
                        seg=seg,
                        text=text,
                        voice=voice,
                        config_fingerprint=resolved_fingerprint,
                        source_identity=resolved_source,
                        checkpoint_status="completed",
                        seg_status="generated",
                        cache_key=cache_key,
                        audio_path=final_wav,
                        audio_meta=audio_meta,
                        error=None,
                        protected_dirs=checkpoint_protected,
                    )
                except Exception as exc:  # noqa: BLE001
                    checkpoint_error = exc

            if checkpoint_error is not None:
                # Valid WAV was generated and must remain preserved on disk for safe cache recovery,
                # but we must report the checkpoint failure and never falsely mark it completed.
                seg_result = _failed_segment_result(
                    seg,
                    text=text,
                    voice=voice,
                    cache_key=cache_key,
                    error=(
                        f"Checkpoint persistence failed after valid WAV generation "
                        f"('{final_wav.name}' preserved): {checkpoint_error}"
                    ),
                )
            else:
                seg_result = TTSSegmentResult(
                    segment_index=seg.index,
                    source_text=text,
                    voice=voice,
                    audio_path=final_wav,
                    duration_seconds=audio_meta.duration_seconds,
                    original_start=seg.start,
                    original_end=seg.end,
                    status="generated",
                    cache_key=cache_key,
                    sample_rate=audio_meta.sample_rate,
                    channels=audio_meta.channels,
                    codec=audio_meta.codec,
                )
                transient_failure_streak = 0

        results.append(seg_result)
        _emit_progress(
            progress_callback,
            segment_index=seg.index,
            completed_count=pos,
            total_segments=total,
            status=seg_result.status,
        )

        if breaker_reason is not None:
            remaining = segments[idx_in_list + 1 :]
            _complete_unattempted_segments(
                results,
                remaining,
                cached_entries=cached_entries,
                voice=voice,
                reason=breaker_reason,
                progress_callback=progress_callback,
                total=total,
            )
            break

        processed_since_flush += 1
        should_flush = (
            seg_result.status == "failed"
            or (manifest_flush_interval > 0 and processed_since_flush >= manifest_flush_interval)
        )
        if should_flush and pos < total:
            snapshot_segments = _snapshot_manifest_segments(
                results,
                segments[idx_in_list + 1 :],
                cached_entries=cached_entries,
                voice=voice,
            )
            snapshot_result = _build_tts_result(
                transcript_path=transcript_path,
                output_dir=output_dir,
                manifest_path=manifest_path,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
                sample_rate=sample_rate,
                channels=channels,
                segments=snapshot_segments,
                started=started,
            )
            save_tts_manifest(snapshot_result, protected_dirs=manifest_protected)
            processed_since_flush = 0

    tts_result = _build_tts_result(
        transcript_path=transcript_path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        voice=voice,
        rate=rate,
        volume=volume,
        pitch=pitch,
        sample_rate=sample_rate,
        channels=channels,
        segments=results,
        started=started,
    )
    save_tts_manifest(tts_result, protected_dirs=manifest_protected)

    if breaker_reason is not None:
        raise TTSSynthesisError(breaker_reason, result=tts_result)

    if tts_result.failed_count > 0:
        failed_indices = [str(seg.segment_index) for seg in results if seg.status == "failed"]
        raise TTSSynthesisError(
            f"{tts_result.failed_count} of {len(segments)} TTS segment(s) failed "
            f"(indices: {', '.join(failed_indices)}). Manifest saved to: {manifest_path}",
            result=tts_result,
        )

    return tts_result


def synthesize_from_transcript_json(
    transcript_json_path: Path,
    *,
    cache_paths: CachePaths | None = None,
    voice: str = RuntimeSettings.tts_voice,
    rate: str = RuntimeSettings.tts_rate,
    volume: str = RuntimeSettings.tts_volume,
    pitch: str = RuntimeSettings.tts_pitch,
    force: bool = False,
    chunk_checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    source_identity: SourceIdentity | None = None,
    config_fingerprint: str | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: TTSProgressCallback | None = None,
) -> TTSResult:
    """Load Phase 3 transcript JSON and synthesize normalized WAV segments."""
    stem, segments = load_segments_from_transcript_json(transcript_json_path)
    return synthesize_segments(
        segments,
        transcript_stem=stem,
        transcript_path=transcript_json_path,
        cache_paths=cache_paths,
        voice=voice,
        rate=rate,
        volume=volume,
        pitch=pitch,
        force=force,
        chunk_checkpoint_dir=chunk_checkpoint_dir,
        job_id=job_id,
        source_identity=source_identity,
        config_fingerprint=config_fingerprint,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        progress_callback=progress_callback,
    )
