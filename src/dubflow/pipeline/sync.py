"""Phase 5 audio synchronization: pitch-preserving FFmpeg stretch and streaming assembly."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.metadata import (
    MediaProbeError,
    atomic_install_file,
    probe_media,
    resolve_binary,
    same_filesystem,
    summarize_probe_streams,
)
from dubflow.pipeline.sync_models import (
    SyncInputError,
    SyncResult,
    SyncSegmentReport,
    derive_tts_stem,
    resolve_unique_sync_paths,
    save_sync_report,
    sync_report_protected_dirs,
)
from dubflow.pipeline.tts import TTS_AUDIO_CODEC, validate_normalized_wav
from dubflow.utils.storage import require_free_space, unlink_if_exists

STREAM_BLOCK_SECONDS = 5
_AUDIO_ONLY_EXTENSIONS = frozenset({".wav", ".mp3", ".aac", ".flac", ".ogg", ".opus", ".m4a", ".wma"})


class SyncError(RuntimeError):
    """Raised when audio synchronization or FFmpeg processing fails."""


@dataclass(frozen=True)
class SyncProgress:
    """Progress snapshot emitted while synchronizing segments."""

    segment_index: int
    completed_count: int
    total_segments: int
    action: str
    percent: float


SyncProgressCallback = Callable[[SyncProgress], None]


@dataclass(frozen=True)
class _ManifestSegment:
    segment_index: int
    original_start: float
    original_end: float
    status: str
    audio_path: Path | None
    duration_seconds: float


def supports_filter(ffmpeg_bin: str, filter_name: str) -> bool:
    """Return True if the installed FFmpeg binary exposes ``filter_name``."""
    try:
        completed = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return False
    if completed.returncode != 0:
        return False
    return f" {filter_name} " in completed.stdout


def supports_rubberband(ffmpeg_bin: str) -> bool:
    """Return True if the installed FFmpeg binary exposes the ``rubberband`` filter."""
    return supports_filter(ffmpeg_bin, "rubberband")


def build_atempo_filter_chain(tempo: float) -> str:
    """Build a chained ``atempo`` filter string with each stage inside [0.5, 2.0]."""
    if tempo <= 0:
        raise SyncInputError(f"Tempo must be positive, got {tempo}.")
    factors: list[float] = []
    remaining = float(tempo)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def build_stretch_filter(tempo: float, *, use_rubberband: bool) -> tuple[str, str]:
    """Return ``(filter_name, ffmpeg_filter_expr)`` for time-stretching."""
    if use_rubberband:
        return "rubberband", f"rubberband=tempo={tempo:.6f}:pitch=1.0"
    return "atempo", build_atempo_filter_chain(tempo)


def build_ffmpeg_stretch_command(
    input_wav: Path,
    output_wav: Path,
    *,
    filter_expr: str,
    sample_rate: int,
    channels: int,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Construct the FFmpeg command to pitch-preservingly stretch a single segment WAV."""
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(input_wav),
        "-vn",
        "-af",
        filter_expr,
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
        str(output_wav),
    ]


def _load_tts_manifest(tts_manifest_path: Path) -> tuple[dict[str, Any], list[_ManifestSegment]]:
    if not tts_manifest_path.exists() or not tts_manifest_path.is_file():
        raise SyncInputError(f"TTS manifest JSON does not exist: {tts_manifest_path}")

    try:
        payload = json.loads(tts_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncInputError(f"Invalid TTS manifest JSON '{tts_manifest_path.name}': {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise SyncInputError("TTS manifest JSON is missing 'segments' list.")

    parsed: list[_ManifestSegment] = []
    for raw in payload["segments"]:
        if not isinstance(raw, dict):
            raise SyncInputError("Each segment entry in TTS manifest must be an object.")
        try:
            idx = int(raw["segment_index"])
            orig_start = float(raw["original_start"])
            orig_end = float(raw["original_end"])
            status = str(raw["status"])
            audio_raw = raw.get("audio_path")
            audio_path = Path(audio_raw) if audio_raw else None
            dur = float(raw.get("duration_seconds") or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise SyncInputError(f"Invalid segment record in TTS manifest: {exc}") from exc

        if orig_start < 0 or orig_end < orig_start:
            raise SyncInputError(
                f"Invalid timestamps ({orig_start} -> {orig_end}) for segment {idx}."
            )
        if status == "failed":
            raise SyncInputError(
                f"TTS manifest contains failed segment {idx}. Re-run `dubflow tts` before syncing."
            )
        if status in {"generated", "cached"}:
            if audio_path is None or not audio_path.exists() or not audio_path.is_file():
                raise SyncInputError(
                    f"Missing TTS audio file for segment {idx}: {audio_path}"
                )
            if dur <= 0:
                raise SyncInputError(
                    f"TTS audio duration must be positive for segment {idx}, got {dur}."
                )
        elif status != "skipped_empty":
            raise SyncInputError(f"Unsupported TTS segment status '{status}' for segment {idx}.")

        parsed.append(
            _ManifestSegment(
                segment_index=idx,
                original_start=orig_start,
                original_end=orig_end,
                status=status,
                audio_path=audio_path,
                duration_seconds=dur,
            )
        )

    parsed.sort(key=lambda s: (s.original_start, s.segment_index))
    return payload, parsed


def _duration_tolerance_seconds(expected_duration: float) -> float:
    """Allow small container/stream padding (2s..15s cap) while catching wrong media."""
    return max(2.0, min(15.0, 0.01 * float(expected_duration)))


def _resolve_relocated_cache_paths(
    *,
    meta_path: Path,
    meta_payload: dict[str, Any],
    recorded_audio: Path,
    expected_audio: Path,
    recorded_video: Path,
    cache_paths: CachePaths,
) -> Path | None:
    """Validate and resolve a migrated cache video path when exact paths moved roots.

    Returns the validated destination video ``Path`` inside ``cache_paths.downloads`` when
    ``meta_payload['metadata_path']``, ``recorded_audio``, and ``recorded_video`` prove a
    single consistent relocated ingest structure (``<old_root>/Audio/...`` and
    ``<old_root>/Downloads/...`` -> ``cache_paths``), or ``None`` if relocation evidence is
    absent or inconsistent.
    """
    resolved_cache_audio = cache_paths.audio.resolve()
    resolved_cache_downloads = cache_paths.downloads.resolve()

    if meta_path.parent.resolve() != resolved_cache_audio:
        return None
    if expected_audio.parent.resolve() != resolved_cache_audio:
        return None
    if not expected_audio.exists() or not expected_audio.is_file() or expected_audio.stat().st_size <= 0:
        return None

    # Old recorded audio path must no longer exist at its prior root and must match Audio/<name>.
    if recorded_audio.exists():
        return None
    if recorded_audio.name != expected_audio.name:
        return None
    if recorded_audio.parent.name.lower() != cache_paths.audio.name.lower():
        return None

    # Require recorded metadata_path provenance from the exact same old Audio directory.
    meta_recorded_raw = str(meta_payload.get("metadata_path") or "").strip()
    if not meta_recorded_raw:
        return None
    meta_recorded = Path(meta_recorded_raw)
    if meta_recorded.name != meta_path.name or meta_recorded.parent != recorded_audio.parent:
        return None

    old_cache_root = recorded_audio.parent.parent
    # Case A: video also came from the same old cache root's Downloads directory and moved to active Downloads.
    if (
        recorded_video.parent.name.lower() == cache_paths.downloads.name.lower()
        and recorded_video.parent.parent == old_cache_root
        and not recorded_video.exists()
    ):
        return cache_paths.downloads / recorded_video.name

    # Case B: video already points directly inside active cache_paths.downloads and matches extracted audio stem.
    if (
        recorded_video.parent.resolve() == resolved_cache_downloads
        and bool(re.fullmatch(rf"{re.escape(recorded_video.stem)}(?:_\d+)?", expected_audio.stem))
    ):
        return recorded_video

    return None


def _validate_probed_source_video(
    video_path: Path,
    *,
    origin_label: str,
    ffprobe_bin: str | None = None,
    expected_duration: float | None = None,
) -> float:
    """Validate file existence, non-empty size, ffprobe video stream, and duration bounds."""
    if not video_path.exists() or not video_path.is_file():
        raise SyncInputError(
            f"Resolved source video ({origin_label}) does not exist: {video_path}"
        )
    if video_path.stat().st_size <= 0:
        raise SyncInputError(
            f"Resolved source video ({origin_label}) is empty: {video_path}"
        )
    if video_path.suffix.lower() in _AUDIO_ONLY_EXTENSIONS:
        raise SyncInputError(
            f"Resolved source path ({origin_label}) is an audio file, not a video: {video_path}"
        )

    try:
        probe_data = probe_media(video_path, ffprobe_bin=ffprobe_bin)
        _, _, probed_duration, _ = summarize_probe_streams(probe_data)
    except MediaProbeError as exc:
        raise SyncInputError(
            f"Failed to probe source video ({origin_label}) '{video_path.name}': {exc}"
        ) from exc

    streams = probe_data.get("streams", [])
    if not any(isinstance(s, dict) and s.get("codec_type") == "video" for s in streams):
        raise SyncInputError(
            f"Resolved source media ({origin_label}) contains no video stream: {video_path}"
        )
    if probed_duration is None or probed_duration <= 0:
        raise SyncInputError(
            f"Resolved source video ({origin_label}) has invalid duration: {video_path}"
        )

    if expected_duration is not None:
        tolerance = _duration_tolerance_seconds(expected_duration)
        if abs(probed_duration - float(expected_duration)) > tolerance:
            raise SyncInputError(
                f"Probed source video duration ({probed_duration:.3f}s, {origin_label}) conflicts "
                f"with expected duration ({float(expected_duration):.3f}s; tolerance {tolerance:.3f}s)."
            )

    return round(probed_duration, 3)


def _extract_video_from_ingest_metadata(
    meta_path: Path,
    *,
    cache_paths: CachePaths,
    expected_audio_path: Path | None,
    expected_duration: float | None,
    ffprobe_bin: str | None = None,
) -> tuple[Path, float]:
    try:
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncInputError(f"Invalid ingest metadata JSON '{meta_path.name}': {exc}") from exc

    if not isinstance(meta_payload, dict):
        raise SyncInputError(f"Ingest metadata JSON '{meta_path.name}' root must be an object.")

    audio_section = meta_payload.get("audio")
    video_section = meta_payload.get("video")
    if not isinstance(audio_section, dict) or not isinstance(video_section, dict):
        raise SyncInputError(
            f"Ingest metadata '{meta_path.name}' must contain both 'audio' and 'video' sections."
        )

    meta_audio_raw = str(audio_section.get("audio_path") or "").strip()
    if not meta_audio_raw:
        raise SyncInputError(
            f"Ingest metadata '{meta_path.name}' does not record an extracted audio path."
        )
    meta_audio_path = Path(meta_audio_raw)

    audio_dur: float | None = None
    video_dur: float | None = None
    for raw_val, label in (
        (audio_section.get("duration_seconds"), "audio"),
        (video_section.get("duration_seconds"), "video"),
    ):
        if raw_val is not None:
            try:
                parsed = float(raw_val)
                if parsed > 0:
                    if label == "audio":
                        audio_dur = parsed
                    else:
                        video_dur = parsed
            except (TypeError, ValueError):
                pass

    meta_dur_val = audio_dur or video_dur
    if meta_dur_val is None or meta_dur_val <= 0:
        raise SyncInputError(
            f"Ingest metadata '{meta_path.name}' does not contain a valid positive duration."
        )

    if audio_dur is not None and video_dur is not None:
        internal_tol = _duration_tolerance_seconds(meta_dur_val)
        if abs(audio_dur - video_dur) > internal_tol:
            raise SyncInputError(
                f"Ingest metadata '{meta_path.name}' has inconsistent audio ({audio_dur:.3f}s) "
                f"and video ({video_dur:.3f}s) durations."
            )

    if expected_duration is not None:
        tolerance = _duration_tolerance_seconds(expected_duration)
        if abs(float(expected_duration) - meta_dur_val) > tolerance:
            raise SyncInputError(
                f"Ingest metadata duration ({meta_dur_val:.3f}s) conflicts with transcript duration "
                f"({float(expected_duration):.3f}s; tolerance {tolerance:.3f}s) in '{meta_path.name}'."
            )

    video_raw = str(video_section.get("video_path") or "").strip()
    if not video_raw:
        raise SyncInputError(
            f"Ingest metadata '{meta_path.name}' does not record a source video path."
        )
    candidate_video = Path(video_raw)

    if expected_audio_path is not None:
        exact_audio_match = False
        try:
            exact_audio_match = meta_audio_path.resolve() == expected_audio_path.resolve()
        except OSError:
            pass
        if not exact_audio_match:
            relocated_video = _resolve_relocated_cache_paths(
                meta_path=meta_path,
                meta_payload=meta_payload,
                recorded_audio=meta_audio_path,
                expected_audio=expected_audio_path,
                recorded_video=candidate_video,
                cache_paths=cache_paths,
            )
            if relocated_video is None:
                raise SyncInputError(
                    f"Ingest metadata '{meta_path.name}' references audio '{meta_audio_raw}', "
                    f"which does not match transcript audio '{expected_audio_path}'."
                )
            candidate_video = relocated_video

    _validate_probed_source_video(
        candidate_video,
        origin_label=f"recorded in '{meta_path.name}'",
        ffprobe_bin=ffprobe_bin,
        expected_duration=expected_duration if expected_duration is not None else meta_dur_val,
    )
    return candidate_video, meta_dur_val


def resolve_original_duration(
    *,
    stem: str,
    cache_paths: CachePaths,
    tts_payload: dict[str, Any],
    transcript_path: Path | None = None,
    source_media_path: Path | None = None,
    ffprobe_bin: str | None = None,
) -> tuple[float, Path | None, Path]:
    """Resolve exact original media duration and ffprobe-validated source video without estimation.

    Returns ``(duration_seconds, resolved_transcript_path, resolved_source_media_path)``.
    """
    resolved_transcript = transcript_path
    if resolved_transcript is None and tts_payload.get("transcript_path"):
        candidate = Path(str(tts_payload["transcript_path"]))
        if candidate.exists() and candidate.is_file():
            resolved_transcript = candidate

    tr_audio_path: Path | None = None
    tr_dur: float | None = None
    tr_direct_video_raw = ""

    if resolved_transcript is not None and resolved_transcript.exists():
        try:
            tr_payload = json.loads(resolved_transcript.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SyncInputError(
                f"Failed to read transcript JSON '{resolved_transcript.name}': {exc}"
            ) from exc

        if not isinstance(tr_payload, dict):
            raise SyncInputError(f"Transcript JSON '{resolved_transcript.name}' root must be an object.")

        tr_section = tr_payload.get("transcription") or {}
        if not isinstance(tr_section, dict):
            tr_section = {}

        tr_dur_raw = tr_section.get("duration_seconds")
        if tr_dur_raw is not None:
            try:
                parsed_dur = float(tr_dur_raw)
            except (TypeError, ValueError) as exc:
                raise SyncInputError(
                    f"Invalid duration_seconds in transcript JSON '{resolved_transcript.name}': {exc}"
                ) from exc
            if not math.isfinite(parsed_dur) or parsed_dur <= 0:
                raise SyncInputError(
                    f"Transcript JSON '{resolved_transcript.name}' has non-positive or non-finite "
                    f"duration_seconds ({parsed_dur!r})."
                )
            tr_dur = parsed_dur

        tr_audio_raw = str(tr_section.get("audio_path") or "").strip()
        tr_audio_path = Path(tr_audio_raw) if tr_audio_raw else None
        tr_direct_video_raw = str(
            tr_payload.get("source_video_path") or tr_payload.get("video_path") or ""
        ).strip()
        tr_metadata_raw = str(tr_payload.get("metadata_path") or "").strip()
    else:
        tr_metadata_raw = ""

    if source_media_path is not None:
        probed_duration = _validate_probed_source_video(
            source_media_path,
            origin_label=f"explicit --source-media '{source_media_path.name}'",
            ffprobe_bin=ffprobe_bin,
            expected_duration=tr_dur,
        )
        return probed_duration, resolved_transcript, source_media_path

    if resolved_transcript is not None and resolved_transcript.exists() and tr_dur is not None:
        meta_candidates: list[Path] = []
        if tr_metadata_raw:
            meta_candidates.append(Path(tr_metadata_raw))
        if tr_audio_path is not None:
            meta_candidates.append(tr_audio_path.parent / f"{tr_audio_path.stem}.metadata.json")
            meta_candidates.append(cache_paths.audio / f"{tr_audio_path.stem}.metadata.json")
        meta_candidates.append(cache_paths.audio / f"{stem}.metadata.json")

        seen_meta: set[Path] = set()
        for candidate_meta in meta_candidates:
            if candidate_meta in seen_meta:
                continue
            seen_meta.add(candidate_meta)
            if candidate_meta.exists() and candidate_meta.is_file():
                resolved_video, _ = _extract_video_from_ingest_metadata(
                    candidate_meta,
                    cache_paths=cache_paths,
                    expected_audio_path=tr_audio_path,
                    expected_duration=tr_dur,
                    ffprobe_bin=ffprobe_bin,
                )
                return round(tr_dur, 3), resolved_transcript, resolved_video

        if tr_direct_video_raw:
            candidate_direct = Path(tr_direct_video_raw)
            _validate_probed_source_video(
                candidate_direct,
                origin_label=f"recorded in '{resolved_transcript.name}'",
                ffprobe_bin=ffprobe_bin,
                expected_duration=tr_dur,
            )
            return round(tr_dur, 3), resolved_transcript, candidate_direct

        raise SyncInputError(
            f"Could not resolve original source video path for transcript '{resolved_transcript.name}'. "
            f"Ensure matching ingest metadata JSON exists in '{cache_paths.audio}' or pass --source-media."
        )

    ingest_meta = cache_paths.audio / f"{stem}.metadata.json"
    if ingest_meta.exists() and ingest_meta.is_file():
        resolved_video, meta_dur = _extract_video_from_ingest_metadata(
            ingest_meta,
            cache_paths=cache_paths,
            expected_audio_path=tr_audio_path,
            expected_duration=tr_dur,
            ffprobe_bin=ffprobe_bin,
        )
        return round(meta_dur, 3), resolved_transcript, resolved_video

    raise SyncInputError(
        "Could not determine exact original media duration and source video path. "
        "Provide --transcript (with matching ingest metadata) or --source-media."
    )


def estimate_sync_disk_requirements(
    manifest_segments: list[_ManifestSegment],
    *,
    original_duration: float,
    sample_rate: int,
    channels: int,
) -> tuple[int, int]:
    """Return ``(assembled_wav_plus_report_bytes, max_temp_segment_bytes)`` without loading audio."""
    cursor = 0.0
    max_seg_dur = 0.0
    for seg in manifest_segments:
        if seg.status == "skipped_empty":
            continue
        start = max(seg.original_start, cursor)
        cursor = start + seg.duration_seconds
        if seg.duration_seconds > max_seg_dur:
            max_seg_dur = seg.duration_seconds

    est_duration = max(original_duration, cursor)
    bytes_per_sec = sample_rate * channels * 2
    assembled_bytes = int(math.ceil(est_duration * bytes_per_sec)) + 4096 + (512 * 1024)
    temp_seg_bytes = (
        (int(math.ceil(max_seg_dur * bytes_per_sec)) + 4096) if max_seg_dur > 0 else 0
    )
    return assembled_bytes, temp_seg_bytes


def _stretch_segment_wav(
    *,
    input_wav: Path,
    temp_wav: Path,
    tempo: float,
    sample_rate: int,
    channels: int,
    ffmpeg_exec: str,
    ffprobe_exec: str,
    use_rubberband: bool,
    allow_atempo_fallback: bool,
) -> tuple[float, str]:
    """Stretch ``input_wav`` into ``temp_wav`` via FFmpeg and return ``(actual_dur, filter_name)``."""
    filter_order: list[bool] = []
    if use_rubberband:
        filter_order.append(True)
    if allow_atempo_fallback:
        filter_order.append(False)
    if not filter_order:
        raise SyncError("Neither FFmpeg 'rubberband' nor 'atempo' filter is available.")
    last_error = ""

    for try_rb in filter_order:
        filter_name, filter_expr = build_stretch_filter(tempo, use_rubberband=try_rb)
        unlink_if_exists(temp_wav)
        cmd = build_ffmpeg_stretch_command(
            input_wav=input_wav,
            output_wav=temp_wav,
            filter_expr=filter_expr,
            sample_rate=sample_rate,
            channels=channels,
            ffmpeg_bin=ffmpeg_exec,
        )
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode != 0 or not temp_wav.exists():
            last_error = completed.stderr.strip() or f"exit code {completed.returncode}"
            continue

        try:
            meta = validate_normalized_wav(
                temp_wav,
                expected_sample_rate=sample_rate,
                expected_channels=channels,
                ffprobe_bin=ffprobe_exec,
            )
            return meta.duration_seconds, filter_name
        except MediaProbeError as exc:
            last_error = str(exc)
            unlink_if_exists(temp_wav)

    raise SyncError(f"FFmpeg time-stretch failed for '{input_wav.name}': {last_error}")


def _write_silence_samples(
    out_wav: sf.SoundFile,
    num_samples: int,
    *,
    sample_rate: int,
    channels: int,
) -> int:
    """Stream exact ``num_samples`` of silence in bounded memory blocks."""
    if num_samples <= 0:
        return 0
    block_frames = sample_rate * STREAM_BLOCK_SECONDS
    zero_block = np.zeros(
        (min(block_frames, num_samples), channels) if channels > 1 else min(block_frames, num_samples),
        dtype=np.int16,
    )
    remaining = num_samples
    written = 0
    while remaining > 0:
        chunk_len = min(block_frames, remaining)
        if chunk_len == len(zero_block):
            out_wav.write(zero_block)
        else:
            out_wav.write(zero_block[:chunk_len])
        written += chunk_len
        remaining -= chunk_len
    return written


def _stream_wav_into_output(
    src_wav_path: Path,
    out_wav: sf.SoundFile,
    *,
    sample_rate: int,
    expected_channels: int,
) -> int:
    """Copy PCM_16 blocks from ``src_wav_path`` into ``out_wav`` without loading full files."""
    written = 0
    with sf.SoundFile(str(src_wav_path), mode="r") as src:
        if src.samplerate != sample_rate or src.channels != expected_channels:
            raise SyncError(
                f"Segment audio format mismatch in '{src_wav_path.name}': "
                f"{src.samplerate} Hz / {src.channels} ch "
                f"(expected {sample_rate} Hz / {expected_channels} ch)."
            )
        for block in src.blocks(blocksize=sample_rate, dtype="int16", always_2d=(expected_channels > 1)):
            if len(block) == 0:
                continue
            out_wav.write(block)
            written += len(block)
    return written


def _estimate_absorbable_downstream_shift(
    manifest_segments: list[_ManifestSegment],
    next_active_starts: list[float],
    *,
    start_pos: int,
    max_shift: float,
    origin_time: float,
    max_lookahead_seconds: float = 45.0,
) -> float:
    """Estimate how much inherited shift upcoming downstream pauses can absorb."""
    if max_shift <= 0.0 or start_pos >= len(manifest_segments):
        return 0.0
    cumulative_slack = 0.0
    peak_slack = 0.0
    for idx in range(start_pos, len(manifest_segments)):
        future_seg = manifest_segments[idx]
        if future_seg.status == "skipped_empty":
            continue
        if (future_seg.original_start - origin_time) > max_lookahead_seconds:
            break
        future_slot_end = next_active_starts[idx]
        future_slot_dur = future_slot_end - future_seg.original_start
        cumulative_slack += future_slot_dur - max(0.0, future_seg.duration_seconds)
        if cumulative_slack > peak_slack:
            peak_slack = cumulative_slack
            if peak_slack >= max_shift:
                return max_shift
    return max(0.0, peak_slack)


def synchronize_from_tts_manifest(
    tts_manifest_path: Path,
    *,
    transcript_path: Path | None = None,
    source_media_path: Path | None = None,
    cache_paths: CachePaths | None = None,
    max_tempo: float = RuntimeSettings.sync_max_tempo,
    use_rubberband: bool = RuntimeSettings.sync_use_rubberband,
    force: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: SyncProgressCallback | None = None,
) -> SyncResult:
    """Synchronize Phase 4 TTS segments into one continuous dubbed WAV matching original duration."""
    if max_tempo < 1.0:
        raise SyncInputError(f"max_tempo must be >= 1.0, got {max_tempo}.")

    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    try:
        ffmpeg_exec = resolve_binary("ffmpeg", ffmpeg_bin)
        ffprobe_exec = resolve_binary("ffprobe", ffprobe_bin)
    except MediaProbeError as exc:
        raise SyncError(str(exc)) from exc

    stem = derive_tts_stem(tts_manifest_path)
    tts_payload, manifest_segments = _load_tts_manifest(tts_manifest_path)

    sample_rate = int(tts_payload.get("sample_rate") or RuntimeSettings.tts_sample_rate)
    channels = int(tts_payload.get("channels") or RuntimeSettings.tts_channels)
    codec = str(tts_payload.get("codec") or TTS_AUDIO_CODEC)
    if codec != TTS_AUDIO_CODEC:
        raise SyncInputError(f"Unsupported TTS manifest codec '{codec}'; expected '{TTS_AUDIO_CODEC}'.")

    original_duration, resolved_transcript, resolved_source_media = resolve_original_duration(
        stem=stem,
        cache_paths=paths,
        tts_payload=tts_payload,
        transcript_path=transcript_path,
        source_media_path=source_media_path,
        ffprobe_bin=ffprobe_exec,
    )

    output_dir = paths.audio / "synced" / stem
    output_audio_path, report_path = resolve_unique_sync_paths(output_dir, stem, force=force)

    assembled_bytes, temp_seg_bytes = estimate_sync_disk_requirements(
        manifest_segments,
        original_duration=original_duration,
        sample_rate=sample_rate,
        channels=channels,
    )
    if same_filesystem(paths.temp, output_dir):
        require_free_space(
            output_dir,
            assembled_bytes + temp_seg_bytes,
            safety_margin_ratio=0.15,
        )
    else:
        require_free_space(
            paths.temp,
            assembled_bytes + temp_seg_bytes,
            safety_margin_ratio=0.15,
        )
        require_free_space(
            output_dir,
            assembled_bytes,
            safety_margin_ratio=0.15,
        )

    temp_assembled_wav = paths.temp / f"{output_audio_path.stem}.part.wav"
    unlink_if_exists(temp_assembled_wav)

    rubberband_available = use_rubberband and supports_rubberband(ffmpeg_exec)
    atempo_available = supports_filter(ffmpeg_exec, "atempo")
    started = time.perf_counter()

    # Precompute next active segment start for each manifest entry so look-ahead skips empty gaps.
    next_active_starts: list[float] = [original_duration] * len(manifest_segments)
    next_start = original_duration
    for idx in range(len(manifest_segments) - 1, -1, -1):
        next_active_starts[idx] = next_start
        if manifest_segments[idx].status != "skipped_empty":
            next_start = manifest_segments[idx].original_start

    reports: list[SyncSegmentReport] = []
    warnings: list[str] = []
    timeline_cursor = 0.0
    samples_written = 0
    total_segments = len(manifest_segments)
    naturally_placed = 0
    time_stretched = 0
    tempo_capped_count = 0
    shifted_count = 0
    skipped_empty = 0
    failed_count = 0
    temp_segment_files: list[Path] = []

    try:
        with sf.SoundFile(
            str(temp_assembled_wav),
            mode="w",
            samplerate=sample_rate,
            channels=channels,
            subtype="PCM_16",
        ) as out_wav:
            for pos, seg in enumerate(manifest_segments, start=1):
                if seg.status == "skipped_empty":
                    skipped_empty += 1
                    report = SyncSegmentReport(
                        segment_index=seg.segment_index,
                        status="skipped_empty",
                        action="skipped_empty",
                        original_start=seg.original_start,
                        original_end=seg.original_end,
                        placement_start=seg.original_start,
                        placement_end=seg.original_start,
                        target_start_sample=round(seg.original_start * sample_rate),
                        actual_start_sample=samples_written,
                        actual_end_sample=samples_written,
                        tts_duration_seconds=0.0,
                        synchronized_duration_seconds=0.0,
                        applied_tempo=1.0,
                        tempo_capped=False,
                        shifted=False,
                        shift_seconds=0.0,
                        overlap_adjusted=False,
                        sample_shift_samples=0,
                        source_audio_path=None,
                        note="Empty translation segment skipped.",
                    )
                    reports.append(report)
                    if progress_callback is not None:
                        progress_callback(
                            SyncProgress(
                                segment_index=seg.segment_index,
                                completed_count=pos,
                                total_segments=total_segments,
                                action=report.action,
                                percent=(pos / total_segments) * 100.0 if total_segments else 100.0,
                            )
                        )
                    continue

                assert seg.audio_path is not None
                seg_meta = validate_normalized_wav(
                    seg.audio_path,
                    expected_sample_rate=sample_rate,
                    expected_channels=channels,
                    ffprobe_bin=ffprobe_exec,
                )
                tts_dur = seg_meta.duration_seconds

                # Dynamic timeline recalculation from updated cursor after any shift.
                placement_start = max(seg.original_start, timeline_cursor)
                raw_shift = max(0.0, placement_start - seg.original_start)
                shifted = placement_start > (seg.original_start + 1e-6)
                shift_seconds = round(raw_shift, 3)

                slot_end = next_active_starts[pos - 1]
                unshifted_window = max(0.0, slot_end - seg.original_start)
                raw_window = slot_end - placement_start
                absorbable_shift = _estimate_absorbable_downstream_shift(
                    manifest_segments,
                    next_active_starts,
                    start_pos=pos,
                    max_shift=raw_shift,
                    origin_time=seg.original_start,
                )
                available_window = max(0.0, min(unshifted_window, raw_window + absorbable_shift))
                applied_tempo = 1.0
                tempo_capped = False
                stretch_filter: str | None = None
                audio_to_stream = seg.audio_path
                stretched_temp_wav: Path | None = None
                note: str | None = None

                if tts_dur <= available_window + 1e-4:
                    actual_dur = tts_dur
                    action = "shifted_natural" if shifted else "placed_natural"
                else:
                    if available_window <= 0.0:
                        applied_tempo = max_tempo
                        tempo_capped = True
                    else:
                        needed_tempo = tts_dur / available_window
                        if needed_tempo > max_tempo:
                            applied_tempo = max_tempo
                            tempo_capped = True
                        else:
                            applied_tempo = needed_tempo

                    stretched_temp_wav = paths.temp / f"{output_audio_path.stem}_seg_{seg.segment_index:04d}.part.wav"
                    temp_segment_files.append(stretched_temp_wav)
                    actual_dur, stretch_filter = _stretch_segment_wav(
                        input_wav=seg.audio_path,
                        temp_wav=stretched_temp_wav,
                        tempo=applied_tempo,
                        sample_rate=sample_rate,
                        channels=channels,
                        ffmpeg_exec=ffmpeg_exec,
                        ffprobe_exec=ffprobe_exec,
                        use_rubberband=rubberband_available,
                        allow_atempo_fallback=atempo_available,
                    )
                    audio_to_stream = stretched_temp_wav
                    time_stretched += 1

                    if tempo_capped:
                        tempo_capped_count += 1
                        action = "stretched_capped_and_shifted" if shifted else "stretched_capped"
                        overrun = max(0.0, actual_dur - available_window)
                        note = (
                            f"Required tempo exceeded max {max_tempo:.2f}x; capped at {max_tempo:.2f}x "
                            f"(overrun {overrun:.3f}s without truncation)."
                        )
                        warnings.append(f"Segment {seg.segment_index}: {note}")
                    else:
                        action = "stretched_and_shifted" if shifted else "time_stretched"

                # Strict integer-sample overlap check before writing any audio blocks.
                target_start_sample = round(placement_start * sample_rate)
                if target_start_sample < samples_written:
                    overlap_adjusted = True
                    sample_shift_samples = samples_written - target_start_sample
                    effective_start_sample = samples_written
                    warnings.append(
                        f"Segment {seg.segment_index} integer sample target ({target_start_sample}) "
                        f"preceded written cursor ({samples_written}); advanced by {sample_shift_samples} sample(s)."
                    )
                else:
                    overlap_adjusted = False
                    sample_shift_samples = 0
                    effective_start_sample = target_start_sample

                effective_shifted = shifted or overlap_adjusted
                if effective_shifted:
                    shifted_count += 1
                    if shifted:
                        warnings.append(
                            f"Segment {seg.segment_index} shifted forward by {shift_seconds:.3f}s "
                            f"(from {seg.original_start:.3f}s to {placement_start:.3f}s) to avoid overlap."
                        )
                    if action == "placed_natural":
                        action = "shifted_natural"
                    elif action == "time_stretched":
                        action = "stretched_and_shifted"
                    elif action == "stretched_capped":
                        action = "stretched_capped_and_shifted"
                elif action == "placed_natural":
                    naturally_placed += 1

                gap_samples = effective_start_sample - samples_written
                samples_written += _write_silence_samples(
                    out_wav,
                    gap_samples,
                    sample_rate=sample_rate,
                    channels=channels,
                )

                actual_start_sample = samples_written
                written_seg_samples = _stream_wav_into_output(
                    audio_to_stream,
                    out_wav,
                    sample_rate=sample_rate,
                    expected_channels=channels,
                )
                samples_written += written_seg_samples
                actual_end_sample = samples_written

                if stretched_temp_wav is not None:
                    unlink_if_exists(stretched_temp_wav)

                actual_placement_start = round(actual_start_sample / sample_rate, 3)
                actual_placement_end = round(actual_end_sample / sample_rate, 3)
                timeline_cursor = actual_end_sample / sample_rate

                report = SyncSegmentReport(
                    segment_index=seg.segment_index,
                    status="ok",
                    action=action,
                    original_start=seg.original_start,
                    original_end=seg.original_end,
                    placement_start=actual_placement_start,
                    placement_end=actual_placement_end,
                    target_start_sample=target_start_sample,
                    actual_start_sample=actual_start_sample,
                    actual_end_sample=actual_end_sample,
                    tts_duration_seconds=round(tts_dur, 3),
                    synchronized_duration_seconds=round(written_seg_samples / sample_rate, 3),
                    applied_tempo=round(applied_tempo, 4),
                    tempo_capped=tempo_capped,
                    shifted=shifted or overlap_adjusted,
                    shift_seconds=round(max(0.0, actual_placement_start - seg.original_start), 3),
                    overlap_adjusted=overlap_adjusted,
                    sample_shift_samples=sample_shift_samples,
                    source_audio_path=seg.audio_path,
                    stretch_filter=stretch_filter,
                    note=note,
                )
                reports.append(report)
                if progress_callback is not None:
                    progress_callback(
                        SyncProgress(
                            segment_index=seg.segment_index,
                            completed_count=pos,
                            total_segments=total_segments,
                            action=report.action,
                            percent=(pos / total_segments) * 100.0 if total_segments else 100.0,
                        )
                    )

            target_total_samples = round(original_duration * sample_rate)
            if samples_written < target_total_samples:
                samples_written += _write_silence_samples(
                    out_wav,
                    target_total_samples - samples_written,
                    sample_rate=sample_rate,
                    channels=channels,
                )

        tail_overflow_seconds = round(
            max(0.0, (samples_written - target_total_samples) / sample_rate),
            3,
        )
        if tail_overflow_seconds > 0.0:
            warnings.append(
                f"Final dubbed audio exceeds original duration ({original_duration:.3f}s) "
                f"by {tail_overflow_seconds:.3f}s; complete speech preserved without truncation."
            )

        validate_normalized_wav(
            temp_assembled_wav,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            ffprobe_bin=ffprobe_exec,
        )
        atomic_install_file(temp_assembled_wav, output_audio_path)
        final_meta = validate_normalized_wav(
            output_audio_path,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            ffprobe_bin=ffprobe_exec,
        )
    except Exception:
        unlink_if_exists(temp_assembled_wav)
        raise
    finally:
        unlink_if_exists(temp_assembled_wav)
        for tmp in temp_segment_files:
            unlink_if_exists(tmp)

    elapsed = round(time.perf_counter() - started, 3)
    sync_status = "completed_with_warnings" if (warnings or tail_overflow_seconds > 0.0) else "ok"

    result = SyncResult(
        tts_manifest_path=tts_manifest_path,
        transcript_path=resolved_transcript,
        source_media_path=resolved_source_media,
        output_audio_path=output_audio_path,
        report_path=report_path,
        status=sync_status,
        sample_rate=final_meta.sample_rate,
        channels=final_meta.channels,
        codec=final_meta.codec,
        original_duration_seconds=original_duration,
        assembled_duration_seconds=final_meta.duration_seconds,
        tail_overflow_seconds=tail_overflow_seconds,
        max_tempo=max_tempo,
        naturally_placed_count=naturally_placed,
        time_stretched_count=time_stretched,
        tempo_capped_count=tempo_capped_count,
        shifted_count=shifted_count,
        skipped_empty_count=skipped_empty,
        failed_count=failed_count,
        segments=reports,
        warnings=warnings,
        processing_seconds=elapsed,
    )
    save_sync_report(result, protected_dirs=sync_report_protected_dirs(paths))
    return result
