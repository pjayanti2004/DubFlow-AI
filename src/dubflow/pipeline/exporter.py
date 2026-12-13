"""Phase 6 final MP4 video muxing, fallback handling, and ffprobe validation."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.export_models import (
    DurationMismatchError,
    ExportError,
    ExportInputError,
    ExportResult,
    ExportValidationReport,
    derive_sync_stem,
    export_report_protected_dirs,
    resolve_unique_export_paths,
    save_export_report,
)
from dubflow.pipeline.metadata import (
    ExtractedAudioMetadata,
    MediaProbeError,
    atomic_install_file,
    parse_extracted_audio_metadata,
    probe_media,
    resolve_binary,
    same_filesystem,
)
from dubflow.utils.storage import require_free_space

MP4_COPY_COMPATIBLE_CODECS = frozenset({"h264", "hevc", "av1", "mpeg4"})

_INELIGIBLE_FALLBACK_PATTERNS = (
    "no space left",
    "disk full",
    "not enough space",
    "device full",
    "permission denied",
    "access is denied",
    "operation not permitted",
    "no such file or directory",
    "does not exist",
    "invalid argument",
    "invalid data found",
    "moov atom not found",
    "ebml header parsing failed",
    "corrupt",
    "error reading header",
)


@dataclass(frozen=True)
class ExportProgress:
    """Progress snapshot emitted while FFmpeg muxes the final MP4."""

    processed_seconds: float
    total_seconds: float
    percent: float
    video_mode: str


ExportProgressCallback = Callable[[ExportProgress], None]


@dataclass(frozen=True)
class SourceVideoInfo:
    """Inspected stream and container properties of the source video."""

    video_path: Path
    container_duration_seconds: float
    video_stream_duration_seconds: float | None
    video_codec: str
    resolution: str
    fps: str
    rotation: int | None


def _unlink_if_exists(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "N/A":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "N/A":
            return None
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def extract_video_rotation(video_stream: dict[str, Any]) -> int | None:
    """Extract display-matrix or tag rotation angle in degrees, if present."""
    for side in video_stream.get("side_data_list") or []:
        if isinstance(side, dict) and "rotation" in side:
            rot = _safe_int(side.get("rotation"))
            if rot is not None:
                return rot
    tags = video_stream.get("tags") or {}
    if isinstance(tags, dict) and "rotate" in tags:
        return _safe_int(tags.get("rotate"))
    return None


def is_stream_copy_compatible(video_codec: str) -> bool:
    """Return True if ``video_codec`` supports direct MP4 stream copying."""
    return video_codec.strip().lower() in MP4_COPY_COMPATIBLE_CODECS


def is_fallback_eligible_error(stderr_text: str) -> bool:
    """Return True only when FFmpeg error reflects muxing/codec compatibility, not I/O or corruption."""
    lower = stderr_text.lower()
    if any(pattern in lower for pattern in _INELIGIBLE_FALLBACK_PATTERNS):
        return False
    return True


def inspect_source_video(video_path: Path, ffprobe_bin: str) -> SourceVideoInfo:
    """Inspect source video container duration, codec, resolution, FPS, and rotation."""
    try:
        probe_data = probe_media(video_path, ffprobe_bin=ffprobe_bin)
    except MediaProbeError as exc:
        raise ExportInputError(f"Failed to probe source video '{video_path.name}': {exc}") from exc

    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ExportInputError(f"Source file contains no video stream: {video_path}")

    video_stream_dur = _safe_float(video_stream.get("duration"))
    container_dur = _safe_float(fmt.get("duration")) or video_stream_dur
    if container_dur is None or container_dur <= 0:
        raise ExportInputError(f"Source video has missing or invalid duration: {video_path}")

    codec = str(video_stream.get("codec_name") or "").strip()
    width = _safe_int(video_stream.get("width"))
    height = _safe_int(video_stream.get("height"))
    if not codec or not width or not height:
        raise ExportInputError(f"Source video stream lacks codec or dimensions: {video_path}")

    avg_fps = str(video_stream.get("avg_frame_rate") or "0/0")
    r_fps = str(video_stream.get("r_frame_rate") or "0/0")
    fps = avg_fps if avg_fps not in {"0/0", "N/A", ""} else r_fps

    return SourceVideoInfo(
        video_path=video_path,
        container_duration_seconds=round(container_dur, 6),
        video_stream_duration_seconds=round(video_stream_dur, 6) if video_stream_dur is not None else None,
        video_codec=codec,
        resolution=f"{width}x{height}",
        fps=fps,
        rotation=extract_video_rotation(video_stream),
    )


def inspect_dubbed_audio(audio_path: Path, ffprobe_bin: str) -> ExtractedAudioMetadata:
    """Validate and inspect the synchronized dubbed WAV file."""
    try:
        probe_data = probe_media(audio_path, ffprobe_bin=ffprobe_bin)
        return parse_extracted_audio_metadata(audio_path, probe_data)
    except MediaProbeError as exc:
        raise ExportInputError(f"Invalid dubbed audio WAV '{audio_path.name}': {exc}") from exc


def build_ffmpeg_mux_command(
    *,
    source_video_path: Path,
    dubbed_audio_path: Path,
    output_mp4_path: Path,
    use_stream_copy: bool,
    ffmpeg_bin: str = "ffmpeg",
    audio_codec: str = RuntimeSettings.export_audio_codec,
    audio_bitrate: str = RuntimeSettings.export_audio_bitrate,
    audio_sample_rate: int = RuntimeSettings.export_audio_sample_rate,
    audio_channels: int = RuntimeSettings.export_audio_channels,
) -> list[str]:
    """Construct the FFmpeg MP4 mux command (never uses ``-shortest`` or ``-t``)."""
    video_args = (
        ["-c:v", "copy"]
        if use_stream_copy
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    )
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_video_path),
        "-i",
        str(dubbed_audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-dn",
        "-map_metadata",
        "0",
        *video_args,
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
        "-ar",
        str(audio_sample_rate),
        "-ac",
        str(audio_channels),
        "-movflags",
        "+faststart",
        "-metadata:s:a:0",
        "language=eng",
        "-progress",
        "pipe:1",
        "-loglevel",
        "error",
        str(output_mp4_path),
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


def _run_ffmpeg_mux(
    cmd: list[str],
    *,
    total_duration: float,
    video_mode: str,
    progress_callback: ExportProgressCallback | None,
) -> tuple[int, str]:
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
        raise ExportError(f"Failed to start FFmpeg muxer: {exc}") from exc

    try:
        if process.stdout is not None:
            for line in process.stdout:
                stripped = line.strip()
                processed_s = _parse_out_time_us(stripped)
                if processed_s is not None and progress_callback is not None:
                    progress_callback(
                        ExportProgress(
                            processed_seconds=processed_s,
                            total_seconds=total_duration,
                            percent=min(100.0, (processed_s / max(total_duration, 0.001)) * 100.0),
                            video_mode=video_mode,
                        )
                    )
                elif stripped == "progress=end" and progress_callback is not None:
                    progress_callback(
                        ExportProgress(
                            processed_seconds=total_duration,
                            total_seconds=total_duration,
                            percent=100.0,
                            video_mode=video_mode,
                        )
                    )
        _, stderr_output = process.communicate()
    except Exception:
        process.kill()
        process.wait()
        raise

    return process.returncode, (stderr_output or "").strip()


def validate_exported_mp4(
    mp4_path: Path,
    *,
    source_video: SourceVideoInfo,
    dubbed_audio: ExtractedAudioMetadata,
    expected_video_codec: str,
    expected_audio_codec: str,
    expected_sample_rate: int,
    expected_channels: int,
    ffprobe_bin: str,
) -> ExportValidationReport:
    """Validate exported MP4 streams, duration, rotation, start_time, and playability."""
    if not mp4_path.exists() or not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise ExportError(f"Exported MP4 is missing or empty: {mp4_path}")

    file_size = mp4_path.stat().st_size
    try:
        probe_data = probe_media(mp4_path, ffprobe_bin=ffprobe_bin)
    except MediaProbeError as exc:
        raise ExportError(f"Exported MP4 failed ffprobe inspection: {exc}") from exc

    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if len(video_streams) != 1:
        raise ExportError(f"Expected 1 video stream in exported MP4, found {len(video_streams)}.")
    if len(audio_streams) != 1:
        raise ExportError(f"Expected 1 audio stream in exported MP4, found {len(audio_streams)}.")

    vs = video_streams[0]
    aus = audio_streams[0]

    v_codec = str(vs.get("codec_name") or "").strip()
    if v_codec.lower() != expected_video_codec.lower():
        raise ExportError(
            f"Exported video codec '{v_codec}' does not match expected '{expected_video_codec}'."
        )

    v_res = f"{_safe_int(vs.get('width'))}x{_safe_int(vs.get('height'))}"
    if v_res != source_video.resolution:
        raise ExportError(
            f"Exported video resolution '{v_res}' does not match source '{source_video.resolution}'."
        )

    avg_fps = str(vs.get("avg_frame_rate") or "0/0")
    r_fps = str(vs.get("r_frame_rate") or "0/0")
    v_fps = avg_fps if avg_fps not in {"0/0", "N/A", ""} else r_fps
    if expected_video_codec.lower() == source_video.video_codec.lower() and v_fps != source_video.fps:
        raise ExportError(
            f"Exported video FPS '{v_fps}' does not match source '{source_video.fps}'."
        )

    exported_rot = extract_video_rotation(vs)
    if source_video.rotation is not None and exported_rot != source_video.rotation:
        raise ExportError(
            f"Source video rotation ({source_video.rotation}) was not preserved "
            f"(exported: {exported_rot})."
        )

    a_codec = str(aus.get("codec_name") or "").strip()
    a_sr = _safe_int(aus.get("sample_rate"))
    a_ch = _safe_int(aus.get("channels"))
    if a_codec.lower() != expected_audio_codec.lower():
        raise ExportError(f"Exported audio codec '{a_codec}' does not match '{expected_audio_codec}'.")
    if a_sr != expected_sample_rate or a_ch != expected_channels:
        raise ExportError(
            f"Exported audio format ({a_sr} Hz, {a_ch} ch) does not match "
            f"expected ({expected_sample_rate} Hz, {expected_channels} ch)."
        )

    v_start = _safe_float(vs.get("start_time"))
    a_start = _safe_float(aus.get("start_time"))
    v_start_val = round(v_start, 6) if v_start is not None else 0.0
    a_start_val = round(a_start, 6) if a_start is not None else 0.0
    if abs(v_start_val) > 0.25 or abs(a_start_val) > 0.25:
        raise ExportError(
            f"Unexpected stream start_time offset in exported MP4 "
            f"(video={v_start_val}s, audio={a_start_val}s)."
        )

    final_dur = _safe_float(fmt.get("duration")) or _safe_float(aus.get("duration"))
    if final_dur is None or final_dur <= 0:
        raise ExportError("Exported MP4 has missing or non-positive duration.")
    if final_dur < dubbed_audio.duration_seconds - 0.25:
        raise ExportError(
            f"Exported MP4 duration ({final_dur:.3f}s) is shorter than dubbed audio "
            f"({dubbed_audio.duration_seconds:.3f}s)."
        )

    return ExportValidationReport(
        original_container_duration_seconds=round(source_video.container_duration_seconds, 3),
        original_video_stream_duration_seconds=(
            round(source_video.video_stream_duration_seconds, 3)
            if source_video.video_stream_duration_seconds is not None
            else None
        ),
        dubbed_audio_duration_seconds=round(dubbed_audio.duration_seconds, 3),
        final_mp4_duration_seconds=round(final_dur, 3),
        video_stream_count=len(video_streams),
        audio_stream_count=len(audio_streams),
        video_codec=v_codec,
        video_resolution=v_res,
        video_fps=v_fps,
        video_start_time=v_start_val,
        video_rotation=exported_rot,
        audio_codec=a_codec,
        audio_sample_rate=a_sr,
        audio_channels=a_ch,
        audio_start_time=a_start_val,
        file_size_bytes=file_size,
        playable=True,
    )


def _parse_bitrate_bps(bitrate: str, *, default_bps: int = 192_000) -> int:
    raw = (bitrate or "").strip().lower()
    try:
        if raw.endswith("k"):
            return max(1, int(round(float(raw[:-1]) * 1000)))
        if raw.endswith("m"):
            return max(1, int(round(float(raw[:-1]) * 1_000_000)))
        return max(1, int(round(float(raw))))
    except ValueError:
        return default_bps


def estimate_export_required_bytes(
    *,
    source_video_path: Path,
    dubbed_duration_seconds: float,
    audio_bitrate: str = RuntimeSettings.export_audio_bitrate,
) -> int:
    """Estimate output MP4 bytes from source video size plus encoded AAC audio track."""
    source_bytes = source_video_path.stat().st_size if source_video_path.exists() else 0
    aac_bps = _parse_bitrate_bps(audio_bitrate)
    audio_bytes = int(math.ceil(max(0.0, dubbed_duration_seconds) * (aac_bps / 8.0)))
    container_headroom = 2 * 1024 * 1024  # MP4 moov/faststart + export JSON headroom
    return max(container_headroom, source_bytes + audio_bytes + container_headroom)


def export_dubbed_video(
    *,
    source_video_path: Path,
    dubbed_audio_path: Path,
    base_stem: str,
    sync_report_path: Path | None = None,
    sync_tail_overflow_seconds: float = 0.0,
    cache_paths: CachePaths | None = None,
    audio_codec: str = RuntimeSettings.export_audio_codec,
    audio_bitrate: str = RuntimeSettings.export_audio_bitrate,
    audio_sample_rate: int = RuntimeSettings.export_audio_sample_rate,
    audio_channels: int = RuntimeSettings.export_audio_channels,
    duration_tolerance_seconds: float = RuntimeSettings.export_duration_tolerance_seconds,
    force: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: ExportProgressCallback | None = None,
) -> ExportResult:
    """Mux source video with synchronized dubbed WAV into a validated MP4 in Output."""
    if not source_video_path.exists() or not source_video_path.is_file():
        raise ExportInputError(f"Source video file does not exist: {source_video_path}")
    if not dubbed_audio_path.exists() or not dubbed_audio_path.is_file():
        raise ExportInputError(f"Synchronized dubbed audio WAV does not exist: {dubbed_audio_path}")

    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    try:
        ffmpeg_exec = resolve_binary("ffmpeg", ffmpeg_bin)
        ffprobe_exec = resolve_binary("ffprobe", ffprobe_bin)
    except MediaProbeError as exc:
        raise ExportError(str(exc)) from exc

    source_info = inspect_source_video(source_video_path, ffprobe_bin=ffprobe_exec)
    dubbed_info = inspect_dubbed_audio(dubbed_audio_path, ffprobe_bin=ffprobe_exec)

    if sync_tail_overflow_seconds > duration_tolerance_seconds:
        raise DurationMismatchError(
            f"Sync report indicates dubbed audio exceeds original duration by "
            f"{sync_tail_overflow_seconds:.3f}s (tolerance {duration_tolerance_seconds:.3f}s). "
            "Refusing to truncate dubbed speech."
        )

    wav_overrun = round(
        dubbed_info.duration_seconds - source_info.container_duration_seconds,
        6,
    )
    if wav_overrun > duration_tolerance_seconds:
        raise DurationMismatchError(
            f"Dubbed audio duration ({dubbed_info.duration_seconds:.3f}s) exceeds source container "
            f"duration ({source_info.container_duration_seconds:.3f}s) by {wav_overrun:.3f}s "
            f"(tolerance {duration_tolerance_seconds:.3f}s). Refusing to truncate dubbed speech."
        )

    output_video_path, export_report_path = resolve_unique_export_paths(
        paths.output,
        base_stem,
        force=force,
    )
    if output_video_path.resolve() == source_video_path.resolve():
        raise ExportInputError("Export destination cannot overwrite the source video.")

    estimated_mp4_bytes = estimate_export_required_bytes(
        source_video_path=source_video_path,
        dubbed_duration_seconds=dubbed_info.duration_seconds,
        audio_bitrate=audio_bitrate,
    )
    if same_filesystem(paths.temp, paths.output):
        require_free_space(paths.output, estimated_mp4_bytes, safety_margin_ratio=0.15)
    else:
        require_free_space(paths.temp, estimated_mp4_bytes, safety_margin_ratio=0.15)
        require_free_space(paths.output, estimated_mp4_bytes, safety_margin_ratio=0.15)

    temp_part_mp4 = paths.temp / f"{output_video_path.stem}.part.mp4"
    _unlink_if_exists(temp_part_mp4)

    started = time.perf_counter()
    fallback_used = False
    fallback_reason: str | None = None
    video_mode = "stream_copy"
    expected_v_codec = source_info.video_codec
    total_dur = max(source_info.container_duration_seconds, dubbed_info.duration_seconds)

    try:
        if is_stream_copy_compatible(source_info.video_codec):
            copy_cmd = build_ffmpeg_mux_command(
                source_video_path=source_video_path,
                dubbed_audio_path=dubbed_audio_path,
                output_mp4_path=temp_part_mp4,
                use_stream_copy=True,
                ffmpeg_bin=ffmpeg_exec,
                audio_codec=audio_codec,
                audio_bitrate=audio_bitrate,
                audio_sample_rate=audio_sample_rate,
                audio_channels=audio_channels,
            )
            rc, stderr = _run_ffmpeg_mux(
                copy_cmd,
                total_duration=total_dur,
                video_mode=video_mode,
                progress_callback=progress_callback,
            )
            if rc != 0:
                if not is_fallback_eligible_error(stderr):
                    raise ExportError(f"FFmpeg muxing failed (no fallback eligible): {stderr or rc}")
                fallback_used = True
                fallback_reason = f"Stream-copy muxing failed for '{source_info.video_codec}': {stderr or rc}"
                video_mode = "transcoded_libx264"
                expected_v_codec = "h264"
        else:
            fallback_used = True
            fallback_reason = (
                f"Source video codec '{source_info.video_codec}' is not MP4 stream-copy compatible."
            )
            video_mode = "transcoded_libx264"
            expected_v_codec = "h264"

        if fallback_used:
            _unlink_if_exists(temp_part_mp4)
            reencode_cmd = build_ffmpeg_mux_command(
                source_video_path=source_video_path,
                dubbed_audio_path=dubbed_audio_path,
                output_mp4_path=temp_part_mp4,
                use_stream_copy=False,
                ffmpeg_bin=ffmpeg_exec,
                audio_codec=audio_codec,
                audio_bitrate=audio_bitrate,
                audio_sample_rate=audio_sample_rate,
                audio_channels=audio_channels,
            )
            rc2, stderr2 = _run_ffmpeg_mux(
                reencode_cmd,
                total_duration=total_dur,
                video_mode=video_mode,
                progress_callback=progress_callback,
            )
            if rc2 != 0:
                raise ExportError(f"FFmpeg libx264 fallback muxing failed: {stderr2 or rc2}")

        validation = validate_exported_mp4(
            temp_part_mp4,
            source_video=source_info,
            dubbed_audio=dubbed_info,
            expected_video_codec=expected_v_codec,
            expected_audio_codec=audio_codec,
            expected_sample_rate=audio_sample_rate,
            expected_channels=audio_channels,
            ffprobe_bin=ffprobe_exec,
        )

        atomic_install_file(temp_part_mp4, output_video_path)
    finally:
        _unlink_if_exists(temp_part_mp4)

    elapsed = round(time.perf_counter() - started, 3)
    result = ExportResult(
        sync_report_path=sync_report_path,
        source_video_path=source_video_path,
        dubbed_audio_path=dubbed_audio_path,
        output_video_path=output_video_path,
        export_report_path=export_report_path,
        video_mode=video_mode,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        validation=validation,
        processing_seconds=elapsed,
    )
    save_export_report(result, protected_dirs=export_report_protected_dirs(paths))
    return result


def export_from_sync_report(
    sync_report_path: Path,
    *,
    video_path: Path | None = None,
    audio_path: Path | None = None,
    cache_paths: CachePaths | None = None,
    force: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: ExportProgressCallback | None = None,
) -> ExportResult:
    """Resolve source video and dubbed WAV from a Phase 5 ``.sync.json`` and export MP4."""
    if not sync_report_path.exists() or not sync_report_path.is_file():
        raise ExportInputError(f"Sync report JSON does not exist: {sync_report_path}")

    try:
        payload = json.loads(sync_report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportInputError(f"Invalid sync report JSON '{sync_report_path.name}': {exc}") from exc

    if not isinstance(payload, dict):
        raise ExportInputError("Sync report JSON root must be an object.")

    summary = payload.get("summary") or {}
    if isinstance(summary, dict) and int(summary.get("failed") or 0) > 0:
        raise ExportInputError("Sync report indicates failed audio segments; refusing to export.")

    resolved_video = video_path
    if resolved_video is None:
        source_media_raw = str(payload.get("source_media_path") or "").strip()
        if source_media_raw:
            resolved_video = Path(source_media_raw)
    if resolved_video is None:
        raise ExportInputError(
            "Source video path is not recorded in sync report; pass --video explicitly."
        )

    resolved_audio = audio_path
    if resolved_audio is None:
        output_audio_raw = str(payload.get("output_audio_path") or "").strip()
        if output_audio_raw:
            resolved_audio = Path(output_audio_raw)
    if resolved_audio is None:
        raise ExportInputError(
            "Synchronized dubbed WAV path is not recorded in sync report; pass --audio explicitly."
        )

    tail_overflow = float(payload.get("tail_overflow_seconds") or 0.0)
    return export_dubbed_video(
        source_video_path=resolved_video,
        dubbed_audio_path=resolved_audio,
        base_stem=derive_sync_stem(sync_report_path),
        sync_report_path=sync_report_path,
        sync_tail_overflow_seconds=tail_overflow,
        cache_paths=cache_paths,
        force=force,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        progress_callback=progress_callback,
    )
