"""Media metadata models and ffprobe inspection helpers for DubFlow AI."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dubflow.pipeline.checkpoint import compute_file_sha256
from dubflow.utils.storage import atomic_write_json, find_existing_ancestor

if TYPE_CHECKING:
    from dubflow.config import CachePaths


class MediaProbeError(RuntimeError):
    """Raised when ffprobe fails or a media file lacks required streams."""


@dataclass(frozen=True)
class VideoDownloadMetadata:
    """Metadata collected for a downloaded source video."""

    title: str
    source_url: str
    video_id: str
    duration_seconds: float | None
    resolution: str | None
    original_audio_info: str | None
    video_path: Path


@dataclass(frozen=True)
class ExtractedAudioMetadata:
    """Metadata validated from an extracted audio file."""

    audio_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    codec: str


@dataclass(frozen=True)
class IngestResult:
    """Combined result of downloading a video and extracting its audio."""

    video: VideoDownloadMetadata
    audio: ExtractedAudioMetadata
    metadata_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ingest metadata into JSON-compatible primitives."""
        payload = asdict(self)
        payload["video"]["video_path"] = str(self.video.video_path)
        payload["audio"]["audio_path"] = str(self.audio.audio_path)
        payload["metadata_path"] = str(self.metadata_path) if self.metadata_path else None
        return payload


def resolve_binary(name: str, explicit_path: str | None = None) -> str:
    """Locate a required external CLI binary (e.g. ffmpeg or ffprobe)."""
    if explicit_path:
        return explicit_path
    resolved = shutil.which(name)
    if not resolved:
        raise MediaProbeError(f"Required tool '{name}' was not found on PATH.")
    return resolved


def build_ffprobe_command(media_path: Path, ffprobe_bin: str = "ffprobe") -> list[str]:
    """Construct the ffprobe JSON inspection command."""
    return [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]


def probe_media(media_path: Path, ffprobe_bin: str | None = None) -> dict[str, Any]:
    """Inspect a video or audio file with ffprobe and return parsed JSON."""
    if not media_path.exists() or not media_path.is_file():
        raise MediaProbeError(f"Media file does not exist: {media_path}")

    binary = resolve_binary("ffprobe", ffprobe_bin)
    cmd = build_ffprobe_command(media_path, binary)
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise MediaProbeError(f"Failed to execute ffprobe: {exc}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise MediaProbeError(f"ffprobe failed for '{media_path.name}': {detail}")

    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"Invalid ffprobe JSON output for '{media_path.name}': {exc}") from exc

    if not isinstance(data, dict) or not data.get("streams"):
        raise MediaProbeError(f"No media streams found in '{media_path.name}'.")
    return data


def parse_ffmpeg_out_time_us(line: str) -> float | None:
    """Parse an FFmpeg ``-progress`` ``out_time_us=<int>`` line into seconds."""
    if not line.startswith("out_time_us="):
        return None
    raw = line.split("=", 1)[1].strip()
    if not raw or raw == "N/A":
        return None
    try:
        return max(0.0, int(raw) / 1_000_000.0)
    except ValueError:
        return None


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
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize_probe_streams(probe_data: dict[str, Any]) -> tuple[str | None, str | None, float | None, bool]:
    """Extract (resolution, original_audio_info, duration_seconds, has_audio) from ffprobe JSON."""
    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})

    resolution: str | None = None
    audio_info: str | None = None
    has_audio = False

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and resolution is None:
            width = _safe_int(stream.get("width"))
            height = _safe_int(stream.get("height"))
            if width and height:
                resolution = f"{width}x{height}"
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            parts: list[str] = []
            codec = stream.get("codec_name")
            if codec:
                parts.append(str(codec))
            sample_rate = _safe_int(stream.get("sample_rate"))
            if sample_rate:
                parts.append(f"{sample_rate} Hz")
            channels = _safe_int(stream.get("channels"))
            if channels:
                parts.append(f"{channels} ch")
            bit_rate = _safe_int(stream.get("bit_rate"))
            if bit_rate:
                parts.append(f"{bit_rate // 1000} kbps")
            audio_info = ", ".join(parts) if parts else None

    duration = _safe_float(fmt.get("duration"))
    if duration is None:
        for stream in streams:
            duration = _safe_float(stream.get("duration"))
            if duration is not None:
                break

    return resolution, audio_info, duration, has_audio


def parse_extracted_audio_metadata(audio_path: Path, probe_data: dict[str, Any]) -> ExtractedAudioMetadata:
    """Validate and extract required metadata from an ffprobe payload for extracted audio."""
    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise MediaProbeError(f"Extracted file contains no audio stream: {audio_path}")

    codec = str(audio_stream.get("codec_name") or "").strip()
    sample_rate = _safe_int(audio_stream.get("sample_rate"))
    channels = _safe_int(audio_stream.get("channels"))
    duration = _safe_float(fmt.get("duration")) or _safe_float(audio_stream.get("duration"))

    if not codec or not sample_rate or sample_rate <= 0 or not channels or channels <= 0:
        raise MediaProbeError(
            f"Extracted audio stream has invalid properties in '{audio_path.name}'."
        )
    if duration is None or duration <= 0:
        raise MediaProbeError(
            f"Extracted audio has non-positive or missing duration in '{audio_path.name}'."
        )

    return ExtractedAudioMetadata(
        audio_path=audio_path,
        duration_seconds=round(duration, 3),
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
    )


def same_filesystem(src_dir: Path, dst_dir: Path) -> bool:
    """Return True if ``src_dir`` and ``dst_dir`` appear to reside on the same filesystem."""
    try:
        src_probe = find_existing_ancestor(src_dir)
        dst_probe = find_existing_ancestor(dst_dir)
        if src_probe.anchor and dst_probe.anchor:
            if src_probe.anchor.lower() != dst_probe.anchor.lower():
                return False
        return os.stat(src_probe).st_dev == os.stat(dst_probe).st_dev
    except OSError:
        return False


def atomic_install_file(temp_path: Path, final_path: Path) -> None:
    """Atomically install validated ``temp_path`` to ``final_path`` without corrupting prior files.

    Uses a same-filesystem ``os.replace`` directly when on the same volume, and falls back
    to staging a same-directory temporary ``.part`` copy verified by exact byte size and
    streaming SHA-256 hash before ``os.replace`` across volumes.
    """
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if same_filesystem(temp_path.parent, final_path.parent):
        try:
            os.replace(str(temp_path), str(final_path))
            return
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise

    src_size = temp_path.stat().st_size
    src_sha256 = compute_file_sha256(temp_path)
    staged_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(final_path.parent),
            prefix=f".{final_path.stem}.",
            suffix=f"{final_path.suffix}.part",
            delete=False,
        ) as handle:
            staged_path = Path(handle.name)
            with temp_path.open("rb") as src:
                shutil.copyfileobj(src, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())

        staged_size = staged_path.stat().st_size
        if staged_size != src_size:
            raise OSError(
                f"Cross-volume staged file size mismatch for '{final_path.name}': "
                f"expected {src_size} bytes, got {staged_size} bytes."
            )
        staged_sha256 = compute_file_sha256(staged_path)
        if staged_sha256 != src_sha256:
            raise OSError(
                f"Cross-volume staged file SHA-256 mismatch for '{final_path.name}'."
            )

        os.replace(str(staged_path), str(final_path))
        staged_path = None
    finally:
        if staged_path is not None and staged_path.exists():
            try:
                staged_path.unlink()
            except OSError:
                pass
    try:
        if temp_path.exists():
            temp_path.unlink()
    except OSError:
        pass


def ingest_metadata_protected_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Protect unrelated cache directories while permitting ingest metadata in ``Audio``."""
    return (
        cache_paths.downloads,
        cache_paths.output,
        cache_paths.transcripts,
        cache_paths.models,
        cache_paths.chunks,
        cache_paths.temp,
        cache_paths.audio / "tts",
        cache_paths.audio / "synced",
    )


def save_ingest_metadata(
    result: IngestResult,
    metadata_path: Path,
    *,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically write ingest metadata JSON and return the written path."""
    return atomic_write_json(
        metadata_path,
        result.to_dict(),
        protected_dirs=protected_dirs,
    )
