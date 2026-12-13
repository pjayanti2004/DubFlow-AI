"""YouTube URL validation and yt-dlp video downloader for DubFlow AI."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp
from yt_dlp.utils import DownloadError as YtDlpDownloadError

from dubflow.config import CachePaths, get_cache_paths
from dubflow.pipeline.exporter import MP4_COPY_COMPATIBLE_CODECS
from dubflow.pipeline.metadata import (
    MediaProbeError,
    VideoDownloadMetadata,
    probe_media,
    same_filesystem,
    summarize_probe_streams,
)
from dubflow.utils import storage as _storage_utils
from dubflow.utils.storage import InsufficientDiskSpaceError, require_free_space

DEFAULT_DOWNLOAD_SAFETY_MARGIN_RATIO = 0.15
DEFAULT_DOWNLOAD_SAFETY_MARGIN_BYTES = 16 * 1024 * 1024
# Used ONLY when the caller explicitly passes allow_unbounded_download=True:
OVERRIDE_UNKNOWN_BYTES_PER_SEC = 1_500_000
OVERRIDE_MIN_FLOOR_BYTES = 256 * 1024 * 1024
OVERRIDE_UNKNOWN_NO_DURATION_BYTES = 1024 * 1024 * 1024

YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RUN = re.compile(r"\s+")
_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,32}$")
_PINNED_FORMAT_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_AMBIGUOUS_FORMAT_TOKENS = frozenset(
    {"b", "best", "bv", "ba", "bestvideo", "bestaudio", "worst", "worstvideo", "worstaudio"}
)

_FFPROBE_TO_YTDLP_VCODEC_PREFIXES: dict[str, tuple[str, ...]] = {
    "h264": ("avc1", "avc3", "h264"),
    "av1": ("av01", "av1"),
    "hevc": ("hev1", "hvc1", "hevc"),
    "mpeg4": ("mp4v", "mpeg4"),
}


def _build_vcodec_regex(codecs: tuple[str, ...] | frozenset[str]) -> str:
    prefixes: list[str] = []
    for codec in codecs:
        if codec not in MP4_COPY_COMPATIBLE_CODECS:
            continue
        prefixes.extend(_FFPROBE_TO_YTDLP_VCODEC_PREFIXES.get(codec, (codec,)))
    if not prefixes:
        raise ValueError("No MP4 stream-copy compatible video codecs configured.")
    return "^(" + "|".join(prefixes) + ")"


def build_default_video_format_selector() -> str:
    """Build tiered format selector preferring exact-size, non-HLS, copy-compatible streams."""
    non_hls_exact = "[protocol!*=m3u8][filesize>0]"
    aac_m4a_exact = f"ba[ext=m4a]{non_hls_exact}[acodec^=mp4a]"
    any_audio_exact = f"ba{non_hls_exact}"

    h264_regex = _build_vcodec_regex(("h264",))
    av1_regex = _build_vcodec_regex(("av1",))
    other_copy_codecs = tuple(sorted(MP4_COPY_COMPATIBLE_CODECS - {"h264", "av1"}))
    all_copy_codecs = tuple(
        codec for codec in ("h264", "av1", *other_copy_codecs) if codec in MP4_COPY_COMPATIBLE_CODECS
    )
    all_copy_regex = _build_vcodec_regex(all_copy_codecs)

    tiers: list[str] = [
        # Tier 1: Exact-size non-HLS H.264 MP4 + AAC M4A
        f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{h264_regex}']+{aac_m4a_exact}",
        # Tier 2: Exact-size non-HLS AV1 MP4 + AAC M4A
        f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{av1_regex}']+{aac_m4a_exact}",
    ]
    if other_copy_codecs:
        other_copy_regex = _build_vcodec_regex(other_copy_codecs)
        # Tier 3a: Other stream-copy-compatible MP4 codecs (e.g. HEVC, MPEG4) + AAC M4A
        tiers.append(f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{other_copy_regex}']+{aac_m4a_exact}")

    # Tier 3b & 3c: Copy-compatible MP4 video (H.264 -> AV1 -> others) + any exact-size non-HLS audio,
    # then copy-compatible single-file MP4.
    tiers.extend(
        [
            f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{h264_regex}']+{any_audio_exact}",
            f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{av1_regex}']+{any_audio_exact}",
            f"bv*[ext=mp4]{non_hls_exact}[vcodec~='{all_copy_regex}']+{any_audio_exact}",
            f"b[ext=mp4]{non_hls_exact}[vcodec~='{h264_regex}']",
            f"b[ext=mp4]{non_hls_exact}[vcodec~='{all_copy_regex}']",
            # Tier 4: Exact-size non-HLS MP4 (even if codec requires libx264 export fallback)
            f"bv*[ext=mp4]{non_hls_exact}+{any_audio_exact}",
            f"b[ext=mp4]{non_hls_exact}",
            # Tier 5: Exact-size non-HLS video+audio or single-file in any container
            f"bv*{non_hls_exact}+{any_audio_exact}",
            f"b{non_hls_exact}",
        ]
    )
    return "/".join(tiers)


DEFAULT_VIDEO_FORMAT_SELECTOR = build_default_video_format_selector()
LEGACY_DIAGNOSTIC_FORMAT_SELECTOR = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"


class InvalidYouTubeURLError(ValueError):
    """Raised when the provided URL is not a valid single YouTube video URL."""


class VideoDownloadError(RuntimeError):
    """Raised when downloading a YouTube video fails."""


class UnknownDownloadSizeError(VideoDownloadError):
    """Raised when yt-dlp metadata lacks a reliable size bound before download."""


@dataclass(frozen=True)
class DownloadProgress:
    """Progress snapshot emitted while yt-dlp downloads a video."""

    status: str
    downloaded_bytes: int
    total_bytes: int | None
    speed_bytes_per_sec: float | None
    eta_seconds: float | None
    filename: str | None = None


ProgressCallback = Callable[[DownloadProgress], None]


def validate_youtube_url(url: str) -> str:
    """Validate that ``url`` points to a single YouTube video and return it normalized."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidYouTubeURLError("YouTube URL cannot be empty.")

    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidYouTubeURLError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Use http:// or https://."
        )

    host = parsed.hostname.lower() if parsed.hostname else ""
    if host not in YOUTUBE_HOSTS:
        raise InvalidYouTubeURLError(
            f"Unsupported host '{host or 'unknown'}'. Expected a YouTube URL."
        )

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None

    if host in {"youtu.be", "www.youtu.be"}:
        if path_parts:
            video_id = path_parts[0]
    elif parsed.path == "/watch":
        query_v = parse_qs(parsed.query).get("v", [])
        if query_v:
            video_id = query_v[0].strip()
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
        video_id = path_parts[1]

    if not video_id or not _VIDEO_ID_PATTERN.match(video_id):
        raise InvalidYouTubeURLError(
            "URL must reference a specific YouTube video (watch, youtu.be, shorts, or live)."
        )

    return cleaned


def sanitize_filename(name: str, max_length: int = 100) -> str:
    """Convert an arbitrary video title into a filesystem-safe filename stem."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", name)
    cleaned = _WHITESPACE_RUN.sub(" ", cleaned).strip(" ._-")
    if not cleaned:
        return "youtube_video"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" ._-")
    return cleaned or "youtube_video"


def resolve_unique_stem(directory: Path, base_stem: str) -> str:
    """Return a stem that will not overwrite any existing file with the same base name."""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = base_stem
    counter = 1
    while any(directory.glob(f"{candidate}.*")):
        candidate = f"{base_stem}_{counter}"
        counter += 1
    return candidate


def classify_yt_dlp_error(message: str) -> str:
    """Translate raw yt-dlp error strings into clear, actionable messages."""
    lower = message.lower().replace("\u2019", "'")
    if any(
        token in lower
        for token in (
            "sign in to confirm your age",
            "age-restricted",
            "age restricted",
            "confirm you're not a bot",
            "login required",
            "members-only",
            "requires authentication",
        )
    ):
        return (
            "Video requires age verification, sign-in, or restricted access. "
            "DubFlow AI does not bypass access restrictions or authentication."
        )
    if any(
        token in lower
        for token in (
            "video unavailable",
            "private video",
            "has been removed",
            "account associated with this video has been terminated",
            "this live event will begin",
            "copyright",
        )
    ):
        return f"Video is unavailable or restricted on YouTube: {message}"
    if any(
        token in lower
        for token in (
            "timed out",
            "timeout",
            "connection",
            "network",
            "name resolution",
            "nodename nor servname",
            "temporary failure",
            "http error 5",
            "unable to download",
        )
    ):
        return f"Network interruption or download error occurred: {message}"
    if "ffmpeg" in lower and ("not found" in lower or "not installed" in lower):
        return f"FFmpeg is required to merge video and audio streams: {message}"
    return f"YouTube download failed: {message}"


def _format_original_audio_from_info(info: dict[str, Any]) -> str | None:
    parts: list[str] = []
    acodec = info.get("acodec")
    if acodec and acodec != "none":
        parts.append(str(acodec))
    asr = info.get("asr")
    if asr:
        parts.append(f"{asr} Hz")
    audio_channels = info.get("audio_channels")
    if audio_channels:
        parts.append(f"{audio_channels} ch")
    abr = info.get("abr")
    if abr:
        parts.append(f"{int(abr)} kbps")
    return ", ".join(parts) if parts else None


def _format_resolution_from_info(info: dict[str, Any]) -> str | None:
    width = info.get("width")
    height = info.get("height")
    if width and height:
        return f"{width}x{height}"
    resolution = info.get("resolution")
    return str(resolution) if resolution and resolution != "audio only" else None


def build_yt_dlp_options(
    downloads_dir: Path,
    temp_dir: Path,
    outtmpl: str,
    ffmpeg_location: str | None = None,
    progress_callback: ProgressCallback | None = None,
    format_selector: str | None = None,
) -> dict[str, Any]:
    """Build yt-dlp configuration enforcing safe paths and reliable FFmpeg merging."""
    hooks: list[Callable[[dict[str, Any]], None]] = []
    if progress_callback is not None:

        def _hook(status_dict: dict[str, Any]) -> None:
            total = status_dict.get("total_bytes") or status_dict.get("total_bytes_estimate")
            progress_callback(
                DownloadProgress(
                    status=str(status_dict.get("status") or "downloading"),
                    downloaded_bytes=int(status_dict.get("downloaded_bytes") or 0),
                    total_bytes=int(total) if total else None,
                    speed_bytes_per_sec=float(status_dict["speed"]) if status_dict.get("speed") else None,
                    eta_seconds=float(status_dict["eta"]) if status_dict.get("eta") else None,
                    filename=status_dict.get("filename"),
                )
            )

        hooks.append(_hook)

    opts: dict[str, Any] = {
        "format": format_selector or DEFAULT_VIDEO_FORMAT_SELECTOR,
        "outtmpl": outtmpl,
        "paths": {
            "home": str(downloads_dir),
            "temp": str(temp_dir),
        },
        "noplaylist": True,
        "overwrites": False,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": hooks,
    }
    if ffmpeg_location:
        opts["ffmpeg_location"] = ffmpeg_location
    return opts


def _resolve_downloaded_filepath(ydl: Any, info: dict[str, Any], downloads_dir: Path, unique_stem: str) -> Path:
    requested = info.get("requested_downloads")
    if isinstance(requested, list) and requested:
        filepath = requested[0].get("filepath")
        if filepath and Path(filepath).is_file():
            return Path(filepath)

    prepared = ydl.prepare_filename(info)
    if prepared and Path(prepared).is_file():
        return Path(prepared)

    matches = [p for p in downloads_dir.glob(f"{unique_stem}.*") if p.is_file() and not p.name.endswith(".part")]
    if matches:
        return matches[0]

    raise VideoDownloadError("Download reported completion, but the output video file could not be located.")


@dataclass(frozen=True)
class DownloadDiskEstimate:
    """Disk requirement classification returned before running ``yt-dlp``.

    ``size_tier`` distinguishes:
    - ``"reliable_bound"``: exact extractor ``filesize`` on all selected stream(s).
    - ``"metadata_estimate"``: non-guaranteed ``filesize_approx`` or ``duration * bitrate``.
    - ``"unknown"``: neither reliable size nor bitrate+duration metadata is available.
    """

    estimated_bytes: int | None
    size_tier: str
    size_known: bool
    basis: str
    requires_merge_temp: bool


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _find_probe_ancestor(path: Path) -> Path:
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate.exists():
            return candidate
    return Path(resolved.anchor or ".")


def estimate_download_disk_requirement(info_probe: dict[str, Any]) -> DownloadDiskEstimate:
    """Classify download size from ``yt-dlp`` probe metadata without inventing safe bounds."""
    req_formats = info_probe.get("requested_formats")
    is_multi_format = isinstance(req_formats, list) and len(req_formats) > 1
    duration = _positive_float(info_probe.get("duration"))

    if isinstance(req_formats, list) and req_formats:
        exact_sizes: list[int] = []
        approx_or_exact_sizes: list[int] = []
        stream_bitrates: list[float] = []
        for fmt in req_formats:
            if not isinstance(fmt, dict):
                exact_sizes = []
                approx_or_exact_sizes = []
                stream_bitrates = []
                break
            exact_sz = _positive_int(fmt.get("filesize"))
            approx_sz = _positive_int(fmt.get("filesize_approx"))
            if exact_sz is not None:
                exact_sizes.append(exact_sz)
                approx_or_exact_sizes.append(exact_sz)
            elif approx_sz is not None:
                approx_or_exact_sizes.append(approx_sz)

            fmt_tbr = _positive_float(fmt.get("tbr"))
            if fmt_tbr is None:
                fmt_vbr = _positive_float(fmt.get("vbr")) or 0.0
                fmt_abr = _positive_float(fmt.get("abr")) or 0.0
                if fmt_vbr + fmt_abr > 0:
                    fmt_tbr = fmt_vbr + fmt_abr
            if fmt_tbr is not None:
                stream_bitrates.append(fmt_tbr)

        if len(exact_sizes) == len(req_formats):
            return DownloadDiskEstimate(
                estimated_bytes=sum(exact_sizes),
                size_tier="reliable_bound",
                size_known=True,
                basis="requested_formats exact filesize metadata",
                requires_merge_temp=len(req_formats) > 1,
            )
        if len(approx_or_exact_sizes) == len(req_formats):
            return DownloadDiskEstimate(
                estimated_bytes=sum(approx_or_exact_sizes),
                size_tier="metadata_estimate",
                size_known=False,
                basis=(
                    "requested_formats approximate filesize metadata (filesize_approx is an "
                    "estimate, not a guaranteed upper bound)"
                ),
                requires_merge_temp=len(req_formats) > 1,
            )
        if duration is not None and len(stream_bitrates) == len(req_formats):
            total_tbr = sum(stream_bitrates)
            est = max(1, int(round(duration * (total_tbr * 1000.0 / 8.0))))
            return DownloadDiskEstimate(
                estimated_bytes=est,
                size_tier="metadata_estimate",
                size_known=False,
                basis=(
                    f"requested_formats bitrate estimate ({total_tbr:.0f} kbps over {duration:.1f}s; "
                    "average bitrate is not a guaranteed upper bound)"
                ),
                requires_merge_temp=is_multi_format,
            )

    if is_multi_format:
        return DownloadDiskEstimate(
            estimated_bytes=None,
            size_tier="unknown",
            size_known=False,
            basis=(
                "multi-format requested_formats lacks complete stream-level size or "
                "bitrate metadata for every requested stream; refusing top-level fallback"
            ),
            requires_merge_temp=True,
        )

    direct_exact = _positive_int(info_probe.get("filesize"))
    if direct_exact is not None:
        return DownloadDiskEstimate(
            estimated_bytes=direct_exact,
            size_tier="reliable_bound",
            size_known=True,
            basis="direct format exact filesize metadata",
            requires_merge_temp=False,
        )

    direct_approx = _positive_int(info_probe.get("filesize_approx"))
    if direct_approx is not None:
        return DownloadDiskEstimate(
            estimated_bytes=direct_approx,
            size_tier="metadata_estimate",
            size_known=False,
            basis=(
                "direct format approximate filesize metadata (filesize_approx is an estimate, "
                "not a guaranteed upper bound)"
            ),
            requires_merge_temp=False,
        )

    tbr = _positive_float(info_probe.get("tbr"))
    if tbr is None:
        vbr = _positive_float(info_probe.get("vbr")) or 0.0
        abr = _positive_float(info_probe.get("abr")) or 0.0
        if vbr + abr > 0:
            tbr = vbr + abr

    if duration is not None and tbr is not None:
        est = max(1, int(round(duration * (tbr * 1000.0 / 8.0))))
        return DownloadDiskEstimate(
            estimated_bytes=est,
            size_tier="metadata_estimate",
            size_known=False,
            basis=(
                f"metadata bitrate estimate ({tbr:.0f} kbps over {duration:.1f}s; "
                "not a guaranteed upper bound)"
            ),
            requires_merge_temp=True,
        )

    return DownloadDiskEstimate(
        estimated_bytes=None,
        size_tier="unknown",
        size_known=False,
        basis="unknown download size (neither reliable filesize nor duration+bitrate available)",
        requires_merge_temp=True,
    )


def preflight_download_disk_space(
    info_probe: dict[str, Any],
    *,
    downloads_dir: Path,
    temp_dir: Path,
    safety_margin_ratio: float = DEFAULT_DOWNLOAD_SAFETY_MARGIN_RATIO,
    safety_margin_bytes: int = DEFAULT_DOWNLOAD_SAFETY_MARGIN_BYTES,
    allow_unbounded_download: bool = False,
) -> DownloadDiskEstimate:
    """Validate sufficient free space on destination volume(s), failing closed without a bound."""
    estimate = estimate_download_disk_requirement(info_probe)

    if estimate.size_tier != "reliable_bound" and not allow_unbounded_download:
        avail_bytes = _storage_utils.get_drive_free_bytes(_find_probe_ancestor(downloads_dir))
        est_note = (
            f"unverified metadata estimate: {estimate.estimated_bytes} bytes "
            f"({estimate.estimated_bytes / (1024**2):.2f} MiB); "
            if estimate.estimated_bytes is not None
            else ""
        )
        raise UnknownDownloadSizeError(
            f"Cannot safely preflight download to '{downloads_dir}': no reliable maximum filesize "
            f"bound is available (size_tier='{estimate.size_tier}', {est_note}"
            f"destination available={avail_bytes} bytes). Reason: {estimate.basis}. "
            "Refusing unbounded download by default; pass allow_unbounded_download=True explicitly "
            "if you accept the risk of disk exhaustion."
        )

    effective_bytes = estimate.estimated_bytes
    if effective_bytes is None:
        duration = _positive_float(info_probe.get("duration"))
        if duration is not None:
            effective_bytes = max(
                OVERRIDE_MIN_FLOOR_BYTES,
                int(round(duration * OVERRIDE_UNKNOWN_BYTES_PER_SEC)),
            )
        else:
            effective_bytes = OVERRIDE_UNKNOWN_NO_DURATION_BYTES

    try:
        if same_filesystem(downloads_dir, temp_dir):
            peak_bytes = effective_bytes * (2 if estimate.requires_merge_temp else 1)
            require_free_space(
                downloads_dir,
                peak_bytes,
                safety_margin_bytes=safety_margin_bytes,
                safety_margin_ratio=safety_margin_ratio,
            )
        else:
            require_free_space(
                temp_dir,
                effective_bytes,
                safety_margin_bytes=safety_margin_bytes,
                safety_margin_ratio=safety_margin_ratio,
            )
            require_free_space(
                downloads_dir,
                effective_bytes,
                safety_margin_bytes=safety_margin_bytes,
                safety_margin_ratio=safety_margin_ratio,
            )
    except InsufficientDiskSpaceError as exc:
        if not estimate.size_known:
            exc.args = (
                f"{exc} Estimate basis: {estimate.basis} "
                "(explicit override active; disk exhaustion remains possible).",
            )
        raise
    return estimate


def _validate_single_format_id(raw_id: Any) -> str:
    if not isinstance(raw_id, str):
        raise VideoDownloadError(
            "Cannot pin download format: selected stream format_id is missing or invalid."
        )
    cleaned = raw_id.strip()
    if (
        not cleaned
        or cleaned.lower() in _AMBIGUOUS_FORMAT_TOKENS
        or not _PINNED_FORMAT_TOKEN_RE.match(cleaned)
    ):
        raise VideoDownloadError(
            f"Cannot pin download format: malformed or ambiguous format_id '{raw_id}'."
        )
    return cleaned


def _resolve_pinned_format_id(info_probe: dict[str, Any]) -> str:
    """Resolve and validate an exact non-wildcard format ID from probe metadata."""
    req_formats = info_probe.get("requested_formats")
    if req_formats is not None:
        if not isinstance(req_formats, list) or not req_formats:
            raise VideoDownloadError(
                "Cannot pin download format: requested_formats is empty or malformed."
            )
        stream_ids: list[str] = []
        for fmt in req_formats:
            if not isinstance(fmt, dict):
                raise VideoDownloadError(
                    "Cannot pin download format: requested_formats entry is malformed."
                )
            stream_ids.append(_validate_single_format_id(fmt.get("format_id")))
        pinned = "+".join(stream_ids)
        top_id = info_probe.get("format_id")
        if top_id is not None and str(top_id).strip() != pinned:
            raise VideoDownloadError(
                f"Cannot pin download format: ambiguous format_id '{top_id}' vs requested_formats '{pinned}'."
            )
        return pinned

    return _validate_single_format_id(info_probe.get("format_id"))


def _contains_hls_stream(info_probe: dict[str, Any]) -> bool:
    req_formats = info_probe.get("requested_formats")
    if isinstance(req_formats, list) and req_formats:
        for fmt in req_formats:
            if isinstance(fmt, dict) and "m3u8" in str(fmt.get("protocol") or "").lower():
                return True
        return False
    return "m3u8" in str(info_probe.get("protocol") or "").lower()


def _verify_post_download_format(info: dict[str, Any], pinned_format_id: str) -> None:
    """Reject format mismatches if yt-dlp returns format metadata after download."""
    req_formats = info.get("requested_formats")
    if isinstance(req_formats, list) and req_formats:
        stream_ids = [
            str(fmt.get("format_id")).strip()
            for fmt in req_formats
            if isinstance(fmt, dict) and fmt.get("format_id") is not None
        ]
        if len(stream_ids) != len(req_formats) or not stream_ids:
            raise VideoDownloadError(
                f"Downloaded metadata reported malformed requested_formats (expected pinned '{pinned_format_id}')."
            )
        actual_id = "+".join(stream_ids)
        if actual_id != pinned_format_id:
            raise VideoDownloadError(
                f"Downloaded format '{actual_id}' does not match preflight-pinned format '{pinned_format_id}'."
            )
        return

    top_id = info.get("format_id")
    if top_id is not None:
        actual_id = str(top_id).strip()
        if actual_id != pinned_format_id:
            raise VideoDownloadError(
                f"Downloaded format '{actual_id}' does not match preflight-pinned format '{pinned_format_id}'."
            )


def _is_format_unavailable_error(message: str) -> bool:
    lower = message.lower()
    return "requested format is not available" in lower or "no video formats" in lower


def download_video(
    url: str,
    cache_paths: CachePaths | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
    allow_unbounded_download: bool = False,
) -> VideoDownloadMetadata:
    """Validate and download a YouTube video into ``cache_paths.downloads``."""
    validated_url = validate_youtube_url(url)
    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise VideoDownloadError("FFmpeg is required on PATH to merge downloaded YouTube streams.")

    probe_opts = build_yt_dlp_options(
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        outtmpl="%(title)s.%(ext)s",
        ffmpeg_location=resolved_ffmpeg,
    )

    used_diagnostic_probe = False
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info_probe = ydl.extract_info(validated_url, download=False)
    except YtDlpDownloadError as exc:
        if not _is_format_unavailable_error(str(exc)):
            raise VideoDownloadError(classify_yt_dlp_error(str(exc))) from exc
        used_diagnostic_probe = True
        diag_opts = build_yt_dlp_options(
            downloads_dir=paths.downloads,
            temp_dir=paths.temp,
            outtmpl="%(title)s.%(ext)s",
            ffmpeg_location=resolved_ffmpeg,
            format_selector=LEGACY_DIAGNOSTIC_FORMAT_SELECTOR,
        )
        try:
            with yt_dlp.YoutubeDL(diag_opts) as ydl:
                info_probe = ydl.extract_info(validated_url, download=False)
        except YtDlpDownloadError as diag_exc:
            raise VideoDownloadError(classify_yt_dlp_error(str(diag_exc))) from diag_exc
        except Exception as diag_exc:  # noqa: BLE001
            raise VideoDownloadError(classify_yt_dlp_error(str(diag_exc))) from diag_exc
    except Exception as exc:  # noqa: BLE001
        raise VideoDownloadError(classify_yt_dlp_error(str(exc))) from exc

    if not isinstance(info_probe, dict):
        raise VideoDownloadError("Unable to retrieve metadata for the provided YouTube URL.")

    video_id = str(info_probe.get("id") or "video")
    title = str(info_probe.get("title") or f"youtube_{video_id}").strip()
    safe_title = sanitize_filename(title)
    unique_stem = resolve_unique_stem(paths.downloads, f"{safe_title}_{video_id}")
    outtmpl = f"{unique_stem}.%(ext)s"

    if not allow_unbounded_download and (_contains_hls_stream(info_probe) or used_diagnostic_probe):
        # Run standard preflight first so missing-size cases emit the canonical UnknownDownloadSizeError.
        preflight_download_disk_space(
            info_probe,
            downloads_dir=paths.downloads,
            temp_dir=paths.temp,
            allow_unbounded_download=False,
        )
        avail_bytes = _storage_utils.get_drive_free_bytes(_find_probe_ancestor(paths.downloads))
        raise UnknownDownloadSizeError(
            f"Cannot safely preflight download to '{paths.downloads}': no non-HLS format with a "
            f"reliable maximum filesize bound passed strict selection (destination available={avail_bytes} bytes). "
            "Refusing fallback to HLS or unverified formats by default; pass allow_unbounded_download=True "
            "explicitly if you accept the risk."
        )

    preflight_download_disk_space(
        info_probe,
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        allow_unbounded_download=allow_unbounded_download,
    )

    pinned_format_id = _resolve_pinned_format_id(info_probe)

    dl_opts = build_yt_dlp_options(
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        outtmpl=outtmpl,
        ffmpeg_location=resolved_ffmpeg,
        progress_callback=progress_callback,
        format_selector=pinned_format_id,
    )

    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            info = ydl.extract_info(validated_url, download=True)
            if not isinstance(info, dict):
                raise VideoDownloadError("yt-dlp did not return download metadata.")
            _verify_post_download_format(info, pinned_format_id)
            video_path = _resolve_downloaded_filepath(ydl, info, paths.downloads, unique_stem)
    except VideoDownloadError:
        raise
    except YtDlpDownloadError as exc:
        raise VideoDownloadError(classify_yt_dlp_error(str(exc))) from exc
    except Exception as exc:  # noqa: BLE001
        raise VideoDownloadError(classify_yt_dlp_error(str(exc))) from exc

    if not video_path.exists() or video_path.stat().st_size == 0:
        raise VideoDownloadError(f"Downloaded video file is missing or empty: {video_path}")

    resolution = _format_resolution_from_info(info)
    original_audio = _format_original_audio_from_info(info)
    duration = float(info["duration"]) if info.get("duration") is not None else None

    try:
        probed = probe_media(video_path, ffprobe_bin=ffprobe_bin)
        probed_res, probed_audio, probed_dur, _ = summarize_probe_streams(probed)
        resolution = probed_res or resolution
        original_audio = probed_audio or original_audio
        duration = probed_dur if probed_dur is not None else duration
    except MediaProbeError:
        # Preserve yt-dlp metadata if ffprobe inspection of source container fails here;
        # audio extraction will still strictly validate the extracted audio stream.
        pass

    return VideoDownloadMetadata(
        title=title,
        source_url=validated_url,
        video_id=video_id,
        duration_seconds=round(duration, 3) if duration is not None else None,
        resolution=resolution,
        original_audio_info=original_audio,
        video_path=video_path,
    )
