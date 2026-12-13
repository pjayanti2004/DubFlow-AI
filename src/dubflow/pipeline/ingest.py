"""Phase 2 ingest orchestrator: YouTube download + streaming audio extraction."""

from __future__ import annotations

from dubflow.config import CachePaths, get_cache_paths
from dubflow.pipeline.audio import ExtractionProgressCallback, extract_audio
from dubflow.pipeline.downloader import ProgressCallback, download_video
from dubflow.pipeline.metadata import (
    IngestResult,
    ingest_metadata_protected_dirs,
    resolve_binary,
    save_ingest_metadata,
)


def ingest_youtube_video(
    url: str,
    cache_paths: CachePaths | None = None,
    download_progress_callback: ProgressCallback | None = None,
    extraction_progress_callback: ExtractionProgressCallback | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> IngestResult:
    """Download a YouTube video, stream-extract mono 16 kHz WAV audio, and persist metadata."""
    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=False)

    resolved_ffmpeg = resolve_binary("ffmpeg", ffmpeg_bin)
    resolved_ffprobe = resolve_binary("ffprobe", ffprobe_bin)

    video_meta = download_video(
        url=url,
        cache_paths=paths,
        ffmpeg_bin=resolved_ffmpeg,
        ffprobe_bin=resolved_ffprobe,
        progress_callback=download_progress_callback,
    )

    audio_meta = extract_audio(
        video_path=video_meta.video_path,
        cache_paths=paths,
        expected_duration_seconds=video_meta.duration_seconds,
        ffmpeg_bin=resolved_ffmpeg,
        ffprobe_bin=resolved_ffprobe,
        progress_callback=extraction_progress_callback,
    )

    metadata_path = paths.audio / f"{audio_meta.audio_path.stem}.metadata.json"
    result = IngestResult(
        video=video_meta,
        audio=audio_meta,
        metadata_path=metadata_path,
    )
    save_ingest_metadata(
        result,
        metadata_path,
        protected_dirs=ingest_metadata_protected_dirs(paths),
    )
    return result
