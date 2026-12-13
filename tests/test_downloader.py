"""Tests for YouTube URL validation and mocked yt-dlp downloading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from yt_dlp.utils import DownloadError as YtDlpDownloadError

from dubflow.config import CachePaths
from dubflow.pipeline import downloader
from dubflow.pipeline.downloader import (
    DEFAULT_VIDEO_FORMAT_SELECTOR,
    LEGACY_DIAGNOSTIC_FORMAT_SELECTOR,
    InvalidYouTubeURLError,
    UnknownDownloadSizeError,
    VideoDownloadError,
    _resolve_pinned_format_id,
    build_yt_dlp_options,
    classify_yt_dlp_error,
    download_video,
    estimate_download_disk_requirement,
    preflight_download_disk_space,
    resolve_unique_stem,
    sanitize_filename,
    validate_youtube_url,
)
from dubflow.pipeline.exporter import MP4_COPY_COMPATIBLE_CODECS
from dubflow.utils import storage
from dubflow.utils.storage import InsufficientDiskSpaceError


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        "https://youtu.be/jNQXAC9IVRw",
        "https://m.youtube.com/watch?v=jNQXAC9IVRw&t=5s",
        "https://www.youtube.com/shorts/jNQXAC9IVRw",
        "https://www.youtube.com/live/jNQXAC9IVRw",
    ],
)
def test_validate_youtube_url_accepts_valid_urls(url: str) -> None:
    assert validate_youtube_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "not-a-url",
        "ftp://www.youtube.com/watch?v=jNQXAC9IVRw",
        "https://vimeo.com/12345678",
        "https://www.youtube.com/",
        "https://www.youtube.com/watch?list=PL123456",
        "https://youtu.be/",
    ],
)
def test_validate_youtube_url_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        validate_youtube_url(url)


def test_sanitize_filename_and_unique_stem(tmp_path: Path) -> None:
    assert sanitize_filename('My <Bad>: "Title" / Test?*') == "My _Bad__ _Title_ _ Test"
    assert sanitize_filename("   ...   ") == "youtube_video"

    (tmp_path / "Sample_abc123.mp4").write_bytes(b"existing")
    (tmp_path / "Sample_abc123_1.mkv").write_bytes(b"existing2")
    assert resolve_unique_stem(tmp_path, "Sample_abc123") == "Sample_abc123_2"


def test_build_yt_dlp_options_uses_cache_paths(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    opts = build_yt_dlp_options(
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        outtmpl="video_id.%(ext)s",
        ffmpeg_location="ffmpeg",
    )
    assert opts["paths"]["home"] == str(paths.downloads)
    assert opts["paths"]["temp"] == str(paths.temp)
    assert opts["overwrites"] is False
    assert opts["noplaylist"] is True
    assert opts["ffmpeg_location"] == "ffmpeg"


@pytest.mark.parametrize(
    ("raw_msg", "expected_fragment"),
    [
        ("Sign in to confirm your age", "does not bypass access restrictions"),
        ("Sign in to confirm you\u2019re not a bot", "does not bypass access restrictions"),
        ("Video unavailable", "unavailable or restricted"),
        ("HTTP Error 503: Service Unavailable", "Network interruption"),
    ],
)
def test_classify_yt_dlp_error(raw_msg: str, expected_fragment: str) -> None:
    assert expected_fragment in classify_yt_dlp_error(raw_msg)


def test_download_video_success_with_mocked_yt_dlp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    # Pre-create existing file to ensure collision avoidance does not overwrite it.
    existing = paths.downloads / "Me at the zoo_jNQXAC9IVRw.mp4"
    existing.write_bytes(b"old-content")

    events: list[str] = []
    observed_formats: list[tuple[bool, str]] = []

    class FakeYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> FakeYoutubeDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            observed_formats.append((download, str(self.opts.get("format"))))
            if not download:
                return {
                    "id": "jNQXAC9IVRw",
                    "title": "Me at the zoo",
                    "duration": 19.0,
                    "format_id": "137+140",
                    "requested_formats": [
                        {"format_id": "137", "filesize": 800_000},
                        {"format_id": "140", "filesize": 200_000},
                    ],
                }
            out_stem = self.opts["outtmpl"].replace(".%(ext)s", "")
            target = Path(self.opts["paths"]["home"]) / f"{out_stem}.mp4"
            target.write_bytes(b"fake-video-bytes")
            for hook in self.opts.get("progress_hooks", []):
                hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 100})
                hook({"status": "finished", "downloaded_bytes": 100, "total_bytes": 100, "filename": str(target)})
            return {
                "id": "jNQXAC9IVRw",
                "title": "Me at the zoo",
                "duration": 19.0,
                "format_id": "137+140",
                "requested_formats": [
                    {"format_id": "137", "filesize": 800_000},
                    {"format_id": "140", "filesize": 200_000},
                ],
                "width": 320,
                "height": 240,
                "acodec": "mp4a.40.2",
                "asr": 44100,
                "audio_channels": 2,
                "requested_downloads": [{"filepath": str(target)}],
            }

        def prepare_filename(self, info: dict[str, Any]) -> str:
            return ""

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(
        downloader,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {"codec_type": "video", "width": 320, "height": 240},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
            ],
            "format": {"duration": "19.0"},
        },
    )

    meta = download_video(
        "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        progress_callback=lambda p: events.append(p.status),
    )

    assert meta.video_path.parent == paths.downloads
    assert meta.video_path != existing
    assert meta.video_path.name == "Me at the zoo_jNQXAC9IVRw_1.mp4"
    assert existing.read_bytes() == b"old-content"
    assert meta.resolution == "320x240"
    assert meta.original_audio_info == "aac, 44100 Hz, 2 ch"
    assert meta.duration_seconds == 19.0
    assert events == ["downloading", "finished"]
    assert observed_formats == [(False, DEFAULT_VIDEO_FORMAT_SELECTOR), (True, "137+140")]


def test_download_video_handles_yt_dlp_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")

    class FailingYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> FailingYoutubeDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            raise YtDlpDownloadError("ERROR: Private video. Sign in if you've been granted access")

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FailingYoutubeDL)

    with pytest.raises(VideoDownloadError, match="unavailable or restricted"):
        download_video(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )


def test_download_disk_preflight_rejects_before_download_and_reports_unknown_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    # 1) Exact requested_formats estimate rejects before download=True begins
    download_calls: list[bool] = []

    class TrackingYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> TrackingYoutubeDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            download_calls.append(download)
            return {
                "id": "abc123def45",
                "title": "Large Video",
                "requested_formats": [
                    {"filesize": 400 * 1024 * 1024},
                    {"filesize": 100 * 1024 * 1024},
                ],
            }

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", TrackingYoutubeDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 200 * 1024 * 1024)

    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        download_video(
            "https://www.youtube.com/watch?v=abc123def45",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert download_calls == [False]  # stopped at probe, never attempted download=True
    assert str(paths.downloads) in str(exc_info.value)
    assert exc_info.value.available_bytes == 200 * 1024 * 1024

    # 2) Unknown size AND duration fails closed BEFORE download=True even when plenty of disk is free
    unknown_est = estimate_download_disk_requirement({"id": "abc123def45", "title": "Unknown"})
    assert unknown_est.size_tier == "unknown"
    assert unknown_est.size_known is False
    assert unknown_est.estimated_bytes is None

    class UnknownTrackingYDL(TrackingYoutubeDL):
        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            download_calls.append(download)
            return {"id": "abc123def45", "title": "Unknown"}

    download_calls.clear()
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", UnknownTrackingYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)  # 50 GiB free!
    with pytest.raises(UnknownDownloadSizeError, match="no reliable maximum filesize bound"):
        download_video(
            "https://www.youtube.com/watch?v=abc123def45",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert download_calls == [False]  # stopped at probe!

    # 2b) Metadata-only estimate (filesize_approx or tbr*duration) is NOT a guaranteed bound -> fails closed by default
    approx_est = estimate_download_disk_requirement(
        {"id": "abc123def45", "title": "Approx", "filesize_approx": 5_000_000}
    )
    assert approx_est.size_tier == "metadata_estimate"
    assert approx_est.size_known is False
    assert approx_est.estimated_bytes == 5_000_000

    fmt_tbr_probe = {
        "id": "abc123def45",
        "title": "Bitrate Only",
        "duration": 100.0,
        "requested_formats": [{"tbr": 800.0}, {"tbr": 200.0}],
    }
    fmt_tbr_est = estimate_download_disk_requirement(fmt_tbr_probe)
    assert fmt_tbr_est.size_tier == "metadata_estimate"
    assert fmt_tbr_est.size_known is False
    assert fmt_tbr_est.requires_merge_temp is True
    assert fmt_tbr_est.estimated_bytes == 12_500_000  # 1000 kbps * 100s / 8

    with pytest.raises(UnknownDownloadSizeError, match="metadata_estimate"):
        preflight_download_disk_space(
            fmt_tbr_probe,
            downloads_dir=paths.downloads,
            temp_dir=paths.temp,
        )

    # 2c) Explicit opt-in override (allow_unbounded_download=True) is disabled by default;
    # when enabled, it still enforces free-space check against estimate/floor and warns on exhaustion risk.
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 10 * 1024**2)
    with pytest.raises(InsufficientDiskSpaceError, match="disk exhaustion remains possible"):
        preflight_download_disk_space(
            fmt_tbr_probe,
            downloads_dir=paths.downloads,
            temp_dir=paths.temp,
            allow_unbounded_download=True,
        )
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)
    override_res = preflight_download_disk_space(
        fmt_tbr_probe,
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        allow_unbounded_download=True,
    )
    assert override_res.size_tier == "metadata_estimate"

    # 3) Reliable exact single-stream download passes when space suffices without double counting
    monkeypatch.setattr(downloader, "same_filesystem", lambda a, b: True)
    single_info = {"id": "single1", "title": "Single", "filesize": 50 * 1024 * 1024}
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 80 * 1024 * 1024)
    est = preflight_download_disk_space(
        single_info,
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
    )
    assert est.size_tier == "reliable_bound"
    assert est.size_known is True
    assert est.requires_merge_temp is False
    assert est.estimated_bytes == 50 * 1024 * 1024


def test_multiformat_incomplete_streams_do_not_trust_top_level_filesize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    # 1) requested_formats has 2 streams, 1 missing filesize/tbr, while top-level filesize is present
    partial_with_top_exact = {
        "id": "multi123",
        "title": "Partial Multi",
        "filesize": 400 * 1024 * 1024,
        "requested_formats": [
            {"filesize": 400 * 1024 * 1024},
            {"format_id": "251"},  # missing filesize, filesize_approx, and tbr!
        ],
    }
    est_exact_top = estimate_download_disk_requirement(partial_with_top_exact)
    assert est_exact_top.size_tier == "unknown"
    assert est_exact_top.size_known is False
    assert est_exact_top.requires_merge_temp is True
    assert est_exact_top.estimated_bytes is None

    # 2) requested_formats has incomplete exact sizes + top-level filesize_approx -> NOT reliable_bound
    partial_with_top_approx = {
        "id": "multi456",
        "title": "Partial Multi Approx",
        "filesize_approx": 500 * 1024 * 1024,
        "requested_formats": [
            {"filesize": 400 * 1024 * 1024},
            {"format_id": "251"},
        ],
    }
    est_approx_top = estimate_download_disk_requirement(partial_with_top_approx)
    assert est_approx_top.size_tier == "unknown"
    assert est_approx_top.size_known is False

    # 3) Complete exact sizes on ALL requested_formats still qualify as reliable_bound
    complete_multi = {
        "id": "multi789",
        "title": "Complete Multi",
        "requested_formats": [
            {"filesize": 400 * 1024 * 1024},
            {"filesize": 100 * 1024 * 1024},
        ],
    }
    est_complete = estimate_download_disk_requirement(complete_multi)
    assert est_complete.size_tier == "reliable_bound"
    assert est_complete.size_known is True
    assert est_complete.requires_merge_temp is True
    assert est_complete.estimated_bytes == 500 * 1024 * 1024

    # 4) Default preflight rejects incomplete multi-format before extract_info(download=True)
    download_calls: list[bool] = []

    class PartialMultiYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> PartialMultiYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            download_calls.append(download)
            return partial_with_top_exact

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", PartialMultiYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)
    with pytest.raises(UnknownDownloadSizeError, match="multi-format requested_formats"):
        download_video(
            "https://www.youtube.com/watch?v=multi123",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert download_calls == [False]

    # 5) Explicit allow_unbounded_download=True preserves opt-in disk check behavior
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 100 * 1024**2)
    with pytest.raises(InsufficientDiskSpaceError, match="disk exhaustion remains possible"):
        preflight_download_disk_space(
            partial_with_top_exact,
            downloads_dir=paths.downloads,
            temp_dir=paths.temp,
            allow_unbounded_download=True,
        )

    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)
    override_est = preflight_download_disk_space(
        partial_with_top_exact,
        downloads_dir=paths.downloads,
        temp_dir=paths.temp,
        allow_unbounded_download=True,
    )
    assert override_est.size_tier == "unknown"


def _select_offline_with_yt_dlp(formats: list[dict[str, Any]], *, duration: float, video_id: str, title: str) -> dict[str, Any]:
    """Run real yt_dlp.YoutubeDL.build_format_selector completely offline against synthetic metadata."""
    ydl = downloader.yt_dlp.YoutubeDL({"quiet": True})
    selector = ydl.build_format_selector(DEFAULT_VIDEO_FORMAT_SELECTOR)
    matches = list(
        selector(
            {
                "id": video_id,
                "title": title,
                "duration": duration,
                "formats": [dict(f) for f in formats],
                "incomplete_formats": False,
            }
        )
    )
    if not matches:
        raise YtDlpDownloadError("ERROR: Requested format is not available. Use --list-formats for a list of available formats")
    chosen = dict(matches[0])
    chosen["id"] = video_id
    chosen["title"] = title
    chosen["duration"] = duration
    return chosen


def test_default_selector_excludes_unrestricted_fallback_and_uses_copy_compatible_codecs() -> None:
    assert not DEFAULT_VIDEO_FORMAT_SELECTOR.endswith(LEGACY_DIAGNOSTIC_FORMAT_SELECTOR)
    assert "[filesize>0]" in DEFAULT_VIDEO_FORMAT_SELECTOR
    assert "[protocol!*=m3u8]" in DEFAULT_VIDEO_FORMAT_SELECTOR
    if "h264" in MP4_COPY_COMPATIBLE_CODECS:
        assert "avc1" in DEFAULT_VIDEO_FORMAT_SELECTOR
    if "av1" in MP4_COPY_COMPATIBLE_CODECS:
        assert "av01" in DEFAULT_VIDEO_FORMAT_SELECTOR
    if "hevc" in MP4_COPY_COMPATIBLE_CODECS:
        assert "hvc1" in DEFAULT_VIDEO_FORMAT_SELECTOR
    assert DEFAULT_VIDEO_FORMAT_SELECTOR.index("avc1") < DEFAULT_VIDEO_FORMAT_SELECTOR.index("av01")


def test_candidate_hzewm8pebdu_prefers_h264_over_av1_and_rejects_hls_616() -> None:
    formats = [
        {
            "format_id": "140",
            "ext": "m4a",
            "vcodec": "none",
            "acodec": "mp4a.40.2",
            "protocol": "https",
            "filesize": 31_845_226,
            "tbr": 129.474,
        },
        {
            "format_id": "137",
            "ext": "mp4",
            "vcodec": "avc1.640028",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "https",
            "filesize": 425_364_005,
            "tbr": 1729.503,
        },
        {
            "format_id": "399",
            "ext": "mp4",
            "vcodec": "av01.0.08M.08",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "https",
            "filesize": 331_189_634,
            "tbr": 1346.596,
        },
        {
            "format_id": "616",
            "ext": "mp4",
            "vcodec": "vp09.00.40.08",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "m3u8_native",
            "filesize": None,
            "tbr": 3502.12,
        },
    ]
    probe = _select_offline_with_yt_dlp(
        formats, duration=1968.0, video_id="HzEwM8PEBDU", title="Nuclear Tests Doc"
    )
    assert probe["format_id"] == "137+140"
    assert _resolve_pinned_format_id(probe) == "137+140"

    est = estimate_download_disk_requirement(probe)
    assert est.size_tier == "reliable_bound"
    assert est.size_known is True
    assert est.requires_merge_temp is True
    assert est.estimated_bytes == 425_364_005 + 31_845_226


def test_candidate_xwqix6lnao8_prefers_h264_exact_size_over_av1_and_hls_616() -> None:
    formats = [
        {
            "format_id": "140",
            "ext": "m4a",
            "vcodec": "none",
            "acodec": "mp4a.40.2",
            "protocol": "https",
            "filesize": 129_626_836,
            "tbr": 129.472,
        },
        {
            "format_id": "137",
            "ext": "mp4",
            "vcodec": "avc1.640028",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "https",
            "filesize": 882_606_350,
            "tbr": 881.563,
        },
        {
            "format_id": "399",
            "ext": "mp4",
            "vcodec": "av01.0.08M.08",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "https",
            "filesize": 843_859_219,
            "tbr": 842.861,
        },
        {
            "format_id": "616",
            "ext": "mp4",
            "vcodec": "vp09.00.40.08",
            "acodec": "none",
            "width": 1920,
            "height": 1080,
            "protocol": "m3u8_native",
            "filesize": None,
            "tbr": 3626.106,
        },
    ]
    probe = _select_offline_with_yt_dlp(
        formats, duration=8010.0, video_id="xWqix6lNao8", title="History of Japan"
    )
    assert probe["format_id"] == "137+140"
    assert _resolve_pinned_format_id(probe) == "137+140"

    est = estimate_download_disk_requirement(probe)
    assert est.size_tier == "reliable_bound"
    assert est.size_known is True
    assert est.requires_merge_temp is True
    assert est.estimated_bytes == 882_606_350 + 129_626_836


def test_selector_priorities_av1_fallback_single_file_and_codec_compatibility() -> None:
    # 1) AV1 selected when H.264 is absent (still beats HLS 616)
    av1_formats = [
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": 31_000_000, "tbr": 129.0},
        {"format_id": "399", "ext": "mp4", "vcodec": "av01.0.08M.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "https", "filesize": 331_000_000, "tbr": 1346.0},
        {"format_id": "616", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "m3u8_native", "filesize": None, "tbr": 3502.0},
    ]
    av1_probe = _select_offline_with_yt_dlp(av1_formats, duration=1900.0, video_id="vidav1", title="AV1")
    assert av1_probe["format_id"] == "399+140"
    assert estimate_download_disk_requirement(av1_probe).size_tier == "reliable_bound"

    # 2) HLS with even a synthetic filesize never beats HTTPS H.264
    hls_plus_https = [
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": 31_000_000, "tbr": 129.0},
        {"format_id": "136", "ext": "mp4", "vcodec": "avc1.4D401F", "acodec": "none", "width": 1280, "height": 720, "protocol": "https", "filesize": 200_000_000, "tbr": 800.0},
        {"format_id": "616", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "m3u8_native", "filesize": 900_000_000, "tbr": 3502.0},
    ]
    assert _select_offline_with_yt_dlp(hls_plus_https, duration=100.0, video_id="vidhls", title="NoHLS")["format_id"] == "136+140"

    # 3) Copy-compatible lower-res codec beats incompatible VP9 even when VP9 has exact filesize
    compat_vs_vp9 = [
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": 30_000_000, "tbr": 128.0},
        {"format_id": "136", "ext": "mp4", "vcodec": "avc1.4D401F", "acodec": "none", "width": 1280, "height": 720, "protocol": "https", "filesize": 200_000_000, "tbr": 800.0},
        {"format_id": "999", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "https", "filesize": 450_000_000, "tbr": 2000.0},
    ]
    assert _select_offline_with_yt_dlp(compat_vs_vp9, duration=100.0, video_id="vidcomp", title="Compat")["format_id"] == "136+140"

    # 4) Copy-compatible H.264 beats AV1 even when only non-M4A exact-size audio (Opus) exists
    opus_fallback = [
        {"format_id": "251", "ext": "webm", "vcodec": "none", "acodec": "opus", "protocol": "https", "filesize": 25_000_000, "tbr": 115.0},
        {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "width": 1920, "height": 1080, "protocol": "https", "filesize": 425_000_000, "tbr": 1729.0},
        {"format_id": "399", "ext": "mp4", "vcodec": "av01.0.08M.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "https", "filesize": 331_000_000, "tbr": 1346.0},
    ]
    assert _select_offline_with_yt_dlp(opus_fallback, duration=100.0, video_id="vidopus", title="Opus")["format_id"] == "137+251"

    # 5) Incompatible exact-size MP4 still qualifies in Tier 4 when no copy-compatible stream exists
    vp9_only_exact = [
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": 30_000_000, "tbr": 128.0},
        {"format_id": "999", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "https", "filesize": 450_000_000, "tbr": 2000.0},
    ]
    vp9_probe = _select_offline_with_yt_dlp(vp9_only_exact, duration=100.0, video_id="vidvp9", title="VP9")
    assert vp9_probe["format_id"] == "999+140"
    assert estimate_download_disk_requirement(vp9_probe).size_tier == "reliable_bound"

    # 6) Single-file exact-size MP4 beats HLS and sets requires_merge_temp=False
    single_file = [
        {"format_id": "18", "ext": "mp4", "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "width": 640, "height": 360, "protocol": "https", "filesize": 95_000_000, "tbr": 400.0},
        {"format_id": "616", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "width": 1920, "height": 1080, "protocol": "m3u8_native", "filesize": None, "tbr": 3502.0},
    ]
    single_probe = _select_offline_with_yt_dlp(single_file, duration=100.0, video_id="vidsing", title="SingleMP4")
    assert single_probe["format_id"] == "18"
    assert _resolve_pinned_format_id(single_probe) == "18"
    single_est = estimate_download_disk_requirement(single_probe)
    assert single_est.size_tier == "reliable_bound"
    assert single_est.requires_merge_temp is False


@pytest.mark.parametrize(
    "formats",
    [
        # Only unknown-size HLS streams available
        [
            {"format_id": "616", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "protocol": "m3u8_native", "filesize": None, "tbr": 3502.0},
            {"format_id": "234", "ext": "mp4", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "m3u8_native", "filesize": None, "tbr": 128.0},
        ],
        # Only filesize_approx available (no exact filesize)
        [
            {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "protocol": "https", "filesize": None, "filesize_approx": 400_000_000, "tbr": 1700.0},
            {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": None, "filesize_approx": 30_000_000, "tbr": 128.0},
        ],
        # Video exact filesize missing
        [
            {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "protocol": "https", "filesize": None, "tbr": 1700.0},
            {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": 30_000_000, "tbr": 128.0},
        ],
        # Audio exact filesize missing
        [
            {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "protocol": "https", "filesize": 400_000_000, "tbr": 1700.0},
            {"format_id": "234", "ext": "mp4", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "https", "filesize": None, "tbr": 128.0},
        ],
    ],
)
def test_strict_selector_diagnostic_fallback_never_downloads_unsafe_formats(
    formats: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    calls: list[tuple[bool, str]] = []
    real_ydl_cls = downloader.yt_dlp.YoutubeDL

    class SelectorEvaluatingYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> SelectorEvaluatingYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            fmt_expr = str(self.opts.get("format") or "")
            calls.append((download, fmt_expr))
            if download:
                raise AssertionError("download=True must never run for unpreflighted/unsafe formats")
            real_ydl = real_ydl_cls({"quiet": True})
            sel = real_ydl.build_format_selector(fmt_expr)
            matches = list(
                sel(
                    {
                        "id": "unsafe123",
                        "title": "Unsafe",
                        "duration": 100.0,
                        "formats": [dict(f) for f in formats],
                        "incomplete_formats": False,
                    }
                )
            )
            if not matches:
                raise YtDlpDownloadError("ERROR: Requested format is not available")
            out = dict(matches[0])
            out["id"] = "unsafe123"
            out["title"] = "Unsafe"
            out["duration"] = 100.0
            return out

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", SelectorEvaluatingYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)

    with pytest.raises(UnknownDownloadSizeError):
        download_video(
            "https://www.youtube.com/watch?v=unsafe123",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )

    assert all(dl is False for dl, _ in calls)
    assert calls[0][1] == DEFAULT_VIDEO_FORMAT_SELECTOR
    assert calls[-1][1] == LEGACY_DIAGNOSTIC_FORMAT_SELECTOR


def test_hls_with_bogus_size_refused_by_default_and_explicit_override_stays_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    real_ydl_cls = downloader.yt_dlp.YoutubeDL
    calls: list[tuple[bool, str]] = []
    formats = [
        {"format_id": "616", "ext": "mp4", "vcodec": "vp09.00.40.08", "acodec": "none", "protocol": "m3u8_native", "filesize": 900_000_000, "tbr": 3502.0},
        {"format_id": "234", "ext": "mp4", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "m3u8_native", "filesize": None, "tbr": 128.0},
    ]

    class BogusSizeHLSYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> BogusSizeHLSYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            fmt_expr = str(self.opts.get("format") or "")
            calls.append((download, fmt_expr))
            if not download:
                real_ydl = real_ydl_cls({"quiet": True})
                sel = real_ydl.build_format_selector(fmt_expr)
                matches = list(sel({"id": "hls1", "title": "HLS", "duration": 100.0, "formats": [dict(f) for f in formats], "incomplete_formats": False}))
                if not matches:
                    raise YtDlpDownloadError("ERROR: Requested format is not available")
                out = dict(matches[0])
                out["id"] = "hls1"
                out["title"] = "HLS"
                out["duration"] = 100.0
                return out
            out_stem = self.opts["outtmpl"].replace(".%(ext)s", "")
            target = Path(self.opts["paths"]["home"]) / f"{out_stem}.mp4"
            target.write_bytes(b"hls-override-bytes")
            return {
                "id": "hls1",
                "title": "HLS",
                "duration": 100.0,
                "format_id": "616+234",
                "requested_formats": [{"format_id": "616"}, {"format_id": "234"}],
                "requested_downloads": [{"filepath": str(target)}],
            }

        def prepare_filename(self, info: dict[str, Any]) -> str:
            return ""

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", BogusSizeHLSYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)
    monkeypatch.setattr(
        downloader,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [{"codec_type": "video", "width": 1920, "height": 1080}, {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2}],
            "format": {"duration": "100.0"},
        },
    )

    # Default allow_unbounded_download=False fails closed without calling download=True
    with pytest.raises(UnknownDownloadSizeError):
        download_video("https://www.youtube.com/watch?v=hls1234", cache_paths=paths, ffmpeg_bin="ffmpeg")
    assert all(dl is False for dl, _ in calls)

    # Explicit opt-in allow_unbounded_download=True pins diagnostic format and succeeds
    calls.clear()
    meta = download_video(
        "https://www.youtube.com/watch?v=hls1234",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        allow_unbounded_download=True,
    )
    assert meta.video_path.is_file()
    assert calls == [
        (False, DEFAULT_VIDEO_FORMAT_SELECTOR),
        (False, LEGACY_DIAGNOSTIC_FORMAT_SELECTOR),
        (True, "616+234"),
    ]


@pytest.mark.parametrize(
    "bad_probe",
    [
        {"id": "x", "title": "t", "filesize": 1000},
        {"id": "x", "title": "t", "format_id": "", "filesize": 1000},
        {"id": "x", "title": "t", "format_id": "best", "filesize": 1000},
        {"id": "x", "title": "t", "format_id": "137/399", "filesize": 1000},
        {"id": "x", "title": "t", "format_id": "137+140", "filesize": 1000},  # ambiguous without requested_formats
        {"id": "x", "title": "t", "requested_formats": [{"filesize": 500}, {"format_id": "140", "filesize": 500}]},
        {"id": "x", "title": "t", "requested_formats": [{"format_id": "bv*", "filesize": 500}, {"format_id": "140", "filesize": 500}]},
        {"id": "x", "title": "t", "format_id": "999+140", "requested_formats": [{"format_id": "137", "filesize": 500}, {"format_id": "140", "filesize": 500}]},
    ],
)
def test_missing_or_malformed_format_id_fails_before_download(
    bad_probe: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(VideoDownloadError):
        _resolve_pinned_format_id(bad_probe)

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    download_calls: list[bool] = []

    class BadProbeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> BadProbeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            download_calls.append(download)
            return dict(bad_probe)

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", BadProbeYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)

    with pytest.raises(VideoDownloadError, match="Cannot pin download format"):
        download_video(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert download_calls == [False]


def test_pinned_format_disappears_or_mismatches_post_download_preserves_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    prior_file = paths.downloads / "Demo_jNQXAC9IVRw.mp4"
    prior_file.write_bytes(b"verified-prior-video")

    # 1) Selected pinned format disappears between probe and download -> fail without fallback
    seen_opts: list[tuple[bool, str]] = []

    class DisappearingFormatYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> DisappearingFormatYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            seen_opts.append((download, str(self.opts.get("format"))))
            if not download:
                return {
                    "id": "jNQXAC9IVRw",
                    "title": "Demo",
                    "format_id": "137+140",
                    "requested_formats": [
                        {"format_id": "137", "filesize": 1_000_000},
                        {"format_id": "140", "filesize": 200_000},
                    ],
                }
            assert self.opts["format"] == "137+140"
            raise YtDlpDownloadError("ERROR: Requested format is not available")

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", DisappearingFormatYDL)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)

    with pytest.raises(VideoDownloadError, match="Requested format is not available"):
        download_video(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert seen_opts == [(False, DEFAULT_VIDEO_FORMAT_SELECTOR), (True, "137+140")]
    assert prior_file.read_bytes() == b"verified-prior-video"

    # 2) Post-download metadata mismatch (switched from 137+140 to 616+140) is rejected safely
    class MismatchYDL(DisappearingFormatYDL):
        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            if not download:
                return {
                    "id": "jNQXAC9IVRw",
                    "title": "Demo",
                    "format_id": "137+140",
                    "requested_formats": [
                        {"format_id": "137", "filesize": 1_000_000},
                        {"format_id": "140", "filesize": 200_000},
                    ],
                }
            return {
                "id": "jNQXAC9IVRw",
                "title": "Demo",
                "format_id": "616+140",
                "requested_formats": [
                    {"format_id": "616"},
                    {"format_id": "140"},
                ],
            }

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", MismatchYDL)
    with pytest.raises(VideoDownloadError, match="does not match preflight-pinned format '137\\+140'"):
        download_video(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
        )
    assert prior_file.read_bytes() == b"verified-prior-video"
