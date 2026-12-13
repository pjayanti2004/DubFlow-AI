"""Tests for FFmpeg streaming audio extraction and validation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from dubflow.config import CachePaths
from dubflow.pipeline import audio
from dubflow.pipeline.audio import (
    AudioExtractionError,
    build_ffmpeg_extract_command,
    estimate_extracted_audio_bytes,
    extract_audio,
)
from dubflow.pipeline.metadata import MediaProbeError
from dubflow.utils import storage
from dubflow.utils.storage import InsufficientDiskSpaceError


def test_build_ffmpeg_extract_command_uses_mono_16khz_pcm_wav() -> None:
    cmd = build_ffmpeg_extract_command(
        video_path=Path(r"D:\DubFlow_Cache\Downloads\sample.mp4"),
        output_audio_path=Path(r"D:\DubFlow_Cache\Temp\sample.part.wav"),
        ffmpeg_bin="ffmpeg",
    )
    assert cmd == [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        r"D:\DubFlow_Cache\Downloads\sample.mp4",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "wav",
        "-progress",
        "pipe:1",
        "-loglevel",
        "error",
        r"D:\DubFlow_Cache\Temp\sample.part.wav",
    ]


def test_extract_audio_streams_into_audio_dir_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    video_path = paths.downloads / "clip.mp4"
    video_path.write_bytes(b"video-data")

    progress_values: list[float | None] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.cmd = cmd
            self.returncode = 0
            out_file = Path(cmd[-1])
            out_file.write_bytes(b"RIFFfakewav")
            self.stdout = iter(["out_time_us=5000000\n", "progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "16000",
                    "channels": 1,
                    "duration": "10.0",
                }
            ],
            "format": {"duration": "10.0"},
        },
    )

    meta = extract_audio(
        video_path=video_path,
        cache_paths=paths,
        expected_duration_seconds=10.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        progress_callback=lambda p: progress_values.append(p.percent),
    )

    assert meta.audio_path == paths.audio / "clip.wav"
    assert meta.audio_path.exists()
    assert not (paths.temp / "clip.part.wav").exists()
    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert meta.codec == "pcm_s16le"
    assert meta.duration_seconds == 10.0
    assert progress_values == [50.0, 100.0]


def test_extract_audio_cleans_temp_on_ffmpeg_failure_and_preserves_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    video_path = paths.downloads / "clip.mp4"
    video_path.write_bytes(b"keep-me")

    class FailingPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 1
            Path(cmd[-1]).write_bytes(b"partial")
            self.stdout = iter([])

        def communicate(self) -> tuple[str, str]:
            return ("", "Output file does not contain any stream")

    monkeypatch.setattr(subprocess, "Popen", FailingPopen)
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda *a, **kw: {"streams": [{"codec_type": "video"}], "format": {"duration": "10.0"}},
    )

    with pytest.raises(AudioExtractionError, match="contains no audio stream"):
        extract_audio(
            video_path=video_path,
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )

    assert video_path.exists()
    assert video_path.read_bytes() == b"keep-me"
    assert not (paths.temp / "clip.part.wav").exists()
    assert not (paths.audio / "clip.wav").exists()


def test_extract_audio_disk_preflight_rejects_before_ffmpeg_and_notes_unknown_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    video_path = paths.downloads / "long_clip.mp4"
    video_path.write_bytes(b"video-data")

    popen_called = False

    def fail_if_called(*args: object, **kwargs: object) -> object:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("FFmpeg should not start when disk preflight fails.")

    monkeypatch.setattr(subprocess, "Popen", fail_if_called)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 1024)

    with pytest.raises(InsufficientDiskSpaceError) as known_exc:
        extract_audio(
            video_path=video_path,
            cache_paths=paths,
            expected_duration_seconds=3600.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert popen_called is False
    assert str(paths.audio) in str(known_exc.value)

    # Unavailable probe + missing duration -> FAILS CLOSED before FFmpeg even with ample disk space!
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda *a, **kw: (_ for _ in ()).throw(MediaProbeError("cannot probe container")),
    )
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024**3)
    with pytest.raises(AudioExtractionError, match="expected duration is unavailable/invalid"):
        extract_audio(
            video_path=video_path,
            cache_paths=paths,
            expected_duration_seconds=None,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert popen_called is False

    # Non-positive / invalid expected duration + missing probe duration -> FAILS CLOSED (never falls back to heuristic)
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda *a, **kw: {"streams": [{"codec_type": "video"}], "format": {"duration": "0.0"}},
    )
    for invalid_dur in (0.0, -5.0, float("nan")):
        with pytest.raises(AudioExtractionError, match="valid positive source duration"):
            extract_audio(
                video_path=video_path,
                cache_paths=paths,
                expected_duration_seconds=invalid_dur,
                ffmpeg_bin="ffmpeg",
                ffprobe_bin="ffprobe",
            )
    assert popen_called is False

    # Small compressed source (1 MiB) whose probed duration is 3600s (~110 MiB PCM WAV) -> rejects 50 MiB!
    small_compressed = paths.downloads / "small_long.mp4"
    small_compressed.write_bytes(b"x" * (1024 * 1024))
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda *a, **kw: {
            "streams": [{"codec_type": "video", "width": 640, "height": 360}],
            "format": {"duration": "3600.0"},
        },
    )
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 50 * 1024 * 1024)
    est_bytes = estimate_extracted_audio_bytes(
        video_path=small_compressed,
        expected_duration_seconds=None,
        ffprobe_bin="ffprobe",
    )
    assert est_bytes == (3600 * 16_000 * 2) + 4096
    with pytest.raises(InsufficientDiskSpaceError):
        extract_audio(
            video_path=small_compressed,
            cache_paths=paths,
            expected_duration_seconds=None,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert popen_called is False

    # When expected_duration_seconds IS provided (ingest path), avoid redundant video probe_media calls.
    probed_paths: list[Path] = []
    monkeypatch.setattr(audio, "same_filesystem", lambda a, b: True)
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 500 * 1024 * 1024)

    class OkProbePopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"RIFFwav")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    def track_probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        probed_paths.append(path)
        return {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "16000",
                    "channels": 1,
                    "duration": "10.0",
                }
            ],
            "format": {"duration": "10.0"},
        }

    monkeypatch.setattr(subprocess, "Popen", OkProbePopen)
    monkeypatch.setattr(audio, "probe_media", track_probe)
    extract_audio(
        video_path=small_compressed,
        cache_paths=paths,
        expected_duration_seconds=10.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    assert small_compressed not in probed_paths
    assert len(probed_paths) == 1  # only temp WAV was probed


def test_extract_audio_validates_temp_before_install_and_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    video_path = paths.downloads / "clip.mp4"
    video_path.write_bytes(b"video-data")

    class OkPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"bad-wav")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", OkPopen)
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda path, ffprobe_bin=None: {"streams": [], "format": {}},
    )

    with pytest.raises(AudioExtractionError, match="validation failed"):
        extract_audio(
            video_path=video_path,
            cache_paths=paths,
            expected_duration_seconds=10.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )

    assert not (paths.temp / "clip.part.wav").exists()
    assert not (paths.audio / "clip.wav").exists()


def test_extract_audio_uses_canonical_progress_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline import metadata as metadata_mod

    assert audio.parse_ffmpeg_out_time_us is metadata_mod.parse_ffmpeg_out_time_us

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    video_path = paths.downloads / "clip.mp4"
    video_path.write_bytes(b"video-data")

    seen_progress: list[tuple[float, float | None]] = []

    class ProgressPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"RIFFfakewav")
            self.stdout = iter(
                [
                    "out_time_us=N/A\n",
                    "out_time_us=bad\n",
                    "out_time_us=2500000\n",
                    "out_time_us=7500000\n",
                    "progress=end\n",
                ]
            )

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", ProgressPopen)
    monkeypatch.setattr(
        audio,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "16000",
                    "channels": 1,
                    "duration": "10.0",
                }
            ],
            "format": {"duration": "10.0"},
        },
    )

    extract_audio(
        video_path=video_path,
        cache_paths=paths,
        expected_duration_seconds=10.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        progress_callback=lambda ev: seen_progress.append((ev.processed_seconds, ev.percent)),
    )

    assert seen_progress == [
        (2.5, 25.0),
        (7.5, 75.0),
        (10.0, 100.0),
    ]
