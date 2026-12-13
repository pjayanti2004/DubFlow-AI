"""Tests for media metadata probing and parsing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dubflow.config import CachePaths
from dubflow.pipeline.metadata import (
    ExtractedAudioMetadata,
    IngestResult,
    MediaProbeError,
    VideoDownloadMetadata,
    atomic_install_file,
    build_ffprobe_command,
    ingest_metadata_protected_dirs,
    parse_extracted_audio_metadata,
    parse_ffmpeg_out_time_us,
    probe_media,
    save_ingest_metadata,
    summarize_probe_streams,
)
from dubflow.utils.storage import AtomicWriteError, StorageSafetyError


def test_build_ffprobe_command() -> None:
    cmd = build_ffprobe_command(Path("sample.mp4"), ffprobe_bin="ffprobe")
    assert cmd == [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "sample.mp4",
    ]


def test_summarize_probe_streams_extracts_resolution_audio_and_duration() -> None:
    payload = {
        "streams": [
            {"codec_type": "video", "width": 1920, "height": 1080},
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "bit_rate": "128000",
            },
        ],
        "format": {"duration": "42.5"},
    }
    resolution, audio_info, duration, has_audio = summarize_probe_streams(payload)
    assert resolution == "1920x1080"
    assert audio_info == "aac, 48000 Hz, 2 ch, 128 kbps"
    assert duration == pytest.approx(42.5)
    assert has_audio is True


def test_parse_extracted_audio_metadata_validates_fields(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    payload = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "pcm_s16le",
                "sample_rate": "16000",
                "channels": 1,
                "duration": "19.12",
            }
        ],
        "format": {"duration": "19.12"},
    }
    meta = parse_extracted_audio_metadata(audio_path, payload)
    assert meta.audio_path == audio_path
    assert meta.codec == "pcm_s16le"
    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert meta.duration_seconds == pytest.approx(19.12)


def test_parse_extracted_audio_metadata_rejects_missing_audio_stream(tmp_path: Path) -> None:
    with pytest.raises(MediaProbeError, match="no audio stream"):
        parse_extracted_audio_metadata(tmp_path / "bad.wav", {"streams": [{"codec_type": "video"}]})


def test_probe_media_handles_ffprobe_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"fake")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="Invalid data found")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(MediaProbeError, match="Invalid data found"):
        probe_media(media, ffprobe_bin="ffprobe")


def test_save_ingest_metadata_writes_json(tmp_path: Path) -> None:
    video_path = tmp_path / "Downloads" / "clip.mp4"
    audio_path = tmp_path / "Audio" / "clip.wav"
    meta_path = tmp_path / "Audio" / "clip.metadata.json"

    result = IngestResult(
        video=VideoDownloadMetadata(
            title="Test Clip",
            source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            video_id="dQw4w9WgXcQ",
            duration_seconds=12.0,
            resolution="1280x720",
            original_audio_info="aac, 44100 Hz, 2 ch",
            video_path=video_path,
        ),
        audio=ExtractedAudioMetadata(
            audio_path=audio_path,
            duration_seconds=12.0,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        ),
        metadata_path=meta_path,
    )
    written = save_ingest_metadata(result, meta_path)
    loaded = json.loads(written.read_text(encoding="utf-8"))
    assert loaded["video"]["title"] == "Test Clip"
    assert loaded["audio"]["sample_rate"] == 16000
    assert loaded["audio"]["codec"] == "pcm_s16le"


def test_save_ingest_metadata_atomic_failure_preserves_prior_and_enforces_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    meta_path = paths.audio / "clip.metadata.json"
    meta_path.write_text('{"previous": true}', encoding="utf-8")

    result = IngestResult(
        video=VideoDownloadMetadata(
            title="New Title",
            source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            video_id="dQw4w9WgXcQ",
            duration_seconds=12.0,
            resolution="1280x720",
            original_audio_info=None,
            video_path=paths.downloads / "clip.mp4",
        ),
        audio=ExtractedAudioMetadata(
            audio_path=paths.audio / "clip.wav",
            duration_seconds=12.0,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        ),
        metadata_path=meta_path,
    )

    with pytest.raises(StorageSafetyError):
        save_ingest_metadata(
            result,
            paths.downloads / "clip.metadata.json",
            protected_dirs=ingest_metadata_protected_dirs(paths),
        )

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(AtomicWriteError):
        save_ingest_metadata(result, meta_path, protected_dirs=ingest_metadata_protected_dirs(paths))

    assert meta_path.read_text(encoding="utf-8") == '{"previous": true}'
    assert [p.name for p in paths.audio.iterdir()] == ["clip.metadata.json"]


def test_atomic_install_file_cross_volume_preserves_prior_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline import metadata as metadata_mod

    temp_dir = tmp_path / "Temp"
    out_dir = tmp_path / "Output"
    temp_dir.mkdir()
    out_dir.mkdir()

    temp_file = temp_dir / "clip.part.mp4"
    final_file = out_dir / "clip.mp4"
    temp_file.write_bytes(b"new-valid-bytes")
    final_file.write_bytes(b"prior-valid-bytes")

    monkeypatch.setattr(metadata_mod, "same_filesystem", lambda a, b: False)
    real_replace = metadata_mod.os.replace

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("disk IO error during replace")

    monkeypatch.setattr(metadata_mod.os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk IO error"):
        atomic_install_file(temp_file, final_file)

    assert final_file.read_bytes() == b"prior-valid-bytes"
    assert [p.name for p in out_dir.iterdir()] == ["clip.mp4"]

    monkeypatch.setattr(metadata_mod.os, "replace", real_replace)
    atomic_install_file(temp_file, final_file)
    assert final_file.read_bytes() == b"new-valid-bytes"
    assert not temp_file.exists()


def test_atomic_install_file_cross_volume_rejects_size_hash_and_copy_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline import metadata as metadata_mod

    temp_dir = tmp_path / "Temp"
    out_dir = tmp_path / "Output"
    temp_dir.mkdir()
    out_dir.mkdir()

    temp_file = temp_dir / "clip.part.mp4"
    final_file = out_dir / "clip.mp4"
    temp_file.write_bytes(b"VALID-STAGE-DATA")
    final_file.write_bytes(b"PRIOR-FINAL-DATA")

    monkeypatch.setattr(metadata_mod, "same_filesystem", lambda a, b: False)

    # 1) Copy failure preserves prior final artifact and removes staged .part
    def fail_copy(src: object, dst: object, length: int = 0) -> None:
        dst.write(b"PARTIAL")  # type: ignore[attr-defined]
        raise OSError("copy interrupted")

    monkeypatch.setattr(metadata_mod.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="copy interrupted"):
        atomic_install_file(temp_file, final_file)
    assert final_file.read_bytes() == b"PRIOR-FINAL-DATA"
    assert temp_file.exists()
    assert [p.name for p in out_dir.iterdir()] == ["clip.mp4"]

    # 2) Truncated copy (size mismatch) rejects before os.replace and preserves prior artifact
    def truncated_copy(src: object, dst: object, length: int = 0) -> None:
        dst.write(b"SHORT")  # type: ignore[attr-defined]

    monkeypatch.setattr(metadata_mod.shutil, "copyfileobj", truncated_copy)
    with pytest.raises(OSError, match="size mismatch"):
        atomic_install_file(temp_file, final_file)
    assert final_file.read_bytes() == b"PRIOR-FINAL-DATA"
    assert [p.name for p in out_dir.iterdir()] == ["clip.mp4"]

    # 3) Same-length corrupted copy (SHA-256 mismatch) rejects before os.replace
    def corrupt_same_size_copy(src: object, dst: object, length: int = 0) -> None:
        dst.write(b"CORRUPT-STAGE-XX")  # type: ignore[attr-defined] # exact 16 bytes!

    monkeypatch.setattr(metadata_mod.shutil, "copyfileobj", corrupt_same_size_copy)
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        atomic_install_file(temp_file, final_file)
    assert final_file.read_bytes() == b"PRIOR-FINAL-DATA"
    assert [p.name for p in out_dir.iterdir()] == ["clip.mp4"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("out_time_us=5000000", 5.0),
        ("out_time_us=55658000", 55.658),
        ("out_time_us=3723450000", 3723.45),  # 1h 02m 03.45s
        ("out_time_us=7265123456", 7265.123456),  # 2h 01m 05.123456s
        ("out_time_us=0", 0.0),
        ("out_time_us=-250000", 0.0),
        ("out_time_us=  1500000  ", 1.5),
        ("", None),
        ("progress=continue", None),
        ("progress=end", None),
        ("out_time_us=", None),
        ("out_time_us=   ", None),
        ("out_time_us=N/A", None),
        (" out_time_us=1500000", None),
        ("out_time_us=abc", None),
        ("out_time_us=12.5", None),
        ("out_time_us=01:02:03.450", None),
        ("out_time=01:02:03.450", None),
    ],
)
def test_parse_ffmpeg_out_time_us_formats_and_edge_cases(line: str, expected: float | None) -> None:
    result = parse_ffmpeg_out_time_us(line)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)
