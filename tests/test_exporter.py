"""Unit tests for Phase 6 MP4 muxing, fallback, duration checks, and ffprobe validation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from dubflow.config import CachePaths
from dubflow.pipeline import exporter
from dubflow.pipeline.export_models import (
    DurationMismatchError,
    ExportError,
    ExportInputError,
    derive_sync_stem,
    export_report_protected_dirs,
    resolve_unique_export_paths,
    save_export_report,
)
from dubflow.pipeline.exporter import (
    build_ffmpeg_mux_command,
    export_dubbed_video,
    export_from_sync_report,
    is_fallback_eligible_error,
    is_stream_copy_compatible,
)
from dubflow.utils import storage
from dubflow.utils.storage import AtomicWriteError, InsufficientDiskSpaceError, StorageSafetyError


def _source_probe(
    *,
    codec: str = "h264",
    width: int = 1920,
    height: int = 1080,
    fps: str = "30000/1001",
    container_dur: float = 55.658,
    video_stream_dur: float = 55.589,
    rotation: int | None = None,
) -> dict[str, Any]:
    vs: dict[str, Any] = {
        "index": 0,
        "codec_type": "video",
        "codec_name": codec,
        "width": width,
        "height": height,
        "avg_frame_rate": fps,
        "r_frame_rate": fps,
        "start_time": "0.000000",
        "duration": str(video_stream_dur),
    }
    if rotation is not None:
        vs["side_data_list"] = [{"side_data_type": "Display Matrix", "rotation": rotation}]
    return {
        "streams": [
            vs,
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "44100",
                "channels": 2,
                "duration": str(container_dur),
            },
        ],
        "format": {"duration": str(container_dur)},
    }


def _wav_probe(duration: float = 55.658) -> dict[str, Any]:
    return {
        "streams": [
            {
                "index": 0,
                "codec_type": "audio",
                "codec_name": "pcm_s16le",
                "sample_rate": "24000",
                "channels": 1,
                "duration": str(duration),
            }
        ],
        "format": {"duration": str(duration)},
    }


def _mp4_probe(
    *,
    video_codec: str = "h264",
    width: int = 1920,
    height: int = 1080,
    fps: str = "30000/1001",
    audio_streams: int = 1,
    video_streams: int = 1,
    audio_codec: str = "aac",
    audio_sr: int = 48000,
    audio_ch: int = 1,
    v_start: float = 0.0,
    a_start: float = 0.0,
    duration: float = 55.658,
    rotation: int | None = None,
) -> dict[str, Any]:
    streams: list[dict[str, Any]] = []
    for i in range(video_streams):
        vs: dict[str, Any] = {
            "index": i,
            "codec_type": "video",
            "codec_name": video_codec,
            "width": width,
            "height": height,
            "avg_frame_rate": fps,
            "r_frame_rate": fps,
            "start_time": str(v_start),
            "duration": str(duration),
        }
        if rotation is not None:
            vs["side_data_list"] = [{"side_data_type": "Display Matrix", "rotation": rotation}]
        streams.append(vs)
    for j in range(audio_streams):
        streams.append(
            {
                "index": video_streams + j,
                "codec_type": "audio",
                "codec_name": audio_codec,
                "sample_rate": str(audio_sr),
                "channels": audio_ch,
                "start_time": str(a_start),
                "duration": str(duration),
            }
        )
    return {"streams": streams, "format": {"duration": str(duration)}}


def test_command_construction_and_stream_copy_selection() -> None:
    assert is_stream_copy_compatible("h264") is True
    assert is_stream_copy_compatible("hevc") is True
    assert is_stream_copy_compatible("vp8") is False

    copy_cmd = build_ffmpeg_mux_command(
        source_video_path=Path("src.mp4"),
        dubbed_audio_path=Path("dub.wav"),
        output_mp4_path=Path("out.part.mp4"),
        use_stream_copy=True,
        ffmpeg_bin="ffmpeg",
    )
    assert "-c:v" in copy_cmd and copy_cmd[copy_cmd.index("-c:v") + 1] == "copy"
    assert copy_cmd[copy_cmd.index("-c:a") + 1] == "aac"
    assert copy_cmd[copy_cmd.index("-b:a") + 1] == "192k"
    assert copy_cmd[copy_cmd.index("-ar") + 1] == "48000"
    assert copy_cmd[copy_cmd.index("-ac") + 1] == "1"
    assert "+faststart" in copy_cmd
    assert "-shortest" not in copy_cmd
    assert "-t" not in copy_cmd

    fb_cmd = build_ffmpeg_mux_command(
        source_video_path=Path("src.webm"),
        dubbed_audio_path=Path("dub.wav"),
        output_mp4_path=Path("out.part.mp4"),
        use_stream_copy=False,
        ffmpeg_bin="ffmpeg",
    )
    assert fb_cmd[fb_cmd.index("-c:v") + 1] == "libx264"
    assert "-shortest" not in fb_cmd


def test_fallback_eligibility_classification() -> None:
    assert is_fallback_eligible_error("Could not find tag for codec vp8 in stream #0") is True
    assert is_fallback_eligible_error("Error writing trailer: No space left on device") is False
    assert is_fallback_eligible_error("Permission denied opening output") is False
    assert is_fallback_eligible_error("Invalid data found when processing input") is False
    assert is_fallback_eligible_error("moov atom not found") is False


def test_unique_output_paths_and_force(tmp_path: Path) -> None:
    assert derive_sync_stem(Path("clip.sync.json")) == "clip"
    out_dir = tmp_path / "Output"
    mp4_0, rep_0 = resolve_unique_export_paths(out_dir, "clip", force=False)
    mp4_0.write_bytes(b"existing")
    mp4_1, rep_1 = resolve_unique_export_paths(out_dir, "clip", force=False)
    assert mp4_1.name == "clip_dubbed_1.mp4"
    assert rep_1.name == "clip_dubbed_1.export.json"

    mp4_f, rep_f = resolve_unique_export_paths(out_dir, "clip", force=True)
    assert mp4_f == mp4_0
    assert rep_f == rep_0


def test_duration_mismatch_stops_without_muxing_and_allows_small_video_stream_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "video.mp4"
    dub_wav = paths.audio / "video.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    # 1) Dubbed WAV exceeds container duration by > 0.10s -> stops with DurationMismatchError
    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: _source_probe(container_dur=55.658)
        if path == src_mp4
        else _wav_probe(duration=56.200),
    )

    with pytest.raises(DurationMismatchError, match="Refusing to truncate dubbed speech"):
        export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="video",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )

    # 2) Video stream shorter (55.589s) than container (55.658s) and WAV (55.658s) -> succeeds!
    part_mp4_probe = _mp4_probe(duration=55.658)
    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe(container_dur=55.658, video_stream_dur=55.589)
            if path == src_mp4
            else (_wav_probe(duration=55.658) if path == dub_wav else part_mp4_probe)
        ),
    )

    class OkPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"mp4-bytes")
            self.stdout = iter(["out_time_us=55658000\n", "progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", OkPopen)

    res = export_dubbed_video(
        source_video_path=src_mp4,
        dubbed_audio_path=dub_wav,
        base_stem="video",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    assert res.video_mode == "stream_copy"
    assert res.fallback_used is False
    assert res.output_video_path.exists()
    assert list(paths.temp.iterdir()) == []


def test_eligible_vs_ineligible_fallback_and_temp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "src.mp4"
    dub_wav = paths.audio / "src.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe(codec="h264")
            if path == src_mp4
            else (_wav_probe() if path == dub_wav else _mp4_probe(video_codec="h264"))
        ),
    )

    # Ineligible error (disk full) -> must NOT retry with libx264!
    popen_calls: list[list[str]] = []

    class DiskFullPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            popen_calls.append(cmd)
            self.returncode = 1
            Path(cmd[-1]).write_bytes(b"partial")
            self.stdout = iter([])

        def communicate(self) -> tuple[str, str]:
            return ("", "Error writing trailer: No space left on device")

    monkeypatch.setattr(subprocess, "Popen", DiskFullPopen)

    with pytest.raises(ExportError, match="no fallback eligible"):
        export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="src",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert len(popen_calls) == 1
    assert list(paths.temp.iterdir()) == []

    # Eligible error (stream-copy mux fails) -> retries once with libx264 and records fallback!
    popen_calls.clear()

    class FallbackPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            popen_calls.append(cmd)
            self.stdout = iter(["progress=end\n"])
            if len(popen_calls) == 1:
                self.returncode = 1
                Path(cmd[-1]).write_bytes(b"broken")
            else:
                self.returncode = 0
                Path(cmd[-1]).write_bytes(b"good-libx264-mp4")

        def communicate(self) -> tuple[str, str]:
            if len(popen_calls) == 1:
                return ("", "Could not find tag for codec in mp4")
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", FallbackPopen)

    res = export_dubbed_video(
        source_video_path=src_mp4,
        dubbed_audio_path=dub_wav,
        base_stem="src",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    assert len(popen_calls) == 2
    assert res.fallback_used is True
    assert res.video_mode == "transcoded_libx264"
    assert "Could not find tag" in (res.fallback_reason or "")
    assert list(paths.temp.iterdir()) == []


@pytest.mark.parametrize(
    ("probe_kwargs", "err_match"),
    [
        ({"audio_streams": 0}, "Expected 1 audio stream"),
        ({"audio_streams": 2}, "Expected 1 audio stream"),
        ({"video_streams": 0}, "Expected 1 video stream"),
        ({"v_start": 1.2}, "Unexpected stream start_time offset"),
        ({"rotation": None}, "rotation"),
    ],
)
def test_validation_rejects_bad_streams_start_time_and_lost_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_kwargs: dict[str, Any],
    err_match: str,
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "rot.mp4"
    dub_wav = paths.audio / "rot.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    src_rot = 90 if err_match == "rotation" else None
    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe(rotation=src_rot)
            if path == src_mp4
            else (_wav_probe() if path == dub_wav else _mp4_probe(**probe_kwargs))
        ),
    )

    class OkPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"mp4-bytes")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", OkPopen)

    with pytest.raises(ExportError, match=err_match):
        export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="rot",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert list(paths.temp.iterdir()) == []
    assert list(paths.output.iterdir()) == []


def test_export_from_sync_report_checks_tail_overflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "clip.mp4"
    dub_wav = paths.audio / "synced" / "clip" / "clip.dubbed.wav"
    dub_wav.parent.mkdir(parents=True, exist_ok=True)
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    sync_json = dub_wav.parent / "clip.sync.json"
    sync_json.write_text(
        json.dumps(
            {
                "source_media_path": str(src_mp4),
                "output_audio_path": str(dub_wav),
                "tail_overflow_seconds": 0.45,
                "summary": {"failed": 0},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: _source_probe() if path == src_mp4 else _wav_probe(),
    )

    with pytest.raises(DurationMismatchError, match="0.450s"):
        export_from_sync_report(
            sync_json,
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )

    with pytest.raises(ExportInputError, match="does not exist"):
        export_from_sync_report(tmp_path / "missing.sync.json", cache_paths=paths)


def test_export_disk_preflight_rejects_insufficient_space_before_muxing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "big_src.mp4"
    dub_wav = paths.audio / "big_src.dubbed.wav"
    src_mp4.write_bytes(b"x" * (5 * 1024 * 1024))
    dub_wav.write_bytes(b"wav")

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: _source_probe() if path == src_mp4 else _wav_probe(),
    )
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: 1024)

    popen_called = False

    def fail_if_muxed(*args: object, **kwargs: object) -> object:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Muxing should not begin when disk preflight fails.")

    monkeypatch.setattr(subprocess, "Popen", fail_if_muxed)

    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="big_src",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert popen_called is False
    assert str(paths.output) in str(exc_info.value)
    assert list(paths.output.iterdir()) == []
    assert list(paths.temp.iterdir()) == []


def test_export_preserves_existing_mp4_and_report_when_finalization_or_report_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "clip.mp4"
    dub_wav = paths.audio / "clip.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    prior_mp4 = paths.output / "clip_dubbed.mp4"
    prior_report = paths.output / "clip_dubbed.export.json"
    prior_mp4.write_bytes(b"EXISTING-VALID-MP4")
    prior_report.write_text('{"prior_export": true}', encoding="utf-8")

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe()
            if path == src_mp4
            else (_wav_probe() if path == dub_wav else _mp4_probe(audio_streams=0))  # fail validation!
        ),
    )

    class OkPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"new-invalid-mp4")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", OkPopen)

    with pytest.raises(ExportError, match="Expected 1 audio stream"):
        export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="clip",
            force=True,
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
    assert prior_mp4.read_bytes() == b"EXISTING-VALID-MP4"
    assert prior_report.read_text(encoding="utf-8") == '{"prior_export": true}'
    assert list(paths.temp.iterdir()) == []

    # Atomic export report preservation + protected directory check
    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe() if path == src_mp4 else (_wav_probe() if path == dub_wav else _mp4_probe())
        ),
    )
    ok_res = export_dubbed_video(
        source_video_path=src_mp4,
        dubbed_audio_path=dub_wav,
        base_stem="clip",
        force=True,
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    saved_report = ok_res.export_report_path.read_bytes()

    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("replace fail")))
    with pytest.raises(AtomicWriteError):
        save_export_report(ok_res, protected_dirs=export_report_protected_dirs(paths))
    assert ok_res.export_report_path.read_bytes() == saved_report

    with pytest.raises(StorageSafetyError):
        save_export_report(
            exporter.ExportResult(**{**ok_res.__dict__, "export_report_path": paths.downloads / "bad.export.json"}),
            protected_dirs=export_report_protected_dirs(paths),
        )


@pytest.mark.parametrize(
    ("wav_duration", "sync_tail_overflow", "should_pass"),
    [
        (8010.0, 0.0, True),
        (8010.05, 0.05, True),
        (8010.1, 0.1, True),
        (8010.11, 0.0, False),
        (8010.0, 0.11, False),
    ],
)
def test_export_dubbed_video_two_hour_duration_precision_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wav_duration: float,
    sync_tail_overflow: float,
    should_pass: bool,
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "long_2h.mp4"
    dub_wav = paths.audio / "long_2h.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    # Confirm the raw IEEE-754 overrun case actually exceeds 0.10 without rounding.
    assert (8010.1 - 8010.0) > 0.10

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe(container_dur=8010.0, video_stream_dur=8010.0)
            if path == src_mp4
            else (_wav_probe(duration=wav_duration) if path == dub_wav else _mp4_probe(duration=wav_duration))
        ),
    )

    popen_calls: list[list[str]] = []

    class OkPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            popen_calls.append(cmd)
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"mp4-bytes")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", OkPopen)

    if should_pass:
        res = export_dubbed_video(
            source_video_path=src_mp4,
            dubbed_audio_path=dub_wav,
            base_stem="long_2h",
            cache_paths=paths,
            sync_tail_overflow_seconds=sync_tail_overflow,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )
        assert len(popen_calls) == 1
        assert res.output_video_path.exists()
        assert list(paths.temp.iterdir()) == []
    else:
        with pytest.raises(DurationMismatchError, match="0.110s"):
            export_dubbed_video(
                source_video_path=src_mp4,
                dubbed_audio_path=dub_wav,
                base_stem="long_2h",
                cache_paths=paths,
                sync_tail_overflow_seconds=sync_tail_overflow,
                ffmpeg_bin="ffmpeg",
                ffprobe_bin="ffprobe",
            )
        assert popen_calls == []
        assert list(paths.output.iterdir()) == []
        assert list(paths.temp.iterdir()) == []


def test_export_uses_canonical_progress_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline import metadata as metadata_mod

    assert exporter.parse_ffmpeg_out_time_us is metadata_mod.parse_ffmpeg_out_time_us

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    src_mp4 = paths.downloads / "clip.mp4"
    dub_wav = paths.audio / "clip.dubbed.wav"
    src_mp4.write_bytes(b"src")
    dub_wav.write_bytes(b"wav")

    monkeypatch.setattr(
        exporter,
        "probe_media",
        lambda path, ffprobe_bin=None: (
            _source_probe(container_dur=10.0, video_stream_dur=10.0)
            if path == src_mp4
            else (_wav_probe(duration=10.0) if path == dub_wav else _mp4_probe(duration=10.0))
        ),
    )

    seen_progress: list[tuple[float, float]] = []

    class ProgressPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"mp4-bytes")
            self.stdout = iter(
                [
                    "out_time_us=\n",
                    "out_time_us=N/A\n",
                    "out_time_us=bad\n",
                    "out_time_us=2500000\n",
                    "out_time_us=5000000\n",
                    "progress=end\n",
                ]
            )

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", ProgressPopen)

    export_dubbed_video(
        source_video_path=src_mp4,
        dubbed_audio_path=dub_wav,
        base_stem="clip",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        progress_callback=lambda ev: seen_progress.append((ev.processed_seconds, ev.percent)),
    )

    assert seen_progress == [
        (2.5, 25.0),
        (5.0, 50.0),
        (10.0, 100.0),
    ]
