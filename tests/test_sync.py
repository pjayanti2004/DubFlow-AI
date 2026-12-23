"""Unit tests for Phase 5 audio synchronization and timeline safeguards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dubflow.config import CachePaths
from dubflow.pipeline import exporter, metadata, sync
from dubflow.pipeline.exporter import export_from_sync_report
from dubflow.pipeline.metadata import MediaProbeError
from dubflow.pipeline.sync import (
    build_atempo_filter_chain,
    build_ffmpeg_stretch_command,
    build_stretch_filter,
    synchronize_from_tts_manifest,
)
from dubflow.pipeline.sync_models import (
    SyncInputError,
    derive_tts_stem,
    resolve_unique_sync_paths,
    save_sync_report,
    sync_report_protected_dirs,
)
from dubflow.utils import storage
from dubflow.utils.storage import AtomicWriteError, InsufficientDiskSpaceError, StorageSafetyError


def _write_pcm_wav(path: Path, duration_seconds: float, sample_rate: int = 24000, amp: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration_seconds * sample_rate))
    t = np.linspace(0.0, duration_seconds, frames, endpoint=False, dtype=np.float32)
    samples = amp * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")


def _write_manifest(
    manifest_path: Path,
    *,
    transcript_path: Path,
    segments: list[dict[str, object]],
    sample_rate: int = 24000,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "transcript_path": str(transcript_path),
                "sample_rate": sample_rate,
                "channels": 1,
                "codec": "pcm_s16le",
                "segments": segments,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


_SYNTHETIC_VIDEO_DURATIONS: dict[Path, float] = {}


@pytest.fixture(autouse=True)
def _mock_registered_synthetic_videos(monkeypatch: pytest.MonkeyPatch):
    _SYNTHETIC_VIDEO_DURATIONS.clear()

    def _probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        resolved = path.resolve()
        if resolved in _SYNTHETIC_VIDEO_DURATIONS:
            dur = _SYNTHETIC_VIDEO_DURATIONS[resolved]
            return {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1280,
                        "height": 720,
                        "duration": str(dur),
                    },
                    {
                        "codec_type": "audio",
                        "codec_name": "aac",
                        "sample_rate": "44100",
                        "channels": 2,
                        "duration": str(dur),
                    },
                ],
                "format": {"duration": str(dur)},
            }
        return metadata.probe_media(path, ffprobe_bin=ffprobe_bin)

    monkeypatch.setattr(sync, "probe_media", _probe)
    yield
    _SYNTHETIC_VIDEO_DURATIONS.clear()


def _register_synthetic_video(video_path: Path, duration_seconds: float) -> None:
    _SYNTHETIC_VIDEO_DURATIONS[video_path.resolve()] = duration_seconds


def _write_transcript(transcript_path: Path, duration_seconds: float) -> Path:
    """Write paired transcript JSON, ingest metadata JSON, and registered source video."""
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    stem = transcript_path.name.removesuffix(".transcript.json")
    cache_root = transcript_path.parent.parent
    video_path = cache_root / "Downloads" / f"{stem}.mp4"
    audio_path = cache_root / "Audio" / f"{stem}.wav"
    meta_path = cache_root / "Audio" / f"{stem}.metadata.json"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        video_path.write_bytes(b"fake-source-video")
    _register_synthetic_video(video_path, duration_seconds)
    meta_path.write_text(
        json.dumps(
            {
                "video": {
                    "video_path": str(video_path),
                    "duration_seconds": duration_seconds,
                },
                "audio": {
                    "audio_path": str(audio_path),
                    "duration_seconds": duration_seconds,
                },
            }
        ),
        encoding="utf-8",
    )
    transcript_path.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(audio_path),
                    "duration_seconds": duration_seconds,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    return video_path


def test_filter_builders_and_unique_paths(tmp_path: Path) -> None:
    assert build_stretch_filter(1.25, use_rubberband=True) == (
        "rubberband",
        "rubberband=tempo=1.250000:pitch=1.0",
    )
    assert build_stretch_filter(1.25, use_rubberband=False) == (
        "atempo",
        "atempo=1.250000",
    )
    assert build_atempo_filter_chain(3.0) == "atempo=2.000000,atempo=1.500000"

    cmd = build_ffmpeg_stretch_command(
        Path("in.wav"),
        Path("out.wav"),
        filter_expr="rubberband=tempo=1.200000:pitch=1.0",
        sample_rate=24000,
        channels=1,
        ffmpeg_bin="ffmpeg",
    )
    assert "-af" in cmd and "rubberband=tempo=1.200000:pitch=1.0" in cmd
    assert derive_tts_stem(Path("clip.tts.json")) == "clip"

    out_dir = tmp_path / "synced"
    wav0, rep0 = resolve_unique_sync_paths(out_dir, "clip", force=False)
    wav0.write_bytes(b"existing")
    wav1, rep1 = resolve_unique_sync_paths(out_dir, "clip", force=False)
    assert wav1.name == "clip_1.dubbed.wav"
    assert rep1.name == "clip_1.sync.json"

    wav_f, rep_f = resolve_unique_sync_paths(out_dir, "clip", force=True)
    assert wav_f == wav0
    assert rep_f == rep0


def test_sync_rejects_failed_tts_manifest(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "bad.transcript.json"
    _write_transcript(tr_path, 5.0)
    manifest_path = paths.audio / "tts" / "bad" / "bad.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "failed",
                "audio_path": None,
                "duration_seconds": 0.0,
            }
        ],
    )

    with pytest.raises(SyncInputError, match="failed segment 0"):
        synchronize_from_tts_manifest(
            manifest_path,
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
        )


def test_sync_natural_placement_gap_lookahead_and_exact_duration(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "clean.transcript.json"
    _write_transcript(tr_path, 8.0)

    seg0_wav = paths.audio / "tts" / "clean" / "seg_0000.wav"
    seg2_wav = paths.audio / "tts" / "clean" / "seg_0002.wav"
    _write_pcm_wav(seg0_wav, 2.5)  # slot is 1.0->2.5 (1.5s), but seg1 is skipped_empty so window reaches 4.0!
    _write_pcm_wav(seg2_wav, 1.5)  # slot 4.0->6.0 (window until 8.0)

    manifest_path = paths.audio / "tts" / "clean" / "clean.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 1.0,
                "original_end": 2.5,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 2.5,
            },
            {
                "segment_index": 1,
                "original_start": 2.6,
                "original_end": 3.8,
                "status": "skipped_empty",
                "audio_path": None,
                "duration_seconds": 0.0,
            },
            {
                "segment_index": 2,
                "original_start": 4.0,
                "original_end": 6.0,
                "status": "cached",
                "audio_path": str(seg2_wav),
                "duration_seconds": 1.5,
            },
        ],
    )

    result = synchronize_from_tts_manifest(manifest_path, cache_paths=paths)

    assert result.status == "ok"
    assert result.original_duration_seconds == pytest.approx(8.0)
    assert result.assembled_duration_seconds == pytest.approx(8.0, abs=0.002)
    assert result.tail_overflow_seconds == 0.0
    assert result.naturally_placed_count == 2
    assert result.time_stretched_count == 0
    assert result.tempo_capped_count == 0
    assert result.shifted_count == 0
    assert result.skipped_empty_count == 1
    assert result.failed_count == 0
    assert result.output_audio_path.exists()
    assert result.report_path.exists()
    assert list(paths.temp.iterdir()) == []

    # Verify silence at 0..1s and speech at 1.0..3.5s in assembled WAV.
    assembled, sr = sf.read(str(result.output_audio_path), dtype="float32")
    assert sr == 24000
    assert np.max(np.abs(assembled[: 23900])) == 0.0
    assert np.max(np.abs(assembled[24100 : 24000 * 3])) > 0.05


def test_sync_caps_stretch_recalculates_shift_and_reports_tail_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "overflow.transcript.json"
    _write_transcript(tr_path, 5.0)

    seg0_wav = paths.audio / "tts" / "overflow" / "seg_0000.wav"
    seg1_wav = paths.audio / "tts" / "overflow" / "seg_0001.wav"
    _write_pcm_wav(seg0_wav, 4.05)  # window 0.0->2.0 (2.0s) => needs 2.025x, capped at 1.35x -> 3.0s
    _write_pcm_wav(seg1_wav, 3.00)  # original start 2.0, shifted to 3.0 -> ends at 6.0s (> 5.0s)!

    manifest_path = paths.audio / "tts" / "overflow" / "overflow.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 4.05,
            },
            {
                "segment_index": 1,
                "original_start": 2.0,
                "original_end": 4.5,
                "status": "generated",
                "audio_path": str(seg1_wav),
                "duration_seconds": 3.00,
            },
        ],
    )

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)

    real_run = subprocess.run

    def fake_ffmpeg_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        out_path = Path(cmd[-1])
        # Simulate exact 1.35x pitch-preserving stretch output (4.05 / 1.35 = 3.0s, or 3.0 / 1.35 = 2.222s)
        in_path = Path(cmd[cmd.index("-i") + 1])
        af = cmd[cmd.index("-af") + 1]
        tempo_val = float(af.split("tempo=")[1].split(":")[0])
        info = sf.info(str(in_path))
        _write_pcm_wav(out_path, info.duration / tempo_val)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_stretch)

    result = synchronize_from_tts_manifest(
        manifest_path,
        cache_paths=paths,
        max_tempo=1.35,
    )

    assert result.status == "completed_with_warnings"
    assert result.time_stretched_count == 2
    assert result.tempo_capped_count == 2
    assert result.shifted_count == 1
    assert result.failed_count == 0
    assert result.segments[0].applied_tempo == pytest.approx(1.35)
    assert result.segments[0].tempo_capped is True
    # Seg 1 shifted from 2.0s -> 3.0s, recalculated window = 5.0 - 3.0 = 2.0s; 3.0s > 2.0s -> capped 1.35x -> 2.222s -> ends ~5.222s!
    assert result.segments[1].shifted is True
    assert result.segments[1].placement_start == pytest.approx(3.0, abs=0.01)
    assert result.assembled_duration_seconds > 5.0
    assert result.tail_overflow_seconds == pytest.approx(0.222, abs=0.01)
    assert any("exceeds original duration" in w for w in result.warnings)
    saved_report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved_report["summary"]["tempo_capped"] == 2
    assert saved_report["summary"]["failed"] == 0
    assert saved_report["summary"]["tail_overflow_seconds"] == pytest.approx(0.222, abs=0.01)
    assert list(paths.temp.iterdir()) == []


def test_sync_handles_overlapping_source_timestamps_without_overwriting_samples(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "overlap.transcript.json"
    _write_transcript(tr_path, 6.0)

    seg0_wav = paths.audio / "tts" / "overlap" / "seg_0000.wav"
    seg1_wav = paths.audio / "tts" / "overlap" / "seg_0001.wav"
    _write_pcm_wav(seg0_wav, 2.0)
    _write_pcm_wav(seg1_wav, 1.5)

    manifest_path = paths.audio / "tts" / "overlap" / "overlap.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 2.0,
            },
            {
                "segment_index": 1,
                "original_start": 1.0,  # overlaps segment 0!
                "original_end": 3.5,
                "status": "generated",
                "audio_path": str(seg1_wav),
                "duration_seconds": 1.5,
            },
        ],
    )

    result = synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert result.status == "completed_with_warnings"
    assert result.shifted_count == 1
    assert result.segments[0].applied_tempo == pytest.approx(1.35)
    assert result.segments[0].actual_end_sample > 0
    assert result.segments[1].actual_start_sample >= result.segments[0].actual_end_sample
    assert result.segments[1].placement_start >= result.segments[0].placement_end


def test_sync_capped_and_shifted_within_duration_has_zero_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "capped_ok.transcript.json"
    _write_transcript(tr_path, 6.0)

    seg0_wav = paths.audio / "tts" / "capped_ok" / "seg_0000.wav"
    seg1_wav = paths.audio / "tts" / "capped_ok" / "seg_0001.wav"
    _write_pcm_wav(seg0_wav, 2.7)  # window 0->1.5s => needs 1.8x, capped at 1.35x -> 2.0s
    _write_pcm_wav(seg1_wav, 1.5)  # shifts from 1.5s -> 2.0s, ends at 3.5s (< 6.0s!)

    manifest_path = paths.audio / "tts" / "capped_ok" / "capped_ok.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 1.5,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 2.7,
            },
            {
                "segment_index": 1,
                "original_start": 1.5,
                "original_end": 3.5,
                "status": "generated",
                "audio_path": str(seg1_wav),
                "duration_seconds": 1.5,
            },
        ],
    )

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)
    real_run = subprocess.run

    def fake_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        out_path = Path(cmd[-1])
        in_path = Path(cmd[cmd.index("-i") + 1])
        af = cmd[cmd.index("-af") + 1]
        tempo_val = float(af.split("tempo=")[1].split(":")[0])
        _write_pcm_wav(out_path, sf.info(str(in_path)).duration / tempo_val)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_stretch)

    result = synchronize_from_tts_manifest(manifest_path, cache_paths=paths, max_tempo=1.35)
    assert result.status == "completed_with_warnings"
    assert result.tempo_capped_count == 1
    assert result.time_stretched_count == 1
    assert result.shifted_count == 1
    assert result.naturally_placed_count == 0
    assert result.failed_count == 0
    assert result.tail_overflow_seconds == 0.0
    assert result.segments[0].status == "ok"
    assert result.segments[0].action == "stretched_capped"
    assert result.segments[1].status == "ok"
    assert result.segments[1].action == "shifted_natural"

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["summary"]["tempo_capped"] == 1
    assert report["summary"]["failed"] == 0
    assert report["summary"]["tail_overflow_seconds"] == 0.0


def test_sync_raises_sync_error_and_cleans_temp_on_stretch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.sync import SyncError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "fail_stretch.transcript.json"
    _write_transcript(tr_path, 4.0)

    seg0_wav = paths.audio / "tts" / "fail_stretch" / "seg_0000.wav"
    _write_pcm_wav(seg0_wav, 5.0)  # exceeds 4.0s total duration -> triggers FFmpeg stretch

    manifest_path = paths.audio / "tts" / "fail_stretch" / "fail_stretch.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 1.0,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 5.0,
            }
        ],
    )

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)
    real_run = subprocess.run

    def failing_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="Filter initialization failed")

    monkeypatch.setattr(subprocess, "run", failing_stretch)

    with pytest.raises(SyncError, match="FFmpeg time-stretch failed"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)

    assert list(paths.temp.iterdir()) == []


def test_sync_preserves_explicit_source_media_and_resolves_transcript_or_ingest_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    # Case 1: Explicit --source-media preserved even when transcript lacks metadata.json
    explicit_video = paths.downloads / "explicit_clip.mp4"
    explicit_video.write_bytes(b"explicit-mp4")
    tr_bare = paths.transcripts / "explicit.transcript.json"
    tr_bare.write_text(json.dumps({"transcription": {"duration_seconds": 3.0, "segments": []}}), encoding="utf-8")
    seg_wav = paths.audio / "tts" / "explicit" / "seg_0000.wav"
    _write_pcm_wav(seg_wav, 1.5)
    manifest_explicit = paths.audio / "tts" / "explicit" / "explicit.tts.json"
    _write_manifest(
        manifest_explicit,
        transcript_path=tr_bare,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_wav),
                "duration_seconds": 1.5,
            }
        ],
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            sync,
            "probe_media",
            lambda path, ffprobe_bin=None: {
                "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
                "format": {"duration": "3.0"},
            },
        )
        res_explicit = synchronize_from_tts_manifest(
            manifest_explicit,
            source_media_path=explicit_video,
            cache_paths=paths,
        )
    assert res_explicit.source_media_path == explicit_video
    saved_explicit = json.loads(res_explicit.report_path.read_text(encoding="utf-8"))
    assert saved_explicit["source_media_path"] == str(explicit_video)

    # Case 2: Source video resolved via transcript_json -> <audio_stem>.metadata.json (even when transcript stem has _1 suffix)
    orig_video = paths.downloads / "lecture.mp4"
    orig_video.write_bytes(b"lecture-video")
    _register_synthetic_video(orig_video, 4.0)
    orig_audio = paths.audio / "lecture.wav"
    (paths.audio / "lecture.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(orig_video), "duration_seconds": 4.0},
                "audio": {"audio_path": str(orig_audio), "duration_seconds": 4.0},
            }
        ),
        encoding="utf-8",
    )
    tr_suffixed = paths.transcripts / "lecture_1.transcript.json"
    tr_suffixed.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(orig_audio),
                    "duration_seconds": 4.0,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    seg_tr = paths.audio / "tts" / "lecture_1" / "seg_0000.wav"
    _write_pcm_wav(seg_tr, 1.5)
    manifest_tr = paths.audio / "tts" / "lecture_1" / "lecture_1.tts.json"
    _write_manifest(
        manifest_tr,
        transcript_path=tr_suffixed,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_tr),
                "duration_seconds": 1.5,
            }
        ],
    )
    res_tr = synchronize_from_tts_manifest(manifest_tr, cache_paths=paths)
    assert res_tr.source_media_path == orig_video
    assert json.loads(res_tr.report_path.read_text(encoding="utf-8"))["source_media_path"] == str(orig_video)

    # Case 3: Duration & source video resolved directly via <stem>.metadata.json when transcript missing
    seg_meta = paths.audio / "tts" / "lecture" / "seg_0000.wav"
    _write_pcm_wav(seg_meta, 1.5)
    manifest_meta = paths.audio / "tts" / "lecture" / "lecture.tts.json"
    _write_manifest(
        manifest_meta,
        transcript_path=paths.transcripts / "nonexistent.transcript.json",
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_meta),
                "duration_seconds": 1.5,
            }
        ],
    )
    res_meta = synchronize_from_tts_manifest(manifest_meta, cache_paths=paths)
    assert res_meta.source_media_path == orig_video
    assert res_meta.original_duration_seconds == pytest.approx(4.0)


def test_sync_rejects_unresolvable_missing_or_mismatched_source_video_without_writing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    seg_wav = paths.audio / "tts" / "badsrc" / "seg_0000.wav"
    _write_pcm_wav(seg_wav, 1.2)
    tr_path = paths.transcripts / "badsrc.transcript.json"
    manifest_path = paths.audio / "tts" / "badsrc" / "badsrc.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_wav),
                "duration_seconds": 1.2,
            }
        ],
    )

    # 1) Transcript without metadata or --source-media
    tr_path.write_text(json.dumps({"transcription": {"duration_seconds": 4.0, "segments": []}}), encoding="utf-8")
    with pytest.raises(SyncInputError, match="Could not resolve original source video path"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not (paths.audio / "synced" / "badsrc" / "badsrc.sync.json").exists()

    # 2) Metadata references missing video file
    (paths.audio / "badsrc.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(paths.downloads / "deleted.mp4"), "duration_seconds": 4.0},
                "audio": {"audio_path": str(paths.audio / "badsrc.wav"), "duration_seconds": 4.0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SyncInputError, match="does not exist"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not (paths.audio / "synced" / "badsrc" / "badsrc.sync.json").exists()

    # 3) Mismatched audio_path between transcript and ingest metadata
    other_video = paths.downloads / "badsrc.mp4"
    other_video.write_bytes(b"vid")
    tr_path.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(paths.audio / "completely_different.wav"),
                    "duration_seconds": 4.0,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    (paths.audio / "completely_different.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(other_video), "duration_seconds": 4.0},
                "audio": {"audio_path": str(paths.audio / "wrong.wav"), "duration_seconds": 4.0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SyncInputError, match="does not match transcript audio"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not (paths.audio / "synced" / "badsrc" / "badsrc.sync.json").exists()

    # 4) Explicit --source-media lacking video stream (.mp4 container with audio only)
    audio_only = paths.downloads / "only_audio.mp4"
    audio_only.write_bytes(b"mp4-audio-only")
    with monkeypatch.context() as mp:
        mp.setattr(
            sync,
            "probe_media",
            lambda path, ffprobe_bin=None: {
                "streams": [{"codec_type": "audio"}],
                "format": {"duration": "4.0"},
            },
        )
        with pytest.raises(SyncInputError, match="no video stream"):
            synchronize_from_tts_manifest(manifest_path, source_media_path=audio_only, cache_paths=paths)


def test_sync_metadata_validation_rejects_corrupt_audio_only_duration_drift_and_unrelated_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    seg_wav = paths.audio / "tts" / "strict" / "seg_0000.wav"
    _write_pcm_wav(seg_wav, 1.2)
    tr_path = paths.transcripts / "strict.transcript.json"
    manifest_path = paths.audio / "tts" / "strict" / "strict.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_wav),
                "duration_seconds": 1.2,
            }
        ],
    )
    sync_json = paths.audio / "synced" / "strict" / "strict.sync.json"

    # 1) Corrupt non-empty .mp4 resolved via metadata -> rejected by ffprobe before assembly
    corrupt_mp4 = paths.downloads / "strict.mp4"
    corrupt_mp4.write_bytes(b"not-actually-an-mp4-stream")
    tr_audio = paths.audio / "strict.wav"
    tr_path.write_text(
        json.dumps({"transcription": {"audio_path": str(tr_audio), "duration_seconds": 10.0, "segments": []}}),
        encoding="utf-8",
    )
    (paths.audio / "strict.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(corrupt_mp4), "duration_seconds": 10.0},
                "audio": {"audio_path": str(tr_audio), "duration_seconds": 10.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sync,
        "probe_media",
        lambda path, ffprobe_bin=None: (_ for _ in ()).throw(MediaProbeError("moov atom not found")),
    )
    with pytest.raises(SyncInputError, match="Failed to probe source video"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not sync_json.exists()

    # 2) Audio-only MP4 container (.mp4 extension, no video stream) -> rejected
    monkeypatch.setattr(
        sync,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [{"codec_type": "audio", "codec_name": "aac"}],
            "format": {"duration": "10.0"},
        },
    )
    with pytest.raises(SyncInputError, match="no video stream"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not sync_json.exists()

    # 3) Long-video duration mismatch beyond capped 15s tolerance -> rejected
    tr_path.write_text(
        json.dumps({"transcription": {"audio_path": str(tr_audio), "duration_seconds": 7200.0, "segments": []}}),
        encoding="utf-8",
    )
    (paths.audio / "strict.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(corrupt_mp4), "duration_seconds": 7200.0},
                "audio": {"audio_path": str(tr_audio), "duration_seconds": 7200.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sync,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [{"codec_type": "video", "codec_name": "h264"}],
            "format": {"duration": "7225.0"},  # +25s exceeds tight 15s cap!
        },
    )
    with pytest.raises(SyncInputError, match="conflicts with expected duration"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not sync_json.exists()

    # 4) Same-basename file in unrelated directory -> rejected (no loose basename spoofing)
    unrelated_audio = tmp_path / "unrelated_dir" / "strict.wav"
    unrelated_audio.parent.mkdir(parents=True, exist_ok=True)
    unrelated_audio.write_bytes(b"unrelated")
    tr_path.write_text(
        json.dumps({"transcription": {"audio_path": str(tr_audio), "duration_seconds": 10.0, "segments": []}}),
        encoding="utf-8",
    )
    (paths.audio / "strict.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(corrupt_mp4), "duration_seconds": 10.0},
                "audio": {"audio_path": str(unrelated_audio), "duration_seconds": 10.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sync,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [{"codec_type": "video", "codec_name": "h264"}],
            "format": {"duration": "10.0"},
        },
    )
    with pytest.raises(SyncInputError, match="does not match transcript audio"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not sync_json.exists()

    # 4b) Deleted unrelated OtherDirectory/Audio/<filename> path -> rejected!
    unrelated_deleted = tmp_path / "OtherDirectory" / "Audio" / "strict.wav"
    assert not unrelated_deleted.exists()
    (paths.audio / "strict.wav").write_bytes(b"active-audio")
    (paths.audio / "strict.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(corrupt_mp4), "duration_seconds": 10.0},
                "audio": {"audio_path": str(unrelated_deleted), "duration_seconds": 10.0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SyncInputError, match="does not match transcript audio"):
        synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert not sync_json.exists()

    # 4c) Transcript duration_seconds <= 0 -> rejected explicitly (never falls through to metadata)
    for bad_dur in (0.0, -5.0):
        tr_path.write_text(
            json.dumps({"transcription": {"audio_path": str(tr_audio), "duration_seconds": bad_dur, "segments": []}}),
            encoding="utf-8",
        )
        (paths.audio / "strict.metadata.json").write_text(
            json.dumps(
                {
                    "video": {"video_path": str(corrupt_mp4), "duration_seconds": 10.0},
                    "audio": {"audio_path": str(tr_audio), "duration_seconds": 10.0},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(SyncInputError, match="non-positive or non-finite duration_seconds"):
            synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
        assert not sync_json.exists()

    # 5) Direct ingest-metadata fallback rejects missing audio_path field & rejects mismatched video probe
    no_dur_tr = paths.transcripts / "direct_meta.transcript.json"
    no_dur_tr.write_text(json.dumps({"transcription": {"audio_path": str(paths.audio / "direct_meta.wav")}}), encoding="utf-8")
    seg_dm = paths.audio / "tts" / "direct_meta" / "seg_0000.wav"
    _write_pcm_wav(seg_dm, 1.2)
    manifest_dm = paths.audio / "tts" / "direct_meta" / "direct_meta.tts.json"
    _write_manifest(
        manifest_dm,
        transcript_path=no_dur_tr,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_dm),
                "duration_seconds": 1.2,
            }
        ],
    )
    dm_video = paths.downloads / "direct_meta.mp4"
    dm_video.write_bytes(b"dm-vid")
    (paths.audio / "direct_meta.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(dm_video), "duration_seconds": 10.0},
                "audio": {"duration_seconds": 10.0},  # missing audio_path!
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SyncInputError, match="does not record an extracted audio path"):
        synchronize_from_tts_manifest(manifest_dm, cache_paths=paths)
    assert not (paths.audio / "synced" / "direct_meta" / "direct_meta.sync.json").exists()

    # 6) Legitimate single-cache relocation (old root migrated consistently to cache_paths) succeeds!
    old_root = tmp_path / "OldCache"
    old_relocated_audio = old_root / "Audio" / "reloc.wav"
    old_relocated_meta = old_root / "Audio" / "reloc.metadata.json"
    old_relocated_video = old_root / "Downloads" / "reloc.mp4"
    assert not old_relocated_audio.exists()
    assert not old_relocated_video.exists()

    (paths.audio / "reloc.wav").write_bytes(b"relocated-wav")
    reloc_tr = paths.transcripts / "reloc.transcript.json"
    reloc_tr.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(paths.audio / "reloc.wav"),
                    "duration_seconds": 55.658,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    reloc_vid = paths.downloads / "reloc.mp4"
    reloc_vid.write_bytes(b"reloc-mp4")
    (paths.audio / "reloc.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(old_relocated_video), "duration_seconds": 55.658},
                "audio": {"audio_path": str(old_relocated_audio), "duration_seconds": 55.658},
                "metadata_path": str(old_relocated_meta),
            }
        ),
        encoding="utf-8",
    )
    seg_reloc = paths.audio / "tts" / "reloc" / "seg_0000.wav"
    _write_pcm_wav(seg_reloc, 1.2)
    manifest_reloc = paths.audio / "tts" / "reloc" / "reloc.tts.json"
    _write_manifest(
        manifest_reloc,
        transcript_path=reloc_tr,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_reloc),
                "duration_seconds": 1.2,
            }
        ],
    )
    monkeypatch.setattr(
        sync,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [{"codec_type": "video", "codec_name": "h264"}],
            "format": {"duration": "55.589"},  # slight container/stream diff vs 55.658 passes!
        },
    )
    res_reloc = synchronize_from_tts_manifest(manifest_reloc, cache_paths=paths)
    assert res_reloc.source_media_path == reloc_vid

    # 6b) Case B: video already in cache_paths.downloads with valid numeric suffix reloc_1.wav -> reloc.mp4 succeeds
    old_audio_suffixed = old_root / "Audio" / "reloc_1.wav"
    old_meta_suffixed = old_root / "Audio" / "reloc_1.metadata.json"
    (paths.audio / "reloc_1.wav").write_bytes(b"relocated-suffixed-wav")
    reloc_tr_suffixed = paths.transcripts / "reloc_1.transcript.json"
    reloc_tr_suffixed.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(paths.audio / "reloc_1.wav"),
                    "duration_seconds": 55.658,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    (paths.audio / "reloc_1.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(reloc_vid), "duration_seconds": 55.658},
                "audio": {"audio_path": str(old_audio_suffixed), "duration_seconds": 55.658},
                "metadata_path": str(old_meta_suffixed),
            }
        ),
        encoding="utf-8",
    )
    seg_reloc_1 = paths.audio / "tts" / "reloc_1" / "seg_0000.wav"
    _write_pcm_wav(seg_reloc_1, 1.2)
    manifest_reloc_1 = paths.audio / "tts" / "reloc_1" / "reloc_1.tts.json"
    _write_manifest(
        manifest_reloc_1,
        transcript_path=reloc_tr_suffixed,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_reloc_1),
                "duration_seconds": 1.2,
            }
        ],
    )
    res_reloc_1 = synchronize_from_tts_manifest(manifest_reloc_1, cache_paths=paths)
    assert res_reloc_1.source_media_path == reloc_vid

    # 6c) Prefix-only mismatch (reloc_extra.wav pointing to reloc.mp4 in Downloads) is rejected!
    old_audio_extra = old_root / "Audio" / "reloc_extra.wav"
    old_meta_extra = old_root / "Audio" / "reloc_extra.metadata.json"
    (paths.audio / "reloc_extra.wav").write_bytes(b"relocated-extra-wav")
    tr_extra = paths.transcripts / "reloc_extra.transcript.json"
    tr_extra.write_text(
        json.dumps(
            {
                "transcription": {
                    "audio_path": str(paths.audio / "reloc_extra.wav"),
                    "duration_seconds": 55.658,
                    "segments": [],
                }
            }
        ),
        encoding="utf-8",
    )
    (paths.audio / "reloc_extra.metadata.json").write_text(
        json.dumps(
            {
                "video": {"video_path": str(reloc_vid), "duration_seconds": 55.658},
                "audio": {"audio_path": str(old_audio_extra), "duration_seconds": 55.658},
                "metadata_path": str(old_meta_extra),
            }
        ),
        encoding="utf-8",
    )
    seg_extra = paths.audio / "tts" / "reloc_extra" / "seg_0000.wav"
    _write_pcm_wav(seg_extra, 1.2)
    manifest_extra = paths.audio / "tts" / "reloc_extra" / "reloc_extra.tts.json"
    _write_manifest(
        manifest_extra,
        transcript_path=tr_extra,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_extra),
                "duration_seconds": 1.2,
            }
        ],
    )
    with pytest.raises(SyncInputError, match="does not match transcript audio"):
        synchronize_from_tts_manifest(manifest_extra, cache_paths=paths)
    assert not (paths.audio / "synced" / "reloc_extra" / "reloc_extra.sync.json").exists()


def test_sync_to_export_chaining_without_explicit_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "chain.transcript.json"
    src_video = _write_transcript(tr_path, 4.0)

    seg_wav = paths.audio / "tts" / "chain" / "seg_0000.wav"
    _write_pcm_wav(seg_wav, 1.5)
    manifest_path = paths.audio / "tts" / "chain" / "chain.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.5,
                "original_end": 2.5,
                "status": "generated",
                "audio_path": str(seg_wav),
                "duration_seconds": 1.5,
            }
        ],
    )

    sync_res = synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert sync_res.source_media_path == src_video

    def fake_export_probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        if path == src_video:
            return {
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1280,
                        "height": 720,
                        "avg_frame_rate": "30/1",
                        "r_frame_rate": "30/1",
                        "start_time": "0.0",
                        "duration": "4.0",
                    }
                ],
                "format": {"duration": "4.0"},
            }
        if path == sync_res.output_audio_path:
            return {
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "audio",
                        "codec_name": "pcm_s16le",
                        "sample_rate": "24000",
                        "channels": 1,
                        "duration": "4.0",
                    }
                ],
                "format": {"duration": "4.0"},
            }
        return {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1280,
                    "height": 720,
                    "avg_frame_rate": "30/1",
                    "r_frame_rate": "30/1",
                    "start_time": "0.0",
                    "duration": "4.0",
                },
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 1,
                    "start_time": "0.0",
                    "duration": "4.0",
                },
            ],
            "format": {"duration": "4.0"},
        }

    class OkMuxPopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.returncode = 0
            Path(cmd[-1]).write_bytes(b"chained-mp4-bytes")
            self.stdout = iter(["progress=end\n"])

        def communicate(self) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(exporter, "probe_media", fake_export_probe)
    monkeypatch.setattr(subprocess, "Popen", OkMuxPopen)

    # Call export_from_sync_report WITHOUT video_path!
    export_res = export_from_sync_report(
        sync_res.report_path,
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
    )
    assert export_res.source_video_path == src_video
    assert export_res.output_video_path.exists()
    assert export_res.export_report_path.exists()


def test_sync_disk_preflight_and_atomic_preservation_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "preflight.transcript.json"
    _write_transcript(tr_path, 120.0)

    seg_wav = paths.audio / "tts" / "preflight" / "seg_0000.wav"
    _write_pcm_wav(seg_wav, 1.5)
    manifest_path = paths.audio / "tts" / "preflight" / "preflight.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg_wav),
                "duration_seconds": 1.5,
            }
        ],
    )

    # 1) Insufficient disk space stops BEFORE assembly or FFmpeg
    with monkeypatch.context() as mp:
        mp.setattr(storage, "get_drive_free_bytes", lambda _p: 1024)
        with pytest.raises(InsufficientDiskSpaceError):
            synchronize_from_tts_manifest(manifest_path, cache_paths=paths)
    assert list(paths.temp.iterdir()) == []
    assert not (paths.audio / "synced" / "preflight" / "preflight.dubbed.wav").exists()

    # 2) Existing valid dubbed.wav + sync.json survive force=True finalization failure
    synced_dir = paths.audio / "synced" / "preflight"
    synced_dir.mkdir(parents=True, exist_ok=True)
    prior_wav = synced_dir / "preflight.dubbed.wav"
    prior_report = synced_dir / "preflight.sync.json"
    prior_wav.write_bytes(b"PRIOR-VALID-WAV")
    prior_report.write_text('{"prior": true}', encoding="utf-8")

    def fail_install(temp_path: Path, final_path: Path) -> None:
        raise OSError("atomic install failed")

    with monkeypatch.context() as mp:
        mp.setattr(sync, "atomic_install_file", fail_install)
        with pytest.raises(OSError, match="atomic install failed"):
            synchronize_from_tts_manifest(manifest_path, cache_paths=paths, force=True)

    assert prior_wav.read_bytes() == b"PRIOR-VALID-WAV"
    assert prior_report.read_text(encoding="utf-8") == '{"prior": true}'
    assert list(paths.temp.iterdir()) == []

    # 3) save_sync_report enforces protected dirs and preserves prior JSON on replace error
    ok_res = synchronize_from_tts_manifest(manifest_path, cache_paths=paths, force=True)
    saved_bytes = ok_res.report_path.read_bytes()

    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("replace fail")))
    with pytest.raises(AtomicWriteError):
        save_sync_report(ok_res, protected_dirs=sync_report_protected_dirs(paths))
    assert ok_res.report_path.read_bytes() == saved_bytes

    with pytest.raises(StorageSafetyError):
        save_sync_report(
            sync.SyncResult(**{**ok_res.__dict__, "report_path": paths.downloads / "bad.sync.json"}),
            protected_dirs=sync_report_protected_dirs(paths),
        )


def test_sync_shift_aware_lookahead_prevents_unnecessary_tempo_capping_and_absorbs_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "seg848_lookahead.transcript.json"
    _write_transcript(tr_path, 16.0)

    seg0_wav = paths.audio / "tts" / "seg848_lookahead" / "seg_0000.wav"
    seg1_wav = paths.audio / "tts" / "seg848_lookahead" / "seg_0001.wav"
    seg2_wav = paths.audio / "tts" / "seg848_lookahead" / "seg_0002.wav"
    seg3_wav = paths.audio / "tts" / "seg848_lookahead" / "seg_0003.wav"
    _write_pcm_wav(seg0_wav, 6.50)   # 0->2s slot stretched 1.35x -> 4.815s (+2.815s shift into seg1)
    _write_pcm_wav(seg1_wav, 3.888)  # SEG 848 geometry: 5.0s unshifted window (2->7s) comfortably fits 3.888s
    _write_pcm_wav(seg2_wav, 2.00)   # 7->10s slot has 1.0s slack
    _write_pcm_wav(seg3_wav, 1.50)   # 10->16s slot has 4.5s slack, absorbs inherited drift completely

    manifest_path = paths.audio / "tts" / "seg848_lookahead" / "seg848_lookahead.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 2.0,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 6.50,
            },
            {
                "segment_index": 1,
                "original_start": 2.0,
                "original_end": 7.0,
                "status": "generated",
                "audio_path": str(seg1_wav),
                "duration_seconds": 3.888,
            },
            {
                "segment_index": 2,
                "original_start": 7.0,
                "original_end": 10.0,
                "status": "generated",
                "audio_path": str(seg2_wav),
                "duration_seconds": 2.00,
            },
            {
                "segment_index": 3,
                "original_start": 10.0,
                "original_end": 16.0,
                "status": "generated",
                "audio_path": str(seg3_wav),
                "duration_seconds": 1.50,
            },
        ],
    )

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)
    real_run = subprocess.run

    def fake_ffmpeg_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        out_path = Path(cmd[-1])
        in_path = Path(cmd[cmd.index("-i") + 1])
        af = cmd[cmd.index("-af") + 1]
        tempo_val = float(af.split("tempo=")[1].split(":")[0])
        info = sf.info(str(in_path))
        _write_pcm_wav(out_path, info.duration / tempo_val)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_stretch)

    result = synchronize_from_tts_manifest(manifest_path, cache_paths=paths, max_tempo=1.35)

    assert result.failed_count == 0
    assert result.tempo_capped_count == 1  # only seg0; seg1 is NOT needlessly capped
    assert result.segments[0].tempo_capped is True
    assert result.segments[1].action == "shifted_natural"
    assert result.segments[1].applied_tempo == pytest.approx(1.0)
    assert result.segments[1].tempo_capped is False
    assert result.segments[2].action == "shifted_natural"
    assert result.segments[3].action == "shifted_natural"
    assert result.tail_overflow_seconds == 0.0
    for prev_seg, next_seg in zip(result.segments, result.segments[1:]):
        assert prev_seg.actual_end_sample <= next_seg.actual_start_sample


def test_sync_lookahead_handles_zero_strict_window_and_still_caps_genuinely_overlong_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    tr_path = paths.transcripts / "neg_window.transcript.json"
    _write_transcript(tr_path, 22.0)

    seg0_wav = paths.audio / "tts" / "neg_window" / "seg_0000.wav"
    seg1_wav = paths.audio / "tts" / "neg_window" / "seg_0001.wav"
    seg2_wav = paths.audio / "tts" / "neg_window" / "seg_0002.wav"
    seg3_wav = paths.audio / "tts" / "neg_window" / "seg_0003.wav"
    _write_pcm_wav(seg0_wav, 6.00)  # 0->1.5s stretched 1.35x -> 4.444s (pushes past seg1's 4.0s end!)
    _write_pcm_wav(seg1_wav, 2.00)  # 1.5->4.0s (2.5s unshifted slot) fits 2.0s cleanly despite negative strict window
    _write_pcm_wav(seg2_wav, 6.00)  # 4.0->7.0s (3.0s slot) genuinely exceeds 1.35x * 3.0 -> still capped!
    _write_pcm_wav(seg3_wav, 2.00)  # 7.0->22.0s absorbs drift

    manifest_path = paths.audio / "tts" / "neg_window" / "neg_window.tts.json"
    _write_manifest(
        manifest_path,
        transcript_path=tr_path,
        segments=[
            {
                "segment_index": 0,
                "original_start": 0.0,
                "original_end": 1.5,
                "status": "generated",
                "audio_path": str(seg0_wav),
                "duration_seconds": 6.00,
            },
            {
                "segment_index": 1,
                "original_start": 1.5,
                "original_end": 4.0,
                "status": "generated",
                "audio_path": str(seg1_wav),
                "duration_seconds": 2.00,
            },
            {
                "segment_index": 2,
                "original_start": 4.0,
                "original_end": 7.0,
                "status": "generated",
                "audio_path": str(seg2_wav),
                "duration_seconds": 6.00,
            },
            {
                "segment_index": 3,
                "original_start": 7.0,
                "original_end": 22.0,
                "status": "generated",
                "audio_path": str(seg3_wav),
                "duration_seconds": 2.00,
            },
        ],
    )

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)
    real_run = subprocess.run

    def fake_ffmpeg_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        out_path = Path(cmd[-1])
        in_path = Path(cmd[cmd.index("-i") + 1])
        af = cmd[cmd.index("-af") + 1]
        tempo_val = float(af.split("tempo=")[1].split(":")[0])
        info = sf.info(str(in_path))
        _write_pcm_wav(out_path, info.duration / tempo_val)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_stretch)

    result = synchronize_from_tts_manifest(manifest_path, cache_paths=paths, max_tempo=1.35)

    assert result.failed_count == 0
    assert result.segments[0].tempo_capped is True
    assert result.segments[1].action == "shifted_natural"
    assert result.segments[1].applied_tempo == pytest.approx(1.0)
    assert result.segments[1].tempo_capped is False
    assert result.segments[2].tempo_capped is True
    assert result.segments[2].applied_tempo == pytest.approx(1.35)
    assert result.tempo_capped_count == 2
    assert any("Segment 2:" in w and "Required tempo exceeded max" in w for w in result.warnings)
    assert result.tail_overflow_seconds == 0.0
    for prev_seg, next_seg in zip(result.segments, result.segments[1:]):
        assert prev_seg.actual_end_sample <= next_seg.actual_start_sample


def test_sync_45s_lookahead_horizon_absorbs_within_45s_and_ignores_beyond_45s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    assert inspect.signature(sync._estimate_absorbable_downstream_shift).parameters[
        "max_lookahead_seconds"
    ].default == pytest.approx(45.0)

    monkeypatch.setattr(sync, "supports_filter", lambda bin_path, name: True)
    real_run = subprocess.run

    def fake_ffmpeg_stretch(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-filters" in cmd or "-print_format" in cmd:
            return real_run(cmd, **kwargs)
        out_path = Path(cmd[-1])
        in_path = Path(cmd[cmd.index("-i") + 1])
        af = cmd[cmd.index("-af") + 1]
        tempo_val = float(af.split("tempo=")[1].split(":")[0])
        info = sf.info(str(in_path))
        _write_pcm_wav(out_path, info.duration / tempo_val)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_stretch)

    def _run_horizon_case(case_name: str, *, slots: list[tuple[float, float, float]], container_dur: float):
        paths = CachePaths(root=tmp_path / f"cache_{case_name}")
        paths.ensure_dirs()
        tr_path = paths.transcripts / f"{case_name}.transcript.json"
        _write_transcript(tr_path, container_dur)

        manifest_segments = []
        for idx, (start, end, dur) in enumerate(slots):
            wav_path = paths.audio / "tts" / case_name / f"seg_{idx:04d}.wav"
            _write_pcm_wav(wav_path, dur)
            manifest_segments.append(
                {
                    "segment_index": idx,
                    "original_start": start,
                    "original_end": end,
                    "status": "generated",
                    "audio_path": str(wav_path),
                    "duration_seconds": dur,
                }
            )
        manifest_path = paths.audio / "tts" / case_name / f"{case_name}.tts.json"
        _write_manifest(manifest_path, transcript_path=tr_path, segments=manifest_segments)
        return synchronize_from_tts_manifest(manifest_path, cache_paths=paths, max_tempo=1.35)

    # 1) Pause at dt = +36.0s (38.0 - 2.0 <= 45.0s) absorbs +1.0s shift without stretching seg1.
    within_res = _run_horizon_case(
        "within_45s",
        slots=[
            (0.0, 2.0, 4.05),   # caps at 1.35x -> 3.0s (+1.0s shift into seg1)
            (2.0, 8.0, 5.50),   # unshifted=6.0s, strict=5.0s; borrows downstream pause to stay 1.0x
            (8.0, 18.0, 10.0),
            (18.0, 28.0, 10.0),
            (28.0, 38.0, 10.0),
            (38.0, 48.0, 2.00),  # +36.0s from seg1 start: 8.0s slack inside 45s horizon
        ],
        container_dur=48.0,
    )
    assert within_res.failed_count == 0
    assert within_res.tempo_capped_count == 1
    assert within_res.segments[0].tempo_capped is True
    assert within_res.segments[1].action == "shifted_natural"
    assert within_res.segments[1].applied_tempo == pytest.approx(1.0)
    assert within_res.segments[1].tempo_capped is False
    assert within_res.segments[5].action == "shifted_natural"
    assert within_res.tail_overflow_seconds == 0.0
    for prev_seg, next_seg in zip(within_res.segments, within_res.segments[1:]):
        assert prev_seg.actual_end_sample <= next_seg.actual_start_sample

    # 2) Pause at dt = +48.0s (50.0 - 2.0 > 45.0s) is outside the 45s horizon: seg1 catches up gently.
    beyond_res = _run_horizon_case(
        "beyond_45s",
        slots=[
            (0.0, 2.0, 4.05),   # caps at 1.35x -> 3.0s (+1.0s shift into seg1)
            (2.0, 8.0, 5.50),   # unshifted=6.0s, strict=5.0s -> stretches ~1.10x to recover shift cleanly
            (8.0, 18.0, 10.0),
            (18.0, 28.0, 10.0),
            (28.0, 38.0, 10.0),
            (38.0, 50.0, 12.0),
            (50.0, 60.0, 2.00),  # +48.0s from seg1 start: outside 45s horizon
        ],
        container_dur=60.0,
    )
    assert beyond_res.failed_count == 0
    assert beyond_res.tempo_capped_count == 1  # seg0 remains capped; seg1 stays well below 1.35x
    assert beyond_res.segments[0].tempo_capped is True
    assert beyond_res.segments[1].action == "stretched_and_shifted"
    assert beyond_res.segments[1].applied_tempo == pytest.approx(1.10, abs=0.01)
    assert beyond_res.segments[1].tempo_capped is False
    assert all(s.action == "placed_natural" and s.shift_seconds == 0.0 for s in beyond_res.segments[2:])
    assert beyond_res.tail_overflow_seconds == 0.0
    for prev_seg, next_seg in zip(beyond_res.segments, beyond_res.segments[1:]):
        assert prev_seg.actual_end_sample <= next_seg.actual_start_sample
