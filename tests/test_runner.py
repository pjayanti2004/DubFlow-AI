"""Unit and integration tests for Stage 7.4.2 unified pipeline runner."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import numpy as np
import soundfile as sf
from dataclasses import replace
from pathlib import Path

import pytest

from dubflow.config import CachePaths, RuntimeSettings
from dubflow.pipeline import (
    checkpoint as checkpoint_mod,
    exporter as exporter_mod,
    runner,
    speech as speech_mod,
    tts as tts_mod,
)
from dubflow.pipeline.checkpoint import (
    CheckpointCorruptedError,
    CheckpointValidationError,
    compute_file_sha256,
    job_checkpoint_path,
    load_job_checkpoint,
    save_job_checkpoint,
)
from dubflow.pipeline.export_models import (
    DurationMismatchError,
    ExportResult,
    ExportValidationReport,
    save_export_report,
)
from dubflow.pipeline.metadata import ExtractedAudioMetadata, IngestResult, MediaProbeError, VideoDownloadMetadata, save_ingest_metadata
from dubflow.pipeline.runner import (
    PIPELINE_STAGES,
    STAGE_EXPORT,
    STAGE_INGEST,
    STAGE_SPEECH,
    STAGE_SYNC,
    STAGE_TTS,
    JobLockError,
    PipelineConfig,
    PipelineProgress,
    acquire_job_lock,
    compute_pipeline_config_fingerprint,
    derive_youtube_job_id,
    resume_dubbing_pipeline,
    run_dubbing_pipeline,
)
from dubflow.pipeline.sync_models import SyncResult, SyncSegmentReport, save_sync_report
from dubflow.pipeline.transcription_models import (
    LanguageDetectionResult,
    SpeechProcessingResult,
    TranscriptionResult,
    TranscriptSegment,
    TranslationResult,
    TranslationSegment,
    save_speech_outputs,
)
from dubflow.pipeline.tts import compute_tts_cache_key
from dubflow.pipeline.tts_models import TTSResult, TTSSegmentResult, save_tts_manifest
from dubflow.utils.storage import AtomicWriteError


def _write_pcm_wav(path: Path, seconds: float = 1.0, sample_rate: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(seconds * sample_rate)))
    t = np.linspace(0.0, seconds, frames, endpoint=False, dtype=np.float32)
    samples = 0.1 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")


def _install_probe_mocks(monkeypatch: pytest.MonkeyPatch, *, duration: float = 4.0) -> None:
    """Mock ffprobe/ffmpeg inspection helpers consistently across metadata, tts, and exporter."""
    monkeypatch.setattr(runner, "resolve_binary", lambda name, explicit=None: explicit or name)

    def fake_probe_media(media_path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        if not media_path.exists() or not media_path.is_file() or media_path.stat().st_size == 0:
            raise MediaProbeError(f"Missing or empty media: {media_path}")
        raw = media_path.read_bytes()
        if raw.startswith(b"CORRUPT"):
            raise MediaProbeError(f"Corrupt media stream in {media_path.name}")
        suffix = media_path.suffix.lower()
        if suffix == ".mp4":
            is_dubbed = "_dubbed" in media_path.stem
            audio_codec = "aac"
            audio_sr = "48000" if is_dubbed else "44100"
            audio_ch = 1 if is_dubbed else 2
            return {
                "format": {"duration": f"{duration:.3f}"},
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 640,
                        "height": 360,
                        "avg_frame_rate": "30/1",
                        "r_frame_rate": "30/1",
                        "duration": f"{duration:.3f}",
                        "start_time": "0.0",
                    },
                    {
                        "codec_type": "audio",
                        "codec_name": audio_codec,
                        "sample_rate": audio_sr,
                        "channels": audio_ch,
                        "duration": f"{duration:.3f}",
                        "start_time": "0.0",
                    },
                ],
            }
        # WAV files: detect tts vs extracted 16kHz by directory name
        is_tts = "tts" in media_path.parts or "synced" in media_path.parts
        sr = str(RuntimeSettings.tts_sample_rate if is_tts else 16_000)
        return {
            "format": {"duration": f"{duration:.3f}"},
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": sr,
                    "channels": 1,
                    "duration": f"{duration:.3f}",
                }
            ],
        }

    monkeypatch.setattr(tts_mod, "probe_media", fake_probe_media)
    monkeypatch.setattr(exporter_mod, "probe_media", fake_probe_media)


def _install_mock_pipeline_stages(
    monkeypatch: pytest.MonkeyPatch,
    *,
    paths: CachePaths,
    calls: list[str],
    captured_kwargs: dict[str, dict[str, object]] | None = None,
    fail_stage: str | None = None,
    fail_exc: BaseException | None = None,
    duration: float = 4.0,
) -> None:
    """Install deterministic mocks for all five pipeline stage entry points in runner."""
    _install_probe_mocks(monkeypatch, duration=duration)
    recorded = captured_kwargs if captured_kwargs is not None else {}

    def _maybe_fail(stage: str) -> None:
        if fail_stage == stage:
            raise (fail_exc or RuntimeError(f"Injected failure at {stage}"))

    def fake_ingest(
        *,
        url: str,
        cache_paths: CachePaths | None = None,
        download_progress_callback=None,
        extraction_progress_callback=None,
        ffmpeg_bin=None,
        ffprobe_bin=None,
    ) -> IngestResult:
        calls.append(STAGE_INGEST)
        recorded[STAGE_INGEST] = {
            "url": url,
            "cache_paths": cache_paths,
            "ffmpeg_bin": ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
        }
        _maybe_fail(STAGE_INGEST)

        active = cache_paths or paths
        active.ensure_dirs()
        vid = runner._extract_youtube_video_id(url)
        stem = f"demo_video_{vid}"
        video_path = active.downloads / f"{stem}.mp4"
        audio_path = active.audio / f"{stem}.wav"
        meta_path = active.audio / f"{stem}.metadata.json"
        video_path.write_bytes(b"VALID_MP4_SOURCE")
        _write_pcm_wav(audio_path, seconds=duration, sample_rate=16_000)

        res = IngestResult(
            video=VideoDownloadMetadata(
                title=f"Demo Video {vid}",
                source_url=url,
                video_id=vid,
                duration_seconds=duration,
                resolution="640x360",
                original_audio_info="aac, 44100 Hz, 2 ch",
                video_path=video_path,
            ),
            audio=ExtractedAudioMetadata(
                audio_path=audio_path,
                duration_seconds=duration,
                sample_rate=16_000,
                channels=1,
                codec="pcm_s16le",
            ),
            metadata_path=meta_path,
        )
        save_ingest_metadata(res, meta_path)
        return res

    def fake_speech(audio_path: Path, cache_paths: CachePaths | None = None, **kwargs: object) -> SpeechProcessingResult:
        calls.append(STAGE_SPEECH)
        recorded[STAGE_SPEECH] = {"audio_path": audio_path, "cache_paths": cache_paths, **kwargs}
        _maybe_fail(STAGE_SPEECH)

        active = cache_paths or paths
        seg0 = TranscriptSegment(
            index=0,
            start=0.0,
            end=2.0,
            original_text="नमस्ते",
            english_text="Hello world.",
            translation_status="ok",
        )
        seg1 = TranscriptSegment(
            index=1,
            start=2.0,
            end=duration,
            original_text="",
            english_text="",
            translation_status="ok",
        )
        base = SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=audio_path,
                duration_seconds=duration,
                model_size=str(kwargs.get("model_size", RuntimeSettings.whisper_model_size)),
                device=str(kwargs.get("device", RuntimeSettings.whisper_device)),
                compute_type=str(kwargs.get("compute_type", RuntimeSettings.whisper_compute_type)),
                language_detection=LanguageDetectionResult(language="hi", language_probability=0.98),
                segments=[seg0, seg1],
                processing_seconds=0.25,
                vad_enabled=bool(kwargs.get("vad_filter", True)),
            ),
            translation=TranslationResult(
                source_language="hi",
                target_language="en",
                strategy="whisper_translate",
                segments=[TranslationSegment(index=0, start=0.0, end=2.0, text="Hello world.")],
                processing_seconds=0.2,
            ),
        )
        return save_speech_outputs(base, output_dir=active.transcripts, base_stem=audio_path.stem)

    def fake_tts(transcript_json_path: Path, *, cache_paths: CachePaths | None = None, **kwargs: object) -> TTSResult:
        calls.append(STAGE_TTS)
        recorded[STAGE_TTS] = {
            "transcript_json_path": transcript_json_path,
            "cache_paths": cache_paths,
            **kwargs,
        }
        _maybe_fail(STAGE_TTS)

        active = cache_paths or paths
        stem, segments = tts_mod.load_segments_from_transcript_json(transcript_json_path)
        voice = str(kwargs.get("voice", RuntimeSettings.tts_voice))
        rate = str(kwargs.get("rate", RuntimeSettings.tts_rate))
        volume = str(kwargs.get("volume", RuntimeSettings.tts_volume))
        pitch = str(kwargs.get("pitch", RuntimeSettings.tts_pitch))
        out_dir = active.audio / "tts" / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / f"{stem}.tts.json"

        tts_segs: list[TTSSegmentResult] = []
        for seg in segments:
            text = seg.english_text.strip()
            if not text:
                tts_segs.append(
                    TTSSegmentResult(
                        segment_index=seg.index,
                        source_text="",
                        voice=voice,
                        audio_path=None,
                        duration_seconds=0.0,
                        original_start=seg.start,
                        original_end=seg.end,
                        status="skipped_empty",
                    )
                )
                continue
            key = compute_tts_cache_key(
                text,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
                sample_rate=RuntimeSettings.tts_sample_rate,
                channels=RuntimeSettings.tts_channels,
                codec="pcm_s16le",
            )
            wav_path = out_dir / f"seg_{seg.index:04d}_{key}.wav"
            _write_pcm_wav(wav_path, seconds=duration, sample_rate=RuntimeSettings.tts_sample_rate)
            tts_segs.append(
                TTSSegmentResult(
                    segment_index=seg.index,
                    source_text=text,
                    voice=voice,
                    audio_path=wav_path,
                    duration_seconds=duration,
                    original_start=seg.start,
                    original_end=seg.end,
                    status="generated",
                    cache_key=key,
                    sample_rate=RuntimeSettings.tts_sample_rate,
                    channels=RuntimeSettings.tts_channels,
                    codec="pcm_s16le",
                )
            )

        res = TTSResult(
            transcript_path=transcript_json_path,
            output_dir=out_dir,
            manifest_path=manifest_path,
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
            sample_rate=RuntimeSettings.tts_sample_rate,
            channels=RuntimeSettings.tts_channels,
            codec="pcm_s16le",
            segments=tts_segs,
            processing_seconds=0.3,
        )
        save_tts_manifest(res)
        return res

    def fake_sync(tts_manifest_path: Path, *, cache_paths: CachePaths | None = None, **kwargs: object) -> SyncResult:
        calls.append(STAGE_SYNC)
        recorded[STAGE_SYNC] = {"tts_manifest_path": tts_manifest_path, "cache_paths": cache_paths, **kwargs}
        _maybe_fail(STAGE_SYNC)

        active = cache_paths or paths
        stem = tts_manifest_path.stem.replace(".tts", "")
        sync_dir = active.audio / "synced" / stem
        sync_dir.mkdir(parents=True, exist_ok=True)
        dubbed_wav = sync_dir / f"{stem}.dubbed.wav"
        report_path = sync_dir / f"{stem}.sync.json"
        _write_pcm_wav(dubbed_wav, seconds=duration, sample_rate=RuntimeSettings.tts_sample_rate)

        source_media = kwargs.get("source_media_path")
        transcript_path = kwargs.get("transcript_path")
        max_tempo = float(kwargs.get("max_tempo", RuntimeSettings.sync_max_tempo))
        res = SyncResult(
            tts_manifest_path=tts_manifest_path,
            transcript_path=transcript_path if isinstance(transcript_path, Path) else None,
            source_media_path=source_media if isinstance(source_media, Path) else None,
            output_audio_path=dubbed_wav,
            report_path=report_path,
            status="ok",
            sample_rate=RuntimeSettings.tts_sample_rate,
            channels=RuntimeSettings.tts_channels,
            codec="pcm_s16le",
            original_duration_seconds=duration,
            assembled_duration_seconds=duration,
            tail_overflow_seconds=0.0,
            max_tempo=max_tempo,
            naturally_placed_count=1,
            time_stretched_count=0,
            tempo_capped_count=0,
            shifted_count=0,
            skipped_empty_count=1,
            failed_count=0,
            segments=[
                SyncSegmentReport(
                    segment_index=0,
                    status="ok",
                    action="natural",
                    original_start=0.0,
                    original_end=2.0,
                    placement_start=0.0,
                    placement_end=2.0,
                    target_start_sample=0,
                    actual_start_sample=0,
                    actual_end_sample=int(2.0 * RuntimeSettings.tts_sample_rate),
                    tts_duration_seconds=2.0,
                    synchronized_duration_seconds=2.0,
                    applied_tempo=1.0,
                    tempo_capped=False,
                    shifted=False,
                    shift_seconds=0.0,
                    overlap_adjusted=False,
                    sample_shift_samples=0,
                    source_audio_path=None,
                )
            ],
            warnings=[],
            processing_seconds=0.15,
        )
        save_sync_report(res)
        return res

    def fake_export(sync_report_path: Path, *, cache_paths: CachePaths | None = None, **kwargs: object) -> ExportResult:
        calls.append(STAGE_EXPORT)
        recorded[STAGE_EXPORT] = {"sync_report_path": sync_report_path, "cache_paths": cache_paths, **kwargs}
        _maybe_fail(STAGE_EXPORT)

        active = cache_paths or paths
        stem = sync_report_path.stem.replace(".sync", "")
        active.output.mkdir(parents=True, exist_ok=True)
        out_mp4 = active.output / f"{stem}_dubbed.mp4"
        report_json = active.output / f"{stem}_dubbed.export.json"
        out_mp4.write_bytes(b"VALID_DUBBED_MP4")

        source_video = kwargs.get("video_path")
        dubbed_audio = kwargs.get("audio_path")
        assert isinstance(source_video, Path)
        assert isinstance(dubbed_audio, Path)
        res = ExportResult(
            sync_report_path=sync_report_path,
            source_video_path=source_video,
            dubbed_audio_path=dubbed_audio,
            output_video_path=out_mp4,
            export_report_path=report_json,
            video_mode="stream_copy",
            fallback_used=False,
            fallback_reason=None,
            validation=ExportValidationReport(
                original_container_duration_seconds=duration,
                original_video_stream_duration_seconds=duration,
                dubbed_audio_duration_seconds=duration,
                final_mp4_duration_seconds=duration,
                video_stream_count=1,
                audio_stream_count=1,
                video_codec="h264",
                video_resolution="640x360",
                video_fps="30/1",
                video_start_time=0.0,
                video_rotation=None,
                audio_codec="aac",
                audio_sample_rate=48_000,
                audio_channels=1,
                audio_start_time=0.0,
                file_size_bytes=out_mp4.stat().st_size,
                playable=True,
            ),
            processing_seconds=0.12,
        )
        save_export_report(res)
        return res

    monkeypatch.setattr(runner, "ingest_youtube_video", fake_ingest)
    monkeypatch.setattr(runner, "process_audio_speech", fake_speech)
    monkeypatch.setattr(runner, "synthesize_from_transcript_json", fake_tts)
    monkeypatch.setattr(runner, "synchronize_from_tts_manifest", fake_sync)
    monkeypatch.setattr(runner, "export_from_sync_report", fake_export)


# ---------------------------------------------------------------------------
# Normal Execution
# ---------------------------------------------------------------------------


def test_normal_execution_runs_five_stages_in_order_and_marks_job_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    captured: dict[str, dict[str, object]] = {}
    progress_events: list[PipelineProgress] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, captured_kwargs=captured)

    result = run_dubbing_pipeline(
        url,
        cache_paths=paths,
        progress_callback=progress_events.append,
    )

    assert calls == list(PIPELINE_STAGES)
    assert result.executed_stages == PIPELINE_STAGES
    assert result.reused_stages == ()
    assert result.status == "completed"
    assert result.job_id == derive_youtube_job_id(url)
    assert result.checkpoint_path == job_checkpoint_path(paths, result.job_id)
    assert result.output_video_path.exists()
    assert result.export_report_path.exists()

    # Artifact chaining between all five stages
    assert captured[STAGE_SPEECH]["audio_path"] == result.ingest_result.audio.audio_path
    assert captured[STAGE_TTS]["transcript_json_path"] == result.speech_result.json_path
    assert captured[STAGE_SYNC]["tts_manifest_path"] == result.tts_result.manifest_path
    assert captured[STAGE_SYNC]["transcript_path"] == result.speech_result.json_path
    assert captured[STAGE_SYNC]["source_media_path"] == result.ingest_result.video.video_path
    assert captured[STAGE_EXPORT]["sync_report_path"] == result.sync_result.report_path
    assert captured[STAGE_EXPORT]["video_path"] == result.ingest_result.video.video_path
    assert captured[STAGE_EXPORT]["audio_path"] == result.sync_result.output_audio_path

    # Checkpoint persisted with completed job and all stages
    loaded = load_job_checkpoint(result.job_id, paths)
    assert loaded.status == "completed"
    assert loaded.source_language == "hi"
    for stage in PIPELINE_STAGES:
        assert loaded.stages[stage].status == "completed"

    # Progress monotonicity and final 100%
    assert progress_events[0].stage == STAGE_INGEST
    assert progress_events[-1].stage == STAGE_EXPORT
    assert progress_events[-1].stage_status == "completed"
    assert progress_events[-1].overall_percent == 100.0


# ---------------------------------------------------------------------------
# Safe Resume & Validation
# ---------------------------------------------------------------------------


def test_resume_skips_all_completed_valid_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    first = run_dubbing_pipeline(url, cache_paths=paths)
    assert calls == list(PIPELINE_STAGES)

    calls.clear()
    second = resume_dubbing_pipeline(first.job_id, cache_paths=paths)
    assert calls == []
    assert second.reused_stages == PIPELINE_STAGES
    assert second.executed_stages == ()
    assert second.output_video_path == first.output_video_path
    assert second.status == "completed"


def test_resume_rejects_missing_or_corrupt_outputs_and_reruns_from_first_invalid_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    first = run_dubbing_pipeline(url, cache_paths=paths)

    # 1) Corrupt Stage 3 WAV (both corrupt bytes + mismatching ffprobe) -> re-runs tts, sync, export only!
    calls.clear()
    wav_seg0 = next(s.audio_path for s in first.tts_result.segments if s.audio_path is not None)
    wav_seg0.write_bytes(b"CORRUPT_WAV_BYTES")

    resumed_after_corrupt_tts = run_dubbing_pipeline(url, cache_paths=paths, resume=True)
    assert resumed_after_corrupt_tts.reused_stages == (STAGE_INGEST, STAGE_SPEECH)
    assert resumed_after_corrupt_tts.executed_stages == (STAGE_TTS, STAGE_SYNC, STAGE_EXPORT)
    assert calls == [STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 2) Delete final MP4 only -> reuses ingest, speech, tts, sync and re-runs export only!
    calls.clear()
    resumed_after_corrupt_tts.output_video_path.unlink()
    resumed_after_missing_mp4 = resume_dubbing_pipeline(first.job_id, cache_paths=paths)
    assert resumed_after_missing_mp4.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS, STAGE_SYNC)
    assert resumed_after_missing_mp4.executed_stages == (STAGE_EXPORT,)
    assert calls == [STAGE_EXPORT]
    assert resumed_after_missing_mp4.output_video_path.exists()

    # 3) Corrupt transcript JSON -> re-runs speech, tts, sync, export while reusing ingest!
    calls.clear()
    assert resumed_after_missing_mp4.speech_result.json_path is not None
    resumed_after_missing_mp4.speech_result.json_path.write_text("{corrupt-json", encoding="utf-8")
    resumed_after_corrupt_speech = resume_dubbing_pipeline(first.job_id, cache_paths=paths)
    assert resumed_after_corrupt_speech.reused_stages == (STAGE_INGEST,)
    assert resumed_after_corrupt_speech.executed_stages == (STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT)
    assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]


def test_resume_rejects_source_identity_config_fingerprint_and_corrupt_job_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url_a = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    url_b = "https://www.youtube.com/watch?v=ozUxDbKe8_4"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    cfg_small = PipelineConfig(whisper_model_size="small", tts_voice="en-US-AndrewMultilingualNeural")
    first = run_dubbing_pipeline(url_a, cache_paths=paths, config=cfg_small, job_id="explicit_job_01")
    calls.clear()

    # Source identity mismatch (different URL with same job_id)
    with pytest.raises(CheckpointValidationError, match="Source mismatch"):
        run_dubbing_pipeline(url_b, cache_paths=paths, config=cfg_small, job_id="explicit_job_01", resume=True)
    with pytest.raises(CheckpointValidationError, match="Source mismatch"):
        resume_dubbing_pipeline("explicit_job_01", cache_paths=paths, config=cfg_small, source_url=url_b)

    # Config fingerprint mismatch (changed model or voice or sync tempo)
    cfg_medium = PipelineConfig(whisper_model_size="medium", tts_voice="en-US-AndrewMultilingualNeural")
    with pytest.raises(CheckpointValidationError, match="configuration fingerprint mismatch"):
        resume_dubbing_pipeline(first.job_id, cache_paths=paths, config=cfg_medium)

    cfg_voice = PipelineConfig(whisper_model_size="small", tts_voice="en-US-JennyNeural")
    with pytest.raises(CheckpointValidationError, match="configuration fingerprint mismatch"):
        run_dubbing_pipeline(url_a, cache_paths=paths, config=cfg_voice, job_id="explicit_job_01", resume=True)

    # Corrupt job.json rejects resume safely rather than overwriting
    first.checkpoint_path.write_text("{invalid json", encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError):
        resume_dubbing_pipeline(first.job_id, cache_paths=paths, config=cfg_small)
    assert calls == []


# ---------------------------------------------------------------------------
# Chunk Checkpoint Forwarding
# ---------------------------------------------------------------------------


def test_chunk_checkpoint_arguments_forwarded_to_speech_and_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    captured: dict[str, dict[str, object]] = {}
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, captured_kwargs=captured)

    cfg = PipelineConfig(tts_voice="en-US-AndrewMultilingualNeural", tts_rate="+5%", tts_pitch="+2Hz")
    res = run_dubbing_pipeline(url, cache_paths=paths, config=cfg)

    expected_job_dir = paths.chunks / res.job_id
    speech_kwargs = captured[STAGE_SPEECH]
    assert speech_kwargs["chunk_checkpoint_dir"] == expected_job_dir
    assert speech_kwargs["job_id"] == res.job_id

    tts_kwargs = captured[STAGE_TTS]
    assert tts_kwargs["chunk_checkpoint_dir"] == expected_job_dir
    assert tts_kwargs["job_id"] == res.job_id
    tts_src = tts_kwargs["source_identity"]
    assert isinstance(tts_src, checkpoint_mod.SourceIdentity)
    assert tts_src.source_type == "transcript_json"
    assert res.speech_result.json_path is not None
    assert Path(tts_src.source_uri).resolve() == res.speech_result.json_path.resolve()
    assert tts_src.sha256 == compute_file_sha256(res.speech_result.json_path)
    expected_tts_fp = tts_mod._build_tts_config_fingerprint(
        voice=cfg.tts_voice,
        rate=cfg.tts_rate,
        volume=cfg.tts_volume,
        pitch=cfg.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert tts_kwargs["config_fingerprint"] == expected_tts_fp


def test_real_speech_and_tts_chunk_checkpoint_integration_preserves_sha256_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real process_audio_speech & synthesize_from_transcript_json chunk/segment checkpoints."""
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, duration=2.0)

    # Replace speech & tts mocks with real orchestrators backed only by fake WhisperEngine & fake Edge TTS
    class _SegObj:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text
            self.words = None
            self.avg_logprob = -0.1
            self.no_speech_prob = 0.01
            self.compression_ratio = 1.1
            self.temperature = 0.0

    class _InfoObj:
        language = "hi"
        language_probability = 0.99
        all_language_probs = [("hi", 0.99)]

    class _FakeEngine:
        model_size = "small"
        device = "cpu"
        compute_type = "int8"
        cache_paths = paths

        def transcribe_chunk(
            self,
            samples,
            *,
            task: str = "transcribe",
            language: str | None = None,
            beam_size: int = 5,
            vad_filter: bool = True,
            word_timestamps: bool = True,
        ):
            if task == "translate":
                return [_SegObj(0.0, 1.5, "Hello from real checkpoint.")], _InfoObj()
            return [_SegObj(0.0, 1.5, "नमस्ते")], _InfoObj()

    monkeypatch.setattr(speech_mod, "WhisperEngine", lambda **kwargs: _FakeEngine())
    monkeypatch.setattr(runner, "process_audio_speech", speech_mod.process_audio_speech)

    monkeypatch.setattr(tts_mod, "resolve_binary", lambda name, explicit=None: explicit or name)
    monkeypatch.setattr(runner, "synthesize_from_transcript_json", tts_mod.synthesize_from_transcript_json)

    async def fake_voice_lister():
        return [{"ShortName": RuntimeSettings.tts_voice}]

    synth_invocations = 0

    async def fake_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal synth_invocations
        synth_invocations += 1
        out_mp3.write_bytes(b"mp3-bytes")

    real_run = tts_mod.subprocess.run

    def fake_subprocess_run(cmd, **kwargs):
        if isinstance(cmd, list) and cmd and "ffmpeg" in str(cmd[0]).lower():
            Path(cmd[-1]).write_bytes(b"RIFF_REAL_TTS_WAV")
            return tts_mod.subprocess.CompletedProcess(cmd, 0, "", "")
        return real_run(cmd, **kwargs)

    # Patch subprocess.run and tts helpers specifically
    monkeypatch.setattr(tts_mod.subprocess, "run", fake_subprocess_run)
    orig_synth = tts_mod.synthesize_segments

    def patched_synth_segments(*args, **kwargs):
        kwargs.setdefault("voice_lister", fake_voice_lister)
        kwargs.setdefault("synthesizer", fake_synth)
        kwargs.setdefault("sleep_fn", lambda _: None)
        return orig_synth(*args, **kwargs)

    monkeypatch.setattr(tts_mod, "synthesize_segments", patched_synth_segments)

    res = run_dubbing_pipeline(url, cache_paths=paths)
    job_dir = paths.chunks / res.job_id

    # Verify real Phase 7.2 and Phase 7.3.2 chunk/segment checkpoints exist
    assert (job_dir / "transcribe_chunk_0000.json").exists()
    assert (job_dir / "translate_chunk_0000.json").exists()
    tts_cp = job_dir / "tts_seg_0000.json"
    assert tts_cp.exists()
    assert synth_invocations == 1

    # Tamper recorded wav_sha256 in tts_seg_0000.json -> runner MUST reject Stage 3 resume!
    cp_data = json.loads(tts_cp.read_text(encoding="utf-8"))
    cp_data["segments"][0]["wav_sha256"] = "0" * 64
    tts_cp.write_text(json.dumps(cp_data), encoding="utf-8")

    # Runner should detect invalid segment SHA-256 checkpoint, re-run TTS, sync, export cleanly
    res2 = resume_dubbing_pipeline(res.job_id, cache_paths=paths)
    assert res2.reused_stages == (STAGE_INGEST, STAGE_SPEECH)
    assert res2.executed_stages == (STAGE_TTS, STAGE_SYNC, STAGE_EXPORT)
    assert synth_invocations == 2


# ---------------------------------------------------------------------------
# Failure Handling & Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failing_stage", "expected_exc_type"),
    [
        (STAGE_INGEST, RuntimeError),
        (STAGE_SPEECH, ValueError),
        (STAGE_TTS, ConnectionError),
        (STAGE_SYNC, OSError),
        (STAGE_EXPORT, DurationMismatchError),
    ],
)
def test_stage_failure_records_state_preserves_prior_stages_and_resumes_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_stage: str,
    expected_exc_type: type[BaseException],
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(
        monkeypatch,
        paths=paths,
        calls=calls,
        fail_stage=failing_stage,
        fail_exc=expected_exc_type(f"boom at {failing_stage}"),
    )

    with pytest.raises(expected_exc_type, match=f"boom at {failing_stage}"):
        run_dubbing_pipeline(url, cache_paths=paths)

    fail_idx = PIPELINE_STAGES.index(failing_stage)
    assert calls == list(PIPELINE_STAGES[: fail_idx + 1])

    job_id = derive_youtube_job_id(url)
    cp = load_job_checkpoint(job_id, paths)
    assert cp.status == "failed"
    assert cp.retry_count == 1
    assert cp.last_error is not None and failing_stage in cp.last_error

    for idx, stage in enumerate(PIPELINE_STAGES):
        if idx < fail_idx:
            assert cp.stages[stage].status == "completed"
            for saved_path in cp.stages[stage].output_paths.values():
                assert Path(saved_path).exists()
        elif idx == fail_idx:
            assert cp.stages[stage].status == "failed"
        else:
            assert cp.stages[stage].status == "pending"

    # Now fix the failure and resume safely without re-running already-completed prior stages
    calls.clear()
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, fail_stage=None)
    resumed = resume_dubbing_pipeline(job_id, cache_paths=paths)

    assert resumed.reused_stages == PIPELINE_STAGES[:fail_idx]
    assert resumed.executed_stages == PIPELINE_STAGES[fail_idx:]
    assert calls == list(PIPELINE_STAGES[fail_idx:])
    assert resumed.status == "completed"


def test_checkpoint_persistence_failure_never_marks_stage_completed_and_does_not_mask_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    # 1) Fail save_job_checkpoint when trying to mark STAGE_INGEST completed
    real_save = runner.save_job_checkpoint

    def fail_on_ingest_complete(cp, cache_paths=None):
        if cp.stages[STAGE_INGEST].status == "completed":
            raise AtomicWriteError("Simulated atomic write failure")
        return real_save(cp, cache_paths)

    monkeypatch.setattr(runner, "save_job_checkpoint", fail_on_ingest_complete)
    with pytest.raises(AtomicWriteError, match="Simulated atomic write failure"):
        run_dubbing_pipeline(url, cache_paths=paths)

    job_id = derive_youtube_job_id(url)
    persisted = load_job_checkpoint(job_id, paths)
    assert persisted.stages[STAGE_INGEST].status == "in_progress"
    assert calls == [STAGE_INGEST]

    # 2) If stage fails AND recording failed checkpoint raises AtomicWriteError, original error still propagates
    calls.clear()
    _install_mock_pipeline_stages(
        monkeypatch,
        paths=paths,
        calls=calls,
        fail_stage=STAGE_INGEST,
        fail_exc=ValueError("Original network failure"),
    )

    def fail_on_failed_write(cp, cache_paths=None):
        if cp.status == "failed":
            raise AtomicWriteError("Disk full while recording failure")
        return real_save(cp, cache_paths)

    monkeypatch.setattr(runner, "save_job_checkpoint", fail_on_failed_write)
    with pytest.raises(ValueError, match="Original network failure"):
        run_dubbing_pipeline(url, cache_paths=paths)


# ---------------------------------------------------------------------------
# Atomicity, Isolation & Non-Overwriting Behavior
# ---------------------------------------------------------------------------


def test_resume_false_preserves_existing_job_and_checkpoint_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    atomic_calls: list[Path] = []
    real_atomic_write = checkpoint_mod.atomic_write_json

    def spy_atomic(target: Path, payload: object, **kwargs: object) -> Path:
        atomic_calls.append(target)
        return real_atomic_write(target, payload, **kwargs)

    monkeypatch.setattr(checkpoint_mod, "atomic_write_json", spy_atomic)

    res1 = run_dubbing_pipeline(url, cache_paths=paths)
    assert res1.checkpoint_path in atomic_calls
    original_job_bytes = res1.checkpoint_path.read_bytes()

    # Running with resume=False and explicit colliding job_id without force rejects overwrite
    with pytest.raises(CheckpointValidationError, match="Checkpoint already exists"):
        run_dubbing_pipeline(url, cache_paths=paths, job_id=res1.job_id, resume=False)

    # Running with resume=False and no explicit job_id allocates a non-colliding job_id
    res2 = run_dubbing_pipeline(url, cache_paths=paths, resume=False)
    assert res2.job_id != res1.job_id
    assert res1.checkpoint_path.read_bytes() == original_job_bytes
    assert res2.output_video_path.exists()


# ---------------------------------------------------------------------------
# Exclusive Per-Job Lock (Cross-Process & Crash Recovery)
# ---------------------------------------------------------------------------


def test_exclusive_job_lock_rejects_same_job_concurrently_allows_other_jobs_and_recovers_on_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    url_a = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    url_b = "https://www.youtube.com/watch?v=ozUxDbKe8_4"
    job_a = "lock_job_alpha"
    job_b = "lock_job_beta"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    # Seed checkpoint for job_a so resume_dubbing_pipeline can also be tested under lock contention
    res_a = run_dubbing_pipeline(url_a, cache_paths=paths, job_id=job_a)
    assert res_a.status == "completed"
    original_job_bytes = res_a.checkpoint_path.read_bytes()
    calls.clear()

    # Spawn a genuinely independent Python child process holding the OS lock on job_a
    child_code = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "from dubflow.config import CachePaths",
            "from dubflow.pipeline.runner import acquire_job_lock",
            "paths = CachePaths(root=Path(sys.argv[1]))",
            "with acquire_job_lock(paths, sys.argv[2]):",
            "    print('LOCKED', flush=True)",
            "    sys.stdin.readline()",
        ]
    )
    project_src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(paths.root), job_a],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**dict(__import__("os").environ), "PYTHONPATH": project_src},
    )
    try:
        ready = proc.stdout.readline().strip() if proc.stdout else ""
        assert ready == "LOCKED", proc.stderr.read() if proc.stderr else "child failed"

        # 1) Same job_id is rejected by both run_dubbing_pipeline and resume_dubbing_pipeline
        with pytest.raises(JobLockError, match="locked by another active execution"):
            run_dubbing_pipeline(url_a, cache_paths=paths, job_id=job_a)
        with pytest.raises(JobLockError, match="locked by another active execution"):
            resume_dubbing_pipeline(job_a, cache_paths=paths)
        assert calls == []
        assert res_a.checkpoint_path.read_bytes() == original_job_bytes
        assert (paths.chunks / job_a / "job.lock").exists()

        # 2) Different job_id proceeds concurrently with no interference
        res_b = run_dubbing_pipeline(url_b, cache_paths=paths, job_id=job_b)
        assert res_b.status == "completed"
        assert calls == list(PIPELINE_STAGES)

        # 3) Simulate abrupt process termination (kill) -> OS releases lock cleanly
        proc.kill()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # After holder crashes/terminates, resuming job_a succeeds safely without deleting stale files manually
    calls.clear()
    resumed = resume_dubbing_pipeline(job_a, cache_paths=paths)
    assert resumed.status == "completed"
    assert resumed.reused_stages == PIPELINE_STAGES

    # 4) In-process concurrent acquisition on same job_id also raises JobLockError
    entered = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with acquire_job_lock(paths, job_a):
            entered.set()
            release.wait(timeout=5)

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=5)
    try:
        with pytest.raises(JobLockError, match="already running concurrently"):
            run_dubbing_pipeline(url_a, cache_paths=paths, job_id=job_a)
    finally:
        release.set()
        t.join(timeout=5)


# ---------------------------------------------------------------------------
# Progress Callback Exception Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_status", ["started", "in_progress", "completed"])
def test_progress_callback_error_on_started_in_progress_or_completed_is_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_status: str
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    # Trigger in_progress callback as well during ingest
    orig_ingest = runner.ingest_youtube_video

    def ingest_with_progress(**kwargs):
        dl_cb = kwargs.get("download_progress_callback")
        if dl_cb is not None:
            from dubflow.pipeline.downloader import DownloadProgress

            dl_cb(
                DownloadProgress(
                    status="downloading",
                    downloaded_bytes=50,
                    total_bytes=100,
                    speed_bytes_per_sec=100.0,
                    eta_seconds=1.0,
                )
            )
        return orig_ingest(**kwargs)

    monkeypatch.setattr(runner, "ingest_youtube_video", ingest_with_progress)

    def flaky_callback(event: PipelineProgress) -> None:
        if event.stage == STAGE_INGEST and event.stage_status == bad_status:
            raise RuntimeError(f"UI boom at {bad_status}")

    res = run_dubbing_pipeline(url, cache_paths=paths, progress_callback=flaky_callback)
    assert res.status == "completed"
    assert calls == list(PIPELINE_STAGES)


def test_progress_callback_error_on_failed_does_not_mask_stage_exception_or_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(
        monkeypatch,
        paths=paths,
        calls=calls,
        fail_stage=STAGE_TTS,
        fail_exc=ConnectionError("real upstream tts failure"),
    )

    def crashing_callback(event: PipelineProgress) -> None:
        if event.stage_status == "failed":
            raise TypeError("broken UI handler on failed event")

    with pytest.raises(ConnectionError, match="real upstream tts failure"):
        run_dubbing_pipeline(url, cache_paths=paths, progress_callback=crashing_callback)

    job_id = derive_youtube_job_id(url)
    cp = load_job_checkpoint(job_id, paths)
    assert cp.status == "failed"
    assert cp.stages[STAGE_TTS].status == "failed"
    assert "real upstream tts failure" in (cp.last_error or "")


# ---------------------------------------------------------------------------
# Configuration Fingerprint Sensitivity vs Non-Output Settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"whisper_model_size": "medium"},
        {"whisper_device": "auto"},
        {"whisper_compute_type": "float32"},
        {"whisper_beam_size": 3},
        {"max_chunk_seconds": 300},
        {"vad_filter": False},
        {"word_timestamps": True},
        {"condition_on_previous_text": True},
        {"no_repeat_ngram_size": 4},
        {"repetition_penalty": 1.25},
        {"initial_prompt": "Test prompt"},
        {"vad_parameters": {"threshold": 0.45}},
        {"word_timestamps": True, "hallucination_silence_threshold": 2.0},
        {"source_language": "hi"},
        {"min_language_probability": 0.75},
        {"strict_language_detection": True},
        {"tts_voice": "en-US-JennyNeural"},
        {"tts_rate": "+10%"},
        {"tts_volume": "-5%"},
        {"tts_pitch": "+4Hz"},
        {"sync_max_tempo": 1.25},
        {"sync_use_rubberband": False},
    ],
)
def test_output_affecting_config_changes_invalidate_fingerprint_and_reject_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override_kwargs: dict[str, object]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    base_cfg = PipelineConfig()
    changed_cfg = replace(base_cfg, **override_kwargs)
    assert compute_pipeline_config_fingerprint(changed_cfg) != compute_pipeline_config_fingerprint(base_cfg)

    res = run_dubbing_pipeline(url, cache_paths=paths, config=base_cfg)
    calls.clear()
    with pytest.raises(CheckpointValidationError, match="configuration fingerprint mismatch"):
        resume_dubbing_pipeline(res.job_id, cache_paths=paths, config=changed_cfg)
    assert calls == []


def test_non_output_settings_do_not_invalidate_fingerprint_or_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    online_cfg = PipelineConfig(local_files_only=False, whisper_cpu_threads=6)
    offline_cfg = PipelineConfig(local_files_only=True, whisper_cpu_threads=2)
    assert compute_pipeline_config_fingerprint(online_cfg) == compute_pipeline_config_fingerprint(offline_cfg)

    res = run_dubbing_pipeline(url, cache_paths=paths, config=online_cfg)
    calls.clear()
    resumed = resume_dubbing_pipeline(res.job_id, cache_paths=paths, config=offline_cfg)
    assert calls == []
    assert resumed.reused_stages == PIPELINE_STAGES


# ---------------------------------------------------------------------------
# Mandatory SHA-256, Speech Validation, Corrupt Reports, & Crash Transitions
# ---------------------------------------------------------------------------


def test_mandatory_sha256_validation_rejects_missing_malformed_or_modified_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    res = run_dubbing_pipeline(url, cache_paths=paths)
    job_id = res.job_id

    # 1) Missing extra["artifact_sha256"] -> rejects Stage 1 and reruns full pipeline
    calls.clear()
    cp = load_job_checkpoint(job_id, paths)
    cp_no_map = replace(cp, extra={})
    save_job_checkpoint(cp_no_map, paths)
    res_a = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert calls == list(PIPELINE_STAGES)
    assert res_a.executed_stages == PIPELINE_STAGES

    # 2) Missing single digest entry ("sync_report") -> reuses 1..3, reruns sync + export
    calls.clear()
    cp2 = load_job_checkpoint(job_id, paths)
    digests = dict(cp2.extra["artifact_sha256"])
    del digests["sync_report"]
    save_job_checkpoint(replace(cp2, extra={**cp2.extra, "artifact_sha256": digests}), paths)
    res_b = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_b.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS)
    assert calls == [STAGE_SYNC, STAGE_EXPORT]

    # 3) Malformed SHA-256 hash -> rejected conservatively
    calls.clear()
    cp3 = load_job_checkpoint(job_id, paths)
    digests3 = dict(cp3.extra["artifact_sha256"])
    digests3["export_video"] = "z" * 64
    save_job_checkpoint(replace(cp3, extra={**cp3.extra, "artifact_sha256": digests3}), paths)
    res_c = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_c.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS, STAGE_SYNC)
    assert calls == [STAGE_EXPORT]

    # 4) Same-size modified video bytes (valid mock mp4 header, different byte content) -> SHA-256 catches it!
    calls.clear()
    src_video = res_c.ingest_result.video.video_path
    orig_bytes = src_video.read_bytes()
    assert orig_bytes == b"VALID_MP4_SOURCE"
    src_video.write_bytes(b"VALID_MP4_SOURCF")
    res_d = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert calls == list(PIPELINE_STAGES)
    assert res_d.reused_stages == ()


def test_speech_validation_rejects_bad_timestamps_or_modified_optional_files_and_allows_no_speech(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    res = run_dubbing_pipeline(url, cache_paths=paths)
    job_id = res.job_id

    # Helper to rewrite speech_json + its SHA-256 so we isolate _validate_and_load_speech timestamp checks
    def _tamper_speech_json(mutator) -> None:
        cp = load_job_checkpoint(job_id, paths)
        assert res.speech_result.json_path is not None
        payload = json.loads(res.speech_result.json_path.read_text(encoding="utf-8"))
        mutator(payload)
        res.speech_result.json_path.write_text(json.dumps(payload), encoding="utf-8")
        digests = dict(cp.extra["artifact_sha256"])
        digests["speech_json"] = compute_file_sha256(res.speech_result.json_path)
        save_job_checkpoint(replace(cp, extra={**cp.extra, "artifact_sha256": digests}), paths)

    # 1) Negative start timestamp rejected
    calls.clear()
    _tamper_speech_json(lambda p: p["transcription"]["segments"][0].__setitem__("start", -0.5))
    res1 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res1.reused_stages == (STAGE_INGEST,)
    assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 2) Inverted timestamps (end < start) rejected
    calls.clear()
    payload = json.loads(res1.speech_result.json_path.read_text(encoding="utf-8"))
    payload["transcription"]["segments"][0]["start"] = 3.0
    payload["transcription"]["segments"][0]["end"] = 1.0
    res1.speech_result.json_path.write_text(json.dumps(payload), encoding="utf-8")
    cp = load_job_checkpoint(job_id, paths)
    digests = dict(cp.extra["artifact_sha256"])
    digests["speech_json"] = compute_file_sha256(res1.speech_result.json_path)
    save_job_checkpoint(replace(cp, extra={**cp.extra, "artifact_sha256": digests}), paths)
    res2 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res2.reused_stages == (STAGE_INGEST,)
    assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 3) Modified optional English SRT -> rejected because SHA-256 mismatch
    calls.clear()
    assert res2.speech_result.english_srt_path is not None
    res2.speech_result.english_srt_path.write_text("tampered subtitles", encoding="utf-8")
    res3 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res3.reused_stages == (STAGE_INGEST,)
    assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 4) Missing optional TXT -> rejected
    calls.clear()
    assert res3.speech_result.original_txt_path is not None
    res3.speech_result.original_txt_path.unlink()
    res4 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res4.reused_stages == (STAGE_INGEST,)
    assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 4b) Structural transcript validation still rejects malformed segments/types without double parsing:
    for mutator in (
        lambda p: p["transcription"].__setitem__("segments", "not-a-list"),
        lambda p: p["transcription"].__setitem__("segments", ["not-a-dict"]),
        lambda p: p["transcription"]["segments"][0].pop("index", None),
        lambda p: p["transcription"]["segments"][0].__setitem__("start", "bad-float"),
    ):
        calls.clear()
        cp = load_job_checkpoint(job_id, paths)
        assert res4.speech_result.json_path is not None
        payload_bad = json.loads(res4.speech_result.json_path.read_text(encoding="utf-8"))
        mutator(payload_bad)
        res4.speech_result.json_path.write_text(json.dumps(payload_bad), encoding="utf-8")
        digests = dict(cp.extra["artifact_sha256"])
        digests["speech_json"] = compute_file_sha256(res4.speech_result.json_path)
        save_job_checkpoint(replace(cp, extra={**cp.extra, "artifact_sha256": digests}), paths)
        res_bad = resume_dubbing_pipeline(job_id, cache_paths=paths)
        assert res_bad.reused_stages == (STAGE_INGEST,)
        assert calls == [STAGE_SPEECH, STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]
        res4 = res_bad

    # 5) Legitimate empty / no_speech_detected transcript (0-byte TXT/SRT) validates cleanly and reuses!
    paths_empty = CachePaths(root=tmp_path / "Empty_Cache")
    calls_empty: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths_empty, calls=calls_empty)

    def empty_speech(audio_path: Path, cache_paths: CachePaths | None = None, **kwargs: object) -> SpeechProcessingResult:
        calls_empty.append(STAGE_SPEECH)
        active = cache_paths or paths_empty
        base = SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=audio_path,
                duration_seconds=4.0,
                model_size=RuntimeSettings.whisper_model_size,
                device=RuntimeSettings.whisper_device,
                compute_type=RuntimeSettings.whisper_compute_type,
                language_detection=LanguageDetectionResult(language="en", language_probability=0.0),
                segments=[],
                processing_seconds=0.1,
                vad_enabled=True,
            ),
            translation=TranslationResult(
                source_language="en",
                target_language="en",
                strategy="no_speech_detected",
                segments=[],
                processing_seconds=0.05,
            ),
        )
        return save_speech_outputs(base, output_dir=active.transcripts, base_stem=audio_path.stem)

    monkeypatch.setattr(runner, "process_audio_speech", empty_speech)
    first_empty = run_dubbing_pipeline(url, cache_paths=paths_empty)
    assert first_empty.speech_result.english_txt_path is not None
    assert first_empty.speech_result.english_txt_path.stat().st_size == 0

    calls_empty.clear()
    second_empty = resume_dubbing_pipeline(first_empty.job_id, cache_paths=paths_empty)
    assert calls_empty == []
    assert second_empty.reused_stages == PIPELINE_STAGES


def test_corrupt_tts_manifest_sync_and_export_artifacts_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    res = run_dubbing_pipeline(url, cache_paths=paths)
    job_id = res.job_id

    # 1) Corrupt TTS manifest -> reruns tts, sync, export
    calls.clear()
    res.tts_result.manifest_path.write_text("{bad-manifest", encoding="utf-8")
    res_tts = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_tts.reused_stages == (STAGE_INGEST, STAGE_SPEECH)
    assert calls == [STAGE_TTS, STAGE_SYNC, STAGE_EXPORT]

    # 2) Corrupt sync report JSON -> reruns sync, export
    calls.clear()
    res_tts.sync_result.report_path.write_text("{bad-sync-report", encoding="utf-8")
    res_sync1 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_sync1.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS)
    assert calls == [STAGE_SYNC, STAGE_EXPORT]

    # 3) Corrupt dubbed WAV -> reruns sync, export
    calls.clear()
    res_sync1.sync_result.output_audio_path.write_bytes(b"CORRUPT_DUBBED_WAV")
    res_sync2 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_sync2.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS)
    assert calls == [STAGE_SYNC, STAGE_EXPORT]

    # 4) Corrupt export report JSON -> reruns export only
    calls.clear()
    res_sync2.export_result.export_report_path.write_text("{bad-export-report", encoding="utf-8")
    res_exp1 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_exp1.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS, STAGE_SYNC)
    assert calls == [STAGE_EXPORT]

    # 5) Corrupt final MP4 -> reruns export only
    calls.clear()
    res_exp1.output_video_path.write_bytes(b"CORRUPT_FINAL_MP4")
    res_exp2 = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert res_exp2.reused_stages == (STAGE_INGEST, STAGE_SPEECH, STAGE_TTS, STAGE_SYNC)
    assert calls == [STAGE_EXPORT]


def test_crash_after_ingest_artifacts_created_before_completion_checkpoint_reruns_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    real_save = runner.save_job_checkpoint

    def fail_ingest_completion_save(cp, cache_paths=None):
        if cp.stages[STAGE_INGEST].status == "completed":
            raise AtomicWriteError("Simulated power loss right after artifact install")
        return real_save(cp, cache_paths)

    monkeypatch.setattr(runner, "save_job_checkpoint", fail_ingest_completion_save)
    with pytest.raises(AtomicWriteError):
        run_dubbing_pipeline(url, cache_paths=paths)

    # Files exist on disk, yet checkpoint only shows ingest "in_progress"
    job_id = derive_youtube_job_id(url)
    cp = load_job_checkpoint(job_id, paths)
    assert cp.stages[STAGE_INGEST].status == "in_progress"
    assert list(paths.downloads.iterdir())
    assert list(paths.audio.glob("*.wav"))

    # Restore save and resume -> must NOT trust uncheckpointed ingest artifacts!
    calls.clear()
    monkeypatch.setattr(runner, "save_job_checkpoint", real_save)
    resumed = resume_dubbing_pipeline(job_id, cache_paths=paths)
    assert resumed.reused_stages == ()
    assert calls == list(PIPELINE_STAGES)
    assert resumed.status == "completed"


@pytest.mark.parametrize("target_stage", PIPELINE_STAGES)
@pytest.mark.parametrize("transition", ["in_progress", "completed"])
def test_atomic_checkpoint_write_failure_across_all_stage_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_stage: str, transition: str
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    real_save = runner.save_job_checkpoint
    job_id = derive_youtube_job_id(url)
    target_idx = PIPELINE_STAGES.index(target_stage)

    def fail_target_transition(cp, cache_paths=None):
        if cp.stages[target_stage].status == transition:
            raise AtomicWriteError(f"Write failure at {target_stage}:{transition}")
        return real_save(cp, cache_paths)

    monkeypatch.setattr(runner, "save_job_checkpoint", fail_target_transition)
    with pytest.raises(AtomicWriteError, match=f"Write failure at {target_stage}:{transition}"):
        run_dubbing_pipeline(url, cache_paths=paths)

    persisted = load_job_checkpoint(job_id, paths)
    expected_prior_status = "pending" if transition == "in_progress" else "in_progress"
    assert persisted.stages[target_stage].status == expected_prior_status
    for idx, st in enumerate(PIPELINE_STAGES):
        if idx < target_idx:
            assert persisted.stages[st].status == "completed"
        elif idx > target_idx:
            assert persisted.stages[st].status == "pending"


def test_pipeline_config_decoder_defaults_validation_and_runner_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.transcriber import WhisperConfigError

    default_cfg = PipelineConfig()
    assert default_cfg.word_timestamps is False
    assert default_cfg.condition_on_previous_text is False
    assert default_cfg.no_repeat_ngram_size == 3
    assert default_cfg.repetition_penalty == pytest.approx(1.1)
    assert default_cfg.hallucination_silence_threshold is None
    assert default_cfg.initial_prompt is None
    assert default_cfg.vad_parameters is None

    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        PipelineConfig(word_timestamps=False, hallucination_silence_threshold=2.0)

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    captured: dict[str, dict[str, object]] = {}
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, captured_kwargs=captured)

    # 1) Default PipelineConfig forwards word_timestamps=False and decoder defaults
    res_default = run_dubbing_pipeline(url, cache_paths=paths, job_id="runner_default_job")
    assert res_default.status == "completed"
    default_speech_kwargs = captured[STAGE_SPEECH]
    assert default_speech_kwargs["word_timestamps"] is False
    assert default_speech_kwargs["condition_on_previous_text"] is False
    assert default_speech_kwargs["no_repeat_ngram_size"] == 3
    assert default_speech_kwargs["repetition_penalty"] == pytest.approx(1.1)
    assert default_speech_kwargs["hallucination_silence_threshold"] is None
    assert default_speech_kwargs["initial_prompt"] is None
    assert default_speech_kwargs["vad_parameters"] is None

    # 2) Explicit opt-in configuration forwards all overrides
    opt_cfg = PipelineConfig(
        word_timestamps=True,
        condition_on_previous_text=True,
        no_repeat_ngram_size=4,
        repetition_penalty=1.2,
        hallucination_silence_threshold=1.5,
        initial_prompt="Glossary terms",
        vad_parameters={"threshold": 0.45},
    )
    res = run_dubbing_pipeline(url, cache_paths=paths, config=opt_cfg, job_id="runner_opt_job")
    assert res.status == "completed"
    speech_kwargs = captured[STAGE_SPEECH]
    assert speech_kwargs["word_timestamps"] is True
    assert speech_kwargs["condition_on_previous_text"] is True
    assert speech_kwargs["no_repeat_ngram_size"] == 4
    assert speech_kwargs["repetition_penalty"] == pytest.approx(1.2)
    assert speech_kwargs["hallucination_silence_threshold"] == pytest.approx(1.5)
    assert speech_kwargs["initial_prompt"] == "Glossary terms"
    assert speech_kwargs["vad_parameters"] == {"threshold": 0.45}


def test_job_fingerprint_invalidates_on_alignment_version_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls)

    cfg = PipelineConfig()
    fp_v_current = compute_pipeline_config_fingerprint(cfg)
    res = run_dubbing_pipeline(url, cache_paths=paths, config=cfg)

    monkeypatch.setattr(runner, "ALIGNMENT_STRATEGY_VERSION", runner.ALIGNMENT_STRATEGY_VERSION + 1)
    fp_v_next = compute_pipeline_config_fingerprint(cfg)
    assert fp_v_next != fp_v_current

    calls.clear()
    with pytest.raises(CheckpointValidationError, match="configuration fingerprint mismatch"):
        resume_dubbing_pipeline(res.job_id, cache_paths=paths, config=cfg)
    assert calls == []


def test_runner_propagates_custom_and_default_ffmpeg_ffprobe_across_all_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    captured: dict[str, dict[str, object]] = {}
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, captured_kwargs=captured)

    # 1) Default PipelineConfig leaves ffmpeg_bin/ffprobe_bin as None across all 5 stages.
    res_default = run_dubbing_pipeline(url, cache_paths=paths, job_id="bin_default_job")
    assert res_default.status == "completed"
    assert captured[STAGE_INGEST]["ffmpeg_bin"] is None
    assert captured[STAGE_INGEST]["ffprobe_bin"] is None
    assert captured[STAGE_SPEECH]["ffmpeg_bin"] is None
    assert captured[STAGE_TTS]["ffmpeg_bin"] is None
    assert captured[STAGE_TTS]["ffprobe_bin"] is None
    assert captured[STAGE_SYNC]["ffmpeg_bin"] is None
    assert captured[STAGE_SYNC]["ffprobe_bin"] is None
    assert captured[STAGE_EXPORT]["ffmpeg_bin"] is None
    assert captured[STAGE_EXPORT]["ffprobe_bin"] is None

    # 2) Explicit custom binary paths propagate to every relevant stage.
    custom_cfg = PipelineConfig(
        ffmpeg_bin="C:/custom/ffmpeg.exe",
        ffprobe_bin="C:/custom/ffprobe.exe",
    )
    res_custom = run_dubbing_pipeline(url, cache_paths=paths, config=custom_cfg, job_id="bin_custom_job")
    assert res_custom.status == "completed"
    assert captured[STAGE_INGEST]["ffmpeg_bin"] == "C:/custom/ffmpeg.exe"
    assert captured[STAGE_INGEST]["ffprobe_bin"] == "C:/custom/ffprobe.exe"
    assert captured[STAGE_SPEECH]["ffmpeg_bin"] == "C:/custom/ffmpeg.exe"
    assert captured[STAGE_TTS]["ffmpeg_bin"] == "C:/custom/ffmpeg.exe"
    assert captured[STAGE_TTS]["ffprobe_bin"] == "C:/custom/ffprobe.exe"
    assert captured[STAGE_SYNC]["ffmpeg_bin"] == "C:/custom/ffmpeg.exe"
    assert captured[STAGE_SYNC]["ffprobe_bin"] == "C:/custom/ffprobe.exe"
    assert captured[STAGE_EXPORT]["ffmpeg_bin"] == "C:/custom/ffmpeg.exe"
    assert captured[STAGE_EXPORT]["ffprobe_bin"] == "C:/custom/ffprobe.exe"


def test_runner_uses_canonical_tts_fingerprint_and_preserves_cache_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.build_tts_config_fingerprint is tts_mod.build_tts_config_fingerprint

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    calls: list[str] = []
    captured: dict[str, dict[str, object]] = {}
    _install_mock_pipeline_stages(monkeypatch, paths=paths, calls=calls, captured_kwargs=captured)

    res = run_dubbing_pipeline(url, cache_paths=paths, job_id="tts_fp_default")
    assert res.status == "completed"
    default_stage_fp = captured[STAGE_TTS]["config_fingerprint"]
    assert default_stage_fp == "12eca0fb14176b21248224a8cd55345e5df8990225da45f931feda13a51b8c30"

    custom_cfg = PipelineConfig(tts_voice="en-GB-RyanNeural", tts_rate="+10%", tts_volume="+5%", tts_pitch="+2Hz")
    run_dubbing_pipeline(url, cache_paths=paths, config=custom_cfg, job_id="tts_fp_custom")
    custom_stage_fp = captured[STAGE_TTS]["config_fingerprint"]
    assert custom_stage_fp != default_stage_fp
    assert custom_stage_fp == tts_mod.build_tts_config_fingerprint(
        voice=custom_cfg.tts_voice,
        rate=custom_cfg.tts_rate,
        volume=custom_cfg.tts_volume,
        pitch=custom_cfg.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
