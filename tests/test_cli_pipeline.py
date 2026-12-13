"""Tests for Stage 7.4.3 unified CLI integration (`dub` and `resume` commands)."""

from __future__ import annotations

from pathlib import Path

import pytest

from dubflow import cli
from dubflow.config import CachePaths, RuntimeSettings
from dubflow.pipeline.audio import ExtractionProgress
from dubflow.pipeline.checkpoint import (
    CheckpointCorruptedError,
    CheckpointNotFoundError,
    CheckpointValidationError,
    StageState,
)
from dubflow.pipeline.downloader import DownloadProgress, VideoDownloadError
from dubflow.pipeline.export_models import (
    DurationMismatchError,
    ExportResult,
    ExportValidationReport,
)
from dubflow.pipeline.exporter import ExportProgress
from dubflow.pipeline.metadata import ExtractedAudioMetadata, IngestResult, VideoDownloadMetadata
from dubflow.pipeline.runner import (
    PIPELINE_STAGES,
    JobLockError,
    PipelineConfig,
    PipelineProgress,
    PipelineResult,
    derive_youtube_job_id,
)
from dubflow.pipeline.sync import SyncProgress
from dubflow.pipeline.sync_models import SyncResult
from dubflow.pipeline.transcriber import DEFAULT_MIN_LANGUAGE_PROBABILITY, SpeechProgress
from dubflow.pipeline.transcription_models import (
    LanguageDetectionResult,
    SpeechProcessingResult,
    TranscriptionResult,
    TranscriptSegment,
    TranslationResult,
    TranslationSegment,
)
from dubflow.pipeline.tts import TTSProgress
from dubflow.pipeline.tts_models import TTSResult


def _make_sample_pipeline_result(
    paths: CachePaths,
    *,
    job_id: str = "yt_jNQXAC9IVRw_1234567890abcdef",
    url: str = "https://www.youtube.com/watch?v=jNQXAC9IVRw",
    reused_stages: tuple[str, ...] = (),
    executed_stages: tuple[str, ...] = PIPELINE_STAGES,
    no_speech: bool = False,
    sync_warnings: list[str] | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> PipelineResult:
    video_path = paths.downloads / "demo.mp4"
    audio_path = paths.audio / "demo.wav"
    meta_path = paths.audio / "demo.metadata.json"
    transcript_json = paths.transcripts / "demo.transcript.json"
    tts_manifest = paths.audio / "tts" / "demo" / "demo.tts.json"
    dubbed_wav = paths.audio / "synced" / "demo" / "demo.dubbed.wav"
    sync_report = paths.audio / "synced" / "demo" / "demo.sync.json"
    exported_mp4 = paths.output / "demo_dubbed.mp4"
    export_report = paths.output / "demo_dubbed.export.json"
    cp_path = paths.chunks / job_id / "job.json"

    ingest_res = IngestResult(
        video=VideoDownloadMetadata(
            title="Demo Video",
            source_url=url,
            video_id="jNQXAC9IVRw",
            duration_seconds=19.0,
            resolution="640x360",
            original_audio_info="aac, 44100 Hz, 2 ch",
            video_path=video_path,
        ),
        audio=ExtractedAudioMetadata(
            audio_path=audio_path,
            duration_seconds=19.0,
            sample_rate=16_000,
            channels=1,
            codec="pcm_s16le",
        ),
        metadata_path=meta_path,
    )

    segs = (
        []
        if no_speech
        else [
            TranscriptSegment(
                index=0,
                start=0.0,
                end=2.0,
                original_text="नमस्ते",
                english_text="Hello world.",
                translation_status="ok",
            )
        ]
    )
    tl_segs = [] if no_speech else [TranslationSegment(index=0, start=0.0, end=2.0, text="Hello world.")]
    speech_res = SpeechProcessingResult(
        transcription=TranscriptionResult(
            audio_path=audio_path,
            duration_seconds=19.0,
            model_size="small",
            device="cpu",
            compute_type="int8",
            language_detection=LanguageDetectionResult(language="hi", language_probability=0.96),
            segments=segs,
            processing_seconds=0.4,
        ),
        translation=TranslationResult(
            source_language="hi",
            target_language="en",
            strategy="no_speech_detected" if no_speech else "whisper_translate",
            segments=tl_segs,
            processing_seconds=0.2,
        ),
        json_path=transcript_json,
    )

    tts_res = TTSResult(
        transcript_path=transcript_json,
        output_dir=tts_manifest.parent,
        manifest_path=tts_manifest,
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
        codec="pcm_s16le",
        segments=[],
        processing_seconds=0.3,
    )

    sync_res = SyncResult(
        tts_manifest_path=tts_manifest,
        transcript_path=transcript_json,
        source_media_path=video_path,
        output_audio_path=dubbed_wav,
        report_path=sync_report,
        status="completed_with_warnings" if sync_warnings else "ok",
        sample_rate=24_000,
        channels=1,
        codec="pcm_s16le",
        original_duration_seconds=19.0,
        assembled_duration_seconds=19.0,
        tail_overflow_seconds=0.0,
        max_tempo=1.35,
        naturally_placed_count=0 if no_speech else 1,
        time_stretched_count=0,
        tempo_capped_count=0,
        shifted_count=0,
        skipped_empty_count=0,
        failed_count=0,
        segments=[],
        warnings=list(sync_warnings or []),
        processing_seconds=0.1,
    )

    export_res = ExportResult(
        sync_report_path=sync_report,
        source_video_path=video_path,
        dubbed_audio_path=dubbed_wav,
        output_video_path=exported_mp4,
        export_report_path=export_report,
        video_mode="transcoded_libx264" if fallback_used else "stream_copy",
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        validation=ExportValidationReport(
            original_container_duration_seconds=19.0,
            original_video_stream_duration_seconds=19.0,
            dubbed_audio_duration_seconds=19.0,
            final_mp4_duration_seconds=19.0,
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
            file_size_bytes=123456,
            playable=True,
        ),
        processing_seconds=0.25,
    )

    return PipelineResult(
        job_id=job_id,
        source_url=url,
        output_video_path=exported_mp4,
        export_report_path=export_report,
        checkpoint_path=cp_path,
        status="completed",
        stage_states={st: StageState(stage_name=st, status="completed") for st in PIPELINE_STAGES},
        reused_stages=reused_stages,
        executed_stages=executed_stages,
        ingest_result=ingest_res,
        speech_result=speech_res,
        tts_result=tts_res,
        sync_result=sync_res,
        export_result=export_res,
        processing_seconds=1.25,
    )


def test_cli_dub_invokes_runner_with_defaults_no_resume_and_explicit_job_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    recorded: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_run(
        call_url: str,
        *,
        cache_paths: CachePaths | None = None,
        config: PipelineConfig | None = None,
        job_id: str | None = None,
        resume: bool = True,
        progress_callback=None,
    ) -> PipelineResult:
        recorded.append(
            {
                "url": call_url,
                "cache_paths": cache_paths,
                "config": config,
                "job_id": job_id,
                "resume": resume,
                "progress_callback": progress_callback,
            }
        )
        return _make_sample_pipeline_result(paths, job_id=job_id or derive_youtube_job_id(call_url), url=call_url)

    monkeypatch.setattr(cli, "run_dubbing_pipeline", fake_run)

    # 1) Default invocation -> resume=True, job_id=None, PipelineConfig defaults
    code1 = cli.main(["dub", url])
    assert code1 == 0
    assert recorded[-1]["url"] == url
    assert recorded[-1]["cache_paths"] == paths
    assert recorded[-1]["resume"] is True
    assert recorded[-1]["job_id"] is None
    assert recorded[-1]["config"] == PipelineConfig(
        min_language_probability=DEFAULT_MIN_LANGUAGE_PROBABILITY
    )
    out1 = capsys.readouterr().out
    assert "Unified Pipeline Summary" in out1
    assert "demo_dubbed.mp4" in out1

    # 2) --no-resume and explicit --job-id
    code2 = cli.main(["dub", url, "--no-resume", "--job-id", "custom_job_99"])
    assert code2 == 0
    assert recorded[-1]["resume"] is False
    assert recorded[-1]["job_id"] == "custom_job_99"


def test_cli_resume_invokes_runner_with_optional_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    recorded: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_resume(
        job_id: str,
        *,
        cache_paths: CachePaths | None = None,
        config: PipelineConfig | None = None,
        source_url: str | None = None,
        progress_callback=None,
    ) -> PipelineResult:
        recorded.append(
            {
                "job_id": job_id,
                "cache_paths": cache_paths,
                "config": config,
                "source_url": source_url,
            }
        )
        return _make_sample_pipeline_result(
            paths,
            job_id=job_id,
            url=source_url or "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            reused_stages=("ingest", "speech"),
            executed_stages=("tts", "sync", "export"),
        )

    monkeypatch.setattr(cli, "resume_dubbing_pipeline", fake_resume)

    # 1) Without --url (source_url=None)
    code1 = cli.main(["resume", "saved_job_01"])
    assert code1 == 0
    assert recorded[-1]["job_id"] == "saved_job_01"
    assert recorded[-1]["source_url"] is None
    assert recorded[-1]["config"] == PipelineConfig()
    out1 = capsys.readouterr().out
    assert "saved_job_01" in out1
    assert "ingest, speech" in out1
    assert "tts, sync, export" in out1

    # 2) With --url supplied
    url = "https://www.youtube.com/watch?v=ozUxDbKe8_4"
    code2 = cli.main(["resume", "saved_job_01", "--url", url])
    assert code2 == 0
    assert recorded[-1]["source_url"] == url


@pytest.mark.parametrize("subcommand", ["dub", "resume"])
def test_cli_forwards_all_pipeline_config_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subcommand: str
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    captured_cfg: list[PipelineConfig] = []
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_run(url, *, cache_paths=None, config=None, job_id=None, resume=True, progress_callback=None):
        assert config is not None
        captured_cfg.append(config)
        return _make_sample_pipeline_result(paths)

    def fake_resume(job_id, *, cache_paths=None, config=None, source_url=None, progress_callback=None):
        assert config is not None
        captured_cfg.append(config)
        return _make_sample_pipeline_result(paths, job_id=job_id)

    monkeypatch.setattr(cli, "run_dubbing_pipeline", fake_run)
    monkeypatch.setattr(cli, "resume_dubbing_pipeline", fake_resume)

    target = "https://www.youtube.com/watch?v=jNQXAC9IVRw" if subcommand == "dub" else "job_cfg_01"
    argv = [
        subcommand,
        target,
        "--model",
        "medium",
        "--device",
        "auto",
        "--compute-type",
        "float32",
        "--cpu-threads",
        "4",
        "--beam-size",
        "3",
        "--max-chunk-seconds",
        "300",
        "--no-vad",
        "--no-word-timestamps",
        "--local-only",
        "--language",
        "hi",
        "--min-language-probability",
        "0.75",
        "--strict-language-detection",
        "--voice",
        "en-US-JennyNeural",
        "--rate",
        "+10%",
        "--volume=-5%",
        "--pitch",
        "+4Hz",
        "--max-tempo",
        "1.25",
        "--no-rubberband",
        "--force",
        "--ffmpeg-bin",
        "C:/tools/ffmpeg.exe",
        "--ffprobe-bin",
        "C:/tools/ffprobe.exe",
    ]
    code = cli.main(argv)
    assert code == 0
    assert len(captured_cfg) == 1
    cfg = captured_cfg[0]
    assert cfg == PipelineConfig(
        whisper_model_size="medium",
        whisper_device="auto",
        whisper_compute_type="float32",
        whisper_cpu_threads=4,
        whisper_beam_size=3,
        max_chunk_seconds=300,
        vad_filter=False,
        word_timestamps=False,
        local_files_only=True,
        source_language="hi",
        min_language_probability=0.75,
        strict_language_detection=True,
        tts_voice="en-US-JennyNeural",
        tts_rate="+10%",
        tts_volume="-5%",
        tts_pitch="+4Hz",
        sync_max_tempo=1.25,
        sync_use_rubberband=False,
        force=True,
        ffmpeg_bin="C:/tools/ffmpeg.exe",
        ffprobe_bin="C:/tools/ffprobe.exe",
    )


def test_cli_progress_formatting_and_warnings_and_full_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    observed_updates: list[tuple[float | None, str, str]] = []
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    orig_update = cli.Progress.update

    def spy_update(self, task_id, **kwargs):
        if "completed" in kwargs or "description" in kwargs:
            observed_updates.append(
                (
                    kwargs.get("completed"),
                    str(kwargs.get("description", "")),
                    str(kwargs.get("detail", "")),
                )
            )
        return orig_update(self, task_id, **kwargs)

    monkeypatch.setattr(cli.Progress, "update", spy_update)

    def fake_run(call_url, *, cache_paths=None, config=None, job_id=None, resume=True, progress_callback=None):
        assert progress_callback is not None
        events = [
            PipelineProgress("job1", "ingest", 1, 5, "started", 0.0, 0.0, "Start ingest"),
            PipelineProgress(
                "job1",
                "ingest",
                1,
                5,
                "in_progress",
                25.0,
                5.0,
                detail_event=DownloadProgress("downloading", 1024, 4096, 100.0, 1.0),
            ),
            PipelineProgress(
                "job1",
                "ingest",
                1,
                5,
                "in_progress",
                75.0,
                15.0,
                detail_event=ExtractionProgress(5.0, 10.0, 50.0),
            ),
            PipelineProgress("job1", "speech", 2, 5, "cached", 100.0, 40.0, "Cached speech"),
            PipelineProgress(
                "job1",
                "speech",
                2,
                5,
                "in_progress",
                50.0,
                30.0,
                detail_event=SpeechProgress("transcribe", 0, 2, 10.0, 20.0, 50.0, 1, False, 3),
            ),
            PipelineProgress(
                "job1",
                "tts",
                3,
                5,
                "in_progress",
                50.0,
                50.0,
                detail_event=TTSProgress(0, 1, 2, "generated", 50.0),
            ),
            PipelineProgress(
                "job1",
                "sync",
                4,
                5,
                "in_progress",
                100.0,
                80.0,
                detail_event=SyncProgress(0, 1, 1, "natural", 100.0),
            ),
            PipelineProgress(
                "job1",
                "export",
                5,
                5,
                "completed",
                100.0,
                100.0,
                detail_event=ExportProgress(19.0, 19.0, 100.0, "stream_copy"),
            ),
        ]
        for ev in events:
            progress_callback(ev)
        # Never report 100.0 inside callbacks before validated PipelineResult returns
        assert all((c or 0.0) < 100.0 for c, _, _ in observed_updates if c is not None)
        return _make_sample_pipeline_result(
            paths,
            job_id="job1",
            url=call_url,
            reused_stages=("speech",),
            executed_stages=("ingest", "tts", "sync", "export"),
            no_speech=True,
            sync_warnings=["Tail overflow of 0.250s detected."],
            fallback_used=True,
            fallback_reason="Stream copy incompatible with vp9; transcoded to libx264.",
        )

    monkeypatch.setattr(cli, "run_dubbing_pipeline", fake_run)
    code = cli.main(["dub", url])
    out = capsys.readouterr().out

    assert code == 0
    assert observed_updates[-1][0] == 100.0
    assert "validated export" in observed_updates[-1][2]
    assert "No spoken speech segments were detected" in out
    assert "Tail overflow of 0.250s detected." in out
    assert "transcoded to libx264" in out
    for expected in (
        "job1",
        "demo.transcript.json",
        "demo.tts.json",
        "demo.dubbed.wav",
        "demo.sync.json",
        "demo_dubbed.mp4",
        "demo_dubbed.export.json",
        "job.json",
        "1.25s",
    ):
        assert expected in out


@pytest.mark.parametrize(
    ("exc", "expect_resume_hint"),
    [
        (JobLockError("Job 'job_lock_test' is currently locked by another active execution."), False),
        (CheckpointNotFoundError("Checkpoint file does not exist"), False),
        (CheckpointValidationError("Checkpoint configuration fingerprint mismatch"), False),
        (CheckpointCorruptedError("Corrupted checkpoint file"), False),
        (VideoDownloadError("Network timeout during YouTube download"), True),
        (DurationMismatchError("Dubbed audio exceeds source duration"), True),
    ],
)
def test_cli_dub_and_resume_error_handling_and_safe_resume_hints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc: Exception,
    expect_resume_hint: bool,
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    expected_job_id = derive_youtube_job_id(url)
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fail_run(*args, **kwargs):
        raise exc

    def fail_resume(*args, **kwargs):
        raise exc

    monkeypatch.setattr(cli, "run_dubbing_pipeline", fail_run)
    monkeypatch.setattr(cli, "resume_dubbing_pipeline", fail_resume)

    # 1) dub with default resume=True -> known deterministic job ID
    code_dub = cli.main(["dub", url])
    cap_dub = capsys.readouterr()
    assert code_dub == 1
    assert "Error:" in cap_dub.err
    assert str(exc) in cap_dub.err
    assert "Unified Pipeline Summary" not in cap_dub.out
    if expect_resume_hint:
        assert f"dubflow resume {expected_job_id}" in cap_dub.err
    else:
        assert "dubflow resume" not in cap_dub.err

    # 2) dub with --no-resume and no --job-id -> MUST NOT guess any _1/_2 suffix
    code_fresh = cli.main(["dub", url, "--no-resume"])
    cap_fresh = capsys.readouterr()
    assert code_fresh == 1
    assert "dubflow resume" not in cap_fresh.err

    # 3) dub with --no-resume and explicit --job-id -> explicit ID may appear when stage fails
    code_explicit = cli.main(["dub", url, "--no-resume", "--job-id", "explicit_id_77"])
    cap_explicit = capsys.readouterr()
    assert code_explicit == 1
    if expect_resume_hint:
        assert "dubflow resume explicit_id_77" in cap_explicit.err
    else:
        assert "dubflow resume" not in cap_explicit.err

    # 4) resume command -> same non-zero exit & JobLockError/checkpoint safety
    code_res = cli.main(["resume", "resume_id_88"])
    cap_res = capsys.readouterr()
    assert code_res == 1
    assert "Error:" in cap_res.err
    if expect_resume_hint:
        assert "dubflow resume resume_id_88" in cap_res.err
    else:
        assert "dubflow resume" not in cap_res.err


def test_cli_help_outputs_and_backward_compatibility(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    top_help = parser.format_help()
    assert "dub" in top_help
    assert "resume" in top_help
    for existing in ("info", "ingest", "transcribe", "tts", "sync", "export"):
        assert existing in top_help

    for subcmd in ("dub", "resume"):
        with pytest.raises(SystemExit) as exc_info:
            cli.main([subcmd, "--help"])
        assert exc_info.value.code == 0
        help_text = capsys.readouterr().out
        assert "--model" in help_text
        assert "--voice" in help_text
        assert "--max-tempo" in help_text
        assert "--local-only" in help_text
        assert "--force" in help_text

    # Existing subcommands still parse their original arguments identically
    ingest_ns = parser.parse_args(["ingest", "https://youtu.be/jNQXAC9IVRw"])
    assert ingest_ns.command == "ingest"
    tr_ns = parser.parse_args(["transcribe", "audio.wav", "--local-only", "--no-vad"])
    assert tr_ns.command == "transcribe"
    assert tr_ns.local_only is True
    assert tr_ns.no_vad is True
    tts_ns = parser.parse_args(["tts", "demo.transcript.json", "--force"])
    assert tts_ns.command == "tts"
    assert tts_ns.force is True
    sync_ns = parser.parse_args(["sync", "demo.tts.json", "--no-rubberband"])
    assert sync_ns.command == "sync"
    assert sync_ns.no_rubberband is True
    exp_ns = parser.parse_args(["export", "demo.sync.json", "--video", "v.mp4", "--audio", "a.wav"])
    assert exp_ns.command == "export"
    assert exp_ns.video == "v.mp4"


def test_cli_word_timestamp_defaults_opt_in_backward_compat_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "clip.wav"
    wav_path.write_bytes(b"RIFF")
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    dub_cfgs: list[PipelineConfig] = []
    speech_calls: list[dict[str, object]] = []

    def fake_run(url, *, cache_paths=None, config=None, job_id=None, resume=True, progress_callback=None):
        assert config is not None
        dub_cfgs.append(config)
        return _make_sample_pipeline_result(paths)

    def fake_resume(job_id, *, cache_paths=None, config=None, source_url=None, progress_callback=None):
        assert config is not None
        dub_cfgs.append(config)
        return _make_sample_pipeline_result(paths, job_id=job_id)

    def fake_speech(*args, **kwargs):
        from dubflow.pipeline.transcription_models import (
            LanguageDetectionResult,
            SpeechProcessingResult,
            TranscriptionResult,
            TranslationResult,
        )

        speech_calls.append(dict(kwargs))
        return SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=wav_path,
                duration_seconds=5.0,
                model_size="small",
                device="cpu",
                compute_type="int8",
                language_detection=LanguageDetectionResult(language="en", language_probability=0.99),
                segments=[],
                processing_seconds=0.1,
            ),
            translation=TranslationResult(
                source_language="en",
                target_language="en",
                strategy="no_speech_detected",
                segments=[],
                processing_seconds=0.0,
            ),
        )

    monkeypatch.setattr(cli, "run_dubbing_pipeline", fake_run)
    monkeypatch.setattr(cli, "resume_dubbing_pipeline", fake_resume)
    monkeypatch.setattr(cli, "process_audio_speech", fake_speech)

    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    # Default -> word_timestamps=False for dub, resume, and transcribe
    assert cli.main(["dub", url]) == 0
    assert cli.main(["resume", "job_01"]) == 0
    assert cli.main(["transcribe", str(wav_path)]) == 0
    assert dub_cfgs[0].word_timestamps is False
    assert dub_cfgs[1].word_timestamps is False
    assert speech_calls[-1]["word_timestamps"] is False

    # Backward-compatible --no-word-timestamps -> still False
    assert cli.main(["dub", url, "--no-word-timestamps"]) == 0
    assert cli.main(["transcribe", str(wav_path), "--no-word-timestamps"]) == 0
    assert dub_cfgs[-1].word_timestamps is False
    assert speech_calls[-1]["word_timestamps"] is False

    # Explicit --word-timestamps opt-in -> True + forwards decoder options
    assert (
        cli.main(
            [
                "dub",
                url,
                "--word-timestamps",
                "--condition-on-previous-text",
                "--no-repeat-ngram-size",
                "4",
                "--repetition-penalty",
                "1.2",
                "--hallucination-silence-threshold",
                "2.0",
                "--initial-prompt",
                "Technical terms",
                "--vad-parameters",
                '{"threshold": 0.45}',
            ]
        )
        == 0
    )
    cfg = dub_cfgs[-1]
    assert cfg.word_timestamps is True
    assert cfg.condition_on_previous_text is True
    assert cfg.no_repeat_ngram_size == 4
    assert cfg.repetition_penalty == pytest.approx(1.2)
    assert cfg.hallucination_silence_threshold == pytest.approx(2.0)
    assert cfg.initial_prompt == "Technical terms"
    assert cfg.vad_parameters == {"threshold": 0.45}

    assert (
        cli.main(
            [
                "transcribe",
                str(wav_path),
                "--word-timestamps",
                "--hallucination-silence-threshold",
                "2.5",
                "--no-repeat-ngram-size",
                "5",
                "--repetition-penalty",
                "1.3",
                "--initial-prompt",
                "Prompt",
                "--vad-parameters",
                '{"threshold": 0.4}',
            ]
        )
        == 0
    )
    tr_kwargs = speech_calls[-1]
    assert tr_kwargs["word_timestamps"] is True
    assert tr_kwargs["hallucination_silence_threshold"] == pytest.approx(2.5)
    assert tr_kwargs["no_repeat_ngram_size"] == 5
    assert tr_kwargs["repetition_penalty"] == pytest.approx(1.3)
    assert tr_kwargs["initial_prompt"] == "Prompt"
    assert tr_kwargs["vad_parameters"] == {"threshold": 0.4}

    # Conflicting flags exit with argparse error (SystemExit 2)
    for conflicting in (
        ["dub", url, "--word-timestamps", "--no-word-timestamps"],
        ["resume", "job_01", "--word-timestamps", "--no-word-timestamps"],
        ["transcribe", str(wav_path), "--word-timestamps", "--no-word-timestamps"],
        ["dub", url, "--condition-on-previous-text", "--no-condition-on-previous-text"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(conflicting)
        assert exc_info.value.code == 2

    # Invalid hallucination_silence_threshold without --word-timestamps exits 1 cleanly
    capsys.readouterr()
    assert cli.main(["dub", url, "--hallucination-silence-threshold", "2.0"]) == 1
    assert "Error:" in capsys.readouterr().err
    assert cli.main(["resume", "job_01", "--hallucination-silence-threshold", "2.0"]) == 1
    assert "Error:" in capsys.readouterr().err
    assert cli.main(["transcribe", str(wav_path), "--hallucination-silence-threshold", "2.0"]) == 1
    assert "Error:" in capsys.readouterr().err
    assert cli.main(["dub", url, "--vad-parameters", "{bad-json"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_ui_helpers_preserve_progress_tables_and_noninteractive_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from rich.console import Console
    from rich.progress import BarColumn, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn

    buf = io.StringIO()
    non_interactive = Console(file=buf, width=100, force_terminal=False)

    progress = cli._create_progress(non_interactive)
    assert progress.console is non_interactive
    assert [type(col) for col in progress.columns] == [
        SpinnerColumn,
        TextColumn,
        BarColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
    ]
    assert progress.columns[1].text_format == "[bold blue]{task.description}"  # type: ignore[attr-defined]
    assert progress.columns[4].text_format == "[dim]{task.fields[detail]}[/dim]"  # type: ignore[attr-defined]

    tbl_fold = cli._create_summary_table("Fold Table")
    assert tbl_fold.title == "Fold Table"
    assert tbl_fold.show_header is True
    assert [c.header for c in tbl_fold.columns] == ["Field", "Value"]
    assert tbl_fold.columns[0].no_wrap is True
    assert tbl_fold.columns[1].overflow == "fold"

    tbl_ingest = cli._create_summary_table("Ingest Table", fold_values=False)
    assert tbl_ingest.columns[1].overflow == "ellipsis"

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    sample = _make_sample_pipeline_result(paths)
    cli._render_ingest_summary(non_interactive, sample.ingest_result)
    cli._render_speech_summary(non_interactive, sample.speech_result)
    cli._render_tts_summary(non_interactive, sample.tts_result)
    cli._render_sync_summary(non_interactive, sample.sync_result)
    cli._render_export_summary(non_interactive, sample.export_result)
    cli._render_pipeline_summary(non_interactive, sample)

    rendered = buf.getvalue()
    for heading in (
        "DubFlow AI — Ingest Summary",
        "DubFlow AI — Transcription & Translation Summary",
        "DubFlow AI — Text-to-Speech Summary",
        "DubFlow AI — Audio Synchronization Summary",
        "DubFlow AI — Final Video Export Summary",
        "DubFlow AI — Unified Pipeline Summary",
    ):
        assert heading in rendered
