"""Tests for Phase 2 ingest orchestration and CLI integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from dubflow import cli
from dubflow.config import CachePaths
from dubflow.pipeline import ingest
from dubflow.pipeline.audio import AudioExtractionError
from dubflow.pipeline.metadata import ExtractedAudioMetadata, VideoDownloadMetadata


def test_ingest_youtube_video_orchestrates_download_extract_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    downloaded = paths.downloads / "demo.mp4"
    extracted = paths.audio / "demo.wav"
    downloaded.write_bytes(b"video")
    extracted.write_bytes(b"audio")

    monkeypatch.setattr(ingest, "resolve_binary", lambda name, explicit=None: name)
    monkeypatch.setattr(
        ingest,
        "download_video",
        lambda **kwargs: VideoDownloadMetadata(
            title="Demo Video",
            source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
            video_id="jNQXAC9IVRw",
            duration_seconds=19.0,
            resolution="640x480",
            original_audio_info="aac, 44100 Hz, 2 ch",
            video_path=downloaded,
        ),
    )
    monkeypatch.setattr(
        ingest,
        "extract_audio",
        lambda **kwargs: ExtractedAudioMetadata(
            audio_path=extracted,
            duration_seconds=19.0,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        ),
    )

    result = ingest.ingest_youtube_video(
        "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        cache_paths=paths,
    )

    assert result.video.video_path == downloaded
    assert result.audio.audio_path == extracted
    assert result.metadata_path == paths.audio / "demo.metadata.json"
    assert result.metadata_path.exists()


def test_ingest_youtube_video_does_not_delete_source_if_extraction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    downloaded = paths.downloads / "demo.mp4"
    downloaded.write_bytes(b"important-source-video")

    monkeypatch.setattr(ingest, "resolve_binary", lambda name, explicit=None: name)
    monkeypatch.setattr(
        ingest,
        "download_video",
        lambda **kwargs: VideoDownloadMetadata(
            title="Demo Video",
            source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
            video_id="jNQXAC9IVRw",
            duration_seconds=19.0,
            resolution="640x480",
            original_audio_info="aac, 44100 Hz, 2 ch",
            video_path=downloaded,
        ),
    )

    def fail_extract(**kwargs: object) -> ExtractedAudioMetadata:
        raise AudioExtractionError("ffprobe validation failed")

    monkeypatch.setattr(ingest, "extract_audio", fail_extract)

    with pytest.raises(AudioExtractionError, match="ffprobe validation failed"):
        ingest.ingest_youtube_video(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",
            cache_paths=paths,
        )

    assert downloaded.exists()
    assert downloaded.read_bytes() == b"important-source-video"
    assert not (paths.audio / "demo.metadata.json").exists()


def test_cli_ingest_returns_nonzero_on_invalid_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_cache_paths", lambda: CachePaths(root=tmp_path / "DubFlow_Cache"))
    exit_code = cli.main(["ingest", "https://example.com/not-youtube"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err
    assert "Ingest Summary" not in captured.out


def test_cli_ingest_displays_summary_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    downloaded = paths.downloads / "demo.mp4"
    extracted = paths.audio / "demo.wav"
    meta_json = paths.audio / "demo.metadata.json"

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_ingest(**kwargs: object):
        from dubflow.pipeline.metadata import IngestResult

        return IngestResult(
            video=VideoDownloadMetadata(
                title="Short Test",
                source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
                video_id="jNQXAC9IVRw",
                duration_seconds=19.0,
                resolution="320x240",
                original_audio_info="aac, 44100 Hz, 2 ch",
                video_path=downloaded,
            ),
            audio=ExtractedAudioMetadata(
                audio_path=extracted,
                duration_seconds=19.0,
                sample_rate=16000,
                channels=1,
                codec="pcm_s16le",
            ),
            metadata_path=meta_json,
        )

    monkeypatch.setattr(cli, "ingest_youtube_video", fake_ingest)

    exit_code = cli.main(["ingest", "https://www.youtube.com/watch?v=jNQXAC9IVRw"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Short Test" in captured.out
    assert "16000 Hz" in captured.out
    assert "pcm_s16le" in captured.out


def test_cli_transcribe_returns_nonzero_on_missing_audio(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli.main(["transcribe", str(tmp_path / "does_not_exist.wav")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Audio file does not exist" in captured.err


def test_cli_transcribe_returns_nonzero_on_processing_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.transcriber import ModelLoadError

    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"placeholder")
    monkeypatch.setattr(cli, "get_cache_paths", lambda: CachePaths(root=tmp_path / "DubFlow_Cache"))

    def fail_speech(*args, **kwargs):
        raise ModelLoadError("Model missing locally")

    monkeypatch.setattr(cli, "process_audio_speech", fail_speech)
    exit_code = cli.main(["transcribe", str(wav_path), "--local-only"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Model missing locally" in captured.err


def test_cli_transcribe_displays_summary_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.transcription_models import (
        LanguageDetectionResult,
        SpeechProcessingResult,
        TranscriptionResult,
        TranscriptSegment,
        TranslationResult,
        TranslationSegment,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "clip.wav"
    wav_path.write_bytes(b"placeholder")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_speech(*args, **kwargs):
        return SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=wav_path,
                duration_seconds=5.0,
                model_size="small",
                device="cpu",
                compute_type="int8",
                language_detection=LanguageDetectionResult(language="en", language_probability=0.99),
                segments=[
                    TranscriptSegment(
                        index=0,
                        start=0.0,
                        end=5.0,
                        original_text="Testing one two",
                        english_text="Testing one two",
                        translation_status="ok",
                    )
                ],
                processing_seconds=0.5,
            ),
            translation=TranslationResult(
                source_language="en",
                target_language="en",
                strategy="passthrough_english",
                segments=[TranslationSegment(index=0, start=0.0, end=5.0, text="Testing one two")],
                processing_seconds=0.01,
            ),
            json_path=paths.transcripts / "clip.transcript.json",
            original_txt_path=paths.transcripts / "clip.original.txt",
            english_txt_path=paths.transcripts / "clip.english.txt",
            original_srt_path=paths.transcripts / "clip.original.srt",
            english_srt_path=paths.transcripts / "clip.english.srt",
        )

    monkeypatch.setattr(cli, "process_audio_speech", fake_speech)
    exit_code = cli.main(["transcribe", str(wav_path)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "en (99.00%)" in captured.out
    assert "passthrough_english" in captured.out
    assert "clip.transcript.json" in captured.out


def test_cli_transcribe_warns_on_zero_speech_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.transcription_models import (
        LanguageDetectionResult,
        SpeechProcessingResult,
        TranscriptionResult,
        TranslationResult,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "music_only.wav"
    wav_path.write_bytes(b"placeholder")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def fake_zero_speech(*args, **kwargs):
        return SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=wav_path,
                duration_seconds=10.0,
                model_size="small",
                device="cpu",
                compute_type="int8",
                language_detection=LanguageDetectionResult(language="en", language_probability=0.36),
                segments=[],
                processing_seconds=0.2,
            ),
            translation=TranslationResult(
                source_language="en",
                target_language="en",
                strategy="no_speech_detected",
                segments=[],
                processing_seconds=0.0,
            ),
            json_path=paths.transcripts / "music_only.transcript.json",
            original_txt_path=paths.transcripts / "music_only.original.txt",
            english_txt_path=paths.transcripts / "music_only.english.txt",
            original_srt_path=paths.transcripts / "music_only.original.srt",
            english_srt_path=paths.transcripts / "music_only.english.srt",
        )

    monkeypatch.setattr(cli, "process_audio_speech", fake_zero_speech)
    exit_code = cli.main(["transcribe", str(wav_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Warning:" in captured.out
    assert "No spoken speech segments were detected" in captured.out
    assert "no_speech_detected" in captured.out
    assert "passthrough_english" not in captured.out
    assert "Translation complete" not in captured.out


def test_cli_tts_returns_nonzero_on_missing_transcript(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli.main(["tts", str(tmp_path / "missing.transcript.json")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Transcript JSON file does not exist" in captured.err


def test_cli_tts_displays_summary_on_success_and_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.tts import TTSSynthesisError
    from dubflow.pipeline.tts_models import TTSResult, TTSSegmentResult

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    transcript_json = paths.transcripts / "demo.transcript.json"
    transcript_json.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    ok_result = TTSResult(
        transcript_path=transcript_json,
        output_dir=paths.audio / "tts" / "demo",
        manifest_path=paths.audio / "tts" / "demo" / "demo.tts.json",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
        codec="pcm_s16le",
        segments=[
            TTSSegmentResult(
                segment_index=0,
                source_text="Hello",
                voice="en-US-AndrewMultilingualNeural",
                audio_path=paths.audio / "tts" / "demo" / "seg_0000_abc.wav",
                duration_seconds=1.5,
                original_start=0.0,
                original_end=2.0,
                status="generated",
                cache_key="abc",
                sample_rate=24000,
                channels=1,
                codec="pcm_s16le",
            )
        ],
        processing_seconds=0.8,
    )
    monkeypatch.setattr(cli, "synthesize_from_transcript_json", lambda **kwargs: ok_result)
    exit_code = cli.main(["tts", str(transcript_json)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "en-US-AndrewMultilingualNeural" in captured.out
    assert "pcm_s16le, 24000 Hz, 1 ch" in captured.out
    assert "demo.tts.json" in captured.out

    def fail_tts(**kwargs):
        raise TTSSynthesisError("1 of 1 TTS segment(s) failed", result=ok_result)

    monkeypatch.setattr(cli, "synthesize_from_transcript_json", fail_tts)
    fail_code = cli.main(["tts", str(transcript_json)])
    captured_fail = capsys.readouterr()
    assert fail_code == 1
    assert "1 of 1 TTS segment(s) failed" in captured_fail.err
    assert "demo.tts.json" in captured_fail.out


def test_cli_sync_handles_missing_manifest_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.sync_models import SyncResult

    missing_code = cli.main(["sync", str(tmp_path / "missing.tts.json")])
    captured_missing = capsys.readouterr()
    assert missing_code == 1
    assert "TTS manifest JSON does not exist" in captured_missing.err

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    manifest_json = paths.audio / "tts" / "demo" / "demo.tts.json"
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    warn_result = SyncResult(
        tts_manifest_path=manifest_json,
        transcript_path=paths.transcripts / "demo.transcript.json",
        source_media_path=None,
        output_audio_path=paths.audio / "synced" / "demo" / "demo.dubbed.wav",
        report_path=paths.audio / "synced" / "demo" / "demo.sync.json",
        status="completed_with_warnings",
        sample_rate=24000,
        channels=1,
        codec="pcm_s16le",
        original_duration_seconds=10.0,
        assembled_duration_seconds=10.5,
        tail_overflow_seconds=0.5,
        max_tempo=1.35,
        naturally_placed_count=1,
        time_stretched_count=1,
        tempo_capped_count=1,
        shifted_count=1,
        skipped_empty_count=0,
        failed_count=0,
        segments=[],
        warnings=["Final dubbed audio exceeds original duration (10.000s) by 0.500s."],
        processing_seconds=0.3,
    )

    monkeypatch.setattr(cli, "synchronize_from_tts_manifest", lambda **kwargs: warn_result)
    exit_code = cli.main(["sync", str(manifest_json)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Synchronization finished with timing warnings" in captured.out
    assert "Synchronization complete" not in captured.out
    assert "Warning:" in captured.out
    assert "completed_with_warnings" in captured.out
    assert "Tempo-Capped" in captured.out
    assert "Failed / Unresolved" not in captured.out
    assert "0.500s" in captured.out


def test_cli_export_handles_missing_report_mismatch_and_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.pipeline.export_models import (
        DurationMismatchError,
        ExportResult,
        ExportValidationReport,
    )

    missing_code = cli.main(["export", str(tmp_path / "missing.sync.json")])
    captured_missing = capsys.readouterr()
    assert missing_code == 1
    assert "Sync report JSON does not exist" in captured_missing.err

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    sync_json = paths.audio / "synced" / "demo" / "demo.sync.json"
    sync_json.parent.mkdir(parents=True, exist_ok=True)
    sync_json.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    def raise_mismatch(**kwargs):
        raise DurationMismatchError("Dubbed audio exceeds container duration by 0.500s.")

    monkeypatch.setattr(cli, "export_from_sync_report", raise_mismatch)
    mismatch_code = cli.main(["export", str(sync_json)])
    captured_mismatch = capsys.readouterr()
    assert mismatch_code == 1
    assert "0.500s" in captured_mismatch.err

    ok_export = ExportResult(
        sync_report_path=sync_json,
        source_video_path=paths.downloads / "demo.mp4",
        dubbed_audio_path=paths.audio / "synced" / "demo" / "demo.dubbed.wav",
        output_video_path=paths.output / "demo_dubbed.mp4",
        export_report_path=paths.output / "demo_dubbed.export.json",
        video_mode="stream_copy",
        fallback_used=False,
        fallback_reason=None,
        validation=ExportValidationReport(
            original_container_duration_seconds=55.658,
            original_video_stream_duration_seconds=55.589,
            dubbed_audio_duration_seconds=55.658,
            final_mp4_duration_seconds=55.658,
            video_stream_count=1,
            audio_stream_count=1,
            video_codec="h264",
            video_resolution="1920x1080",
            video_fps="30000/1001",
            video_start_time=0.0,
            video_rotation=None,
            audio_codec="aac",
            audio_sample_rate=48000,
            audio_channels=1,
            audio_start_time=0.0,
            file_size_bytes=18000000,
            playable=True,
        ),
        processing_seconds=0.45,
    )
    monkeypatch.setattr(cli, "export_from_sync_report", lambda **kwargs: ok_export)
    ok_code = cli.main(["export", str(sync_json)])
    captured_ok = capsys.readouterr()
    assert ok_code == 0
    assert "stream_copy" in captured_ok.out
    assert "aac, 48000 Hz, 1 ch" in captured_ok.out
    assert "demo_dubbed.mp4" in captured_ok.out


def test_cli_standalone_commands_propagate_ffmpeg_and_ffprobe_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.export_models import ExportResult, ExportValidationReport
    from dubflow.pipeline.metadata import IngestResult
    from dubflow.pipeline.sync_models import SyncResult
    from dubflow.pipeline.transcription_models import (
        LanguageDetectionResult,
        SpeechProcessingResult,
        TranscriptionResult,
        TranslationResult,
    )
    from dubflow.pipeline.tts_models import TTSResult

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "clip.wav"
    tx_json = paths.transcripts / "clip.transcript.json"
    tts_json = paths.audio / "tts" / "clip" / "clip.tts.json"
    sync_json = paths.audio / "synced" / "clip" / "clip.sync.json"
    tts_json.parent.mkdir(parents=True, exist_ok=True)
    sync_json.parent.mkdir(parents=True, exist_ok=True)
    for f in (wav_path, tx_json, tts_json, sync_json):
        f.write_bytes(b"placeholder")

    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    seen: dict[str, dict[str, object]] = {}

    monkeypatch.setattr(
        cli,
        "ingest_youtube_video",
        lambda **kwargs: (
            seen.__setitem__("ingest", dict(kwargs)),
            IngestResult(
                video=VideoDownloadMetadata(
                    title="Demo",
                    source_url=str(kwargs["url"]),
                    video_id="jNQXAC9IVRw",
                    duration_seconds=5.0,
                    resolution="320x240",
                    original_audio_info="aac",
                    video_path=paths.downloads / "demo.mp4",
                ),
                audio=ExtractedAudioMetadata(
                    audio_path=wav_path,
                    duration_seconds=5.0,
                    sample_rate=16000,
                    channels=1,
                    codec="pcm_s16le",
                ),
            ),
        )[1],
    )
    monkeypatch.setattr(
        cli,
        "process_audio_speech",
        lambda **kwargs: (
            seen.__setitem__("speech", dict(kwargs)),
            SpeechProcessingResult(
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
            ),
        )[1],
    )
    monkeypatch.setattr(
        cli,
        "synthesize_from_transcript_json",
        lambda **kwargs: (
            seen.__setitem__("tts", dict(kwargs)),
            TTSResult(
                transcript_path=tx_json,
                output_dir=tts_json.parent,
                manifest_path=tts_json,
                voice="en-US-AndrewMultilingualNeural",
                rate="+0%",
                volume="+0%",
                pitch="+0Hz",
                sample_rate=24000,
                channels=1,
                codec="pcm_s16le",
                segments=[],
                processing_seconds=0.1,
            ),
        )[1],
    )
    monkeypatch.setattr(
        cli,
        "synchronize_from_tts_manifest",
        lambda **kwargs: (
            seen.__setitem__("sync", dict(kwargs)),
            SyncResult(
                tts_manifest_path=tts_json,
                transcript_path=tx_json,
                source_media_path=None,
                output_audio_path=sync_json.parent / "clip.dubbed.wav",
                report_path=sync_json,
                status="ok",
                sample_rate=24000,
                channels=1,
                codec="pcm_s16le",
                original_duration_seconds=5.0,
                assembled_duration_seconds=5.0,
                tail_overflow_seconds=0.0,
                max_tempo=1.35,
                naturally_placed_count=0,
                time_stretched_count=0,
                tempo_capped_count=0,
                shifted_count=0,
                skipped_empty_count=0,
                failed_count=0,
                segments=[],
                warnings=[],
                processing_seconds=0.1,
            ),
        )[1],
    )
    monkeypatch.setattr(
        cli,
        "export_from_sync_report",
        lambda **kwargs: (
            seen.__setitem__("export", dict(kwargs)),
            ExportResult(
                sync_report_path=sync_json,
                source_video_path=paths.downloads / "demo.mp4",
                dubbed_audio_path=sync_json.parent / "clip.dubbed.wav",
                output_video_path=paths.output / "clip_dubbed.mp4",
                export_report_path=paths.output / "clip_dubbed.export.json",
                video_mode="stream_copy",
                fallback_used=False,
                fallback_reason=None,
                validation=ExportValidationReport(
                    original_container_duration_seconds=5.0,
                    original_video_stream_duration_seconds=5.0,
                    dubbed_audio_duration_seconds=5.0,
                    final_mp4_duration_seconds=5.0,
                    video_stream_count=1,
                    audio_stream_count=1,
                    video_codec="h264",
                    video_resolution="320x240",
                    video_fps="30/1",
                    video_start_time=0.0,
                    video_rotation=None,
                    audio_codec="aac",
                    audio_sample_rate=48000,
                    audio_channels=1,
                    audio_start_time=0.0,
                    file_size_bytes=1024,
                    playable=True,
                ),
                processing_seconds=0.1,
            ),
        )[1],
    )

    url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    # Default omissions pass None (preserving PATH lookup).
    assert cli.main(["ingest", url]) == 0
    assert cli.main(["transcribe", str(wav_path)]) == 0
    assert cli.main(["tts", str(tx_json)]) == 0
    assert cli.main(["sync", str(tts_json)]) == 0
    assert cli.main(["export", str(sync_json)]) == 0
    for stage_key in ("ingest", "tts", "sync", "export"):
        assert seen[stage_key]["ffmpeg_bin"] is None
        assert seen[stage_key]["ffprobe_bin"] is None
    assert seen["speech"]["ffmpeg_bin"] is None

    # Explicit overrides propagate across every subcommand.
    seen.clear()
    assert cli.main(["ingest", url, "--ffmpeg-bin", "C:/bin/ff.exe", "--ffprobe-bin", "C:/bin/fp.exe"]) == 0
    assert cli.main(["transcribe", str(wav_path), "--ffmpeg-bin", "C:/bin/ff.exe"]) == 0
    assert cli.main(["tts", str(tx_json), "--ffmpeg-bin", "C:/bin/ff.exe", "--ffprobe-bin", "C:/bin/fp.exe"]) == 0
    assert cli.main(["sync", str(tts_json), "--ffmpeg-bin", "C:/bin/ff.exe", "--ffprobe-bin", "C:/bin/fp.exe"]) == 0
    assert cli.main(["export", str(sync_json), "--ffmpeg-bin", "C:/bin/ff.exe", "--ffprobe-bin", "C:/bin/fp.exe"]) == 0
    for stage_key in ("ingest", "tts", "sync", "export"):
        assert seen[stage_key]["ffmpeg_bin"] == "C:/bin/ff.exe"
        assert seen[stage_key]["ffprobe_bin"] == "C:/bin/fp.exe"
    assert seen["speech"]["ffmpeg_bin"] == "C:/bin/ff.exe"


def test_cli_info_displays_edge_tts_and_cache_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dubflow.config import RuntimeSettings

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    monkeypatch.setattr(cli, "get_cache_paths", lambda: paths)

    exit_code = cli.main(["info"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Cache root:" in out
    assert "HF cache:" in out
    assert "TTS cache:" in out
    assert "edge-tts" in out
    assert RuntimeSettings.tts_voice in out
    assert "Piper" not in out


def test_ingest_youtube_video_enforces_protected_dirs_on_metadata_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.metadata import ingest_metadata_protected_dirs
    from dubflow.utils.storage import StorageSafetyError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    downloaded = paths.downloads / "demo.mp4"
    extracted = paths.audio / "demo.wav"
    downloaded.write_bytes(b"video")
    extracted.write_bytes(b"audio")

    recorded_protected: list[tuple[Path, ...]] = []
    real_save = ingest.save_ingest_metadata

    def spy_save(result, metadata_path, *, protected_dirs=()):
        recorded_protected.append(protected_dirs)
        return real_save(result, metadata_path, protected_dirs=protected_dirs)

    monkeypatch.setattr(ingest, "resolve_binary", lambda name, explicit=None: name)
    monkeypatch.setattr(
        ingest,
        "download_video",
        lambda **kwargs: VideoDownloadMetadata(
            title="Demo Video",
            source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
            video_id="jNQXAC9IVRw",
            duration_seconds=19.0,
            resolution="640x360",
            original_audio_info="aac, 44100 Hz, 2 ch",
            video_path=downloaded,
        ),
    )
    monkeypatch.setattr(
        ingest,
        "extract_audio",
        lambda **kwargs: ExtractedAudioMetadata(
            audio_path=extracted,
            duration_seconds=19.0,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        ),
    )
    monkeypatch.setattr(ingest, "save_ingest_metadata", spy_save)

    res = ingest.ingest_youtube_video("https://www.youtube.com/watch?v=jNQXAC9IVRw", cache_paths=paths)
    assert res.metadata_path is not None and res.metadata_path.exists()
    assert recorded_protected == [ingest_metadata_protected_dirs(paths)]

    # Simulate an unsafe metadata target inside Downloads -> protected-dir safeguard blocks overwrite.
    class UnsafeAudioPaths(CachePaths):
        @property
        def audio(self) -> Path:
            return self.downloads

    unsafe_paths = UnsafeAudioPaths(root=tmp_path / "Unsafe_Cache")
    unsafe_paths.ensure_dirs()
    (unsafe_paths.downloads / "demo.mp4").write_bytes(b"video")
    with pytest.raises(StorageSafetyError, match="protected path"):
        ingest.ingest_youtube_video("https://www.youtube.com/watch?v=jNQXAC9IVRw", cache_paths=unsafe_paths)
