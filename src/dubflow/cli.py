"""Command-line entry point for DubFlow AI."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from dubflow import __version__
from dubflow.config import RuntimeSettings, get_cache_paths
from dubflow.pipeline.audio import AudioExtractionError, ExtractionProgress
from dubflow.pipeline.checkpoint import (
    CheckpointCorruptedError,
    CheckpointError,
    CheckpointNotFoundError,
    CheckpointValidationError,
)
from dubflow.pipeline.downloader import (
    DownloadProgress,
    InvalidYouTubeURLError,
    VideoDownloadError,
)
from dubflow.pipeline.ingest import ingest_youtube_video
from dubflow.pipeline.metadata import IngestResult, MediaProbeError
from dubflow.pipeline.runner import (
    JobLockError,
    PipelineConfig,
    PipelineProgress,
    PipelineResult,
    derive_youtube_job_id,
    resume_dubbing_pipeline,
    run_dubbing_pipeline,
)
from dubflow.pipeline.speech import process_audio_speech
from dubflow.pipeline.transcriber import (
    DEFAULT_MIN_LANGUAGE_PROBABILITY,
    AudioInputError,
    ModelLoadError,
    SpeechProgress,
    TranscriptionError,
    WhisperConfigError,
    validate_whisper_decoder_options,
)
from dubflow.pipeline.transcription_models import SpeechProcessingResult
from dubflow.pipeline.translator import TranslationError
from dubflow.pipeline.tts import (
    TTSProgress,
    TTSSynthesisError,
    synthesize_from_transcript_json,
)
from dubflow.pipeline.tts_models import TTSInputError, TTSResult
from dubflow.pipeline.sync import (
    SyncError,
    SyncProgress,
    synchronize_from_tts_manifest,
)
from dubflow.pipeline.sync_models import SyncInputError, SyncResult
from dubflow.pipeline.export_models import (
    DurationMismatchError,
    ExportError,
    ExportInputError,
    ExportResult,
)
from dubflow.pipeline.exporter import (
    ExportProgress,
    export_from_sync_report,
)
from dubflow.utils.storage import (
    AtomicWriteError,
    InsufficientDiskSpaceError,
    StorageSafetyError,
)


_STAGE_LABELS: dict[str, str] = {
    "ingest": "Ingest",
    "speech": "Transcribe & Translate",
    "tts": "Text-to-Speech",
    "sync": "Audio Sync",
    "export": "MP4 Export",
}

_PIPELINE_CLI_ERRORS = (
    JobLockError,
    CheckpointNotFoundError,
    CheckpointValidationError,
    CheckpointCorruptedError,
    CheckpointError,
    StorageSafetyError,
    AtomicWriteError,
    InsufficientDiskSpaceError,
    InvalidYouTubeURLError,
    VideoDownloadError,
    AudioExtractionError,
    MediaProbeError,
    AudioInputError,
    ModelLoadError,
    TranscriptionError,
    TranslationError,
    TTSInputError,
    TTSSynthesisError,
    SyncInputError,
    SyncError,
    ExportInputError,
    DurationMismatchError,
    ExportError,
    OSError,
)


def _add_whisper_speech_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared Whisper word-timestamp, decoder, and VAD options."""
    word_ts_group = parser.add_mutually_exclusive_group()
    word_ts_group.add_argument(
        "--word-timestamps",
        action="store_true",
        default=RuntimeSettings.whisper_word_timestamps,
        help="Enable word-level timestamps in transcription output (default: disabled).",
    )
    word_ts_group.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="Disable word-level timestamps (backward-compatible flag; disabled by default).",
    )

    cond_group = parser.add_mutually_exclusive_group()
    cond_group.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        default=RuntimeSettings.whisper_condition_on_previous_text,
        help="Condition Whisper decoding on previous segment text (default: disabled).",
    )
    cond_group.add_argument(
        "--no-condition-on-previous-text",
        action="store_true",
        help="Disable conditioning Whisper decoding on previous text (disabled by default).",
    )

    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=RuntimeSettings.whisper_no_repeat_ngram_size,
        help=f"Prevent repeated n-grams of this size (default: {RuntimeSettings.whisper_no_repeat_ngram_size}).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=RuntimeSettings.whisper_repetition_penalty,
        help=f"Whisper repetition penalty > 0 (default: {RuntimeSettings.whisper_repetition_penalty}).",
    )
    parser.add_argument(
        "--hallucination-silence-threshold",
        type=float,
        default=RuntimeSettings.whisper_hallucination_silence_threshold,
        help="Skip silent periods longer than N seconds when --word-timestamps is enabled (default: None).",
    )
    parser.add_argument(
        "--initial-prompt",
        default=RuntimeSettings.whisper_initial_prompt,
        help="Optional initial prompt string for Whisper decoding (default: unset).",
    )
    parser.add_argument(
        "--vad-parameters",
        default=None,
        help="Optional JSON object of Silero VAD parameters (only valid when VAD is enabled).",
    )


def _parse_vad_parameters_arg(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WhisperConfigError(f"Invalid --vad-parameters JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise WhisperConfigError("--vad-parameters must be a JSON object mapping option names to values.")
    return parsed


def _add_media_binary_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_ffprobe: bool = True,
) -> None:
    """Attach optional ``--ffmpeg-bin`` and ``--ffprobe-bin`` binary overrides."""
    parser.add_argument(
        "--ffmpeg-bin",
        default=None,
        help="Optional explicit path to the ffmpeg executable.",
    )
    if include_ffprobe:
        parser.add_argument(
            "--ffprobe-bin",
            default=None,
            help="Optional explicit path to the ffprobe executable.",
        )


def _add_pipeline_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared ``PipelineConfig`` options to ``dub`` and ``resume`` parsers."""
    parser.add_argument(
        "--model",
        default=RuntimeSettings.whisper_model_size,
        help=f"Faster-Whisper model size (default: {RuntimeSettings.whisper_model_size}).",
    )
    parser.add_argument(
        "--device",
        default=RuntimeSettings.whisper_device,
        help=f"Inference device for Faster-Whisper (default: {RuntimeSettings.whisper_device}).",
    )
    parser.add_argument(
        "--compute-type",
        default=RuntimeSettings.whisper_compute_type,
        help=f"CTranslate2 compute type (default: {RuntimeSettings.whisper_compute_type}).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=RuntimeSettings.whisper_cpu_threads,
        help=f"CPU threads for Faster-Whisper (default: {RuntimeSettings.whisper_cpu_threads}).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=RuntimeSettings.whisper_beam_size,
        help=f"Whisper beam size (default: {RuntimeSettings.whisper_beam_size}).",
    )
    parser.add_argument(
        "--max-chunk-seconds",
        type=int,
        default=RuntimeSettings.max_chunk_seconds,
        help=f"Audio chunk duration in seconds (default: {RuntimeSettings.max_chunk_seconds}).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD filtering during transcription/translation.",
    )
    _add_whisper_speech_arguments(parser)
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Fail if the model is not already cached locally in D:\\DubFlow_Cache.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional explicit source language code (default: auto-detect).",
    )
    parser.add_argument(
        "--min-language-probability",
        type=float,
        default=DEFAULT_MIN_LANGUAGE_PROBABILITY,
        help=f"Minimum probability to lock detected language (default: {DEFAULT_MIN_LANGUAGE_PROBABILITY}).",
    )
    parser.add_argument(
        "--strict-language-detection",
        action="store_true",
        help="Fail instead of falling back if source language cannot be detected reliably.",
    )
    parser.add_argument(
        "--voice",
        default=RuntimeSettings.tts_voice,
        help=f"Edge TTS voice name (default: {RuntimeSettings.tts_voice}).",
    )
    parser.add_argument(
        "--rate",
        default=RuntimeSettings.tts_rate,
        help=f"TTS speaking rate adjustment (default: {RuntimeSettings.tts_rate.replace('%', '%%')}).",
    )
    parser.add_argument(
        "--volume",
        default=RuntimeSettings.tts_volume,
        help=f"TTS speaking volume adjustment (default: {RuntimeSettings.tts_volume.replace('%', '%%')}).",
    )
    parser.add_argument(
        "--pitch",
        default=RuntimeSettings.tts_pitch,
        help=f"TTS speaking pitch adjustment (default: {RuntimeSettings.tts_pitch}).",
    )
    parser.add_argument(
        "--max-tempo",
        type=float,
        default=RuntimeSettings.sync_max_tempo,
        help=f"Maximum pitch-preserving speedup tempo (default: {RuntimeSettings.sync_max_tempo}).",
    )
    parser.add_argument(
        "--no-rubberband",
        action="store_true",
        help="Use FFmpeg atempo instead of librubberband during sync.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration/overwriting of existing outputs.",
    )
    _add_media_binary_arguments(parser)


def _build_pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    """Construct ``PipelineConfig`` from parsed CLI arguments."""
    word_timestamps = bool(args.word_timestamps and not args.no_word_timestamps)
    condition_on_previous_text = bool(
        args.condition_on_previous_text and not args.no_condition_on_previous_text
    )
    vad_parameters = _parse_vad_parameters_arg(args.vad_parameters)
    return PipelineConfig(
        whisper_model_size=args.model,
        whisper_device=args.device,
        whisper_compute_type=args.compute_type,
        whisper_cpu_threads=args.cpu_threads,
        whisper_beam_size=args.beam_size,
        max_chunk_seconds=args.max_chunk_seconds,
        vad_filter=not args.no_vad,
        word_timestamps=word_timestamps,
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
        hallucination_silence_threshold=args.hallucination_silence_threshold,
        initial_prompt=args.initial_prompt,
        vad_parameters=vad_parameters,
        local_files_only=args.local_only,
        source_language=args.language,
        min_language_probability=args.min_language_probability,
        strict_language_detection=args.strict_language_detection,
        tts_voice=args.voice,
        tts_rate=args.rate,
        tts_volume=args.volume,
        tts_pitch=args.pitch,
        sync_max_tempo=args.max_tempo,
        sync_use_rubberband=not args.no_rubberband,
        force=args.force,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dubflow",
        description="DubFlow AI — zero-paid-cost automated video dubbing CLI.",
    )
    parser.add_argument("--version", action="version", version=f"dubflow {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("info", help="Display configured cache paths and tool status.")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Download a YouTube video and extract mono 16 kHz WAV audio.",
    )
    ingest_parser.add_argument("url", help="YouTube video URL to download and extract.")
    _add_media_binary_arguments(ingest_parser)

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe an extracted WAV file and translate speech to English.",
    )
    transcribe_parser.add_argument("audio_path", help="Path to extracted WAV audio file.")
    transcribe_parser.add_argument(
        "--model",
        default=RuntimeSettings.whisper_model_size,
        help="Faster-Whisper model size (default: small).",
    )
    transcribe_parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD filtering during transcription/translation.",
    )
    _add_whisper_speech_arguments(transcribe_parser)
    transcribe_parser.add_argument(
        "--local-only",
        action="store_true",
        help="Fail if the model is not already cached locally in D:\\DubFlow_Cache.",
    )
    _add_media_binary_arguments(transcribe_parser, include_ffprobe=False)

    tts_parser = subparsers.add_parser(
        "tts",
        help="Generate normalized English TTS segment WAVs from a Phase 3 transcript JSON.",
    )
    tts_parser.add_argument("transcript_json", help="Path to Phase 3 .transcript.json file.")
    tts_parser.add_argument(
        "--voice",
        default=RuntimeSettings.tts_voice,
        help=f"Edge TTS voice name (default: {RuntimeSettings.tts_voice}).",
    )
    tts_parser.add_argument(
        "--rate",
        default=RuntimeSettings.tts_rate,
        help=f"Speaking rate adjustment (default: {RuntimeSettings.tts_rate}).",
    )
    tts_parser.add_argument(
        "--volume",
        default=RuntimeSettings.tts_volume,
        help=f"Speaking volume adjustment (default: {RuntimeSettings.tts_volume}).",
    )
    tts_parser.add_argument(
        "--pitch",
        default=RuntimeSettings.tts_pitch,
        help=f"Speaking pitch adjustment (default: {RuntimeSettings.tts_pitch}).",
    )
    tts_parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate segments even if valid cached WAV files already exist.",
    )
    _add_media_binary_arguments(tts_parser)

    sync_parser = subparsers.add_parser(
        "sync",
        help="Synchronize generated TTS segments into a continuous dubbed WAV timeline.",
    )
    sync_parser.add_argument("tts_manifest", help="Path to Phase 4 .tts.json manifest file.")
    sync_parser.add_argument(
        "--transcript",
        default=None,
        help="Optional Phase 3 .transcript.json path for original duration resolution.",
    )
    sync_parser.add_argument(
        "--source-media",
        default=None,
        help="Optional original video or extracted audio path to probe exact duration.",
    )
    sync_parser.add_argument(
        "--max-tempo",
        type=float,
        default=RuntimeSettings.sync_max_tempo,
        help=f"Maximum pitch-preserving speedup tempo (default: {RuntimeSettings.sync_max_tempo}).",
    )
    sync_parser.add_argument(
        "--no-rubberband",
        action="store_true",
        help="Use FFmpeg atempo instead of librubberband.",
    )
    sync_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing synchronized .dubbed.wav and .sync.json if present.",
    )
    _add_media_binary_arguments(sync_parser)

    export_parser = subparsers.add_parser(
        "export",
        help="Mux source video and synchronized dubbed WAV into a final MP4.",
    )
    export_parser.add_argument("sync_report_json", help="Path to Phase 5 .sync.json report file.")
    export_parser.add_argument(
        "--video",
        default=None,
        help="Optional override path to source downloaded video.",
    )
    export_parser.add_argument(
        "--audio",
        default=None,
        help="Optional override path to synchronized dubbed WAV.",
    )
    export_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing exported _dubbed.mp4 and _dubbed.export.json if present.",
    )
    _add_media_binary_arguments(export_parser)

    dub_parser = subparsers.add_parser(
        "dub",
        help="Run the complete 5-stage YouTube dubbing pipeline from a URL.",
    )
    dub_parser.add_argument("url", help="YouTube video URL to dub into English.")
    dub_parser.add_argument(
        "--job-id",
        default=None,
        help="Optional explicit checkpoint job ID (default: derived from URL).",
    )
    dub_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start a fresh non-colliding job instead of resuming an existing checkpoint.",
    )
    _add_pipeline_config_arguments(dub_parser)

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume an interrupted dubbing job by its checkpoint job ID.",
    )
    resume_parser.add_argument("job_id", help="Checkpoint job ID to resume.")
    resume_parser.add_argument(
        "--url",
        default=None,
        help="Optional YouTube URL to cross-check against the stored source identity.",
    )
    _add_pipeline_config_arguments(resume_parser)
    return parser


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d} ({seconds:.2f}s)"
    return f"{minutes:02d}:{secs:02d} ({seconds:.2f}s)"


def _render_ingest_summary(console: Console, result: IngestResult) -> None:
    table = Table(title="DubFlow AI — Ingest Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    table.add_row("Title", result.video.title)
    table.add_row("Source URL", result.video.source_url)
    table.add_row("Video Duration", _format_duration(result.video.duration_seconds))
    table.add_row("Resolution", result.video.resolution or "unknown")
    table.add_row("Original Audio", result.video.original_audio_info or "unknown")
    table.add_row("Downloaded Video", str(result.video.video_path))
    table.add_row("Extracted Audio", str(result.audio.audio_path))
    table.add_row("Audio Duration", _format_duration(result.audio.duration_seconds))
    table.add_row("Audio Sample Rate", f"{result.audio.sample_rate} Hz")
    table.add_row("Audio Channels", str(result.audio.channels))
    table.add_row("Audio Codec", result.audio.codec)
    if result.metadata_path:
        table.add_row("Metadata JSON", str(result.metadata_path))

    console.print(table)


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _run_ingest(
    url: str,
    console: Console,
    err_console: Console,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> int:
    paths = get_cache_paths()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        dl_task = progress.add_task("Downloading video...", total=None, detail="")
        extract_task = progress.add_task(
            "Extracting 16 kHz mono audio...",
            total=100.0,
            start=False,
            detail="",
        )
        extract_started = False

        def on_download(event: DownloadProgress) -> None:
            if event.total_bytes:
                detail = f"{_format_bytes(event.downloaded_bytes)} / {_format_bytes(event.total_bytes)}"
                progress.update(dl_task, total=event.total_bytes, completed=event.downloaded_bytes, detail=detail)
            else:
                progress.update(dl_task, completed=event.downloaded_bytes, detail=_format_bytes(event.downloaded_bytes))
            if event.status == "finished":
                if event.total_bytes:
                    progress.update(dl_task, completed=event.total_bytes)
                progress.update(dl_task, description="Download complete")

        def on_extract(event: ExtractionProgress) -> None:
            nonlocal extract_started
            if not extract_started:
                progress.start_task(extract_task)
                extract_started = True
            detail = (
                f"{event.processed_seconds:.1f}s / {event.total_seconds:.1f}s"
                if event.total_seconds
                else f"{event.processed_seconds:.1f}s"
            )
            if event.percent is not None:
                progress.update(extract_task, completed=event.percent, detail=detail)
            else:
                progress.update(extract_task, detail=detail)

        try:
            result = ingest_youtube_video(
                url=url,
                cache_paths=paths,
                download_progress_callback=on_download,
                extraction_progress_callback=on_extract,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
            )
            if not extract_started:
                progress.start_task(extract_task)
            progress.update(extract_task, completed=100.0, description="Audio extraction complete")
        except (InvalidYouTubeURLError, VideoDownloadError, AudioExtractionError, MediaProbeError, OSError) as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    _render_ingest_summary(console, result)
    return 0


def _render_speech_summary(console: Console, result: SpeechProcessingResult) -> None:
    tr = result.transcription
    tl = result.translation
    lang = tr.language_detection
    prob_str = f" ({lang.language_probability:.2%})" if lang.language_probability is not None else ""

    table = Table(title="DubFlow AI — Transcription & Translation Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")

    table.add_row("Audio Input", str(tr.audio_path))
    table.add_row("Audio Duration", _format_duration(tr.duration_seconds))
    table.add_row("Model / Compute", f"{tr.model_size} ({tr.device}, {tr.compute_type})")
    table.add_row("Detected Language", f"{lang.language}{prob_str}")
    table.add_row("Translation Strategy", tl.strategy)
    table.add_row("Segments", str(len(tr.segments)))
    table.add_row("Transcribe Time", f"{tr.processing_seconds:.2f}s")
    table.add_row("Translate Time", f"{tl.processing_seconds:.2f}s")
    if result.json_path:
        table.add_row("JSON Output", str(result.json_path))
    if result.original_txt_path:
        table.add_row("Original TXT", str(result.original_txt_path))
    if result.english_txt_path:
        table.add_row("English TXT", str(result.english_txt_path))
    if result.original_srt_path:
        table.add_row("Original SRT", str(result.original_srt_path))
    if result.english_srt_path:
        table.add_row("English SRT", str(result.english_srt_path))

    console.print(table)


def _run_transcribe(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    audio_path = Path(args.audio_path)
    if not audio_path.exists() or not audio_path.is_file():
        err_console.print(f"[bold red]Error:[/bold red] Audio file does not exist: {audio_path}")
        return 1

    word_timestamps = bool(args.word_timestamps and not args.no_word_timestamps)
    condition_on_previous_text = bool(
        args.condition_on_previous_text and not args.no_condition_on_previous_text
    )
    try:
        vad_parameters = _parse_vad_parameters_arg(args.vad_parameters)
        validated_decoder = validate_whisper_decoder_options(
            condition_on_previous_text=condition_on_previous_text,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            repetition_penalty=args.repetition_penalty,
            hallucination_silence_threshold=args.hallucination_silence_threshold,
            initial_prompt=args.initial_prompt,
            vad_parameters=vad_parameters,
            word_timestamps=word_timestamps,
            vad_filter=not args.no_vad,
        )
    except WhisperConfigError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    paths = get_cache_paths()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tr_task = progress.add_task("Transcribing speech...", total=100.0, detail="")
        tl_task = progress.add_task("Translating to English...", total=100.0, start=False, detail="")
        tl_started = False

        def on_speech(event: SpeechProgress) -> None:
            nonlocal tl_started
            detail = f"{event.processed_seconds:.1f}s / {event.total_seconds:.1f}s"
            if event.stage == "transcribe":
                progress.update(tr_task, completed=event.percent, detail=detail)
                if event.percent >= 100.0:
                    progress.update(tr_task, description="Transcription complete")
            elif event.stage == "translate":
                if not tl_started:
                    progress.start_task(tl_task)
                    tl_started = True
                progress.update(tl_task, completed=event.percent, detail=detail)
                if event.percent >= 100.0:
                    progress.update(tl_task, description="Translation complete")

        try:
            result = process_audio_speech(
                audio_path=audio_path,
                cache_paths=paths,
                model_size=args.model,
                vad_filter=not args.no_vad,
                word_timestamps=word_timestamps,
                condition_on_previous_text=validated_decoder.condition_on_previous_text,
                no_repeat_ngram_size=validated_decoder.no_repeat_ngram_size,
                repetition_penalty=validated_decoder.repetition_penalty,
                hallucination_silence_threshold=validated_decoder.hallucination_silence_threshold,
                initial_prompt=validated_decoder.initial_prompt,
                vad_parameters=validated_decoder.vad_parameters,
                local_files_only=args.local_only,
                ffmpeg_bin=args.ffmpeg_bin,
                progress_callback=on_speech,
            )
            no_speech = (
                result.translation.strategy == "no_speech_detected"
                or not result.transcription.segments
            )
            if no_speech:
                progress.update(tr_task, completed=100.0, description="No speech detected")
                if not tl_started:
                    progress.start_task(tl_task)
                progress.update(tl_task, completed=100.0, description="Translation skipped (no speech)")
            else:
                progress.update(tr_task, completed=100.0, description="Transcription complete")
                if not tl_started:
                    progress.start_task(tl_task)
                progress.update(tl_task, completed=100.0, description="Translation complete")
        except (AudioInputError, ModelLoadError, TranscriptionError, TranslationError, OSError) as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    if result.translation.strategy == "no_speech_detected" or not result.transcription.segments:
        console.print(
            "[bold yellow]Warning:[/bold yellow] No spoken speech segments were detected "
            "(audio may be silent, instrumental, or filtered by VAD)."
        )

    _render_speech_summary(console, result)
    return 0


def _render_tts_summary(console: Console, result: TTSResult) -> None:
    table = Table(title="DubFlow AI — Text-to-Speech Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")

    if result.transcript_path:
        table.add_row("Transcript JSON", str(result.transcript_path))
    table.add_row("Voice", result.voice)
    table.add_row("Output Format", f"{result.codec}, {result.sample_rate} Hz, {result.channels} ch")
    table.add_row("Total Segments", str(len(result.segments)))
    table.add_row("Generated", str(result.generated_count))
    table.add_row("Cached", str(result.cached_count))
    table.add_row("Skipped (Empty)", str(result.skipped_count))
    table.add_row("Failed", str(result.failed_count))
    table.add_row("Total TTS Audio", _format_duration(result.total_audio_duration_seconds))
    table.add_row("Processing Time", f"{result.processing_seconds:.2f}s")
    table.add_row("Output Directory", str(result.output_dir))
    table.add_row("Manifest JSON", str(result.manifest_path))

    console.print(table)


def _run_tts(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    transcript_path = Path(args.transcript_json)
    if not transcript_path.exists() or not transcript_path.is_file():
        err_console.print(f"[bold red]Error:[/bold red] Transcript JSON file does not exist: {transcript_path}")
        return 1

    paths = get_cache_paths()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tts_task = progress.add_task("Synthesizing English TTS...", total=100.0, detail="")

        def on_tts(event: TTSProgress) -> None:
            detail = f"seg {event.segment_index} ({event.completed_count}/{event.total_segments}: {event.status})"
            progress.update(tts_task, completed=event.percent, detail=detail)
            if event.completed_count >= event.total_segments:
                progress.update(tts_task, description="TTS processing complete")

        try:
            result = synthesize_from_transcript_json(
                transcript_json_path=transcript_path,
                cache_paths=paths,
                voice=args.voice,
                rate=args.rate,
                volume=args.volume,
                pitch=args.pitch,
                force=args.force,
                ffmpeg_bin=args.ffmpeg_bin,
                ffprobe_bin=args.ffprobe_bin,
                progress_callback=on_tts,
            )
            progress.update(tts_task, completed=100.0, description="TTS processing complete")
        except TTSSynthesisError as exc:
            if exc.result is not None:
                _render_tts_summary(console, exc.result)
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1
        except (TTSInputError, OSError) as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    _render_tts_summary(console, result)
    return 0


def _render_sync_summary(console: Console, result: SyncResult) -> None:
    table = Table(title="DubFlow AI — Audio Synchronization Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")

    table.add_row("Status", result.status)
    table.add_row("Audio Format", f"{result.codec}, {result.sample_rate} Hz, {result.channels} ch")
    table.add_row("Original Duration", _format_duration(result.original_duration_seconds))
    table.add_row("Assembled Duration", _format_duration(result.assembled_duration_seconds))
    table.add_row("Tail Overflow", f"{result.tail_overflow_seconds:.3f}s")
    table.add_row("Naturally Placed", str(result.naturally_placed_count))
    table.add_row("Time-Stretched", str(result.time_stretched_count))
    table.add_row("Tempo-Capped", str(result.tempo_capped_count))
    table.add_row("Shifted", str(result.shifted_count))
    table.add_row("Skipped (Empty)", str(result.skipped_empty_count))
    table.add_row("Failed", str(result.failed_count))
    table.add_row("Processing Time", f"{result.processing_seconds:.2f}s")
    table.add_row("Dubbed Audio", str(result.output_audio_path))
    table.add_row("Sync Report JSON", str(result.report_path))

    console.print(table)


def _run_sync(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    manifest_path = Path(args.tts_manifest)
    if not manifest_path.exists() or not manifest_path.is_file():
        err_console.print(f"[bold red]Error:[/bold red] TTS manifest JSON does not exist: {manifest_path}")
        return 1

    transcript_path = Path(args.transcript) if args.transcript else None
    source_media_path = Path(args.source_media) if args.source_media else None
    paths = get_cache_paths()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        sync_task = progress.add_task("Synchronizing dubbed audio...", total=100.0, detail="")

        def on_sync(event: SyncProgress) -> None:
            detail = f"seg {event.segment_index} ({event.completed_count}/{event.total_segments}: {event.action})"
            progress.update(sync_task, completed=event.percent, detail=detail)

        try:
            result = synchronize_from_tts_manifest(
                tts_manifest_path=manifest_path,
                transcript_path=transcript_path,
                source_media_path=source_media_path,
                cache_paths=paths,
                max_tempo=args.max_tempo,
                use_rubberband=not args.no_rubberband,
                force=args.force,
                ffmpeg_bin=args.ffmpeg_bin,
                ffprobe_bin=args.ffprobe_bin,
                progress_callback=on_sync,
            )
            if result.status == "ok":
                progress.update(sync_task, completed=100.0, description="Synchronization complete")
            else:
                progress.update(
                    sync_task,
                    completed=100.0,
                    description="Synchronization finished with timing warnings",
                )
        except (SyncInputError, SyncError, OSError) as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    for warning in result.warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {warning}")

    _render_sync_summary(console, result)
    return 0


def _render_export_summary(console: Console, result: ExportResult) -> None:
    val = result.validation
    table = Table(title="DubFlow AI — Final Video Export Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")

    table.add_row("Video Mode", result.video_mode)
    table.add_row("Fallback Used", "yes" if result.fallback_used else "no")
    if result.fallback_reason:
        table.add_row("Fallback Reason", result.fallback_reason)
    table.add_row("Source Duration", _format_duration(val.original_container_duration_seconds))
    table.add_row("Dubbed WAV Duration", _format_duration(val.dubbed_audio_duration_seconds))
    table.add_row("Final MP4 Duration", _format_duration(val.final_mp4_duration_seconds))
    table.add_row("Video Stream", f"{val.video_codec}, {val.video_resolution}, {val.video_fps} fps")
    table.add_row("Audio Stream", f"{val.audio_codec}, {val.audio_sample_rate} Hz, {val.audio_channels} ch")
    table.add_row("Streams (V/A)", f"{val.video_stream_count} video / {val.audio_stream_count} audio")
    table.add_row("Start Times (V/A)", f"{val.video_start_time:.3f}s / {val.audio_start_time:.3f}s")
    table.add_row("File Size", _format_bytes(val.file_size_bytes))
    table.add_row("Processing Time", f"{result.processing_seconds:.2f}s")
    table.add_row("Exported Video", str(result.output_video_path))
    table.add_row("Export Report JSON", str(result.export_report_path))

    console.print(table)


def _run_export(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    sync_report_path = Path(args.sync_report_json)
    if not sync_report_path.exists() or not sync_report_path.is_file():
        err_console.print(f"[bold red]Error:[/bold red] Sync report JSON does not exist: {sync_report_path}")
        return 1

    video_path = Path(args.video) if args.video else None
    audio_path = Path(args.audio) if args.audio else None
    paths = get_cache_paths()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        export_task = progress.add_task("Exporting dubbed MP4...", total=100.0, detail="")

        def on_export(event: ExportProgress) -> None:
            detail = f"{event.video_mode}: {event.processed_seconds:.1f}s / {event.total_seconds:.1f}s"
            progress.update(export_task, completed=event.percent, detail=detail)

        try:
            result = export_from_sync_report(
                sync_report_path=sync_report_path,
                video_path=video_path,
                audio_path=audio_path,
                cache_paths=paths,
                force=args.force,
                ffmpeg_bin=args.ffmpeg_bin,
                ffprobe_bin=args.ffprobe_bin,
                progress_callback=on_export,
            )
            progress.update(export_task, completed=100.0, description="MP4 export complete")
        except (ExportInputError, DurationMismatchError, ExportError, OSError) as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    if result.fallback_used and result.fallback_reason:
        console.print(f"[bold yellow]Warning:[/bold yellow] {result.fallback_reason}")

    _render_export_summary(console, result)
    return 0


def _format_pipeline_detail(event: PipelineProgress) -> str:
    detail_event = event.detail_event
    stage_pct = f"{event.stage_percent:.0f}%"
    if isinstance(detail_event, DownloadProgress):
        if detail_event.total_bytes:
            return (
                f"{stage_pct} | "
                f"{_format_bytes(detail_event.downloaded_bytes)} / {_format_bytes(detail_event.total_bytes)}"
            )
        return f"{stage_pct} | {_format_bytes(detail_event.downloaded_bytes)}"
    if isinstance(detail_event, (ExtractionProgress, ExportProgress)):
        if detail_event.total_seconds:
            return f"{stage_pct} | {detail_event.processed_seconds:.1f}s / {detail_event.total_seconds:.1f}s"
        return f"{stage_pct} | {detail_event.processed_seconds:.1f}s"
    if isinstance(detail_event, SpeechProgress):
        return (
            f"{stage_pct} | {detail_event.stage} "
            f"{detail_event.completed_chunks}/{detail_event.total_chunks}"
        )
    if isinstance(detail_event, TTSProgress):
        return (
            f"{stage_pct} | seg {detail_event.segment_index} "
            f"({detail_event.completed_count}/{detail_event.total_segments}: {detail_event.status})"
        )
    if isinstance(detail_event, SyncProgress):
        return (
            f"{stage_pct} | seg {detail_event.segment_index} "
            f"({detail_event.completed_count}/{detail_event.total_segments}: {detail_event.action})"
        )
    if event.stage_status == "cached":
        return f"{stage_pct} | cached"
    if event.message:
        return f"{stage_pct} | {event.message}"
    return stage_pct


def _render_pipeline_summary(console: Console, result: PipelineResult) -> None:
    lang = result.speech_result.transcription.language_detection
    prob_str = f" ({lang.language_probability:.2%})" if lang.language_probability is not None else ""

    table = Table(title="DubFlow AI — Unified Pipeline Summary", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")

    table.add_row("Job ID", result.job_id)
    table.add_row("Source URL", result.source_url)
    table.add_row("Status", result.status)
    table.add_row("Reused Stages", ", ".join(result.reused_stages) if result.reused_stages else "none")
    table.add_row("Executed Stages", ", ".join(result.executed_stages) if result.executed_stages else "none")
    table.add_row("Detected Language", f"{lang.language}{prob_str}")
    if result.speech_result.json_path:
        table.add_row("Transcript JSON", str(result.speech_result.json_path))
    table.add_row("TTS Manifest JSON", str(result.tts_result.manifest_path))
    table.add_row("Dubbed WAV", str(result.sync_result.output_audio_path))
    table.add_row("Sync Report JSON", str(result.sync_result.report_path))
    table.add_row("Exported MP4", str(result.output_video_path))
    table.add_row("Export Report JSON", str(result.export_report_path))
    table.add_row("Checkpoint JSON", str(result.checkpoint_path))
    table.add_row("Processing Time", f"{result.processing_seconds:.2f}s")

    console.print(table)


def _execute_pipeline_cli(
    *,
    console: Console,
    err_console: Console,
    initial_description: str,
    known_job_id: str | None,
    runner_call: object,
) -> int:
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}[/dim]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        pipeline_task = progress.add_task(initial_description, total=100.0, detail="")

        def on_progress(event: PipelineProgress) -> None:
            label = _STAGE_LABELS.get(event.stage, event.stage)
            detail = _format_pipeline_detail(event)
            if event.stage_status == "failed":
                progress.update(
                    pipeline_task,
                    description=f"[bold red][{event.stage_index}/{event.total_stages}] {label} failed",
                    detail=detail,
                )
                return
            # Hold below 100% until runner cleanly returns a validated PipelineResult.
            bounded_overall = min(99.0, max(0.0, event.overall_percent))
            progress.update(
                pipeline_task,
                completed=bounded_overall,
                description=f"[{event.stage_index}/{event.total_stages}] {label}",
                detail=detail,
            )

        try:
            result: PipelineResult = runner_call(on_progress)  # type: ignore[operator]
            progress.update(
                pipeline_task,
                completed=100.0,
                description="DubFlow AI pipeline complete",
                detail="100% | validated export",
            )
        except _PIPELINE_CLI_ERRORS as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            if (
                known_job_id is not None
                and not isinstance(
                    exc,
                    (
                        JobLockError,
                        InvalidYouTubeURLError,
                        CheckpointNotFoundError,
                        CheckpointValidationError,
                        CheckpointCorruptedError,
                    ),
                )
            ):
                err_console.print(f"[yellow]To resume safely:[/yellow] dubflow resume {known_job_id}")
            return 1

    if result.speech_result.translation.strategy == "no_speech_detected" or not result.speech_result.transcription.segments:
        console.print(
            "[bold yellow]Warning:[/bold yellow] No spoken speech segments were detected "
            "(audio may be silent, instrumental, or filtered by VAD)."
        )
    for warning in result.sync_result.warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {warning}")
    if result.export_result.fallback_used and result.export_result.fallback_reason:
        console.print(f"[bold yellow]Warning:[/bold yellow] {result.export_result.fallback_reason}")

    _render_pipeline_summary(console, result)
    return 0


def _run_dub(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    paths = get_cache_paths()
    try:
        cfg = _build_pipeline_config(args)
    except WhisperConfigError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    known_job_id: str | None = args.job_id
    if known_job_id is None and not args.no_resume:
        try:
            known_job_id = derive_youtube_job_id(args.url)
        except InvalidYouTubeURLError:
            known_job_id = None

    return _execute_pipeline_cli(
        console=console,
        err_console=err_console,
        initial_description="Running DubFlow AI pipeline...",
        known_job_id=known_job_id,
        runner_call=lambda on_progress: run_dubbing_pipeline(
            args.url,
            cache_paths=paths,
            config=cfg,
            job_id=args.job_id,
            resume=not args.no_resume,
            progress_callback=on_progress,
        ),
    )


def _run_resume(args: argparse.Namespace, console: Console, err_console: Console) -> int:
    paths = get_cache_paths()
    try:
        cfg = _build_pipeline_config(args)
    except WhisperConfigError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    return _execute_pipeline_cli(
        console=console,
        err_console=err_console,
        initial_description=f"Resuming job {args.job_id}...",
        known_job_id=args.job_id,
        runner_call=lambda on_progress: resume_dubbing_pipeline(
            args.job_id,
            cache_paths=paths,
            config=cfg,
            source_url=args.url,
            progress_callback=on_progress,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the DubFlow AI CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()
    err_console = Console(stderr=True)

    if args.command == "info":
        paths = get_cache_paths()
        paths.configure_process_env(overwrite=False)
        console.print(f"DubFlow AI v{__version__}")
        console.print(f"Python: {platform.python_version()} ({sys.executable})")
        console.print(f"Cache root: {paths.root}")
        console.print(f"Transcripts: {paths.transcripts}")
        console.print(f"HF cache: {paths.huggingface_models}")
        console.print(f"TTS cache: {paths.audio / 'tts'} (edge-tts: {RuntimeSettings.tts_voice})")
        console.print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT FOUND'}")
        console.print(f"ffprobe: {shutil.which('ffprobe') or 'NOT FOUND'}")
        return 0

    if args.command == "ingest":
        return _run_ingest(
            args.url,
            console=console,
            err_console=err_console,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=args.ffprobe_bin,
        )

    if args.command == "transcribe":
        return _run_transcribe(args, console=console, err_console=err_console)

    if args.command == "tts":
        return _run_tts(args, console=console, err_console=err_console)

    if args.command == "sync":
        return _run_sync(args, console=console, err_console=err_console)

    if args.command == "export":
        return _run_export(args, console=console, err_console=err_console)

    if args.command == "dub":
        return _run_dub(args, console=console, err_console=err_console)

    if args.command == "resume":
        return _run_resume(args, console=console, err_console=err_console)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
