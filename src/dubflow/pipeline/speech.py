"""Phase 3 orchestrator: streaming transcription, English translation, and exports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from faster_whisper.vad import VadOptions

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.checkpoint import build_source_identity
from dubflow.pipeline.transcriber import (
    DEFAULT_MIN_LANGUAGE_PROBABILITY,
    SpeechProgressCallback,
    WhisperEngine,
    iter_audio_chunks,
    prepare_whisper_wav,
    transcribe_audio_chunks,
    validate_whisper_decoder_options,
)
from dubflow.pipeline.transcription_models import (
    SpeechProcessingResult,
    save_speech_outputs,
    speech_output_protected_dirs,
)
from dubflow.pipeline.translator import translate_audio_chunks


def process_audio_speech(
    audio_path: Path,
    cache_paths: CachePaths | None = None,
    *,
    model_size: str = RuntimeSettings.whisper_model_size,
    device: str = RuntimeSettings.whisper_device,
    compute_type: str = RuntimeSettings.whisper_compute_type,
    cpu_threads: int = RuntimeSettings.whisper_cpu_threads,
    beam_size: int = RuntimeSettings.whisper_beam_size,
    max_chunk_seconds: int = RuntimeSettings.max_chunk_seconds,
    vad_filter: bool = True,
    word_timestamps: bool = RuntimeSettings.whisper_word_timestamps,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    hallucination_silence_threshold: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
    local_files_only: bool = False,
    language: str | None = None,
    min_language_probability: float = DEFAULT_MIN_LANGUAGE_PROBABILITY,
    strict_language_detection: bool = False,
    chunk_checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    engine: WhisperEngine | None = None,
    ffmpeg_bin: str | None = None,
    progress_callback: SpeechProgressCallback | None = None,
) -> SpeechProcessingResult:
    """Transcribe and translate an extracted WAV file and save JSON/TXT/SRT artifacts."""
    decoder_options = validate_whisper_decoder_options(
        condition_on_previous_text=(
            getattr(engine, "condition_on_previous_text", RuntimeSettings.whisper_condition_on_previous_text)
            if condition_on_previous_text is None
            else condition_on_previous_text
        ),
        no_repeat_ngram_size=(
            getattr(engine, "no_repeat_ngram_size", RuntimeSettings.whisper_no_repeat_ngram_size)
            if no_repeat_ngram_size is None
            else no_repeat_ngram_size
        ),
        repetition_penalty=(
            getattr(engine, "repetition_penalty", RuntimeSettings.whisper_repetition_penalty)
            if repetition_penalty is None
            else repetition_penalty
        ),
        hallucination_silence_threshold=(
            getattr(
                engine,
                "hallucination_silence_threshold",
                RuntimeSettings.whisper_hallucination_silence_threshold,
            )
            if hallucination_silence_threshold is None
            else hallucination_silence_threshold
        ),
        initial_prompt=(
            getattr(engine, "initial_prompt", RuntimeSettings.whisper_initial_prompt)
            if initial_prompt is None
            else initial_prompt
        ),
        vad_parameters=(
            getattr(engine, "vad_parameters", RuntimeSettings.whisper_vad_parameters)
            if vad_parameters is None
            else vad_parameters
        ),
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
    )

    paths = cache_paths or get_cache_paths()
    paths.ensure_dirs()
    paths.configure_process_env(overwrite=True)

    usable_wav, created_temp, summary = prepare_whisper_wav(
        audio_path,
        temp_dir=paths.temp,
        ffmpeg_bin=ffmpeg_bin,
    )
    whisper_engine = engine or WhisperEngine(
        model_size=model_size,
        cache_paths=paths,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        local_files_only=local_files_only,
        condition_on_previous_text=decoder_options.condition_on_previous_text,
        no_repeat_ngram_size=decoder_options.no_repeat_ngram_size,
        repetition_penalty=decoder_options.repetition_penalty,
        hallucination_silence_threshold=decoder_options.hallucination_silence_threshold,
        initial_prompt=decoder_options.initial_prompt,
        vad_parameters=decoder_options.vad_parameters,
    )

    shared_source = (
        build_source_identity(
            str(audio_path),
            source_type="audio_file",
            file_path=audio_path,
            include_sha256=True,
        )
        if chunk_checkpoint_dir is not None
        else None
    )

    try:
        transcription = transcribe_audio_chunks(
            iter_audio_chunks(usable_wav, max_chunk_seconds=max_chunk_seconds),
            audio_path=audio_path,
            total_duration_seconds=summary.duration_seconds,
            engine=whisper_engine,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
            condition_on_previous_text=decoder_options.condition_on_previous_text,
            no_repeat_ngram_size=decoder_options.no_repeat_ngram_size,
            repetition_penalty=decoder_options.repetition_penalty,
            hallucination_silence_threshold=decoder_options.hallucination_silence_threshold,
            initial_prompt=decoder_options.initial_prompt,
            vad_parameters=decoder_options.vad_parameters,
            language=language,
            min_language_probability=min_language_probability,
            strict_language_detection=strict_language_detection,
            chunk_checkpoint_dir=chunk_checkpoint_dir,
            job_id=job_id,
            source_identity=shared_source,
            progress_callback=progress_callback,
        )

        aligned_segments, translation = translate_audio_chunks(
            iter_audio_chunks(usable_wav, max_chunk_seconds=max_chunk_seconds),
            transcription=transcription,
            engine=whisper_engine,
            vad_filter=vad_filter,
            beam_size=beam_size,
            condition_on_previous_text=decoder_options.condition_on_previous_text,
            no_repeat_ngram_size=decoder_options.no_repeat_ngram_size,
            repetition_penalty=decoder_options.repetition_penalty,
            initial_prompt=decoder_options.initial_prompt,
            vad_parameters=decoder_options.vad_parameters,
            chunk_checkpoint_dir=chunk_checkpoint_dir,
            job_id=job_id,
            source_identity=shared_source,
            progress_callback=progress_callback,
        )
    finally:
        if created_temp and usable_wav.exists():
            usable_wav.unlink()

    final_transcription = replace(transcription, segments=aligned_segments)
    combined = SpeechProcessingResult(
        transcription=final_transcription,
        translation=translation,
    )
    return save_speech_outputs(
        combined,
        output_dir=paths.transcripts,
        base_stem=audio_path.stem,
        protected_dirs=speech_output_protected_dirs(paths),
    )
