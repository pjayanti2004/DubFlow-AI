"""CPU INT8 speech transcription engine with chunked streaming for long audio."""

from __future__ import annotations

import inspect
import json
import logging
import math
import subprocess
import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions

from dubflow.config import CachePaths, RuntimeSettings, get_cache_paths
from dubflow.pipeline.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCorruptedError,
    CheckpointValidationError,
    ChunkCheckpoint,
    SourceIdentity,
    build_source_identity,
    compute_config_fingerprint,
    derive_stable_job_id,
    protected_cache_dirs,
    validate_job_id,
    verify_source_identity,
)
from dubflow.pipeline.metadata import MediaProbeError, resolve_binary
from dubflow.pipeline.transcription_models import (
    LanguageDetectionResult,
    TranscriptionResult,
    TranscriptSegment,
    WordTimestamp,
)
from dubflow.utils.storage import atomic_write_json, ensure_within_directory

WHISPER_SAMPLE_RATE = 16_000
# Matches faster-whisper's default language_detection_threshold=0.5 so silent/music chunks
# with near-random probabilities (e.g. 0.36) are not prematurely locked across long audio.
DEFAULT_MIN_LANGUAGE_PROBABILITY = 0.50

logger = logging.getLogger(__name__)


class AudioInputError(ValueError):
    """Raised when input audio is missing, empty, corrupted, or unsupported."""


class ModelLoadError(RuntimeError):
    """Raised when the Faster-Whisper model cannot be loaded."""


class TranscriptionError(RuntimeError):
    """Raised when speech transcription fails on an audio file or chunk."""


class WhisperConfigError(TranscriptionError, ValueError):
    """Raised when Whisper decoder or VAD options are invalid or unsupported."""


@dataclass(frozen=True)
class WhisperDecoderOptions:
    """Validated Whisper decoder and VAD options."""

    condition_on_previous_text: bool = RuntimeSettings.whisper_condition_on_previous_text
    no_repeat_ngram_size: int = RuntimeSettings.whisper_no_repeat_ngram_size
    repetition_penalty: float = RuntimeSettings.whisper_repetition_penalty
    hallucination_silence_threshold: float | None = RuntimeSettings.whisper_hallucination_silence_threshold
    initial_prompt: str | None = RuntimeSettings.whisper_initial_prompt
    vad_parameters: dict[str, Any] | None = None


_SUPPORTED_VAD_OPTION_KEYS: frozenset[str] = frozenset(inspect.signature(VadOptions).parameters.keys())


def _normalize_vad_parameters(
    vad_parameters: Mapping[str, Any] | VadOptions | None,
    *,
    vad_filter: bool,
) -> dict[str, Any] | None:
    if vad_parameters is None:
        return None
    if not vad_filter:
        raise WhisperConfigError("vad_parameters cannot be configured when vad_filter=False.")
    if isinstance(vad_parameters, VadOptions):
        raw_map: dict[str, Any] = asdict(vad_parameters)
    elif isinstance(vad_parameters, Mapping):
        raw_map = {}
        for key, value in vad_parameters.items():
            if not isinstance(key, str):
                raise WhisperConfigError(f"vad_parameters keys must be strings, got {type(key).__name__}.")
            raw_map[key] = value
    else:
        raise WhisperConfigError(
            f"vad_parameters must be a mapping, VadOptions, or None, got {type(vad_parameters).__name__}."
        )

    unknown = sorted(set(raw_map.keys()) - _SUPPORTED_VAD_OPTION_KEYS)
    if unknown:
        raise WhisperConfigError(
            f"Unsupported vad_parameters key(s): {', '.join(unknown)}. "
            f"Supported keys: {', '.join(sorted(_SUPPORTED_VAD_OPTION_KEYS))}."
        )
    try:
        VadOptions(**raw_map)
    except (TypeError, ValueError) as exc:
        raise WhisperConfigError(f"Invalid vad_parameters values: {exc}") from exc
    return {k: raw_map[k] for k in sorted(raw_map)}


def validate_whisper_decoder_options(
    *,
    condition_on_previous_text: bool = RuntimeSettings.whisper_condition_on_previous_text,
    no_repeat_ngram_size: int = RuntimeSettings.whisper_no_repeat_ngram_size,
    repetition_penalty: float = RuntimeSettings.whisper_repetition_penalty,
    hallucination_silence_threshold: float | None = RuntimeSettings.whisper_hallucination_silence_threshold,
    initial_prompt: str | None = RuntimeSettings.whisper_initial_prompt,
    vad_parameters: Mapping[str, Any] | VadOptions | None = RuntimeSettings.whisper_vad_parameters,
    word_timestamps: bool | None = None,
    vad_filter: bool = True,
) -> WhisperDecoderOptions:
    """Validate and normalize Faster-Whisper decoder and VAD configuration options."""
    if not isinstance(condition_on_previous_text, bool):
        raise WhisperConfigError(
            f"condition_on_previous_text must be a bool, got {type(condition_on_previous_text).__name__}."
        )
    if isinstance(no_repeat_ngram_size, bool) or not isinstance(no_repeat_ngram_size, int) or no_repeat_ngram_size < 0:
        raise WhisperConfigError(f"no_repeat_ngram_size must be a non-negative integer, got {no_repeat_ngram_size!r}.")
    if (
        isinstance(repetition_penalty, bool)
        or not isinstance(repetition_penalty, (int, float))
        or not math.isfinite(float(repetition_penalty))
        or float(repetition_penalty) <= 0.0
    ):
        raise WhisperConfigError(f"repetition_penalty must be a finite number > 0, got {repetition_penalty!r}.")

    normalized_hst: float | None = None
    if hallucination_silence_threshold is not None:
        if (
            isinstance(hallucination_silence_threshold, bool)
            or not isinstance(hallucination_silence_threshold, (int, float))
            or not math.isfinite(float(hallucination_silence_threshold))
            or float(hallucination_silence_threshold) <= 0.0
        ):
            raise WhisperConfigError(
                "hallucination_silence_threshold must be a finite positive number or None, "
                f"got {hallucination_silence_threshold!r}."
            )
        if word_timestamps is False:
            raise WhisperConfigError(
                "hallucination_silence_threshold requires word_timestamps=True in faster-whisper."
            )
        normalized_hst = float(hallucination_silence_threshold)

    normalized_prompt: str | None = None
    if initial_prompt is not None:
        if not isinstance(initial_prompt, str):
            raise WhisperConfigError(f"initial_prompt must be a string or None, got {type(initial_prompt).__name__}.")
        stripped = initial_prompt.strip()
        normalized_prompt = stripped if stripped else None

    normalized_vad = _normalize_vad_parameters(vad_parameters, vad_filter=vad_filter)
    return WhisperDecoderOptions(
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=int(no_repeat_ngram_size),
        repetition_penalty=float(repetition_penalty),
        hallucination_silence_threshold=normalized_hst,
        initial_prompt=normalized_prompt,
        vad_parameters=normalized_vad,
    )


@dataclass(frozen=True)
class AudioStreamSummary:
    """Header-level metadata inspected without decoding full audio into RAM."""

    audio_path: Path
    sample_rate: int
    channels: int
    frames: int
    duration_seconds: float


@dataclass(frozen=True)
class AudioChunk:
    """Bounded mono float32 audio slice ready for Faster-Whisper."""

    index: int
    total_chunks_estimate: int
    offset_seconds: float
    duration_seconds: float
    samples: np.ndarray


@dataclass(frozen=True)
class SpeechProgress:
    """Progress snapshot emitted during transcription or translation."""

    stage: str
    chunk_index: int
    total_chunks: int
    processed_seconds: float
    total_seconds: float
    percent: float
    completed_chunks: int = 0
    cached_chunk: bool = False
    segments_in_chunk: int = 0


SpeechProgressCallback = Callable[[SpeechProgress], None]


def validate_audio_input(audio_path: Path) -> AudioStreamSummary:
    """Validate audio file existence and readable non-empty stream header."""
    if not audio_path.exists() or not audio_path.is_file():
        raise AudioInputError(f"Audio file does not exist: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise AudioInputError(f"Audio file is empty (0 bytes): {audio_path}")

    try:
        with sf.SoundFile(str(audio_path), mode="r") as snd:
            frames = int(snd.frames)
            sample_rate = int(snd.samplerate)
            channels = int(snd.channels)
    except Exception as exc:  # noqa: BLE001
        raise AudioInputError(
            f"Unsupported or corrupted audio file '{audio_path.name}': {exc}"
        ) from exc

    if frames <= 0 or sample_rate <= 0 or channels <= 0:
        raise AudioInputError(f"Audio file contains no playable samples: {audio_path.name}")

    duration = frames / float(sample_rate)
    return AudioStreamSummary(
        audio_path=audio_path,
        sample_rate=sample_rate,
        channels=channels,
        frames=frames,
        duration_seconds=duration,
    )


def prepare_whisper_wav(
    audio_path: Path,
    temp_dir: Path,
    ffmpeg_bin: str | None = None,
) -> tuple[Path, bool, AudioStreamSummary]:
    """Ensure audio is 16 kHz mono WAV via streaming FFmpeg if needed.

    Returns ``(usable_wav_path, created_temp_file, stream_summary)``.
    """
    summary = validate_audio_input(audio_path)
    if summary.sample_rate == WHISPER_SAMPLE_RATE and summary.channels == 1:
        return audio_path, False, summary

    try:
        ffmpeg_exec = resolve_binary("ffmpeg", ffmpeg_bin)
    except MediaProbeError as exc:
        raise AudioInputError(str(exc)) from exc

    temp_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = temp_dir / f"{audio_path.stem}_norm16k.wav"
    if normalized_path.exists():
        normalized_path.unlink()

    cmd = [
        ffmpeg_exec,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(audio_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(WHISPER_SAMPLE_RATE),
        "-ac",
        "1",
        "-f",
        "wav",
        "-loglevel",
        "error",
        str(normalized_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not normalized_path.exists():
        if normalized_path.exists():
            normalized_path.unlink()
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise AudioInputError(f"Failed to normalize audio to 16 kHz mono WAV: {detail}")

    norm_summary = validate_audio_input(normalized_path)
    return normalized_path, True, norm_summary


def _find_quiet_split_frame(
    snd: sf.SoundFile,
    window_start_frame: int,
    window_end_frame: int,
    sample_rate: int,
) -> int:
    """Locate the lowest-RMS 0.25s block center inside ``[window_start_frame, window_end_frame]``."""
    block_frames = max(1, int(0.25 * sample_rate))
    if window_end_frame - window_start_frame <= block_frames:
        return window_end_frame

    snd.seek(window_start_frame)
    cursor = window_start_frame
    best_rms = float("inf")
    best_split = window_end_frame

    while cursor < window_end_frame:
        to_read = min(block_frames, window_end_frame - cursor)
        block = snd.read(frames=to_read, dtype="float32", always_2d=False)
        if len(block) == 0:
            break
        rms = float(np.sqrt(np.mean(np.square(block))))
        if rms < best_rms:
            best_rms = rms
            best_split = cursor + (len(block) // 2)
        cursor += len(block)

    return max(window_start_frame + 1, min(best_split, window_end_frame))


def iter_audio_chunks(
    audio_path: Path,
    max_chunk_seconds: int = 600,
    search_window_seconds: float = 15.0,
) -> Iterator[AudioChunk]:
    """Yield bounded float32 mono chunks from a WAV file without loading it wholly into RAM."""
    if max_chunk_seconds <= 0:
        raise ValueError("max_chunk_seconds must be positive.")

    summary = validate_audio_input(audio_path)
    sr = summary.sample_rate
    total_frames = summary.frames
    max_chunk_frames = max_chunk_seconds * sr
    search_frames = min(int(search_window_seconds * sr), max_chunk_frames // 2)
    est_chunks = max(1, math.ceil(total_frames / max_chunk_frames))

    with sf.SoundFile(str(audio_path), mode="r") as snd:
        start_frame = 0
        chunk_idx = 0
        while start_frame < total_frames:
            target_end = min(total_frames, start_frame + max_chunk_frames)
            if target_end < total_frames and search_frames > 0:
                window_start = max(start_frame + (max_chunk_frames // 2), target_end - search_frames)
                end_frame = _find_quiet_split_frame(snd, window_start, target_end, sr)
            else:
                end_frame = target_end

            frames_to_read = end_frame - start_frame
            snd.seek(start_frame)
            samples = snd.read(frames=frames_to_read, dtype="float32", always_2d=False)
            if isinstance(samples, np.ndarray) and samples.ndim > 1:
                samples = np.mean(samples, axis=1, dtype=np.float32)

            yield AudioChunk(
                index=chunk_idx,
                total_chunks_estimate=est_chunks,
                offset_seconds=start_frame / float(sr),
                duration_seconds=len(samples) / float(sr),
                samples=np.asarray(samples, dtype=np.float32),
            )
            chunk_idx += 1
            start_frame = end_frame


class WhisperEngine:
    """Reusable Faster-Whisper model holder configured for CPU INT8 execution."""

    def __init__(
        self,
        model_size: str = RuntimeSettings.whisper_model_size,
        cache_paths: CachePaths | None = None,
        device: str = RuntimeSettings.whisper_device,
        compute_type: str = RuntimeSettings.whisper_compute_type,
        cpu_threads: int = RuntimeSettings.whisper_cpu_threads,
        local_files_only: bool = False,
        model_factory: Callable[..., Any] | None = None,
        condition_on_previous_text: bool = RuntimeSettings.whisper_condition_on_previous_text,
        no_repeat_ngram_size: int = RuntimeSettings.whisper_no_repeat_ngram_size,
        repetition_penalty: float = RuntimeSettings.whisper_repetition_penalty,
        hallucination_silence_threshold: float | None = RuntimeSettings.whisper_hallucination_silence_threshold,
        initial_prompt: str | None = RuntimeSettings.whisper_initial_prompt,
        vad_parameters: Mapping[str, Any] | VadOptions | None = RuntimeSettings.whisper_vad_parameters,
    ) -> None:
        validated = validate_whisper_decoder_options(
            condition_on_previous_text=condition_on_previous_text,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            hallucination_silence_threshold=hallucination_silence_threshold,
            initial_prompt=initial_prompt,
            vad_parameters=vad_parameters,
            word_timestamps=None,
            vad_filter=True,
        )
        self.model_size = model_size
        self.cache_paths = cache_paths or get_cache_paths()
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.local_files_only = local_files_only
        self.condition_on_previous_text = validated.condition_on_previous_text
        self.no_repeat_ngram_size = validated.no_repeat_ngram_size
        self.repetition_penalty = validated.repetition_penalty
        self.hallucination_silence_threshold = validated.hallucination_silence_threshold
        self.initial_prompt = validated.initial_prompt
        self.vad_parameters = validated.vad_parameters
        self._model_factory = model_factory or WhisperModel
        self._model: Any | None = None

    def load_model(self) -> Any:
        """Load the WhisperModel once into memory and reuse it across calls."""
        if self._model is not None:
            return self._model

        self.cache_paths.ensure_dirs()
        self.cache_paths.configure_process_env(overwrite=True)

        try:
            self._model = self._model_factory(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(self.cache_paths.huggingface_models),
                local_files_only=self.local_files_only,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Failed to load Faster-Whisper model '{self.model_size}' "
                f"(device={self.device}, compute_type={self.compute_type}): {exc}"
            ) from exc

        return self._model

    def transcribe_chunk(
        self,
        samples: np.ndarray,
        *,
        task: str,
        language: str | None = None,
        beam_size: int = RuntimeSettings.whisper_beam_size,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        condition_on_previous_text: bool | None = None,
        no_repeat_ngram_size: int | None = None,
        repetition_penalty: float | None = None,
        hallucination_silence_threshold: float | None = None,
        initial_prompt: str | None = None,
        vad_parameters: Mapping[str, Any] | VadOptions | None = None,
    ) -> tuple[list[Any], Any]:
        """Run Faster-Whisper on one in-memory audio chunk and materialize segments."""
        validated = validate_whisper_decoder_options(
            condition_on_previous_text=(
                self.condition_on_previous_text
                if condition_on_previous_text is None
                else condition_on_previous_text
            ),
            no_repeat_ngram_size=(
                self.no_repeat_ngram_size if no_repeat_ngram_size is None else no_repeat_ngram_size
            ),
            repetition_penalty=self.repetition_penalty if repetition_penalty is None else repetition_penalty,
            hallucination_silence_threshold=(
                None
                if (hallucination_silence_threshold is None and task == "translate" and word_timestamps is False)
                else (
                    self.hallucination_silence_threshold
                    if hallucination_silence_threshold is None
                    else hallucination_silence_threshold
                )
            ),
            initial_prompt=self.initial_prompt if initial_prompt is None else initial_prompt,
            vad_parameters=self.vad_parameters if vad_parameters is None else vad_parameters,
            word_timestamps=word_timestamps,
            vad_filter=vad_filter,
        )
        model = self.load_model()
        transcribe_kwargs = _build_compatible_model_kwargs(
            model,
            language=language,
            task=task,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            decoder_options=validated,
        )
        segments_iter, info = model.transcribe(samples, **transcribe_kwargs)
        return list(segments_iter), info


def _build_compatible_model_kwargs(
    model: Any,
    *,
    language: str | None,
    task: str,
    beam_size: int,
    vad_filter: bool,
    word_timestamps: bool,
    decoder_options: WhisperDecoderOptions,
) -> dict[str, Any]:
    """Build Faster-Whisper transcribe kwargs while verifying API compatibility."""
    kwargs: dict[str, Any] = {
        "language": language,
        "task": task,
        "beam_size": beam_size,
        "vad_filter": vad_filter,
        "word_timestamps": word_timestamps,
    }
    requested_decoder: dict[str, Any] = {
        "condition_on_previous_text": decoder_options.condition_on_previous_text,
        "no_repeat_ngram_size": decoder_options.no_repeat_ngram_size,
        "repetition_penalty": decoder_options.repetition_penalty,
    }
    if decoder_options.hallucination_silence_threshold is not None and word_timestamps:
        requested_decoder["hallucination_silence_threshold"] = decoder_options.hallucination_silence_threshold
    if decoder_options.initial_prompt is not None:
        requested_decoder["initial_prompt"] = decoder_options.initial_prompt
    if decoder_options.vad_parameters is not None:
        requested_decoder["vad_parameters"] = dict(decoder_options.vad_parameters)

    transcribe_fn = getattr(model, "transcribe", None)
    if transcribe_fn is None:
        raise WhisperConfigError("Loaded Faster-Whisper model object has no 'transcribe' method.")

    sig = inspect.signature(transcribe_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    supported_names = set(sig.parameters.keys())
    if not has_var_kw:
        unsupported = sorted(key for key in requested_decoder if key not in supported_names)
        if unsupported:
            raise WhisperConfigError(
                "Installed faster-whisper model.transcribe() API does not support parameter(s): "
                + ", ".join(unsupported)
            )

    kwargs.update(requested_decoder)
    return kwargs


def _call_engine_transcribe_chunk(
    engine: Any,
    samples: np.ndarray,
    *,
    task: str,
    language: str | None,
    beam_size: int,
    vad_filter: bool,
    word_timestamps: bool,
    decoder_options: WhisperDecoderOptions,
) -> tuple[list[Any], Any]:
    """Call engine.transcribe_chunk while preserving compatibility with minimal fake engines."""
    fn = engine.transcribe_chunk
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    supported = set(sig.parameters.keys())

    optional_kwargs: dict[str, Any] = {
        "condition_on_previous_text": decoder_options.condition_on_previous_text,
        "no_repeat_ngram_size": decoder_options.no_repeat_ngram_size,
        "repetition_penalty": decoder_options.repetition_penalty,
    }
    if word_timestamps and decoder_options.hallucination_silence_threshold is not None:
        optional_kwargs["hallucination_silence_threshold"] = decoder_options.hallucination_silence_threshold
    if decoder_options.initial_prompt is not None:
        optional_kwargs["initial_prompt"] = decoder_options.initial_prompt
    if decoder_options.vad_parameters is not None:
        optional_kwargs["vad_parameters"] = dict(decoder_options.vad_parameters)

    defaults_map: dict[str, Any] = {
        "condition_on_previous_text": RuntimeSettings.whisper_condition_on_previous_text,
        "no_repeat_ngram_size": RuntimeSettings.whisper_no_repeat_ngram_size,
        "repetition_penalty": RuntimeSettings.whisper_repetition_penalty,
        "hallucination_silence_threshold": RuntimeSettings.whisper_hallucination_silence_threshold,
        "initial_prompt": RuntimeSettings.whisper_initial_prompt,
        "vad_parameters": RuntimeSettings.whisper_vad_parameters,
    }

    forwarded: dict[str, Any] = {}
    for key, value in optional_kwargs.items():
        if has_var_kw or key in supported:
            forwarded[key] = value
        elif value != defaults_map[key]:
            raise WhisperConfigError(
                f"Engine {type(engine).__name__}.transcribe_chunk() does not accept non-default '{key}'."
            )

    return fn(
        samples,
        task=task,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        **forwarded,
    )


def _convert_words(raw_words: Any, offset_seconds: float) -> list[WordTimestamp] | None:
    if not raw_words:
        return None
    converted: list[WordTimestamp] = []
    for item in raw_words:
        prob = getattr(item, "probability", None)
        converted.append(
            WordTimestamp(
                start=round(offset_seconds + float(item.start), 3),
                end=round(offset_seconds + float(item.end), 3),
                word=str(item.word),
                probability=round(float(prob), 4) if prob is not None else None,
            )
        )
    return converted


def _optional_float(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _serialize_transcript_segment(seg: TranscriptSegment) -> dict[str, Any]:
    return asdict(seg)


def _deserialize_transcript_segment(raw: dict[str, Any], *, index: int) -> TranscriptSegment:
    try:
        raw_words = raw.get("words")
        words: list[WordTimestamp] | None = None
        if raw_words is not None:
            words = [
                WordTimestamp(
                    start=float(w["start"]),
                    end=float(w["end"]),
                    word=str(w["word"]),
                    probability=float(w["probability"]) if w.get("probability") is not None else None,
                )
                for w in raw_words
            ]
        start = float(raw["start"])
        end = float(raw["end"])
        if end < start:
            raise CheckpointCorruptedError(f"Invalid checkpoint segment timestamps ({start} > {end}).")
        return TranscriptSegment(
            index=index,
            start=start,
            end=end,
            original_text=str(raw["original_text"]),
            english_text=str(raw.get("english_text", "")),
            words=words,
            avg_logprob=float(raw["avg_logprob"]) if raw.get("avg_logprob") is not None else None,
            no_speech_prob=float(raw["no_speech_prob"]) if raw.get("no_speech_prob") is not None else None,
            compression_ratio=(
                float(raw["compression_ratio"]) if raw.get("compression_ratio") is not None else None
            ),
            temperature=float(raw["temperature"]) if raw.get("temperature") is not None else None,
            translation_status=str(raw.get("translation_status", "pending")),
        )
    except CheckpointCorruptedError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointCorruptedError(f"Malformed segment in transcription checkpoint: {exc}") from exc


def _resolve_checkpoint_job_id(chunk_checkpoint_dir: Path, audio_path: Path, job_id: str | None) -> str:
    if job_id is not None:
        return validate_job_id(job_id)
    try:
        return validate_job_id(chunk_checkpoint_dir.name)
    except CheckpointValidationError:
        return derive_stable_job_id(str(audio_path), prefix="transcribe")


def _resolve_engine_decoder_options(
    engine: Any,
    *,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    hallucination_silence_threshold: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
    word_timestamps: bool | None = None,
    vad_filter: bool = True,
    inherit_hallucination_threshold: bool = True,
) -> WhisperDecoderOptions:
    return validate_whisper_decoder_options(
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
            (
                getattr(
                    engine,
                    "hallucination_silence_threshold",
                    RuntimeSettings.whisper_hallucination_silence_threshold,
                )
                if inherit_hallucination_threshold
                else None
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


def _build_transcribe_fingerprint(
    engine: WhisperEngine,
    *,
    vad_filter: bool,
    word_timestamps: bool,
    beam_size: int,
    explicit_language: str | None,
    min_language_probability: float,
    strict_language_detection: bool,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    hallucination_silence_threshold: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
) -> str:
    decoded = _resolve_engine_decoder_options(
        engine,
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        hallucination_silence_threshold=hallucination_silence_threshold,
        initial_prompt=initial_prompt,
        vad_parameters=vad_parameters,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
    )
    return compute_config_fingerprint(
        model_name=engine.model_size,
        device=engine.device,
        compute_type=engine.compute_type,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        beam_size=beam_size,
        source_language=explicit_language,
        target_language="en",
        extra={
            "stage": "transcribe",
            "min_language_probability": round(float(min_language_probability), 6),
            "strict_language_detection": bool(strict_language_detection),
            "condition_on_previous_text": decoded.condition_on_previous_text,
            "no_repeat_ngram_size": decoded.no_repeat_ngram_size,
            "repetition_penalty": round(float(decoded.repetition_penalty), 6),
            "hallucination_silence_threshold": (
                round(float(decoded.hallucination_silence_threshold), 6)
                if word_timestamps and decoded.hallucination_silence_threshold is not None
                else None
            ),
            "initial_prompt": decoded.initial_prompt,
            "vad_parameters": decoded.vad_parameters,
        },
    )


def _load_valid_transcribe_chunk(
    cp_path: Path,
    *,
    chunk_checkpoint_dir: Path,
    chunk: AudioChunk,
    expected_job_id: str,
    expected_source: SourceIdentity,
    expected_fingerprint: str,
) -> ChunkCheckpoint | None:
    if not cp_path.exists():
        return None
    try:
        ensure_within_directory(cp_path, chunk_checkpoint_dir)
        data = json.loads(cp_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        cp = ChunkCheckpoint.from_dict(data)
        if cp.status != "completed" or cp.stage != "transcribe":
            return None
        if cp.job_id != expected_job_id or cp.chunk_index != chunk.index:
            return None
        verify_source_identity(expected_source, cp.source_identity)
        if cp.config_fingerprint != expected_fingerprint:
            return None
        chunk_end = chunk.offset_seconds + chunk.duration_seconds
        if abs(cp.start_seconds - chunk.offset_seconds) > 0.05 or abs(cp.end_seconds - chunk_end) > 0.05:
            return None
        return cp
    except Exception:  # noqa: BLE001
        return None


def _retranscribe_chunk_slice(
    audio_path: Path,
    *,
    offset_seconds: float,
    duration_seconds: float,
    engine: WhisperEngine,
    locked_language: str,
    beam_size: int,
    vad_filter: bool,
    word_timestamps: bool,
    decoder_options: WhisperDecoderOptions | None = None,
) -> list[Any]:
    with sf.SoundFile(str(audio_path), mode="r") as snd:
        sr = int(snd.samplerate)
        start_frame = int(round(offset_seconds * sr))
        frame_count = int(round(duration_seconds * sr))
        snd.seek(start_frame)
        samples = snd.read(frames=frame_count, dtype="float32", always_2d=False)
        if isinstance(samples, np.ndarray) and samples.ndim > 1:
            samples = np.mean(samples, axis=1, dtype=np.float32)
    resolved_decoder = decoder_options or _resolve_engine_decoder_options(
        engine,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
    )
    raw_segments, _ = _call_engine_transcribe_chunk(
        engine,
        np.asarray(samples, dtype=np.float32),
        task="transcribe",
        language=locked_language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        decoder_options=resolved_decoder,
    )
    return raw_segments


def transcribe_audio_chunks(
    chunks: list[AudioChunk] | Iterator[AudioChunk],
    audio_path: Path,
    total_duration_seconds: float,
    engine: WhisperEngine,
    *,
    vad_filter: bool = True,
    word_timestamps: bool = RuntimeSettings.whisper_word_timestamps,
    beam_size: int = RuntimeSettings.whisper_beam_size,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    hallucination_silence_threshold: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
    language: str | None = None,
    min_language_probability: float = DEFAULT_MIN_LANGUAGE_PROBABILITY,
    strict_language_detection: bool = False,
    chunk_checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    source_identity: SourceIdentity | None = None,
    config_fingerprint: str | None = None,
    progress_callback: SpeechProgressCallback | None = None,
) -> TranscriptionResult:
    """Transcribe ordered audio chunks using a reusable ``WhisperEngine``."""
    started = time.perf_counter()
    decoder_options = _resolve_engine_decoder_options(
        engine,
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        hallucination_silence_threshold=hallucination_silence_threshold,
        initial_prompt=initial_prompt,
        vad_parameters=vad_parameters,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
    )
    segments: list[TranscriptSegment] = []
    explicit_language = language.strip().lower() if isinstance(language, str) and language.strip() else None
    locked_language: str | None = explicit_language
    language_detection: LanguageDetectionResult | None = (
        LanguageDetectionResult(language=explicit_language, language_probability=None)
        if explicit_language is not None
        else None
    )
    best_candidate: tuple[tuple[int, float], LanguageDetectionResult] | None = None
    ambiguous_chunks: list[tuple[int, float, float, str, int, int]] = []
    processed_seconds = 0.0
    completed_chunks = 0

    resolved_job_id: str | None = None
    resolved_source: SourceIdentity | None = None
    resolved_fingerprint: str | None = None
    protected_dirs = protected_cache_dirs(engine.cache_paths)

    if chunk_checkpoint_dir is not None:
        chunk_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        resolved_job_id = _resolve_checkpoint_job_id(chunk_checkpoint_dir, audio_path, job_id)
        resolved_source = source_identity or build_source_identity(
            str(audio_path),
            source_type="audio_file",
            file_path=audio_path,
            include_sha256=True,
        )
        resolved_fingerprint = config_fingerprint or _build_transcribe_fingerprint(
            engine,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
            explicit_language=explicit_language,
            min_language_probability=min_language_probability,
            strict_language_detection=strict_language_detection,
            condition_on_previous_text=decoder_options.condition_on_previous_text,
            no_repeat_ngram_size=decoder_options.no_repeat_ngram_size,
            repetition_penalty=decoder_options.repetition_penalty,
            hallucination_silence_threshold=decoder_options.hallucination_silence_threshold,
            initial_prompt=decoder_options.initial_prompt,
            vad_parameters=decoder_options.vad_parameters,
        )

    for chunk in chunks:
        cp_path: Path | None = None
        loaded_cp: ChunkCheckpoint | None = None
        if chunk_checkpoint_dir is not None and resolved_job_id and resolved_source and resolved_fingerprint:
            cp_path = ensure_within_directory(
                chunk_checkpoint_dir / f"transcribe_chunk_{chunk.index:04d}.json",
                chunk_checkpoint_dir,
            )
            loaded_cp = _load_valid_transcribe_chunk(
                cp_path,
                chunk_checkpoint_dir=chunk_checkpoint_dir,
                chunk=chunk,
                expected_job_id=resolved_job_id,
                expected_source=resolved_source,
                expected_fingerprint=resolved_fingerprint,
            )

        if loaded_cp is not None:
            chunk_segments: list[TranscriptSegment] = []
            try:
                for raw_seg in loaded_cp.segments:
                    chunk_segments.append(
                        _deserialize_transcript_segment(raw_seg, index=len(segments) + len(chunk_segments))
                    )
            except CheckpointCorruptedError:
                loaded_cp = None

        if loaded_cp is not None:
            segments.extend(chunk_segments)
            if language_detection is None and loaded_cp.detected_language:
                cp_lang = loaded_cp.detected_language
                cp_prob = loaded_cp.language_probability
                candidate = LanguageDetectionResult(
                    language=cp_lang,
                    language_probability=cp_prob,
                    all_language_probs=None,
                )
                score = (1 if chunk_segments else 0, cp_prob if cp_prob is not None else -1.0)
                if best_candidate is None or score > best_candidate[0]:
                    best_candidate = (score, candidate)
                if chunk_segments and cp_prob is not None and cp_prob >= min_language_probability:
                    language_detection = candidate
                    locked_language = cp_lang

            completed_chunks += 1
            processed_seconds += chunk.duration_seconds
            if progress_callback is not None:
                total = max(total_duration_seconds, processed_seconds, 0.001)
                progress_callback(
                    SpeechProgress(
                        stage="transcribe",
                        chunk_index=chunk.index,
                        total_chunks=max(chunk.total_chunks_estimate, completed_chunks),
                        processed_seconds=processed_seconds,
                        total_seconds=total_duration_seconds,
                        percent=min(100.0, (processed_seconds / total) * 100.0),
                        completed_chunks=completed_chunks,
                        cached_chunk=True,
                        segments_in_chunk=len(chunk_segments),
                    )
                )
            continue

        try:
            raw_segments, info = _call_engine_transcribe_chunk(
                engine,
                chunk.samples,
                task="transcribe",
                language=locked_language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
                decoder_options=decoder_options,
            )
        except (ModelLoadError, WhisperConfigError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(
                f"Transcription failed on chunk {chunk.index} "
                f"(offset {chunk.offset_seconds:.2f}s): {exc}"
            ) from exc

        chunk_segments = []
        for raw_seg in raw_segments:
            text = str(getattr(raw_seg, "text", "") or "").strip()
            if not text:
                continue
            seg_start = round(chunk.offset_seconds + float(raw_seg.start), 3)
            seg_end = round(chunk.offset_seconds + float(raw_seg.end), 3)
            if seg_end < seg_start:
                raise TranscriptionError(
                    f"Invalid segment timestamps ({seg_start} > {seg_end}) in chunk {chunk.index}."
                )
            chunk_segments.append(
                TranscriptSegment(
                    index=len(segments) + len(chunk_segments),
                    start=seg_start,
                    end=seg_end,
                    original_text=text,
                    english_text="",
                    words=_convert_words(getattr(raw_seg, "words", None), chunk.offset_seconds),
                    avg_logprob=_optional_float(getattr(raw_seg, "avg_logprob", None)),
                    no_speech_prob=_optional_float(getattr(raw_seg, "no_speech_prob", None)),
                    compression_ratio=_optional_float(getattr(raw_seg, "compression_ratio", None)),
                    temperature=_optional_float(getattr(raw_seg, "temperature", None)),
                    translation_status="pending",
                )
            )

        chunk_lang: str | None = locked_language
        chunk_lang_prob: float | None = None
        if language_detection is None:
            detected_lang = str(getattr(info, "language", "") or "").strip()
            if not detected_lang:
                raise TranscriptionError("Whisper failed to detect a source language.")
            lang_prob = _optional_float(getattr(info, "language_probability", None))
            all_probs_raw = getattr(info, "all_language_probs", None)
            all_probs = (
                [(str(code), round(float(prob), 4)) for code, prob in all_probs_raw[:5]]
                if all_probs_raw
                else None
            )
            candidate = LanguageDetectionResult(
                language=detected_lang,
                language_probability=lang_prob,
                all_language_probs=all_probs,
            )
            chunk_lang = detected_lang
            chunk_lang_prob = lang_prob
            score = (1 if chunk_segments else 0, lang_prob if lang_prob is not None else -1.0)
            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, candidate)

            has_reliable_speech = (
                bool(chunk_segments)
                and lang_prob is not None
                and lang_prob >= min_language_probability
            )
            if has_reliable_speech:
                language_detection = candidate
                locked_language = detected_lang

                # If earlier speech chunks used a different tentative low-confidence language,
                # re-transcribe only those chunks using the reliably locked language.
                if ambiguous_chunks and audio_path.exists():
                    slice_delta = 0
                    for amb_idx, amb_off, amb_dur, amb_lang, seg_start_pos, seg_end_pos in ambiguous_chunks:
                        adj_start = seg_start_pos + slice_delta
                        adj_end = seg_end_pos + slice_delta
                        if amb_lang != locked_language:
                            re_raw = _retranscribe_chunk_slice(
                                audio_path,
                                offset_seconds=amb_off,
                                duration_seconds=amb_dur,
                                engine=engine,
                                locked_language=locked_language,
                                beam_size=beam_size,
                                vad_filter=vad_filter,
                                word_timestamps=word_timestamps,
                                decoder_options=decoder_options,
                            )
                            re_segs: list[TranscriptSegment] = []
                            for rs in re_raw:
                                rtext = str(getattr(rs, "text", "") or "").strip()
                                if not rtext:
                                    continue
                                r_start = round(amb_off + float(rs.start), 3)
                                r_end = round(amb_off + float(rs.end), 3)
                                re_segs.append(
                                    TranscriptSegment(
                                        index=0,
                                        start=r_start,
                                        end=r_end,
                                        original_text=rtext,
                                        english_text="",
                                        words=_convert_words(getattr(rs, "words", None), amb_off),
                                        avg_logprob=_optional_float(getattr(rs, "avg_logprob", None)),
                                        no_speech_prob=_optional_float(getattr(rs, "no_speech_prob", None)),
                                        compression_ratio=_optional_float(getattr(rs, "compression_ratio", None)),
                                        temperature=_optional_float(getattr(rs, "temperature", None)),
                                        translation_status="pending",
                                    )
                                )
                            segments[adj_start:adj_end] = re_segs
                            slice_delta += len(re_segs) - (adj_end - adj_start)
                            if (
                                chunk_checkpoint_dir is not None
                                and resolved_job_id
                                and resolved_source
                                and resolved_fingerprint
                            ):
                                amb_cp_path = ensure_within_directory(
                                    chunk_checkpoint_dir / f"transcribe_chunk_{amb_idx:04d}.json",
                                    chunk_checkpoint_dir,
                                )
                                amb_cp = ChunkCheckpoint(
                                    schema_version=CHECKPOINT_SCHEMA_VERSION,
                                    job_id=resolved_job_id,
                                    stage="transcribe",
                                    chunk_index=amb_idx,
                                    start_seconds=round(amb_off, 3),
                                    end_seconds=round(amb_off + amb_dur, 3),
                                    status="completed",
                                    model_name=engine.model_size,
                                    config_fingerprint=resolved_fingerprint,
                                    source_identity=resolved_source,
                                    detected_language=locked_language,
                                    language_probability=lang_prob,
                                    target_language="en",
                                    segments=[_serialize_transcript_segment(s) for s in re_segs],
                                )
                                atomic_write_json(
                                    amb_cp_path,
                                    amb_cp.to_dict(),
                                    protected_dirs=protected_dirs,
                                )
                    ambiguous_chunks.clear()
                    for re_i, seg_obj in enumerate(segments):
                        if seg_obj.index != re_i:
                            segments[re_i] = TranscriptSegment(
                                index=re_i,
                                start=seg_obj.start,
                                end=seg_obj.end,
                                original_text=seg_obj.original_text,
                                english_text=seg_obj.english_text,
                                words=seg_obj.words,
                                avg_logprob=seg_obj.avg_logprob,
                                no_speech_prob=seg_obj.no_speech_prob,
                                compression_ratio=seg_obj.compression_ratio,
                                temperature=seg_obj.temperature,
                                translation_status=seg_obj.translation_status,
                            )
                    # Re-index current chunk_segments to follow re-built segments list cleanly.
                    base_idx = len(segments)
                    chunk_segments = [
                        TranscriptSegment(
                            index=base_idx + offset_i,
                            start=s.start,
                            end=s.end,
                            original_text=s.original_text,
                            english_text=s.english_text,
                            words=s.words,
                            avg_logprob=s.avg_logprob,
                            no_speech_prob=s.no_speech_prob,
                            compression_ratio=s.compression_ratio,
                            temperature=s.temperature,
                            translation_status=s.translation_status,
                        )
                        for offset_i, s in enumerate(chunk_segments)
                    ]
            elif chunk_segments:
                ambiguous_chunks.append(
                    (
                        chunk.index,
                        chunk.offset_seconds,
                        chunk.duration_seconds,
                        detected_lang,
                        len(segments),
                        len(segments) + len(chunk_segments),
                    )
                )

        segments.extend(chunk_segments)

        if (
            cp_path is not None
            and resolved_job_id
            and resolved_source
            and resolved_fingerprint
            and (locked_language is not None or not chunk_segments)
        ):
            cp = ChunkCheckpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION,
                job_id=resolved_job_id,
                stage="transcribe",
                chunk_index=chunk.index,
                start_seconds=round(chunk.offset_seconds, 3),
                end_seconds=round(chunk.offset_seconds + chunk.duration_seconds, 3),
                status="completed",
                model_name=engine.model_size,
                config_fingerprint=resolved_fingerprint,
                source_identity=resolved_source,
                detected_language=chunk_lang,
                language_probability=chunk_lang_prob,
                target_language="en",
                segments=[_serialize_transcript_segment(s) for s in chunk_segments],
            )
            atomic_write_json(cp_path, cp.to_dict(), protected_dirs=protected_dirs)

        completed_chunks += 1
        processed_seconds += chunk.duration_seconds
        if progress_callback is not None:
            total = max(total_duration_seconds, processed_seconds, 0.001)
            progress_callback(
                SpeechProgress(
                    stage="transcribe",
                    chunk_index=chunk.index,
                    total_chunks=max(chunk.total_chunks_estimate, completed_chunks),
                    processed_seconds=processed_seconds,
                    total_seconds=total_duration_seconds,
                    percent=min(100.0, (processed_seconds / total) * 100.0),
                    completed_chunks=completed_chunks,
                    cached_chunk=False,
                    segments_in_chunk=len(chunk_segments),
                )
            )

    if language_detection is None:
        if best_candidate is None:
            raise TranscriptionError("Audio yielded no processable chunks during transcription.")
        language_detection = best_candidate[1]
        if segments and (
            language_detection.language_probability is None
            or language_detection.language_probability < min_language_probability
        ):
            if language_detection.language_probability is None:
                msg = (
                    f"Low-confidence language detection ('{language_detection.language}' with "
                    f"unavailable probability < {min_language_probability:.2%} threshold). "
                    "Specify source language explicitly if transcription is inaccurate."
                )
            else:
                msg = (
                    f"Low-confidence language detection ('{language_detection.language}' at "
                    f"{language_detection.language_probability:.2%} < {min_language_probability:.2%} threshold). "
                    "Specify source language explicitly if transcription is inaccurate."
                )
            if strict_language_detection:
                raise TranscriptionError(msg)
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    elapsed = round(time.perf_counter() - started, 3)
    return TranscriptionResult(
        audio_path=audio_path,
        duration_seconds=round(total_duration_seconds, 3),
        model_size=engine.model_size,
        device=engine.device,
        compute_type=engine.compute_type,
        language_detection=language_detection,
        segments=segments,
        processing_seconds=elapsed,
        vad_enabled=vad_filter,
    )
