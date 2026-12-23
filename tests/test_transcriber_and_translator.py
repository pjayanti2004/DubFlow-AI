"""Mocked unit tests for transcription, translation, and chunked long-audio streaming."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from dubflow.config import CachePaths
from dubflow.pipeline.speech import process_audio_speech
from dubflow.pipeline.transcriber import (
    AudioInputError,
    ModelLoadError,
    TranscriptionError,
    WhisperEngine,
    iter_audio_chunks,
    transcribe_audio_chunks,
    validate_audio_input,
)
from dubflow.pipeline.translator import (
    TranslationError,
    align_translations_to_segments,
    ensure_translation_supported,
    translate_audio_chunks,
)


@dataclass
class FakeWord:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class FakeSegment:
    start: float
    end: float
    text: str
    words: list[FakeWord] | None = None
    avg_logprob: float | None = -0.2
    no_speech_prob: float | None = 0.01
    compression_ratio: float | None = 1.1
    temperature: float | None = 0.0


@dataclass
class FakeInfo:
    language: str
    language_probability: float
    all_language_probs: list[tuple[str, float]] | None = None


def _write_wav(path: Path, seconds: float, sample_rate: int = 16000, quiet_at: float | None = None) -> None:
    total_frames = int(seconds * sample_rate)
    t = np.linspace(0, seconds, total_frames, endpoint=False, dtype=np.float32)
    samples = 0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    if quiet_at is not None:
        center = int(quiet_at * sample_rate)
        half = int(0.5 * sample_rate)
        samples[max(0, center - half) : min(total_frames, center + half)] = 0.0
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")


def test_validate_audio_input_rejects_missing_empty_and_corrupt(tmp_path: Path) -> None:
    with pytest.raises(AudioInputError, match="does not exist"):
        validate_audio_input(tmp_path / "missing.wav")

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioInputError, match="empty"):
        validate_audio_input(empty)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not-a-valid-wav-header")
    with pytest.raises(AudioInputError, match="Unsupported or corrupted"):
        validate_audio_input(corrupt)


def test_whisper_engine_reuses_single_loaded_model_and_sets_d_cache(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    factory_calls: list[dict[str, Any]] = []

    class FakeModel:
        def transcribe(self, samples, **kwargs):
            return iter([FakeSegment(start=0.0, end=1.0, text="Hello")]), FakeInfo("en", 0.99)

    def fake_factory(model_size: str, **kwargs: Any) -> FakeModel:
        factory_calls.append({"model_size": model_size, **kwargs})
        return FakeModel()

    engine = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        local_files_only=True,
        model_factory=fake_factory,
    )

    m1 = engine.load_model()
    m2 = engine.load_model()
    assert m1 is m2
    assert len(factory_calls) == 1
    assert factory_calls[0]["model_size"] == "small"
    assert factory_calls[0]["device"] == "cpu"
    assert factory_calls[0]["compute_type"] == "int8"
    assert factory_calls[0]["download_root"] == str(paths.huggingface_models)
    assert factory_calls[0]["local_files_only"] is True


def test_whisper_engine_wraps_load_failure(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")

    def failing_factory(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Model snapshot not found locally")

    engine = WhisperEngine(cache_paths=paths, local_files_only=True, model_factory=failing_factory)
    with pytest.raises(ModelLoadError, match="Failed to load Faster-Whisper model"):
        engine.load_model()


def test_chunked_long_audio_streaming_offsets_and_single_model_load(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "long_simulated.wav"
    # Simulate a multi-chunk recording (12s split into ~5s chunks) with quiet gap near 4.5s.
    _write_wav(wav_path, seconds=12.0, quiet_at=4.5)

    chunks = list(iter_audio_chunks(wav_path, max_chunk_seconds=5, search_window_seconds=2.0))
    assert len(chunks) >= 3
    assert chunks[0].offset_seconds == 0.0
    assert sum(len(c.samples) for c in chunks) == 12 * 16000
    assert all(c.offset_seconds < chunks[i + 1].offset_seconds for i, c in enumerate(chunks[:-1]))

    factory_count = 0
    seen_tasks: list[tuple[str, str | None]] = []

    class FakeModel:
        def transcribe(self, samples, **kwargs):
            seen_tasks.append((kwargs["task"], kwargs.get("language")))
            if kwargs["task"] == "transcribe":
                return (
                    iter(
                        [
                            FakeSegment(
                                start=0.2,
                                end=1.4,
                                text="Bonjour",
                                words=[FakeWord(start=0.2, end=0.9, word="Bonjour", probability=0.91)],
                            )
                        ]
                    ),
                    FakeInfo(language="fr", language_probability=0.97, all_language_probs=[("fr", 0.97)]),
                )
            return (
                iter([FakeSegment(start=0.2, end=1.4, text="Hello")]),
                FakeInfo(language="fr", language_probability=0.97),
            )

    def fake_factory(*args: Any, **kwargs: Any) -> FakeModel:
        nonlocal factory_count
        factory_count += 1
        return FakeModel()

    engine = WhisperEngine(cache_paths=paths, model_factory=fake_factory)
    result = process_audio_speech(
        wav_path,
        cache_paths=paths,
        max_chunk_seconds=5,
        engine=engine,
    )

    # Model loaded exactly once across all transcribe + translate chunk calls.
    assert factory_count == 1
    assert result.transcription.language_detection.language == "fr"
    assert result.transcription.language_detection.language_probability == pytest.approx(0.97)
    assert len(result.transcription.segments) == len(chunks)
    # Segments remain strictly ordered with increasing offset timestamps.
    starts = [s.start for s in result.transcription.segments]
    assert starts == sorted(starts)
    assert starts[1] > starts[0]
    assert all(s.english_text == "Hello" for s in result.transcription.segments)
    assert result.json_path and result.json_path.exists()
    # First chunk auto-detects language (None), subsequent chunks lock detected language ("fr").
    assert seen_tasks[0] == ("transcribe", None)
    assert seen_tasks[1] == ("transcribe", "fr")


def test_transcription_failure_raises_without_silent_skip(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    wav_path = tmp_path / "clip.wav"
    _write_wav(wav_path, seconds=2.0)

    class BrokenModel:
        def transcribe(self, samples, **kwargs):
            raise RuntimeError("CTranslate2 execution failure")

    engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: BrokenModel())
    with pytest.raises(TranscriptionError, match="Transcription failed on chunk 0"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=10),
            audio_path=wav_path,
            total_duration_seconds=2.0,
            engine=engine,
        )


def test_translation_rejects_english_only_model_and_empty_output(tmp_path: Path) -> None:
    with pytest.raises(TranslationError, match="does not reliably support"):
        ensure_translation_supported("small.en")
    with pytest.raises(TranslationError, match="does not reliably support"):
        ensure_translation_supported("large-v3-turbo")

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    wav_path = tmp_path / "spanish.wav"
    _write_wav(wav_path, seconds=2.0)

    class EmptyTranslateModel:
        def transcribe(self, samples, **kwargs):
            if kwargs["task"] == "transcribe":
                return iter([FakeSegment(start=0.0, end=1.5, text="Hola amigo")]), FakeInfo("es", 0.96)
            return iter([]), FakeInfo("es", 0.96)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: EmptyTranslateModel())
    transcription = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        audio_path=wav_path,
        total_duration_seconds=2.0,
        engine=engine,
    )
    with pytest.raises(TranslationError, match="empty output"):
        translate_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=10),
            transcription=transcription,
            engine=engine,
        )


def test_align_translations_marks_unaligned_empty_honestly() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    orig = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="Uno"),
        TranscriptSegment(index=1, start=10.0, end=12.0, original_text="Dos"),
    ]
    trans = [TranslationSegment(index=0, start=0.1, end=1.9, text="One")]
    aligned = align_translations_to_segments(orig, trans)
    assert aligned[0].english_text == "One"
    assert aligned[0].translation_status == "ok"
    assert aligned[1].english_text == ""
    assert aligned[1].translation_status == "unaligned_empty"


def test_translate_audio_chunks_returns_no_speech_detected_when_empty(tmp_path: Path) -> None:
    from dubflow.pipeline.transcription_models import LanguageDetectionResult, TranscriptionResult

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    wav_path = tmp_path / "silent.wav"
    _write_wav(wav_path, seconds=1.0)

    transcription = TranscriptionResult(
        audio_path=wav_path,
        duration_seconds=1.0,
        model_size="small",
        device="cpu",
        compute_type="int8",
        language_detection=LanguageDetectionResult(language="en", language_probability=0.36),
        segments=[],
        processing_seconds=0.1,
    )
    engine = WhisperEngine(model_size="small", cache_paths=paths)
    aligned, translation = translate_audio_chunks([], transcription=transcription, engine=engine)

    assert aligned == []
    assert translation.strategy == "no_speech_detected"
    assert translation.segments == []


def test_stage2_defaults_disable_word_timestamps_and_forward_decoder_controls(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import WhisperEngine

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "sample_defaults.wav"
    _write_wav(wav_path, seconds=2.0)

    seen_calls: list[dict[str, Any]] = []

    class CapturingModel:
        def transcribe(self, samples, **kwargs):
            seen_calls.append(dict(kwargs))
            if kwargs["task"] == "transcribe":
                return iter([FakeSegment(start=0.1, end=1.4, text="Namaste")]), FakeInfo("hi", 0.96)
            return iter([FakeSegment(start=0.1, end=1.4, text="Hello")]), FakeInfo("hi", 0.96)

    engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: CapturingModel())
    result = process_audio_speech(wav_path, cache_paths=paths, engine=engine)

    assert len(seen_calls) == 2
    for call_kwargs in seen_calls:
        assert call_kwargs["word_timestamps"] is False
        assert call_kwargs["condition_on_previous_text"] is False
        assert call_kwargs["no_repeat_ngram_size"] == 3
        assert call_kwargs["repetition_penalty"] == pytest.approx(1.1)
        assert "hallucination_silence_threshold" not in call_kwargs
        assert "initial_prompt" not in call_kwargs
        assert "vad_parameters" not in call_kwargs

    assert result.transcription.segments[0].words is None
    assert result.transcription.segments[0].english_text == "Hello"


def test_explicit_word_timestamps_opt_in_and_hallucination_threshold_handling(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import WhisperConfigError, WhisperEngine

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "sample_optin.wav"
    _write_wav(wav_path, seconds=2.0)

    # Reject hallucination_silence_threshold when word_timestamps is disabled (default).
    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        process_audio_speech(
            wav_path,
            cache_paths=paths,
            word_timestamps=False,
            hallucination_silence_threshold=2.0,
        )

    seen_calls: list[dict[str, Any]] = []

    class OptInModel:
        def transcribe(self, samples, **kwargs):
            seen_calls.append(dict(kwargs))
            if kwargs["task"] == "transcribe":
                return (
                    iter(
                        [
                            FakeSegment(
                                start=0.1,
                                end=1.4,
                                text="Bonjour",
                                words=[FakeWord(start=0.1, end=0.8, word="Bonjour", probability=0.95)],
                            )
                        ]
                    ),
                    FakeInfo("fr", 0.97),
                )
            return iter([FakeSegment(start=0.1, end=1.4, text="Hello")]), FakeInfo("fr", 0.97)

    engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: OptInModel())
    result = process_audio_speech(
        wav_path,
        cache_paths=paths,
        word_timestamps=True,
        condition_on_previous_text=True,
        no_repeat_ngram_size=4,
        repetition_penalty=1.2,
        hallucination_silence_threshold=2.0,
        initial_prompt="Documentary terms",
        vad_parameters={"threshold": 0.45},
        engine=engine,
    )

    tr_call, tl_call = seen_calls
    assert tr_call["word_timestamps"] is True
    assert tr_call["hallucination_silence_threshold"] == pytest.approx(2.0)
    assert tr_call["condition_on_previous_text"] is True
    assert tr_call["no_repeat_ngram_size"] == 4
    assert tr_call["repetition_penalty"] == pytest.approx(1.2)
    assert tr_call["initial_prompt"] == "Documentary terms"
    assert tr_call["vad_parameters"] == {"threshold": 0.45}

    # Translation always runs with word_timestamps=False and must NOT forward hallucination_silence_threshold.
    assert tl_call["word_timestamps"] is False
    assert "hallucination_silence_threshold" not in tl_call
    assert result.transcription.segments[0].words is not None
    assert result.transcription.segments[0].words[0].word == "Bonjour"


def test_faster_whisper_api_compatibility_and_validation_errors(tmp_path: Path) -> None:
    import inspect
    from faster_whisper import WhisperModel
    from dubflow.pipeline.transcriber import WhisperConfigError, validate_whisper_decoder_options

    # Verify installed faster-whisper API supports all configured controls.
    sig = inspect.signature(WhisperModel.transcribe)
    for param in (
        "condition_on_previous_text",
        "no_repeat_ngram_size",
        "repetition_penalty",
        "hallucination_silence_threshold",
        "initial_prompt",
        "vad_parameters",
        "word_timestamps",
    ):
        assert param in sig.parameters

    # Validate error paths cleanly.
    with pytest.raises(WhisperConfigError, match="no_repeat_ngram_size"):
        validate_whisper_decoder_options(no_repeat_ngram_size=-1)
    with pytest.raises(WhisperConfigError, match="repetition_penalty"):
        validate_whisper_decoder_options(repetition_penalty=0.0)
    with pytest.raises(WhisperConfigError, match="hallucination_silence_threshold"):
        validate_whisper_decoder_options(hallucination_silence_threshold=-1.0, word_timestamps=True)
    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        validate_whisper_decoder_options(hallucination_silence_threshold=1.5, word_timestamps=False)
    with pytest.raises(WhisperConfigError, match="Unsupported vad_parameters"):
        validate_whisper_decoder_options(vad_parameters={"nonexistent_key": 1})
    with pytest.raises(WhisperConfigError, match="vad_filter=False"):
        validate_whisper_decoder_options(vad_parameters={"threshold": 0.5}, vad_filter=False)

    # Mock a restricted model lacking new faster-whisper decoder kwargs -> must fail closed.
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")

    class LegacyWhisperModel:
        def transcribe(self, samples, language=None, task="transcribe", beam_size=5, vad_filter=True, word_timestamps=False):
            return iter([]), FakeInfo("en", 0.99)

    engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: LegacyWhisperModel())
    with pytest.raises(WhisperConfigError, match="does not support parameter"):
        engine.transcribe_chunk(np.zeros(1600, dtype=np.float32), task="transcribe")


def test_minimal_fake_engine_compatibility_and_checkpoint_invalidation(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import (
        WhisperConfigError,
        _build_transcribe_fingerprint,
        iter_audio_chunks,
        transcribe_audio_chunks,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "fake_compat.wav"
    _write_wav(wav_path, seconds=2.0)

    class MinimalFakeEngine:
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
            word_timestamps: bool = False,
        ):
            return [FakeSegment(start=0.0, end=1.0, text="Minimal")], FakeInfo("en", 0.98)

    res = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        audio_path=wav_path,
        total_duration_seconds=2.0,
        engine=MinimalFakeEngine(),
    )
    assert len(res.segments) == 1

    # Non-default decoder override with legacy minimal fake engine cannot silently drop setting.
    with pytest.raises(WhisperConfigError, match="does not accept non-default"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=10),
            audio_path=wav_path,
            total_duration_seconds=2.0,
            engine=MinimalFakeEngine(),
            no_repeat_ngram_size=5,
        )

    # Transcribe fingerprint invalidates when decoder settings change, and process_audio_speech invalidates translate chunks.
    base_engine = WhisperEngine(model_size="small", cache_paths=paths)
    fp_base = _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
    )
    assert fp_base != _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
        condition_on_previous_text=True,
    )
    assert fp_base != _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
        no_repeat_ngram_size=4,
    )
    assert fp_base != _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
        repetition_penalty=1.3,
    )
    assert fp_base != _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
        initial_prompt="custom",
    )
    assert fp_base != _build_transcribe_fingerprint(
        base_engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.5,
        strict_language_detection=False,
        vad_parameters={"threshold": 0.4},
    )

    ckpt_dir = paths.chunks / "decoder_fp_speech"
    call_counts = {"transcribe": 0, "translate": 0}

    class ResumeModel:
        def transcribe(self, samples, **kwargs):
            call_counts[kwargs["task"]] += 1
            if kwargs["task"] == "transcribe":
                return iter([FakeSegment(start=0.0, end=1.0, text="Namaste")]), FakeInfo("hi", 0.96)
            return iter([FakeSegment(start=0.0, end=1.0, text="Hello")]), FakeInfo("hi", 0.96)

    def make_engine(ngram: int) -> WhisperEngine:
        return WhisperEngine(
            cache_paths=paths,
            no_repeat_ngram_size=ngram,
            model_factory=lambda *a, **k: ResumeModel(),
        )

    process_audio_speech(
        wav_path,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="decoder_fp_speech",
        no_repeat_ngram_size=3,
        engine=make_engine(3),
    )
    assert call_counts == {"transcribe": 1, "translate": 1}

    # Identical decoder settings reuse both transcribe and translate chunk checkpoints.
    process_audio_speech(
        wav_path,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="decoder_fp_speech",
        no_repeat_ngram_size=3,
        engine=make_engine(3),
    )
    assert call_counts == {"transcribe": 1, "translate": 1}

    # Changed decoder setting invalidates both transcribe and translate chunk checkpoints in process_audio_speech.
    process_audio_speech(
        wav_path,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="decoder_fp_speech",
        no_repeat_ngram_size=4,
        engine=make_engine(4),
    )
    assert call_counts == {"transcribe": 2, "translate": 2}


def test_orphan_translation_recovery_for_158_to_188_gap_and_high_no_speech_prob(tmp_path: Path) -> None:
    from dubflow.pipeline.transcription_models import (
        LanguageDetectionResult,
        SpeechProcessingResult,
        TranscriptionResult,
        TranscriptSegment,
        TranslationResult,
        TranslationSegment,
        save_speech_outputs,
    )
    from dubflow.pipeline.tts_models import load_segments_from_transcript_json

    orig = [
        TranscriptSegment(index=0, start=155.0, end=158.050, original_text="पृष्ठभूमि", words=None),
        TranscriptSegment(index=1, start=188.050, end=191.0, original_text="अगला वाक्य", words=None),
    ]
    # Simulate exact 14 unmatched segments from 158.05-188.05s, including elevated no_speech_prob metadata.
    raw_tx = [
        TranslationSegment(
            index=i,
            start=round(160.0 + i * 2.0, 3),
            end=round(162.0 + i * 2.0, 3),
            text=f"Orphan line {i + 1}.",
            avg_logprob=-0.41,
            no_speech_prob=0.92 if i == 0 else 0.03,
        )
        for i in range(14)
    ]
    raw_tx.insert(0, TranslationSegment(index=100, start=155.1, end=158.0, text="Background line."))
    raw_tx.append(TranslationSegment(index=101, start=188.1, end=190.9, text="Next sentence."))

    aligned = align_translations_to_segments(orig, raw_tx)
    assert len(aligned) == 16
    assert [s.index for s in aligned] == list(range(16))
    assert aligned[0].english_text == "Background line."
    assert aligned[0].translation_status == "ok"
    assert aligned[15].english_text == "Next sentence."
    assert aligned[15].translation_status == "ok"

    orphans = aligned[1:15]
    assert len(orphans) == 14
    for i, seg in enumerate(orphans):
        assert seg.original_text == ""
        assert seg.english_text == f"Orphan line {i + 1}."
        assert seg.translation_status == "orphan_translation"
        assert seg.start == round(160.0 + i * 2.0, 3)
        assert seg.end == round(162.0 + i * 2.0, 3)
        assert seg.words is None
        assert seg.avg_logprob == pytest.approx(-0.41)
        assert seg.no_speech_prob == pytest.approx(0.92 if i == 0 else 0.03)

    # Strict chronological ordering and round-trip compatibility through save_speech_outputs & tts_models loader.
    assert [s.start for s in aligned] == sorted(s.start for s in aligned)
    saved = save_speech_outputs(
        SpeechProcessingResult(
            transcription=TranscriptionResult(
                audio_path=tmp_path / "gap.wav",
                duration_seconds=195.0,
                model_size="small",
                device="cpu",
                compute_type="int8",
                language_detection=LanguageDetectionResult(language="hi", language_probability=0.98),
                segments=aligned,
                processing_seconds=1.0,
            ),
            translation=TranslationResult(
                source_language="hi",
                target_language="en",
                strategy="whisper_translate",
                segments=raw_tx,
                processing_seconds=0.5,
            ),
        ),
        output_dir=tmp_path / "Transcripts",
        base_stem="gap_sample",
    )
    assert saved.json_path is not None
    _, reloaded = load_segments_from_transcript_json(saved.json_path)
    assert len(reloaded) == 16
    assert reloaded[1].translation_status == "orphan_translation"
    assert saved.english_txt_path is not None and "Orphan line 14." in saved.english_txt_path.read_text(encoding="utf-8")
    assert saved.original_txt_path is not None and "Orphan line" not in saved.original_txt_path.read_text(encoding="utf-8")


def test_orphan_recovery_stress_49_segments_leading_middle_trailing_gaps() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    # 3 leading orphans (< 10.0), 40 middle orphans across 4 gaps, 6 trailing orphans (> 150.0) = 49 total.
    orig = [
        TranscriptSegment(index=0, start=10.0, end=12.0, original_text="A0"),
        TranscriptSegment(index=1, start=40.0, end=42.0, original_text="A1"),
        TranscriptSegment(index=2, start=75.0, end=77.0, original_text="A2"),
        TranscriptSegment(index=3, start=110.0, end=112.0, original_text="A3"),
        TranscriptSegment(index=4, start=145.0, end=147.0, original_text="A4"),
    ]
    tx: list[TranslationSegment] = [
        TranslationSegment(index=0, start=10.1, end=11.9, text="Orig zero"),
        TranslationSegment(index=1, start=40.1, end=41.9, text="Orig one"),
        TranslationSegment(index=2, start=75.1, end=76.9, text="Orig two"),
        TranslationSegment(index=3, start=110.1, end=111.9, text="Orig three"),
        TranslationSegment(index=4, start=145.1, end=146.9, text="Orig four"),
    ]
    next_idx = 5
    # 3 leading
    for k in range(3):
        tx.append(TranslationSegment(index=next_idx, start=1.0 + k * 2.0, end=2.5 + k * 2.0, text=f"Lead {k}"))
        next_idx += 1
    # 40 middle (10 in each of the 4 gaps of 28s)
    for g_start in (14.5, 44.5, 79.5, 114.5):
        for k in range(10):
            s = round(g_start + k * 2.2, 3)
            tx.append(TranslationSegment(index=next_idx, start=s, end=round(s + 1.8, 3), text=f"Mid {g_start} {k}"))
            next_idx += 1
    # 6 trailing
    for k in range(6):
        s = round(150.0 + k * 2.0, 3)
        tx.append(TranslationSegment(index=next_idx, start=s, end=round(s + 1.5, 3), text=f"Trail {k}"))
        next_idx += 1

    # Pass unsorted order to confirm deterministic chronological merge and sequential re-indexing.
    aligned = align_translations_to_segments(orig, list(reversed(tx)))
    assert len(aligned) == 5 + 49
    assert [s.index for s in aligned] == list(range(54))
    assert [s.start for s in aligned] == sorted(s.start for s in aligned)
    orphan_count = sum(1 for s in aligned if s.translation_status == "orphan_translation")
    assert orphan_count == 49
    assert all(s.translation_status == "orphan_translation" for s in aligned[:3])
    assert aligned[3].english_text == "Orig zero"
    assert all(s.translation_status == "orphan_translation" for s in aligned[-6:])


def test_repetition_collapse_45_to_61s_loop_intra_segment_and_preserves_legitimate_speech() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    orig = [
        TranscriptSegment(index=0, start=17.96, end=21.54, original_text="पास के गाँव की दीवारें"),
        TranscriptSegment(index=1, start=21.60, end=30.00, original_text="सीआईए"),
        TranscriptSegment(index=2, start=30.00, end=42.00, original_text="दूसरा वाक्य"),
        TranscriptSegment(index=3, start=42.00, end=53.00, original_text="तीसरा वाक्य"),
        TranscriptSegment(index=4, start=70.00, end=74.00, original_text="अलग समय"),
    ]
    tx = [
        TranslationSegment(
            index=0,
            start=17.96,
            end=21.54,
            text="The fields near the village where the walls of people's houses are.",
        ),
    ]
    # 29 consecutive identical hallucinated clauses across 21.6s..52.0s.
    for i in range(29):
        start = round(21.6 + i * 1.04, 3)
        tx.append(
            TranslationSegment(
                index=i + 1,
                start=start,
                end=round(start + 1.0, 3),
                text="the walls of people's houses are",
            )
        )
    # Distinct narration sharing words + legitimate repetition separated by >5s gap + intra-segment repeats.
    tx.extend(
        [
            TranslationSegment(
                index=30,
                start=53.2,
                end=56.0,
                text="The walls of people's houses are the exact same color near the border.",
            ),
            TranslationSegment(
                index=31,
                start=56.1,
                end=59.0,
                text="Wait. Wait. Look closely, look closely, look closely.",
            ),
            TranslationSegment(
                index=32,
                start=60.0,
                end=62.0,
                text="the walls of people's houses are the walls of people's houses are",
            ),
            # Separated by >5s gap from 62.0s -> genuine separated repetition must survive.
            TranslationSegment(
                index=33,
                start=70.1,
                end=73.9,
                text="the walls of people's houses are",
            ),
        ]
    )

    aligned = align_translations_to_segments(orig, tx)
    joined_all = " ".join(s.english_text for s in aligned)
    assert aligned[0].english_text == "The fields near the village where the walls of people's houses are."
    # 29-clause contiguous loop reduced to earliest single occurrence, distinct shared-word clause kept.
    assert aligned[1].english_text == "the walls of people's houses are"
    assert aligned[2].translation_status == "unaligned_empty"  # redundant loop copies not piled onto segment 2
    assert "exact same color near the border" in joined_all
    # Intra-segment: 2x short "Wait. Wait." preserved, 3x "look closely" collapsed to 1, unpunctuated double loop collapsed.
    assert "Wait. Wait." in joined_all
    assert joined_all.count("look closely") == 1
    assert aligned[-1].english_text == "the walls of people's houses are"
    # Verify unpunctuated double loop tx[32] collapsed to 1 copy and 29-clause loop collapsed to 1 copy
    # (1 in seg#0 + 1 from 29-loop + 1 in distinct shared-word border clause + 1 in collapsed tx[32] + 1 separated tx[33] = 5).
    assert joined_all.lower().count("the walls of people's houses are") == 5


def test_boundary_aware_alignment_jai_hind_multi_fragment_and_safe_midpoint_fallback() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    # 1) Exact final "Jai Hind!" boundary case (seg#684 vs seg#685)
    orig_jai = [
        TranscriptSegment(index=684, start=1963.545, end=1965.525, original_text="ऐसी कहानियों के लिए"),
        TranscriptSegment(index=685, start=1965.865, end=1966.505, original_text="जय हिंद!"),
    ]
    tx_jai = [
        TranslationSegment(index=769, start=1962.625, end=1964.625, text="for such stories."),
        TranslationSegment(index=770, start=1964.625, end=1966.625, text="Jai Hind."),
    ]
    aligned_jai = align_translations_to_segments(orig_jai, tx_jai)
    assert aligned_jai[0].english_text == "for such stories."
    assert aligned_jai[0].translation_status == "ok"
    assert aligned_jai[1].english_text == "Jai Hind."
    assert aligned_jai[1].translation_status == "ok"

    # 2) Multiple fragments genuinely inside one long segment still merge; tiny 0.1s overlap does not steal.
    orig_multi = [
        TranscriptSegment(index=0, start=0.0, end=10.0, original_text="Long speech"),
        TranscriptSegment(index=1, start=1.9, end=2.1, original_text="Noise"),
    ]
    tx_multi = [
        TranslationSegment(index=0, start=0.0, end=2.0, text="First clause."),
        TranslationSegment(index=1, start=2.2, end=6.0, text="Second clause."),
    ]
    aligned_multi = align_translations_to_segments(orig_multi, tx_multi)
    assert aligned_multi[0].english_text == "First clause. Second clause."
    assert aligned_multi[1].translation_status == "unaligned_empty"

    # 3) Midpoint fallback snaps onto unoccupied nearby segment, but NEVER into already-occupied segment.
    orig_mid = [
        TranscriptSegment(index=0, start=1.2, end=2.0, original_text="First"),
        TranscriptSegment(index=1, start=10.0, end=11.0, original_text="Jittered"),
    ]
    tx_mid = [
        TranslationSegment(index=0, start=1.25, end=1.95, text="Matched first."),
        # Within 1.0s midpoint of seg 0 and 0.2s gap, but seg 0 is already occupied -> preserved as orphan!
        TranslationSegment(index=1, start=2.2, end=3.0, text="Gap follow-up."),
        # No overlap with seg 1, edge_gap=0.1s, dist=0.5s, seg 1 unoccupied -> snaps cleanly onto seg 1.
        TranslationSegment(index=2, start=11.1, end=11.5, text="Snapped jitter."),
    ]
    aligned_mid = align_translations_to_segments(orig_mid, tx_mid)
    assert len(aligned_mid) == 3
    assert aligned_mid[0].english_text == "Matched first."
    assert aligned_mid[0].translation_status == "ok"
    assert aligned_mid[1].english_text == "Gap follow-up."
    assert aligned_mid[1].translation_status == "orphan_translation"
    assert aligned_mid[1].start == pytest.approx(2.2)
    assert aligned_mid[1].end == pytest.approx(3.0)
    assert aligned_mid[2].english_text == "Snapped jitter."
    assert aligned_mid[2].translation_status == "ok"


def test_direct_translate_fingerprint_and_custom_engine_pipeline_consistency(tmp_path: Path) -> None:
    from dubflow.pipeline.transcription_models import LanguageDetectionResult, TranscriptionResult
    from dubflow.pipeline.translator import _build_translate_fingerprint

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "direct_tl_fp.wav"
    _write_wav(wav_path, seconds=2.0)

    base_eng = WhisperEngine(model_size="small", cache_paths=paths)
    base_fp = _build_translate_fingerprint(base_eng, source_language="hi", vad_filter=True, beam_size=5)
    assert base_fp != _build_translate_fingerprint(
        WhisperEngine(model_size="small", cache_paths=paths, condition_on_previous_text=True),
        source_language="hi",
        vad_filter=True,
        beam_size=5,
    )
    assert base_fp != _build_translate_fingerprint(
        WhisperEngine(model_size="small", cache_paths=paths, no_repeat_ngram_size=5),
        source_language="hi",
        vad_filter=True,
        beam_size=5,
    )
    assert base_fp != _build_translate_fingerprint(
        WhisperEngine(model_size="small", cache_paths=paths, repetition_penalty=1.3),
        source_language="hi",
        vad_filter=True,
        beam_size=5,
    )
    assert base_fp != _build_translate_fingerprint(
        WhisperEngine(model_size="small", cache_paths=paths, initial_prompt="Glossary"),
        source_language="hi",
        vad_filter=True,
        beam_size=5,
    )
    assert base_fp != _build_translate_fingerprint(
        WhisperEngine(model_size="small", cache_paths=paths, vad_parameters={"threshold": 0.42}),
        source_language="hi",
        vad_filter=True,
        beam_size=5,
    )

    # Direct translate_audio_chunks reuses identical checkpoints and invalidates when decoder settings change.
    tl_calls = {"n": 0}

    class TranslateCountModel:
        def transcribe(self, samples, **kwargs):
            tl_calls["n"] += 1
            if kwargs["task"] == "transcribe":
                return iter([FakeSegment(start=0.0, end=1.2, text="Namaste")]), FakeInfo("hi", 0.96)
            return iter([FakeSegment(start=0.0, end=1.2, text="Hello")]), FakeInfo("hi", 0.96)

    ckpt_dir = paths.chunks / "direct_tl_ckpt"
    tr = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        audio_path=wav_path,
        total_duration_seconds=2.0,
        engine=WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: TranslateCountModel()),
    )
    tl_calls["n"] = 0

    eng_a = WhisperEngine(
        cache_paths=paths,
        vad_parameters={"threshold": 0.45},
        model_factory=lambda *a, **k: TranslateCountModel(),
    )
    translate_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        transcription=tr,
        engine=eng_a,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="direct_tl_ckpt",
    )
    assert tl_calls["n"] == 1

    # Same settings reuse checkpoint.
    translate_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        transcription=tr,
        engine=eng_a,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="direct_tl_ckpt",
    )
    assert tl_calls["n"] == 1

    # Different vad_parameters invalidates translate chunk checkpoint directly.
    eng_b = WhisperEngine(
        cache_paths=paths,
        vad_parameters={"threshold": 0.60},
        model_factory=lambda *a, **k: TranslateCountModel(),
    )
    translate_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        transcription=tr,
        engine=eng_b,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="direct_tl_ckpt",
    )
    assert tl_calls["n"] == 2

    # Pipeline process_audio_speech with pre-built custom engine uses exact engine fingerprint.
    import json

    custom_ckpt = paths.chunks / "custom_engine_speech"
    custom_eng = WhisperEngine(
        cache_paths=paths,
        no_repeat_ngram_size=5,
        initial_prompt="Custom prompt",
        model_factory=lambda *a, **k: TranslateCountModel(),
    )
    process_audio_speech(
        wav_path,
        cache_paths=paths,
        chunk_checkpoint_dir=custom_ckpt,
        job_id="custom_engine_speech",
        engine=custom_eng,
    )
    saved_tl_cp = json.loads((custom_ckpt / "translate_chunk_0000.json").read_text(encoding="utf-8"))
    expected_fp = _build_translate_fingerprint(custom_eng, source_language="hi", vad_filter=True, beam_size=5)
    assert saved_tl_cp["config_fingerprint"] == expected_fp


def test_safe_punctuation_splitting_preserves_decimals_thousands_and_collapses_clauses() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    orig = [
        TranscriptSegment(index=0, start=0.0, end=5.0, original_text="दोपहर के पौने चार बजे"),
        TranscriptSegment(index=1, start=6.0, end=10.0, original_text="अगला वाक्य"),
    ]
    tx = [
        TranslationSegment(
            index=0,
            start=0.0,
            end=5.0,
            text="At 3.45 pm, 1,000 people waited at 12.5 km! Is that clear?",
        ),
        TranslationSegment(
            index=1,
            start=6.0,
            end=10.0,
            text="We tested it, we tested it, we tested it. Done at 3.45.",
        ),
    ]

    aligned = align_translations_to_segments(orig, tx)
    assert aligned[0].english_text == "At 3.45 pm, 1,000 people waited at 12.5 km! Is that clear?"
    assert aligned[1].english_text == "We tested it. Done at 3.45."


def test_conservative_single_word_and_bounded_loop_repetition_handling() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    # 1) Two adjacent long single-word segments ("Congratulations!") -> BOTH preserved.
    # 2) Three adjacent short single-word segments ("Okay.") -> 2 kept, 3rd collapsed.
    # 3) Repeated multi-word phrase separated by >5s gap -> BOTH preserved.
    # 4) Tight multi-word loop (21.6..52.0s) collapses, and later narration after pause (54.5s) survives.
    orig = [
        TranscriptSegment(index=0, start=0.0, end=1.0, original_text="A0"),
        TranscriptSegment(index=1, start=1.2, end=2.2, original_text="A1"),
        TranscriptSegment(index=2, start=5.0, end=5.5, original_text="B0"),
        TranscriptSegment(index=3, start=5.7, end=6.2, original_text="B1"),
        TranscriptSegment(index=4, start=6.4, end=6.9, original_text="B2"),
        TranscriptSegment(index=5, start=10.0, end=12.0, original_text="C0"),
        TranscriptSegment(index=6, start=18.0, end=20.0, original_text="C1"),
        TranscriptSegment(index=7, start=21.6, end=52.0, original_text="Loop"),
        TranscriptSegment(index=8, start=54.5, end=56.5, original_text="Resumed"),
    ]
    tx: list[TranslationSegment] = [
        TranslationSegment(index=0, start=0.0, end=1.0, text="Congratulations!"),
        TranslationSegment(index=1, start=1.2, end=2.2, text="Congratulations!"),
        TranslationSegment(index=2, start=5.0, end=5.5, text="Okay."),
        TranslationSegment(index=3, start=5.7, end=6.2, text="Okay."),
        TranslationSegment(index=4, start=6.4, end=6.9, text="Okay."),
        TranslationSegment(index=5, start=10.0, end=12.0, text="We stand ready."),
        TranslationSegment(index=6, start=18.0, end=20.0, text="We stand ready."),
    ]
    for k in range(29):
        s = round(21.6 + k * 1.04, 3)
        tx.append(
            TranslationSegment(
                index=7 + k,
                start=s,
                end=round(s + 1.0, 3),
                text="the walls of people's houses are",
            )
        )
    # After the 30s loop stops at ~51.7s, genuine narration resumes after a 2.8s pause (>2.0s loop cap).
    tx.append(
        TranslationSegment(
            index=36,
            start=54.5,
            end=56.5,
            text="the walls of people's houses are",
        )
    )

    aligned = align_translations_to_segments(orig, tx)
    assert aligned[0].english_text == "Congratulations!"
    assert aligned[1].english_text == "Congratulations!"
    assert aligned[2].english_text == "Okay."
    assert aligned[3].english_text == "Okay."
    assert aligned[4].translation_status == "unaligned_empty"
    assert aligned[5].english_text == "We stand ready."
    assert aligned[6].english_text == "We stand ready."
    assert aligned[7].english_text == "the walls of people's houses are"
    assert aligned[8].english_text == "the walls of people's houses are"
    assert aligned[8].translation_status == "ok"


def test_align_translations_timestamp_validation_and_zero_duration_handling() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    valid_orig = [TranscriptSegment(index=0, start=0.0, end=2.0, original_text="Uno")]
    valid_tx = [TranslationSegment(index=0, start=0.1, end=1.9, text="One")]

    # 1) NaN start (both original and translation paths)
    with pytest.raises(TranslationError, match="Non-finite timestamps"):
        align_translations_to_segments(
            [TranscriptSegment(index=0, start=float("nan"), end=1.0, original_text="bad")],
            valid_tx,
        )
    with pytest.raises(TranslationError, match="Non-finite timestamps"):
        align_translations_to_segments(
            valid_orig,
            [TranslationSegment(index=0, start=float("nan"), end=1.0, text="bad")],
        )

    # 2) Infinite end (even with empty counterpart list -> must not silently ignore)
    with pytest.raises(TranslationError, match="Non-finite timestamps"):
        align_translations_to_segments(
            [],
            [TranslationSegment(index=0, start=0.0, end=float("inf"), text="bad")],
        )

    # 3) Reversed original transcript range (end < start)
    with pytest.raises(TranslationError, match="Reversed timestamps"):
        align_translations_to_segments(
            [TranscriptSegment(index=0, start=5.0, end=4.0, original_text="reversed")],
            [],
        )

    # 4) Reversed translation range (end < start)
    with pytest.raises(TranslationError, match="Reversed timestamps"):
        align_translations_to_segments(
            valid_orig,
            [TranslationSegment(index=0, start=3.0, end=2.5, text="reversed")],
        )

    # 5) Valid zero-duration range (start == end) handled safely without error
    zero_aligned = align_translations_to_segments(
        [TranscriptSegment(index=0, start=2.0, end=2.0, original_text="zero")],
        [
            TranslationSegment(index=0, start=2.0, end=2.0, text="Point."),
            TranslationSegment(index=1, start=8.0, end=8.0, text="Orphan point."),
        ],
    )
    assert len(zero_aligned) == 2
    assert zero_aligned[0].english_text == "Point."
    assert zero_aligned[0].translation_status == "ok"
    assert zero_aligned[1].english_text == "Orphan point."
    assert zero_aligned[1].translation_status == "orphan_translation"
    assert zero_aligned[1].start == 8.0 and zero_aligned[1].end == 8.0

    # 6) Normal valid alignment preserved
    normal = align_translations_to_segments(valid_orig, valid_tx)
    assert len(normal) == 1
    assert normal[0].english_text == "One"
    assert normal[0].translation_status == "ok"


def test_preserves_legitimate_two_sentence_repetition_while_collapsing_runaway_loops() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    # A. Exact confirmed Stage 7.6.2.5 false-positive reproducer (1.5s gap <= 5.0s).
    orig_fp = [
        TranscriptSegment(index=0, start=10.0, end=11.5, original_text="A"),
        TranscriptSegment(index=1, start=13.0, end=14.5, original_text="B"),
    ]
    tx_fp = [
        TranslationSegment(index=0, start=10.0, end=11.5, text="We tested the system successfully."),
        TranslationSegment(index=1, start=13.0, end=14.5, text="We tested the system successfully."),
    ]
    aligned_fp = align_translations_to_segments(orig_fp, tx_fp)
    assert aligned_fp[0].english_text == "We tested the system successfully."
    assert aligned_fp[0].translation_status == "ok"
    assert aligned_fp[0].start == 10.0 and aligned_fp[0].end == 11.5
    assert aligned_fp[1].english_text == "We tested the system successfully."
    assert aligned_fp[1].translation_status == "ok"
    assert aligned_fp[1].start == 13.0 and aligned_fp[1].end == 14.5

    # Also verify a 3.5s gap (<= 5.0s) between two identical multi-word sentences is NOT collapsed.
    orig_fp_35 = [
        TranscriptSegment(index=0, start=10.0, end=11.5, original_text="A"),
        TranscriptSegment(index=1, start=15.0, end=16.5, original_text="B"),
    ]
    tx_fp_35 = [
        TranslationSegment(index=0, start=10.0, end=11.5, text="We tested the system successfully."),
        TranslationSegment(index=1, start=15.0, end=16.5, text="We tested the system successfully."),
    ]
    aligned_fp_35 = align_translations_to_segments(orig_fp_35, tx_fp_35)
    assert [s.translation_status for s in aligned_fp_35] == ["ok", "ok"]
    assert all(s.english_text == "We tested the system successfully." for s in aligned_fp_35)

    # B. Immediate tight repeat (0.2s <= 0.5s) AND tight 3+ runaway loop (0.8s <= 1.0s) collapse conservatively;
    #    1.2s-spaced distinct segments (> 1.0s pause) are preserved alongside distinct shared-word clause D1.
    orig_loop = [
        TranscriptSegment(index=0, start=20.0, end=21.0, original_text="L0"),
        TranscriptSegment(index=1, start=21.2, end=22.2, original_text="L1"),
        TranscriptSegment(index=2, start=24.0, end=25.0, original_text="T0"),
        TranscriptSegment(index=3, start=25.8, end=26.8, original_text="T1"),
        TranscriptSegment(index=4, start=27.6, end=28.6, original_text="T2"),
        TranscriptSegment(index=5, start=29.4, end=30.4, original_text="T3"),
        TranscriptSegment(index=6, start=34.0, end=35.0, original_text="R0"),
        TranscriptSegment(index=7, start=36.2, end=37.2, original_text="R1"),
        TranscriptSegment(index=8, start=38.4, end=39.4, original_text="R2"),
        TranscriptSegment(index=9, start=40.6, end=41.6, original_text="R3"),
        TranscriptSegment(index=10, start=44.5, end=46.0, original_text="D1"),
    ]
    tx_loop = [
        # Tight 0.2s repeat collapses 2nd occurrence immediately.
        TranslationSegment(index=0, start=20.0, end=21.0, text="The system echoed quickly."),
        TranslationSegment(index=1, start=21.2, end=22.2, text="The system echoed quickly."),
        # 4x tight loop (0.8s gaps <= 1.0s): 3rd & 4th collapse conservatively.
        TranslationSegment(index=2, start=24.0, end=25.0, text="Tight loop repeat phrase."),
        TranslationSegment(index=3, start=25.8, end=26.8, text="Tight loop repeat phrase."),
        TranslationSegment(index=4, start=27.6, end=28.6, text="Tight loop repeat phrase."),
        TranslationSegment(index=5, start=29.4, end=30.4, text="Tight loop repeat phrase."),
        # 4x distinct segments with 1.2s pauses (> 1.0s): preserved as paused narration.
        TranslationSegment(index=6, start=34.0, end=35.0, text="We must verify every single module."),
        TranslationSegment(index=7, start=36.2, end=37.2, text="We must verify every single module."),
        TranslationSegment(index=8, start=38.4, end=39.4, text="We must verify every single module."),
        TranslationSegment(index=9, start=40.6, end=41.6, text="We must verify every single module."),
        TranslationSegment(index=10, start=44.5, end=46.0, text="We must verify every single output today."),
    ]
    aligned_loop = align_translations_to_segments(orig_loop, tx_loop)
    assert aligned_loop[0].english_text == "The system echoed quickly."
    assert aligned_loop[1].translation_status == "unaligned_empty"
    assert aligned_loop[2].english_text == "Tight loop repeat phrase."
    assert aligned_loop[3].english_text == "Tight loop repeat phrase."
    assert aligned_loop[4].translation_status == "unaligned_empty"
    assert aligned_loop[5].translation_status == "unaligned_empty"
    assert [s.translation_status for s in aligned_loop[6:10]] == ["ok", "ok", "ok", "ok"]
    assert all(s.english_text == "We must verify every single module." for s in aligned_loop[6:10])
    assert aligned_loop[10].english_text == "We must verify every single output today."


@pytest.mark.parametrize("pause_seconds", [1.5, 2.5, 3.5])
def test_preserves_three_genuine_identical_multi_word_sentences_with_pauses(pause_seconds: float) -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    orig = [
        TranscriptSegment(index=0, start=10.0, end=11.5, original_text="Original 1"),
        TranscriptSegment(index=1, start=11.5 + pause_seconds, end=13.0 + pause_seconds, original_text="Original 2"),
        TranscriptSegment(
            index=2,
            start=13.0 + 2.0 * pause_seconds,
            end=14.5 + 2.0 * pause_seconds,
            original_text="Original 3",
        ),
    ]
    tx = [
        TranslationSegment(index=0, start=o.start, end=o.end, text="We must protect our future.")
        for o in orig
    ]

    aligned = align_translations_to_segments(orig, tx)
    assert len(aligned) == 3
    assert [s.index for s in aligned] == [0, 1, 2]
    assert [s.translation_status for s in aligned] == ["ok", "ok", "ok"]
    assert [s.english_text for s in aligned] == [
        "We must protect our future.",
        "We must protect our future.",
        "We must protect our future.",
    ]
    assert [(s.start, s.end) for s in aligned] == [(o.start, o.end) for o in orig]


def test_speech_forwards_hallucination_silence_threshold_and_isolates_translate_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dubflow.pipeline import speech as speech_mod
    from dubflow.pipeline import transcriber
    from dubflow.pipeline.transcriber import WhisperConfigError, WhisperEngine

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "hst_sample.wav"
    _write_wav(wav_path, seconds=2.0)

    seen_calls: list[dict[str, Any]] = []
    created_engines: list[WhisperEngine] = []

    class OptInModel:
        def transcribe(self, samples, **kwargs):
            seen_calls.append(dict(kwargs))
            if kwargs["task"] == "transcribe":
                return (
                    iter(
                        [
                            FakeSegment(
                                start=0.1,
                                end=1.4,
                                text="नमस्ते",
                                words=[FakeWord(start=0.1, end=0.8, word="नमस्ते", probability=0.95)],
                            )
                        ]
                    ),
                    FakeInfo("hi", 0.98),
                )
            return iter([FakeSegment(start=0.1, end=1.4, text="Hello")]), FakeInfo("hi", 0.98)

    class CapturingEngine(WhisperEngine):
        def __init__(self, *args, **kwargs) -> None:
            kwargs["model_factory"] = lambda *a, **k: OptInModel()
            super().__init__(*args, **kwargs)
            created_engines.append(self)

    monkeypatch.setattr(speech_mod, "WhisperEngine", CapturingEngine)

    ckpt_dir = paths.chunks / "hst_fwd_job"
    res = process_audio_speech(
        wav_path,
        cache_paths=paths,
        word_timestamps=True,
        hallucination_silence_threshold=2.0,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="hst_fwd_job",
    )

    assert len(created_engines) == 1
    assert created_engines[0].hallucination_silence_threshold == pytest.approx(2.0)

    tr_call, tl_call = seen_calls
    assert tr_call["word_timestamps"] is True
    assert tr_call["hallucination_silence_threshold"] == pytest.approx(2.0)
    assert tl_call["word_timestamps"] is False
    assert "hallucination_silence_threshold" not in tl_call
    assert res.transcription.segments[0].english_text == "Hello"
    assert (ckpt_dir / "transcribe_chunk_0000.json").exists()
    assert (ckpt_dir / "translate_chunk_0000.json").exists()

    # Unsupported combinations remain fail-closed.
    configured_engine = WhisperEngine(
        cache_paths=paths,
        hallucination_silence_threshold=2.0,
        model_factory=lambda *a, **k: OptInModel(),
    )
    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        process_audio_speech(wav_path, cache_paths=paths, word_timestamps=False, engine=configured_engine)
    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        configured_engine.transcribe_chunk(
            transcriber.np.zeros(1600, dtype=transcriber.np.float32),
            task="transcribe",
            word_timestamps=False,
        )
    with pytest.raises(WhisperConfigError, match="requires word_timestamps=True"):
        configured_engine.transcribe_chunk(
            transcriber.np.zeros(1600, dtype=transcriber.np.float32),
            task="translate",
            word_timestamps=False,
            hallucination_silence_threshold=2.0,
        )


def test_speech_resampling_propagates_custom_and_default_ffmpeg_bin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import soundfile as sf
    from dubflow.pipeline import speech as speech_mod
    from dubflow.pipeline import transcriber
    from dubflow.pipeline.transcriber import WhisperEngine

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    stereo_wav = paths.audio / "stereo_44k.wav"
    sf.write(str(stereo_wav), transcriber.np.zeros((4410, 2), dtype=transcriber.np.float32), 44100, subtype="PCM_16")

    class MinimalModel:
        def transcribe(self, samples, **kwargs):
            return iter([]), FakeInfo("en", 0.99)

    resolve_calls: list[tuple[str, str | None]] = []
    run_cmds: list[list[str]] = []

    def fake_resolve(name: str, explicit: str | None = None) -> str:
        resolve_calls.append((name, explicit))
        return explicit or f"PATH_{name}"

    def fake_run(cmd: list[str], **kwargs):
        run_cmds.append(list(cmd))
        sf.write(cmd[-1], transcriber.np.zeros(1600, dtype=transcriber.np.float32), 16000, subtype="PCM_16")
        return transcriber.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(transcriber, "resolve_binary", fake_resolve)
    monkeypatch.setattr(transcriber.subprocess, "run", fake_run)
    monkeypatch.setattr(
        speech_mod,
        "WhisperEngine",
        lambda **kwargs: WhisperEngine(**{**kwargs, "model_factory": lambda *a, **k: MinimalModel()}),
    )

    # Custom binary propagates to resampling subprocess.
    process_audio_speech(stereo_wav, cache_paths=paths, ffmpeg_bin="C:/custom/ffmpeg.exe")
    assert resolve_calls[-1] == ("ffmpeg", "C:/custom/ffmpeg.exe")
    assert run_cmds[-1][0] == "C:/custom/ffmpeg.exe"

    # Default None preserves PATH-based discovery.
    process_audio_speech(stereo_wav, cache_paths=paths)
    assert resolve_calls[-1] == ("ffmpeg", None)
    assert run_cmds[-1][0] == "PATH_ffmpeg"


def test_stage_3_2_cia_tiny_fragment_does_not_capture_following_translation() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    orig = [
        TranscriptSegment(index=15, start=44.72, end=46.54, original_text="दुनिया की सबसे ताकतवर"),
        TranscriptSegment(index=16, start=46.54, end=48.14, original_text="जासूसी एजेंसी"),
        TranscriptSegment(index=17, start=48.14, end=48.92, original_text="C"),
        TranscriptSegment(index=18, start=48.92, end=49.92, original_text="I"),
        TranscriptSegment(index=19, start=49.92, end=50.72, original_text="A"),
        TranscriptSegment(index=20, start=50.72, end=61.72, original_text="किसी को अंदाजा नहीं"),
    ]
    tx = [
        TranslationSegment(index=0, start=44.0, end=48.0, text="The most powerful spy agency in the world"),
        TranslationSegment(index=1, start=48.0, end=50.0, text="C.I.A"),
        TranslationSegment(index=2, start=50.0, end=53.0, text="There's everything in the office"),
        TranslationSegment(index=3, start=53.0, end=55.0, text="No one has any idea"),
    ]

    aligned = align_translations_to_segments(orig, tx)

    # Original timestamps and original Hindi texts are strictly preserved.
    assert [(s.start, s.end, s.original_text) for s in aligned] == [
        (o.start, o.end, o.original_text) for o in orig
    ]
    assert aligned[0].english_text == "The most powerful spy agency in the world"
    assert aligned[1].translation_status == "unaligned_empty"
    # C.I.A re-anchors to earliest overlapped C fragment (48.14s), giving full 48.14..50.72s window.
    assert aligned[2].english_text == "C.I.A"
    assert aligned[2].translation_status == "ok"
    assert aligned[3].translation_status == "unaligned_empty"
    # Tiny 0.80s "A" fragment (49.92-50.72s) MUST NOT capture the 3.0s following translation.
    assert aligned[4].translation_status == "unaligned_empty"
    assert aligned[4].english_text == ""
    assert aligned[5].english_text == "There's everything in the office No one has any idea"
    assert aligned[5].translation_status == "ok"


def test_stage_3_2_contiguous_span_recovery_and_boundaries() -> None:
    from dubflow.pipeline import translator
    from dubflow.pipeline.runner import PipelineConfig, compute_pipeline_config_fingerprint
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    assert translator.ALIGNMENT_STRATEGY_VERSION == 3

    # 1) Active seg[0] blocks expansion across its window; multi-slot tx[1] spanning orig[1..3]
    #    reclaims contiguous empty slots back to orig[1] (no dead air before orig[1], no duplication).
    orig = [
        TranscriptSegment(index=0, start=0.0, end=9.8, original_text="Active intro"),
        TranscriptSegment(index=1, start=10.0, end=14.0, original_text="Part 1"),
        TranscriptSegment(index=2, start=14.0, end=18.0, original_text="Part 2"),
        TranscriptSegment(index=3, start=18.0, end=22.0, original_text="Part 3"),
        TranscriptSegment(index=4, start=23.0, end=25.0, original_text="Next active"),
    ]
    tx = [
        TranslationSegment(index=0, start=0.0, end=10.4, text="Intro line."),
        TranslationSegment(index=1, start=10.5, end=22.0, text="Merged sentence covering all three slots."),
        TranslationSegment(index=2, start=23.0, end=25.0, text="Following active line."),
    ]
    aligned = align_translations_to_segments(orig, tx)

    assert [(s.start, s.end, s.original_text) for s in aligned] == [
        (o.start, o.end, o.original_text) for o in orig
    ]
    assert aligned[0].english_text == "Intro line."
    assert aligned[1].english_text == "Merged sentence covering all three slots."
    assert aligned[1].translation_status == "ok"
    assert aligned[2].translation_status == "unaligned_empty"
    assert aligned[3].translation_status == "unaligned_empty"
    assert aligned[4].english_text == "Following active line."
    assert " ".join(s.english_text for s in aligned).count("Merged sentence covering all three slots.") == 1

    # 2) Leading-slack guard: empty ASR slot with only 0.2s tail overlap does not pull tx backward.
    orig_slack = [
        TranscriptSegment(index=0, start=10.0, end=14.0, original_text="Silence then speech"),
        TranscriptSegment(index=1, start=14.0, end=18.0, original_text="Speech continues"),
    ]
    tx_slack = [
        TranslationSegment(index=0, start=13.8, end=18.0, text="Late starting clause."),
    ]
    aligned_slack = align_translations_to_segments(orig_slack, tx_slack)
    assert aligned_slack[0].translation_status == "unaligned_empty"
    assert aligned_slack[1].english_text == "Late starting clause."

    # 3) Two adjacent short translations stay separate and legitimate short slot stays intact.
    orig_adj = [
        TranscriptSegment(index=0, start=30.0, end=31.0, original_text="हाँ"),
        TranscriptSegment(index=1, start=31.0, end=32.5, original_text="ठीक है"),
    ]
    tx_adj = [
        TranslationSegment(index=0, start=30.0, end=30.9, text="Yes."),
        TranslationSegment(index=1, start=31.0, end=32.5, text="Okay."),
    ]
    aligned_adj = align_translations_to_segments(orig_adj, tx_adj)
    assert [s.english_text for s in aligned_adj] == ["Yes.", "Okay."]

    # 4) Pipeline config fingerprint differs across alignment strategy versions (e.g. 2 vs 3).
    fp_v3 = compute_pipeline_config_fingerprint(PipelineConfig())
    orig_ver = translator.ALIGNMENT_STRATEGY_VERSION
    try:
        from dubflow.pipeline import runner

        runner_fp_v3 = compute_pipeline_config_fingerprint(PipelineConfig())
        runner.ALIGNMENT_STRATEGY_VERSION = 2  # type: ignore[misc]
        fp_v2 = compute_pipeline_config_fingerprint(PipelineConfig())
        assert runner_fp_v3 == fp_v3
        assert fp_v3 != fp_v2
    finally:
        from dubflow.pipeline import runner

        runner.ALIGNMENT_STRATEGY_VERSION = orig_ver  # type: ignore[misc]


def test_process_audio_speech_enforces_protected_dirs_on_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline import speech as speech_mod
    from dubflow.pipeline.transcription_models import speech_output_protected_dirs
    from dubflow.utils.storage import StorageSafetyError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "protected_speech.wav"
    _write_wav(wav_path, seconds=2.0)

    class SimpleModel:
        def transcribe(self, samples, **kwargs):
            return iter([FakeSegment(start=0.0, end=1.0, text="Hello")]), FakeInfo("en", 0.99)

    recorded_protected: list[tuple[Path, ...]] = []
    real_save = speech_mod.save_speech_outputs

    def spy_save(result, output_dir, base_stem, *, protected_dirs=()):
        recorded_protected.append(protected_dirs)
        return real_save(result, output_dir, base_stem, protected_dirs=protected_dirs)

    monkeypatch.setattr(speech_mod, "save_speech_outputs", spy_save)

    engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: SimpleModel())
    process_audio_speech(wav_path, cache_paths=paths, engine=engine)
    assert recorded_protected == [speech_output_protected_dirs(paths)]

    class UnsafeTranscriptPaths(CachePaths):
        @property
        def transcripts(self) -> Path:
            return self.downloads

    unsafe_paths = UnsafeTranscriptPaths(root=tmp_path / "Unsafe_Speech_Cache")
    unsafe_paths.ensure_dirs()
    unsafe_wav = unsafe_paths.audio / "clip.wav"
    _write_wav(unsafe_wav, seconds=2.0)
    unsafe_engine = WhisperEngine(cache_paths=unsafe_paths, model_factory=lambda *a, **k: SimpleModel())
    with pytest.raises(StorageSafetyError, match="protected path"):
        process_audio_speech(unsafe_wav, cache_paths=unsafe_paths, engine=unsafe_engine)


def test_prebuilt_engine_decoder_overrides_propagate_to_translation_and_preserve_defaults(
    tmp_path: Path,
) -> None:
    import json
    from dubflow.pipeline.transcriber import WhisperConfigError
    from dubflow.pipeline.translator import _build_translate_fingerprint

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "prebuilt_override.wav"
    _write_wav(wav_path, seconds=2.0)

    seen_calls: list[dict[str, Any]] = []

    class RecordingModel:
        def transcribe(self, samples, **kwargs):
            seen_calls.append(dict(kwargs))
            if kwargs["task"] == "transcribe":
                return (
                    iter(
                        [
                            FakeSegment(
                                start=0.0,
                                end=1.2,
                                text="नमस्ते",
                                words=[FakeWord(start=0.0, end=1.0, word="नमस्ते", probability=0.95)],
                            )
                        ]
                    ),
                    FakeInfo("hi", 0.97),
                )
            return iter([FakeSegment(start=0.0, end=1.2, text="Hello")]), FakeInfo("hi", 0.97)

    # 1) Pre-built default engine with no overrides preserves exact default translation behavior.
    default_engine = WhisperEngine(cache_paths=paths, model_factory=lambda *a, **k: RecordingModel())
    process_audio_speech(wav_path, cache_paths=paths, engine=default_engine)
    _, default_tl_call = seen_calls
    assert default_tl_call["word_timestamps"] is False
    assert default_tl_call["condition_on_previous_text"] is False
    assert default_tl_call["no_repeat_ngram_size"] == 3
    assert default_tl_call["repetition_penalty"] == pytest.approx(1.1)
    assert "hallucination_silence_threshold" not in default_tl_call
    assert "initial_prompt" not in default_tl_call
    assert "vad_parameters" not in default_tl_call

    # 2) Pre-built engine WITH decoder overrides propagates them to BOTH transcribe & translate,
    #    updates translate chunk fingerprint, and keeps word_timestamps/HST isolated from translate.
    seen_calls.clear()
    ckpt_dir = paths.chunks / "prebuilt_override_job"
    process_audio_speech(
        wav_path,
        cache_paths=paths,
        engine=default_engine,
        word_timestamps=True,
        condition_on_previous_text=True,
        no_repeat_ngram_size=5,
        repetition_penalty=1.35,
        hallucination_silence_threshold=2.0,
        initial_prompt="Glossary terms",
        vad_parameters={"threshold": 0.42},
        chunk_checkpoint_dir=ckpt_dir,
        job_id="prebuilt_override_job",
    )
    tr_call, tl_call = seen_calls
    assert tr_call["word_timestamps"] is True
    assert tr_call["hallucination_silence_threshold"] == pytest.approx(2.0)
    assert tl_call["word_timestamps"] is False
    assert "hallucination_silence_threshold" not in tl_call

    for call in (tr_call, tl_call):
        assert call["condition_on_previous_text"] is True
        assert call["no_repeat_ngram_size"] == 5
        assert call["repetition_penalty"] == pytest.approx(1.35)
        assert call["initial_prompt"] == "Glossary terms"
        assert call["vad_parameters"] == {"threshold": 0.42}

    tl_cp = json.loads((ckpt_dir / "translate_chunk_0000.json").read_text(encoding="utf-8"))
    base_tl_fp = _build_translate_fingerprint(default_engine, source_language="hi", vad_filter=True, beam_size=5)
    override_tl_fp = _build_translate_fingerprint(
        default_engine,
        source_language="hi",
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=True,
        no_repeat_ngram_size=5,
        repetition_penalty=1.35,
        initial_prompt="Glossary terms",
        vad_parameters={"threshold": 0.42},
    )
    assert tl_cp["config_fingerprint"] != base_tl_fp
    assert tl_cp["config_fingerprint"] == override_tl_fp

    # 3) Minimal fake engine compatibility: defaults succeed on translate, explicit non-default override fails closed.
    class MinimalBilingualFake:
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
            word_timestamps: bool = False,
        ):
            if task == "translate":
                return [FakeSegment(start=0.0, end=1.0, text="Hello")], FakeInfo("hi", 0.96)
            return [FakeSegment(start=0.0, end=1.0, text="नमस्ते")], FakeInfo("hi", 0.96)

    minimal_res = process_audio_speech(wav_path, cache_paths=paths, engine=MinimalBilingualFake())
    assert minimal_res.transcription.segments[0].english_text == "Hello"

    tr = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=10),
        audio_path=wav_path,
        total_duration_seconds=2.0,
        engine=MinimalBilingualFake(),
    )
    with pytest.raises(WhisperConfigError, match="does not accept non-default"):
        translate_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=10),
            transcription=tr,
            engine=MinimalBilingualFake(),
            no_repeat_ngram_size=5,
        )


def test_ambiguous_chunk_retranscription_adjusts_slice_offsets_across_multiple_chunks(
    tmp_path: Path,
) -> None:
    import json

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "multi_ambiguous_lock.wav"
    _write_wav(wav_path, seconds=10.0)
    ckpt_dir = paths.chunks / "multi_ambig_job"

    seen_calls: list[tuple[int, str | None]] = []

    class MultiAmbiguousModel:
        def __init__(self) -> None:
            self.seq = 0

        def transcribe(self, samples, **kwargs):
            self.seq += 1
            lang = kwargs.get("language")
            seen_calls.append((self.seq, lang))
            if self.seq == 1:
                assert lang is None
                return iter([FakeSegment(0.1, 0.8, "ambig-0")]), FakeInfo("en", 0.30)
            if self.seq == 2:
                assert lang is None
                return iter([FakeSegment(0.2, 0.9, "keep-hi-1")]), FakeInfo("hi", 0.35)
            if self.seq == 3:
                assert lang is None
                return (
                    iter([FakeSegment(0.1, 0.6, "ambig-2a"), FakeSegment(0.7, 1.5, "ambig-2b")]),
                    FakeInfo("ur", 0.32),
                )
            if self.seq == 4:
                assert lang is None
                return (
                    iter([FakeSegment(0.1, 0.7, "lock-3a"), FakeSegment(0.8, 1.5, "lock-3b")]),
                    FakeInfo("hi", 0.95),
                )
            if self.seq == 5:
                # Re-transcription of chunk 0: grows from 1 -> 3 segments (+2 shift)
                assert lang == "hi"
                return (
                    iter(
                        [
                            FakeSegment(0.1, 0.5, "re-0a"),
                            FakeSegment(0.6, 1.1, "re-0b"),
                            FakeSegment(1.2, 1.7, "re-0c"),
                        ]
                    ),
                    FakeInfo("hi", 0.95),
                )
            if self.seq == 6:
                # Chunk 1 ("hi") matched locked language so skipped; this re-transcribes chunk 2 (2 -> 1 segment)
                assert lang == "hi"
                return iter([FakeSegment(0.2, 1.4, "re-2-only")]), FakeInfo("hi", 0.95)
            assert lang == "hi"
            return iter([FakeSegment(0.2, 1.0, f"post-{self.seq}")]), FakeInfo("hi", 0.95)

    engine = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: MultiAmbiguousModel(),
    )
    chunks = list(iter_audio_chunks(wav_path, max_chunk_seconds=2))
    assert len(chunks) >= 5
    res = transcribe_audio_chunks(
        chunks,
        audio_path=wav_path,
        total_duration_seconds=10.0,
        engine=engine,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="multi_ambig_job",
        source_identity="src_multi_ambig",
        config_fingerprint="fp_multi_ambig",
    )

    trailing_count = len(chunks) - 4
    expected_calls = [
        (1, None),
        (2, None),
        (3, None),
        (4, None),
        (5, "hi"),
        (6, "hi"),
    ] + [(7 + i, "hi") for i in range(trailing_count)]
    assert res.language_detection.language == "hi"
    assert seen_calls == expected_calls

    expected_texts = [
        "re-0a",
        "re-0b",
        "re-0c",
        "keep-hi-1",
        "re-2-only",
        "lock-3a",
        "lock-3b",
    ] + [f"post-{7 + i}" for i in range(trailing_count)]
    assert [s.original_text for s in res.segments] == expected_texts
    assert [s.index for s in res.segments] == list(range(len(expected_texts)))

    expected_starts = [
        round(chunks[0].offset_seconds + 0.1, 3),
        round(chunks[0].offset_seconds + 0.6, 3),
        round(chunks[0].offset_seconds + 1.2, 3),
        round(chunks[1].offset_seconds + 0.2, 3),
        round(chunks[2].offset_seconds + 0.2, 3),
        round(chunks[3].offset_seconds + 0.1, 3),
        round(chunks[3].offset_seconds + 0.8, 3),
    ] + [round(chunks[4 + i].offset_seconds + 0.2, 3) for i in range(trailing_count)]
    assert [s.start for s in res.segments] == expected_starts

    cp0 = json.loads((ckpt_dir / "transcribe_chunk_0000.json").read_text(encoding="utf-8"))
    cp2 = json.loads((ckpt_dir / "transcribe_chunk_0002.json").read_text(encoding="utf-8"))
    assert cp0["detected_language"] == "hi"
    assert [seg["original_text"] for seg in cp0["segments"]] == ["re-0a", "re-0b", "re-0c"]
    assert cp2["detected_language"] == "hi"
    assert [seg["original_text"] for seg in cp2["segments"]] == ["re-2-only"]


def test_reclaim_empty_slots_recovers_long_multi_segment_spans_and_preserves_pauses() -> None:
    from dubflow.pipeline.transcription_models import TranscriptSegment, TranslationSegment

    # 1) Documented SEG 1507-1509 scenario: 2.0s + 3.0s + 3.0s covered by one 8.5s translation.
    orig_1507 = [
        TranscriptSegment(index=1507, start=5798.56, end=5800.56, original_text="अणुबम"),
        TranscriptSegment(index=1508, start=5800.56, end=5803.56, original_text="के लिए"),
        TranscriptSegment(index=1509, start=5803.56, end=5806.56, original_text="पोखरण चुना गया"),
    ]
    tx_1507 = [
        TranslationSegment(index=1373, start=5797.65, end=5806.15, text="Pokhran was chosen for the atomic bomb tests."),
    ]
    aligned_1507 = align_translations_to_segments(orig_1507, tx_1507)
    assert aligned_1507[0].english_text == "Pokhran was chosen for the atomic bomb tests."
    assert aligned_1507[0].translation_status == "ok"
    assert aligned_1507[1].translation_status == "unaligned_empty"
    assert aligned_1507[2].translation_status == "unaligned_empty"

    # 2) More than 2 preceding short ASR slots inside a single long translation span.
    orig_many = [
        TranscriptSegment(index=i, start=float(i * 2), end=float((i + 1) * 2), original_text=f"part-{i}")
        for i in range(5)
    ]
    tx_many = [
        TranslationSegment(index=0, start=0.2, end=9.8, text="One continuous five-slot narration sentence."),
    ]
    aligned_many = align_translations_to_segments(orig_many, tx_many)
    assert aligned_many[0].english_text == "One continuous five-slot narration sentence."
    assert aligned_many[0].translation_status == "ok"
    assert all(aligned_many[i].translation_status == "unaligned_empty" for i in range(1, 5))

    # 3) Genuine preceding pause / partial tail overlap (SEG 890 pattern) must NOT be reclaimed.
    orig_pause = [
        TranscriptSegment(index=0, start=3353.86, end=3357.86, original_text="पहले की बात"),
        TranscriptSegment(index=1, start=3357.86, end=3363.09, original_text="अगला वाक्य"),
    ]
    tx_pause = [
        TranslationSegment(index=0, start=3356.09, end=3363.09, text="The next full narration starts later."),
    ]
    aligned_pause = align_translations_to_segments(orig_pause, tx_pause)
    assert aligned_pause[0].translation_status == "unaligned_empty"
    assert aligned_pause[1].english_text == "The next full narration starts later."
    assert aligned_pause[1].translation_status == "ok"
