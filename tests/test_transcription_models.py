"""Tests for Phase 3 structured data models, SRT formatting, and file exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dubflow.config import CachePaths
from dubflow.pipeline.transcription_models import (
    LanguageDetectionResult,
    SpeechProcessingResult,
    TranscriptionResult,
    TranscriptSegment,
    TranslationResult,
    TranslationSegment,
    WordTimestamp,
    _atomic_write_text,
    format_srt_timestamp,
    render_srt,
    render_txt,
    save_speech_outputs,
    speech_output_protected_dirs,
)
from dubflow.utils.storage import AtomicWriteError, StorageSafetyError


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00:00:00,000"),
        (1.234, "00:00:01,234"),
        (59.9999, "00:01:00,000"),
        (3661.5, "01:01:01,500"),
        (-2.0, "00:00:00,000"),
    ],
)
def test_format_srt_timestamp(seconds: float, expected: str) -> None:
    assert format_srt_timestamp(seconds) == expected


def test_render_txt_and_srt_preserve_segment_order() -> None:
    segments = [
        TranscriptSegment(
            index=0,
            start=0.5,
            end=2.25,
            original_text="Hola mundo",
            english_text="Hello world",
            translation_status="ok",
        ),
        TranscriptSegment(
            index=1,
            start=2.5,
            end=5.0,
            original_text="Buenos dias",
            english_text="Good morning",
            translation_status="ok",
        ),
    ]
    assert render_txt(segments, use_english=False) == "Hola mundo\nBuenos dias\n"
    assert render_txt(segments, use_english=True) == "Hello world\nGood morning\n"

    orig_srt = render_srt(segments, use_english=False)
    assert "1\n00:00:00,500 --> 00:00:02,250\nHola mundo" in orig_srt
    assert "2\n00:00:02,500 --> 00:00:05,000\nBuenos dias" in orig_srt

    en_srt = render_srt(segments, use_english=True)
    assert "1\n00:00:00,500 --> 00:00:02,250\nHello world" in en_srt
    assert "2\n00:00:02,500 --> 00:00:05,000\nGood morning" in en_srt


def test_save_speech_outputs_writes_json_txt_and_srt(tmp_path: Path) -> None:
    segments = [
        TranscriptSegment(
            index=0,
            start=0.0,
            end=3.1,
            original_text="Bonjour",
            english_text="Hello",
            words=[WordTimestamp(start=0.0, end=0.8, word="Bonjour", probability=0.95)],
            avg_logprob=-0.21,
            no_speech_prob=0.02,
            translation_status="ok",
        )
    ]
    transcription = TranscriptionResult(
        audio_path=tmp_path / "sample.wav",
        duration_seconds=3.1,
        model_size="small",
        device="cpu",
        compute_type="int8",
        language_detection=LanguageDetectionResult(
            language="fr",
            language_probability=0.98,
            all_language_probs=[("fr", 0.98), ("en", 0.01)],
        ),
        segments=segments,
        processing_seconds=0.4,
    )
    translation = TranslationResult(
        source_language="fr",
        target_language="en",
        strategy="whisper_translate",
        segments=[TranslationSegment(index=0, start=0.0, end=3.1, text="Hello")],
        processing_seconds=0.3,
    )

    saved = save_speech_outputs(
        SpeechProcessingResult(transcription=transcription, translation=translation),
        output_dir=tmp_path / "Transcripts",
        base_stem="sample",
    )

    assert saved.json_path and saved.json_path.exists()
    assert saved.original_txt_path and saved.original_txt_path.exists()
    assert saved.english_txt_path and saved.english_txt_path.exists()
    assert saved.original_srt_path and saved.original_srt_path.exists()
    assert saved.english_srt_path and saved.english_srt_path.exists()

    payload = json.loads(saved.json_path.read_text(encoding="utf-8"))
    assert payload["transcription"]["language_detection"]["language"] == "fr"
    assert payload["transcription"]["segments"][0]["original_text"] == "Bonjour"
    assert payload["transcription"]["segments"][0]["english_text"] == "Hello"
    assert payload["transcription"]["segments"][0]["words"][0]["word"] == "Bonjour"
    assert payload["translation"]["strategy"] == "whisper_translate"


def test_atomic_speech_text_and_json_replacement_preserves_prior_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    txt_path = paths.transcripts / "clip.english.txt"
    txt_path.write_text("existing valid line\n", encoding="utf-8")

    # Protected directory rejection
    with pytest.raises(StorageSafetyError):
        _atomic_write_text(
            paths.downloads / "bad.txt",
            "should not write",
            protected_dirs=speech_output_protected_dirs(paths),
        )

    # Simulated failure preserves existing text file and leaves no .tmp artifacts
    def fail_replace(src: str, dst: str) -> None:
        raise OSError("replace interrupted")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(AtomicWriteError):
        _atomic_write_text(
            txt_path,
            "partial replacement\n",
            protected_dirs=speech_output_protected_dirs(paths),
        )

    assert txt_path.read_text(encoding="utf-8") == "existing valid line\n"
    assert [p.name for p in paths.transcripts.iterdir()] == ["clip.english.txt"]

    # Normal replacement succeeds atomically
    monkeypatch.undo()
    _atomic_write_text(
        txt_path,
        "updated valid line\n",
        protected_dirs=speech_output_protected_dirs(paths),
    )
    assert txt_path.read_text(encoding="utf-8") == "updated valid line\n"
    assert [p.name for p in paths.transcripts.iterdir()] == ["clip.english.txt"]
