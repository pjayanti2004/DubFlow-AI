"""English speech translation using Faster-Whisper with timestamp alignment."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from faster_whisper.vad import VadOptions

from dubflow.config import RuntimeSettings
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
from dubflow.pipeline.transcriber import (
    AudioChunk,
    ModelLoadError,
    SpeechProgress,
    SpeechProgressCallback,
    WhisperConfigError,
    WhisperEngine,
    _call_engine_transcribe_chunk,
    _resolve_engine_decoder_options,
)
from dubflow.pipeline.transcription_models import (
    TranscriptionResult,
    TranscriptSegment,
    TranslationResult,
    TranslationSegment,
)
from dubflow.utils.storage import atomic_write_json, ensure_within_directory

WHISPER_TRANSLATION_LIMITATIONS: tuple[str, ...] = (
    "Whisper task='translate' outputs English only.",
    "Only multilingual Whisper models (tiny, base, small, medium, large-v1/v2/v3) "
    "support translation reliably; '.en', 'distil-*', and 'large-v3-turbo' models do not.",
    "Because Whisper decodes English directly from audio, segment boundaries can differ "
    "slightly from the source-language transcription and very rare proper nouns may vary.",
)


ALIGNMENT_STRATEGY_VERSION: int = 3

_CLAUSE_SPLIT_RE = re.compile(r"([.!?;,]+)(?:\s+|$)")
_WORD_NORM_RE = re.compile(r"[^\w']+", flags=re.UNICODE)
_CONSECUTIVE_REPEAT_MAX_GAP_SECONDS = 1.0
_IMMEDIATE_MULTI_WORD_REPEAT_MAX_GAP_SECONDS = 0.5
_SHORT_REPEAT_MAX_GAP_SECONDS = 1.0
_MIDPOINT_SNAP_MAX_DISTANCE_SECONDS = 1.0
_MIDPOINT_SNAP_MAX_EDGE_GAP_SECONDS = 0.5
_RECLAIM_MIN_ORIG_COVERAGE = 0.65
_RECLAIM_MIN_TRANS_COVERAGE = 0.28
_RECLAIM_MIN_LONG_SPAN_OVERLAP_SECONDS = 1.0
_RECLAIM_MAX_LEADING_SLACK_SECONDS = 0.75


class TranslationError(RuntimeError):
    """Raised when English speech translation fails or produces unusable output."""


def _validate_segment_timestamps(start: Any, end: Any, *, label: str, index: int) -> None:
    """Validate that segment timestamps are finite numbers with ``end >= start``."""
    if isinstance(start, bool) or isinstance(end, bool):
        raise TranslationError(f"Invalid boolean timestamps ({start!r}, {end!r}) on {label} segment {index}.")
    try:
        start_f = float(start)
        end_f = float(end)
    except (TypeError, ValueError) as exc:
        raise TranslationError(
            f"Non-numeric timestamps ({start!r}, {end!r}) on {label} segment {index}: {exc}"
        ) from exc
    if not (math.isfinite(start_f) and math.isfinite(end_f)):
        raise TranslationError(
            f"Non-finite timestamps ({start_f}, {end_f}) on {label} segment {index}."
        )
    if end_f < start_f:
        raise TranslationError(
            f"Reversed timestamps ({start_f} > {end_f}) on {label} segment {index}: end must be >= start."
        )


def ensure_translation_supported(model_size: str) -> None:
    """Reject models known not to support multilingual translation into English."""
    normalized = model_size.strip().lower()
    if normalized.endswith(".en") or "turbo" in normalized or "distil" in normalized:
        raise TranslationError(
            f"Model '{model_size}' does not reliably support Whisper task='translate'. "
            "Use a standard multilingual model such as 'small', 'base', or 'medium'."
        )


def _overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _normalize_clause_key(text: str) -> str:
    cleaned = re.sub(r"[^\w'\s]+", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _collapse_consecutive_word_loops(text: str) -> str:
    """Collapse back-to-back repeated word sequences inside an unpunctuated span."""
    tokens = text.split()
    if len(tokens) < 8:
        return text
    norm_tokens = [_WORD_NORM_RE.sub("", tok.lower()) for tok in tokens]
    kept: list[str] = []
    idx = 0
    total = len(tokens)
    while idx < total:
        matched_span = 0
        max_k = min(16, (total - idx) // 2)
        for k in range(max_k, 2, -1):
            base = norm_tokens[idx : idx + k]
            if not any(base):
                continue
            if norm_tokens[idx + k : idx + 2 * k] == base:
                # 4+ word phrase repeated back-to-back (>=2x), or 3-word phrase repeated >=3x.
                repeats = 2
                while (idx + (repeats + 1) * k) <= total and (
                    norm_tokens[idx + repeats * k : idx + (repeats + 1) * k] == base
                ):
                    repeats += 1
                if k >= 4 or repeats >= 3:
                    kept.extend(tokens[idx : idx + k])
                    idx += repeats * k
                    matched_span = k
                    break
        if matched_span == 0:
            kept.append(tokens[idx])
            idx += 1
    return " ".join(kept)


def _collapse_intra_segment_repetitions(text: str) -> str:
    """Collapse excessive identical consecutive clauses inside a single translation segment."""
    trimmed = " ".join(text.split())
    if not trimmed:
        return ""

    parts = _CLAUSE_SPLIT_RE.split(trimmed)
    clauses: list[tuple[str, str]] = []
    idx = 0
    while idx < len(parts):
        clause_raw = parts[idx].strip()
        delim = parts[idx + 1] if (idx + 1) < len(parts) else ""
        if clause_raw:
            clauses.append((_collapse_consecutive_word_loops(clause_raw), delim))
        idx += 2

    if not clauses:
        return ""

    kept_clauses: list[tuple[str, str]] = []
    last_key = ""
    run_len = 0
    for clause_text, delim in clauses:
        key = _normalize_clause_key(clause_text)
        if not key:
            continue
        if key == last_key:
            run_len += 1
            word_count = len(key.split())
            if word_count >= 3 or run_len >= 3:
                if kept_clauses and delim in {".", "!", "?"} and kept_clauses[-1][1] == ",":
                    prev_text, _ = kept_clauses[-1]
                    kept_clauses[-1] = (prev_text, delim)
                continue
        else:
            last_key = key
            run_len = 1
        kept_clauses.append((clause_text, delim))

    rendered: list[str] = []
    for pos, (clause_text, delim) in enumerate(kept_clauses):
        piece = f"{clause_text}{delim}" if delim else clause_text
        if pos > 0 and rendered:
            rendered.append(" " + piece)
        else:
            rendered.append(piece)
    return "".join(rendered).strip()


def _deduplicate_consecutive_translations(
    translated_segments: list[TranslationSegment],
) -> list[TranslationSegment]:
    """Collapse tight consecutive runaway loops while preserving paused repeated sentences."""
    cleaned: list[TranslationSegment] = []
    prev_kept_key = ""
    prev_loop_end = 0.0
    same_key_run = 0

    for t_seg in translated_segments:
        collapsed_text = _collapse_intra_segment_repetitions(t_seg.text)
        if not collapsed_text:
            continue
        key = _normalize_clause_key(collapsed_text)
        if not key:
            continue

        gap = max(0.0, t_seg.start - prev_loop_end)
        word_count = len(key.split())
        is_multi_word = word_count >= 3
        max_gap = (
            _CONSECUTIVE_REPEAT_MAX_GAP_SECONDS
            if is_multi_word
            else _SHORT_REPEAT_MAX_GAP_SECONDS
        )

        if key == prev_kept_key and gap <= max_gap:
            same_key_run += 1
            should_suppress = same_key_run >= 3 or (
                is_multi_word and gap <= _IMMEDIATE_MULTI_WORD_REPEAT_MAX_GAP_SECONDS
            )
            if should_suppress:
                prev_loop_end = max(prev_loop_end, t_seg.end)
                continue
        else:
            prev_kept_key = key
            same_key_run = 1

        prev_loop_end = t_seg.end
        cleaned.append(replace(t_seg, text=collapsed_text))

    return cleaned


def _score_alignment_candidate(
    t_seg: TranslationSegment,
    o_seg: TranscriptSegment,
) -> tuple[float, float]:
    """Return ``(alignment_score, raw_overlap_seconds)`` balancing IoU and mutual coverage."""
    ov = _overlap_seconds(t_seg.start, t_seg.end, o_seg.start, o_seg.end)
    if ov <= 0.0:
        return 0.0, 0.0
    o_dur = max(o_seg.end - o_seg.start, 1e-6)
    t_dur = max(t_seg.end - t_seg.start, 1e-6)
    union = max(t_seg.end, o_seg.end) - min(t_seg.start, o_seg.start)
    iou = ov / max(union, 1e-6)
    o_cov = ov / o_dur
    t_cov = ov / t_dur
    # F1 harmonic mean prevents tiny ASR fragments from stealing long translations via high o_cov alone.
    f1_cov = (2.0 * o_cov * t_cov) / max(o_cov + t_cov, 1e-6)
    score = (0.35 * iou) + (0.35 * f1_cov) + (0.25 * t_cov) + (0.05 * o_cov) + (1e-4 * ov)
    return score, ov


def _can_reclaim_empty_slot(candidate_o: TranscriptSegment, first_t: TranslationSegment) -> bool:
    """Return True when an empty preceding ASR slot genuinely overlaps the same translation span."""
    ov = _overlap_seconds(first_t.start, first_t.end, candidate_o.start, candidate_o.end)
    if ov <= 0.0:
        return False
    o_dur = max(candidate_o.end - candidate_o.start, 1e-6)
    t_dur = max(first_t.end - first_t.start, 1e-6)
    o_cov = ov / o_dur
    t_cov = ov / t_dur
    if o_cov < _RECLAIM_MIN_ORIG_COVERAGE:
        return False
    if first_t.start > candidate_o.start + _RECLAIM_MAX_LEADING_SLACK_SECONDS:
        return False
    # Allow reclaiming long multi-segment spans even when each short ASR piece covers < 28%
    # of the translation duration, provided overlap is substantial or the slot starts inside it.
    if (
        t_cov < _RECLAIM_MIN_TRANS_COVERAGE
        and ov < _RECLAIM_MIN_LONG_SPAN_OVERLAP_SECONDS
        and candidate_o.start < first_t.start
    ):
        return False
    return True


def align_translations_to_segments(
    original_segments: list[TranscriptSegment],
    translated_segments: list[TranslationSegment],
) -> list[TranscriptSegment]:
    """Map translated English segments onto original-language segments without dropping orphans."""
    for pos, o_seg in enumerate(original_segments):
        _validate_segment_timestamps(
            o_seg.start,
            o_seg.end,
            label="transcript",
            index=getattr(o_seg, "index", pos),
        )
    for pos, t_seg in enumerate(translated_segments):
        _validate_segment_timestamps(
            t_seg.start,
            t_seg.end,
            label="translation",
            index=getattr(t_seg, "index", pos),
        )

    cleaned_translations = _deduplicate_consecutive_translations(translated_segments)

    if not original_segments:
        ordered_orphans = sorted(cleaned_translations, key=lambda s: (s.start, s.end, s.index))
        return [
            TranscriptSegment(
                index=idx,
                start=t_seg.start,
                end=t_seg.end,
                original_text="",
                english_text=t_seg.text,
                words=None,
                avg_logprob=t_seg.avg_logprob,
                no_speech_prob=t_seg.no_speech_prob,
                compression_ratio=None,
                temperature=None,
                translation_status="orphan_translation",
            )
            for idx, t_seg in enumerate(ordered_orphans)
        ]

    buckets: list[list[TranslationSegment]] = [[] for _ in original_segments]
    orphan_segments: list[TranslationSegment] = []

    for t_seg in cleaned_translations:
        best_idx: int | None = None
        best_score = 0.0
        best_overlap = 0.0

        for idx, o_seg in enumerate(original_segments):
            score, ov = _score_alignment_candidate(t_seg, o_seg)
            if ov > 0.0 and (score > best_score or (score == best_score and ov > best_overlap)):
                best_score = score
                best_overlap = ov
                best_idx = idx

        if best_idx is None:
            t_mid = (t_seg.start + t_seg.end) / 2.0
            nearest_idx: int | None = None
            nearest_dist = float("inf")
            for idx, o_seg in enumerate(original_segments):
                if buckets[idx]:
                    continue
                edge_gap = max(0.0, max(t_seg.start - o_seg.end, o_seg.start - t_seg.end))
                if edge_gap > _MIDPOINT_SNAP_MAX_EDGE_GAP_SECONDS:
                    continue
                o_mid = (o_seg.start + o_seg.end) / 2.0
                dist = abs(t_mid - o_mid)
                if dist <= _MIDPOINT_SNAP_MAX_DISTANCE_SECONDS and dist < nearest_dist:
                    nearest_dist = dist
                    nearest_idx = idx
            best_idx = nearest_idx

        if best_idx is not None:
            key = _normalize_clause_key(t_seg.text)
            if not buckets[best_idx] or _normalize_clause_key(buckets[best_idx][-1].text) != key:
                buckets[best_idx].append(t_seg)
        else:
            orphan_segments.append(t_seg)

    # Re-anchor translations to the earliest contiguous overlapped empty ASR slot so
    # downstream sync look-ahead reclaims the full span without leading dead air.
    for idx in range(1, len(original_segments)):
        if not buckets[idx]:
            continue
        first_t = buckets[idx][0]
        target_idx = idx
        while target_idx > 0:
            prev_idx = target_idx - 1
            if buckets[prev_idx]:
                break
            prev_o = original_segments[prev_idx]
            cur_o = original_segments[target_idx]
            if any(prev_o.start <= orph.start <= cur_o.start for orph in orphan_segments):
                break
            if not _can_reclaim_empty_slot(prev_o, first_t):
                break
            target_idx = prev_idx
        if target_idx < idx:
            moved_t = buckets[idx].pop(0)
            buckets[target_idx].append(moved_t)

    merged: list[tuple[tuple[float, float, int, int], TranscriptSegment]] = []
    for idx, o_seg in enumerate(original_segments):
        joined = " ".join(seg.text for seg in buckets[idx]).strip()
        status = "ok" if joined else "unaligned_empty"
        aligned_seg = replace(
            o_seg,
            english_text=joined,
            translation_status=status,
        )
        merged.append(((aligned_seg.start, aligned_seg.end, 0, idx), aligned_seg))

    for pos, t_seg in enumerate(orphan_segments):
        orphan_seg = TranscriptSegment(
            index=-1,
            start=t_seg.start,
            end=t_seg.end,
            original_text="",
            english_text=t_seg.text,
            words=None,
            avg_logprob=t_seg.avg_logprob,
            no_speech_prob=t_seg.no_speech_prob,
            compression_ratio=None,
            temperature=None,
            translation_status="orphan_translation",
        )
        merged.append(((orphan_seg.start, orphan_seg.end, 1, pos), orphan_seg))

    merged.sort(key=lambda item: item[0])
    return [replace(seg, index=final_idx) for final_idx, (_, seg) in enumerate(merged)]


def _serialize_translation_segment(seg: TranslationSegment) -> dict[str, Any]:
    return asdict(seg)


def _deserialize_translation_segment(raw: dict[str, Any], *, index: int) -> TranslationSegment:
    try:
        start = float(raw["start"])
        end = float(raw["end"])
        if end < start:
            raise CheckpointCorruptedError(f"Invalid translated segment timestamps ({start} > {end}).")
        return TranslationSegment(
            index=index,
            start=start,
            end=end,
            text=str(raw["text"]),
            avg_logprob=float(raw["avg_logprob"]) if raw.get("avg_logprob") is not None else None,
            no_speech_prob=float(raw["no_speech_prob"]) if raw.get("no_speech_prob") is not None else None,
        )
    except CheckpointCorruptedError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointCorruptedError(f"Malformed translated segment in checkpoint: {exc}") from exc


def _resolve_translate_job_id(chunk_checkpoint_dir: Path, audio_path: Path, job_id: str | None) -> str:
    if job_id is not None:
        return validate_job_id(job_id)
    try:
        return validate_job_id(chunk_checkpoint_dir.name)
    except CheckpointValidationError:
        return derive_stable_job_id(str(audio_path), prefix="translate")


def _build_translate_fingerprint(
    engine: WhisperEngine,
    *,
    source_language: str,
    vad_filter: bool,
    beam_size: int,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
) -> str:
    decoded = _resolve_engine_decoder_options(
        engine,
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        initial_prompt=initial_prompt,
        vad_parameters=vad_parameters,
        word_timestamps=False,
        vad_filter=vad_filter,
        inherit_hallucination_threshold=False,
    )
    return compute_config_fingerprint(
        model_name=engine.model_size,
        device=engine.device,
        compute_type=engine.compute_type,
        vad_filter=vad_filter,
        word_timestamps=False,
        beam_size=beam_size,
        source_language=source_language,
        target_language="en",
        extra={
            "stage": "translate",
            "condition_on_previous_text": decoded.condition_on_previous_text,
            "no_repeat_ngram_size": decoded.no_repeat_ngram_size,
            "repetition_penalty": round(float(decoded.repetition_penalty), 6),
            "initial_prompt": decoded.initial_prompt,
            "vad_parameters": decoded.vad_parameters,
        },
    )


def _load_valid_translate_chunk(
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
        if cp.status != "completed" or cp.stage != "translate":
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


def translate_audio_chunks(
    chunks: list[AudioChunk] | Iterator[AudioChunk],
    transcription: TranscriptionResult,
    engine: WhisperEngine,
    *,
    vad_filter: bool = True,
    beam_size: int = RuntimeSettings.whisper_beam_size,
    condition_on_previous_text: bool | None = None,
    no_repeat_ngram_size: int | None = None,
    repetition_penalty: float | None = None,
    initial_prompt: str | None = None,
    vad_parameters: Mapping[str, Any] | VadOptions | None = None,
    chunk_checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    source_identity: SourceIdentity | None = None,
    config_fingerprint: str | None = None,
    progress_callback: SpeechProgressCallback | None = None,
) -> tuple[list[TranscriptSegment], TranslationResult]:
    """Generate English translation for transcribed audio and align to original segments."""
    started = time.perf_counter()
    decoder_options = _resolve_engine_decoder_options(
        engine,
        condition_on_previous_text=condition_on_previous_text,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        hallucination_silence_threshold=None,
        initial_prompt=initial_prompt,
        vad_parameters=vad_parameters,
        word_timestamps=False,
        vad_filter=vad_filter,
        inherit_hallucination_threshold=False,
    )
    source_lang = transcription.language_detection.language.lower()

    if not transcription.segments:
        return [], TranslationResult(
            source_language=source_lang,
            target_language="en",
            strategy="no_speech_detected",
            segments=[],
            processing_seconds=round(time.perf_counter() - started, 3),
            limitations=list(WHISPER_TRANSLATION_LIMITATIONS),
        )

    if source_lang == "en":
        passthrough_segments = [
            replace(seg, english_text=seg.original_text, translation_status="ok")
            for seg in transcription.segments
        ]
        trans_segments = [
            TranslationSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                text=seg.original_text,
                avg_logprob=seg.avg_logprob,
                no_speech_prob=seg.no_speech_prob,
            )
            for seg in transcription.segments
        ]
        if progress_callback is not None:
            progress_callback(
                SpeechProgress(
                    stage="translate",
                    chunk_index=0,
                    total_chunks=1,
                    processed_seconds=transcription.duration_seconds,
                    total_seconds=transcription.duration_seconds,
                    percent=100.0,
                    completed_chunks=1,
                    cached_chunk=False,
                    segments_in_chunk=len(trans_segments),
                )
            )
        return passthrough_segments, TranslationResult(
            source_language=source_lang,
            target_language="en",
            strategy="passthrough_english",
            segments=trans_segments,
            processing_seconds=round(time.perf_counter() - started, 3),
            limitations=list(WHISPER_TRANSLATION_LIMITATIONS),
        )

    ensure_translation_supported(engine.model_size)

    translated_segments: list[TranslationSegment] = []
    processed_seconds = 0.0
    completed_chunks = 0
    total_duration = max(transcription.duration_seconds, 0.001)

    resolved_job_id: str | None = None
    resolved_source: SourceIdentity | None = None
    resolved_fingerprint: str | None = None
    protected_dirs = protected_cache_dirs(engine.cache_paths)

    if chunk_checkpoint_dir is not None:
        chunk_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        resolved_job_id = _resolve_translate_job_id(
            chunk_checkpoint_dir, transcription.audio_path, job_id
        )
        resolved_source = source_identity or build_source_identity(
            str(transcription.audio_path),
            source_type="audio_file",
            file_path=transcription.audio_path,
            include_sha256=True,
        )
        resolved_fingerprint = config_fingerprint or _build_translate_fingerprint(
            engine,
            source_language=source_lang,
            vad_filter=vad_filter,
            beam_size=beam_size,
            condition_on_previous_text=decoder_options.condition_on_previous_text,
            no_repeat_ngram_size=decoder_options.no_repeat_ngram_size,
            repetition_penalty=decoder_options.repetition_penalty,
            initial_prompt=decoder_options.initial_prompt,
            vad_parameters=decoder_options.vad_parameters,
        )

    for chunk in chunks:
        cp_path: Path | None = None
        loaded_cp: ChunkCheckpoint | None = None
        if chunk_checkpoint_dir is not None and resolved_job_id and resolved_source and resolved_fingerprint:
            cp_path = ensure_within_directory(
                chunk_checkpoint_dir / f"translate_chunk_{chunk.index:04d}.json",
                chunk_checkpoint_dir,
            )
            loaded_cp = _load_valid_translate_chunk(
                cp_path,
                chunk_checkpoint_dir=chunk_checkpoint_dir,
                chunk=chunk,
                expected_job_id=resolved_job_id,
                expected_source=resolved_source,
                expected_fingerprint=resolved_fingerprint,
            )

        if loaded_cp is not None:
            chunk_trans_segments: list[TranslationSegment] = []
            try:
                for raw_seg in loaded_cp.segments:
                    chunk_trans_segments.append(
                        _deserialize_translation_segment(
                            raw_seg,
                            index=len(translated_segments) + len(chunk_trans_segments),
                        )
                    )
            except CheckpointCorruptedError:
                loaded_cp = None

        if loaded_cp is not None:
            translated_segments.extend(chunk_trans_segments)
            completed_chunks += 1
            processed_seconds += chunk.duration_seconds
            if progress_callback is not None:
                progress_callback(
                    SpeechProgress(
                        stage="translate",
                        chunk_index=chunk.index,
                        total_chunks=max(chunk.total_chunks_estimate, completed_chunks),
                        processed_seconds=processed_seconds,
                        total_seconds=transcription.duration_seconds,
                        percent=min(100.0, (processed_seconds / total_duration) * 100.0),
                        completed_chunks=completed_chunks,
                        cached_chunk=True,
                        segments_in_chunk=len(chunk_trans_segments),
                    )
                )
            continue

        try:
            raw_segments, _ = _call_engine_transcribe_chunk(
                engine,
                chunk.samples,
                task="translate",
                language=source_lang,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=False,
                decoder_options=decoder_options,
            )
        except (ModelLoadError, WhisperConfigError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(
                f"English translation failed on chunk {chunk.index} "
                f"(offset {chunk.offset_seconds:.2f}s): {exc}"
            ) from exc

        chunk_trans_segments = []
        for raw_seg in raw_segments:
            text = str(getattr(raw_seg, "text", "") or "").strip()
            if not text:
                continue
            seg_start = round(chunk.offset_seconds + float(raw_seg.start), 3)
            seg_end = round(chunk.offset_seconds + float(raw_seg.end), 3)
            if seg_end < seg_start:
                raise TranslationError(
                    f"Invalid translated segment timestamps ({seg_start} > {seg_end}) in chunk {chunk.index}."
                )
            avg_lp = getattr(raw_seg, "avg_logprob", None)
            no_sp = getattr(raw_seg, "no_speech_prob", None)
            chunk_trans_segments.append(
                TranslationSegment(
                    index=len(translated_segments) + len(chunk_trans_segments),
                    start=seg_start,
                    end=seg_end,
                    text=text,
                    avg_logprob=round(float(avg_lp), 4) if avg_lp is not None else None,
                    no_speech_prob=round(float(no_sp), 4) if no_sp is not None else None,
                )
            )

        translated_segments.extend(chunk_trans_segments)

        if cp_path is not None and resolved_job_id and resolved_source and resolved_fingerprint:
            cp = ChunkCheckpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION,
                job_id=resolved_job_id,
                stage="translate",
                chunk_index=chunk.index,
                start_seconds=round(chunk.offset_seconds, 3),
                end_seconds=round(chunk.offset_seconds + chunk.duration_seconds, 3),
                status="completed",
                model_name=engine.model_size,
                config_fingerprint=resolved_fingerprint,
                source_identity=resolved_source,
                detected_language=source_lang,
                language_probability=transcription.language_detection.language_probability,
                target_language="en",
                segments=[_serialize_translation_segment(s) for s in chunk_trans_segments],
            )
            atomic_write_json(cp_path, cp.to_dict(), protected_dirs=protected_dirs)

        completed_chunks += 1
        processed_seconds += chunk.duration_seconds
        if progress_callback is not None:
            progress_callback(
                SpeechProgress(
                    stage="translate",
                    chunk_index=chunk.index,
                    total_chunks=max(chunk.total_chunks_estimate, completed_chunks),
                    processed_seconds=processed_seconds,
                    total_seconds=transcription.duration_seconds,
                    percent=min(100.0, (processed_seconds / total_duration) * 100.0),
                    completed_chunks=completed_chunks,
                    cached_chunk=False,
                    segments_in_chunk=len(chunk_trans_segments),
                )
            )

    if transcription.segments and not translated_segments:
        raise TranslationError(
            "English translation produced empty output despite non-empty source transcription."
        )

    aligned_segments = align_translations_to_segments(
        transcription.segments,
        translated_segments,
    )
    elapsed = round(time.perf_counter() - started, 3)
    return aligned_segments, TranslationResult(
        source_language=source_lang,
        target_language="en",
        strategy="whisper_translate",
        segments=translated_segments,
        processing_seconds=elapsed,
        limitations=list(WHISPER_TRANSLATION_LIMITATIONS),
    )
