"""Phase 7.1 tests for atomic checkpoints, source/config invalidation, disk checks, and temp safety."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from dubflow.config import CachePaths
from dubflow.pipeline.checkpoint import (
    CheckpointCorruptedError,
    CheckpointNotFoundError,
    CheckpointValidationError,
    ChunkCheckpoint,
    JobCheckpoint,
    StageState,
    build_source_identity,
    chunk_checkpoint_path,
    compute_config_fingerprint,
    derive_stable_job_id,
    job_checkpoint_path,
    load_chunk_checkpoint,
    load_job_checkpoint,
    protected_cache_dirs,
    save_chunk_checkpoint,
    save_job_checkpoint,
    validate_job_id,
)
from dubflow.utils import storage
from dubflow.utils.storage import (
    AtomicWriteError,
    InsufficientDiskSpaceError,
    StorageSafetyError,
    atomic_write_json,
    cleanup_stale_temp_files,
    ensure_within_directory,
    require_free_space,
)


def test_atomic_write_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    media = paths.audio / "sample.wav"
    media.write_bytes(b"RIFFwave")

    src_id = build_source_identity(
        "https://www.youtube.com/watch?v=ozUxDbKe8_4",
        source_type="youtube_url",
        file_path=media,
        include_sha256=True,
    )
    fp = compute_config_fingerprint(model_name="small", source_language="hi")
    job_id = derive_stable_job_id(src_id.source_uri, prefix="ozUxDbKe8_4")

    job = JobCheckpoint(
        job_id=job_id,
        source_identity=src_id,
        config_fingerprint=fp,
        model_name="small",
        source_language="hi",
        status="in_progress",
        stages={
            "ingest": StageState(stage_name="ingest", status="completed", completed_units=1, total_units=1),
            "transcribe": StageState(stage_name="transcribe", status="in_progress", completed_units=1, total_units=3),
        },
        completed_chunks={"transcribe": [0]},
        pending_chunks={"transcribe": [1, 2]},
    )
    saved_job_path = save_job_checkpoint(job, paths)
    assert saved_job_path == job_checkpoint_path(paths, job_id)
    assert saved_job_path.parent.parent == paths.chunks

    loaded_job = load_job_checkpoint(
        job_id,
        paths,
        expected_source=src_id,
        expected_config_fingerprint=fp,
    )
    assert loaded_job.job_id == job_id
    assert loaded_job.stages["ingest"].status == "completed"
    assert loaded_job.completed_chunks == {"transcribe": [0]}

    chunk = ChunkCheckpoint(
        job_id=job_id,
        stage="transcribe",
        chunk_index=0,
        start_seconds=0.0,
        end_seconds=600.0,
        status="completed",
        model_name="small",
        config_fingerprint=fp,
        source_identity=src_id,
        detected_language="hi",
        language_probability=0.99,
        segments=[{"index": 0, "start": 0.5, "end": 4.2, "original_text": "नमस्ते"}],
    )
    saved_chunk_path = save_chunk_checkpoint(chunk, paths)
    assert saved_chunk_path == chunk_checkpoint_path(paths, job_id, 0)
    assert saved_chunk_path.name == "chunk_0000.json"

    loaded_chunk = load_chunk_checkpoint(
        job_id,
        0,
        paths,
        expected_source=src_id,
        expected_config_fingerprint=fp,
        expected_stage="transcribe",
    )
    assert loaded_chunk.detected_language == "hi"
    assert loaded_chunk.segments[0]["original_text"] == "नमस्ते"


def test_atomic_write_preserves_prior_checkpoint_and_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "Chunks" / "job_1" / "job.json"
    atomic_write_json(target, {"version": 1, "status": "valid"})
    original_bytes = target.read_bytes()

    def failing_replace(src: str, dst: str) -> None:
        raise OSError("Simulated disk I/O error during os.replace")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(AtomicWriteError, match="Simulated disk I/O error"):
        atomic_write_json(target, {"version": 2, "status": "new"})

    assert target.read_bytes() == original_bytes
    assert [p for p in target.parent.iterdir() if p.suffix == ".tmp"] == []


def test_corrupted_and_missing_checkpoint_handling(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    with pytest.raises(CheckpointNotFoundError):
        load_job_checkpoint("missing_job_01", paths)

    bad_job_file = job_checkpoint_path(paths, "corrupt_job_01")
    bad_job_file.parent.mkdir(parents=True, exist_ok=True)
    bad_job_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError, match="Corrupted checkpoint"):
        load_job_checkpoint("corrupt_job_01", paths)

    bad_chunk_file = chunk_checkpoint_path(paths, "corrupt_job_01", 2)
    bad_chunk_file.write_text('{"schema_version": 999}', encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError, match="Unsupported chunk checkpoint version"):
        load_chunk_checkpoint("corrupt_job_01", 2, paths)


def test_source_identity_and_config_fingerprint_mismatch_invalidation(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    media = paths.audio / "clip.wav"
    media.write_bytes(b"original-audio-bytes")

    src_id = build_source_identity(
        "https://www.youtube.com/watch?v=ozUxDbKe8_4",
        source_type="youtube_url",
        file_path=media,
        include_sha256=True,
    )
    fp = compute_config_fingerprint(model_name="small", compute_type="int8")
    job = JobCheckpoint(
        job_id="job_mismatch_01",
        source_identity=src_id,
        config_fingerprint=fp,
        model_name="small",
    )
    save_job_checkpoint(job, paths)

    # Modify source file content -> SHA-256 and size change!
    media.write_bytes(b"modified-audio-bytes-longer")
    changed_src = build_source_identity(
        "https://www.youtube.com/watch?v=ozUxDbKe8_4",
        source_type="youtube_url",
        file_path=media,
        include_sha256=True,
    )
    with pytest.raises(CheckpointValidationError, match="size mismatch"):
        load_job_checkpoint("job_mismatch_01", paths, expected_source=changed_src)

    # Same file size, altered byte content with identical mtime -> SHA-256 mismatch!
    media2 = paths.audio / "clip2.wav"
    media2.write_bytes(b"original-audio-byteX")
    assert src_id.mtime_ns is not None
    os.utime(media2, ns=(src_id.mtime_ns, src_id.mtime_ns))
    same_size_diff_hash = build_source_identity(
        "https://www.youtube.com/watch?v=ozUxDbKe8_4",
        source_type="youtube_url",
        file_path=media2,
        include_sha256=True,
    )
    with pytest.raises(CheckpointValidationError, match="SHA-256 mismatch"):
        load_job_checkpoint("job_mismatch_01", paths, expected_source=same_size_diff_hash)

    # Changed config fingerprint -> invalidates checkpoint!
    new_fp = compute_config_fingerprint(model_name="medium", compute_type="int8")
    with pytest.raises(CheckpointValidationError, match="configuration fingerprint mismatch"):
        load_job_checkpoint(
            "job_mismatch_01",
            paths,
            expected_source=src_id,
            expected_config_fingerprint=new_fp,
        )


@pytest.mark.parametrize(
    "bad_id",
    ["", ".", "..", "../escape", "sub/dir", r"sub\dir", "bad id", "C:drive", "a"],
)
def test_invalid_job_ids_and_path_traversal_prevention(tmp_path: Path, bad_id: str) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    with pytest.raises(CheckpointValidationError):
        validate_job_id(bad_id)
    with pytest.raises(CheckpointValidationError):
        job_checkpoint_path(paths, bad_id)

    with pytest.raises(StorageSafetyError, match="escapes allowed directory"):
        ensure_within_directory(tmp_path / "outside.json", paths.chunks)


def test_disk_space_sufficient_insufficient_and_safety_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "DubFlow_Cache" / "Output" / "future.mp4"
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _: 2_000_000)

    # 1,000,000 + max(200,000, 15% = 150,000) = 1,200,000 <= 2,000,000 -> passes
    res = require_free_space(
        target,
        estimated_bytes=1_000_000,
        safety_margin_bytes=200_000,
        safety_margin_ratio=0.15,
    )
    assert res.sufficient is True
    assert res.safety_margin_bytes == 200_000
    assert res.required_bytes == 1_200_000

    # Ratio margin 25% of 1,800,000 = 450,000 -> required 2,250,000 > 2,000,000 -> fails!
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        require_free_space(
            target,
            estimated_bytes=1_800_000,
            safety_margin_bytes=100_000,
            safety_margin_ratio=0.25,
        )
    assert exc_info.value.required_bytes == 2_250_000
    assert exc_info.value.available_bytes == 2_000_000
    assert exc_info.value.safety_margin_bytes == 450_000


def test_stale_temp_cleanup_dry_run_authorization_protected_and_active_files(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    protected = protected_cache_dirs(paths)
    approved = (paths.temp,)

    now = time.time()
    stale_orphan = paths.temp / "old.part.mp4"
    stale_active = paths.temp / "active_job.part.wav"
    fresh_file = paths.temp / "recent.part.mp3"
    protected_dl = paths.downloads / "source.mp4"

    stale_orphan.write_bytes(b"123456")
    stale_active.write_bytes(b"active")
    fresh_file.write_bytes(b"fresh")
    protected_dl.write_bytes(b"source-video")

    os.utime(stale_orphan, (now - 7200, now - 7200))
    os.utime(stale_active, (now - 7200, now - 7200))
    os.utime(fresh_file, (now - 30, now - 30))

    # 1) Default dry-run reports candidates without deleting
    dry_report = cleanup_stale_temp_files(
        paths.temp,
        approved_temp_dirs=approved,
        protected_dirs=protected,
        min_age_seconds=3600.0,
        active_paths=(stale_active,),
        now_timestamp=now,
    )
    assert dry_report.dry_run is True
    assert dry_report.candidates == (stale_orphan,)
    assert dry_report.skipped_active == (stale_active,)
    assert dry_report.deleted == ()
    assert dry_report.reclaimed_bytes == 6
    assert stale_orphan.exists()

    # 2) dry_run=False without authorize_delete=True is refused
    with pytest.raises(StorageSafetyError, match="Explicit authorization"):
        cleanup_stale_temp_files(
            paths.temp,
            approved_temp_dirs=approved,
            protected_dirs=protected,
            dry_run=False,
        )

    # 3) Protected and unapproved directories are refused
    for forbidden in (paths.downloads, paths.output, paths.transcripts, paths.models, paths.audio):
        with pytest.raises(StorageSafetyError):
            cleanup_stale_temp_files(
                forbidden,
                approved_temp_dirs=approved,
                protected_dirs=protected,
                dry_run=False,
                authorize_delete=True,
            )
        with pytest.raises(StorageSafetyError):
            atomic_write_json(forbidden / "evil.json", {"x": 1}, protected_dirs=protected)

    # 4) Authorized cleanup removes only stale_orphan; preserves active, fresh, and downloads!
    clean_report = cleanup_stale_temp_files(
        paths.temp,
        approved_temp_dirs=approved,
        protected_dirs=protected,
        min_age_seconds=3600.0,
        active_paths=(stale_active,),
        dry_run=False,
        authorize_delete=True,
        now_timestamp=now,
    )
    assert clean_report.deleted == (stale_orphan,)
    assert not stale_orphan.exists()
    assert stale_active.exists()
    assert fresh_file.exists()
    assert protected_dl.exists()


# ---------------------------------------------------------------------------
# Phase 7.2: Transcription & translation chunk checkpointing and resume tests
# ---------------------------------------------------------------------------


def _write_synth_wav(path: Path, seconds: float, sample_rate: int = 16000) -> None:
    import numpy as np
    import soundfile as sf

    total_frames = int(seconds * sample_rate)
    t = np.linspace(0, seconds, total_frames, endpoint=False, dtype=np.float32)
    samples = 0.15 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")


class _FakeWord:
    def __init__(self, start: float, end: float, word: str, probability: float = 0.9) -> None:
        self.start = start
        self.end = end
        self.word = word
        self.probability = probability


class _FakeSegment:
    def __init__(
        self,
        start: float,
        end: float,
        text: str,
        words: list[_FakeWord] | None = None,
        avg_logprob: float | None = -0.2,
        no_speech_prob: float | None = 0.02,
        compression_ratio: float | None = 1.1,
        temperature: float | None = 0.0,
    ) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.words = words
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob
        self.compression_ratio = compression_ratio
        self.temperature = temperature


class _FakeInfo:
    def __init__(
        self,
        language: str,
        language_probability: float,
        all_language_probs: list[tuple[str, float]] | None = None,
    ) -> None:
        self.language = language
        self.language_probability = language_probability
        self.all_language_probs = all_language_probs


def test_transcription_checkpoints_fresh_interrupt_and_resume_preserves_order(tmp_path: Path) -> None:
    import json

    from dubflow.pipeline.transcriber import (
        SpeechProgress,
        TranscriptionError,
        WhisperEngine,
        iter_audio_chunks,
        transcribe_audio_chunks,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "long_clip.wav"
    _write_synth_wav(wav_path, seconds=6.0)
    ckpt_dir = paths.chunks / "job_transcribe_resume"
    src_id = build_source_identity(str(wav_path), source_type="wav", file_path=wav_path, include_sha256=True)

    chunks = list(iter_audio_chunks(wav_path, max_chunk_seconds=2))
    total_chunks = len(chunks)
    assert total_chunks >= 3
    fail_at = total_chunks - 1

    calls: list[tuple[int, str | None]] = []
    chunk_counter = {"idx": 0}
    should_fail_last = {"enabled": True}

    class InterruptibleModel:
        def transcribe(self, samples, **kwargs):
            idx = chunk_counter["idx"]
            chunk_counter["idx"] += 1
            calls.append((idx, kwargs.get("language")))
            if idx == fail_at and should_fail_last["enabled"]:
                raise RuntimeError(f"Simulated crash at chunk {fail_at}")
            seg = _FakeSegment(
                start=0.2,
                end=0.9,
                text=f"Seg chunk {idx}",
                words=[_FakeWord(0.2, 0.5, "Seg", 0.91), _FakeWord(0.55, 0.9, f"chunk{idx}", 0.88)],
            )
            return iter([seg]), _FakeInfo("hi", 0.94)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: InterruptibleModel())

    # 1) Interrupted run: chunks 0..fail_at-1 succeed and persist; chunk fail_at raises.
    with pytest.raises(TranscriptionError, match=f"chunk {fail_at}"):
        transcribe_audio_chunks(
            chunks,
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_transcribe_resume",
            source_identity=src_id,
        )

    for i in range(fail_at):
        ckpt_file = ckpt_dir / f"transcribe_chunk_{i:04d}.json"
        assert ckpt_file.exists()
        payload = json.loads(ckpt_file.read_text(encoding="utf-8"))
        assert payload["status"] == "completed"
    assert not (ckpt_dir / f"transcribe_chunk_{fail_at:04d}.json").exists()

    # 2) Resume run: cached chunks are skipped; only fail_at calls model.transcribe.
    calls.clear()
    chunk_counter["idx"] = fail_at
    should_fail_last["enabled"] = False
    progress_events: list[SpeechProgress] = []

    result = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_transcribe_resume",
        source_identity=src_id,
        progress_callback=progress_events.append,
    )

    assert calls == [(fail_at, "hi")]
    assert result.language_detection.language == "hi"
    assert [s.index for s in result.segments] == list(range(total_chunks))
    assert [s.original_text for s in result.segments] == [f"Seg chunk {i}" for i in range(total_chunks)]
    # Verify chunk offsets were preserved in chronological order for segments and words.
    for i, chunk in enumerate(chunks):
        assert result.segments[i].start == pytest.approx(chunk.offset_seconds + 0.2, abs=1e-3)
        assert result.segments[i].words is not None
        assert result.segments[i].words[0].start == pytest.approx(chunk.offset_seconds + 0.2, abs=1e-3)
        assert result.segments[i].words[1].end == pytest.approx(chunk.offset_seconds + 0.9, abs=1e-3)
    # Progress callback reports cached vs newly computed chunks accurately.
    assert [e.cached_chunk for e in progress_events] == ([True] * fail_at) + [False]
    assert [e.completed_chunks for e in progress_events] == list(range(1, total_chunks + 1))
    assert all(e.completed_chunks <= e.total_chunks for e in progress_events)
    assert progress_events[-1].total_chunks == total_chunks

    # 3) Full reuse run: 0 model calls.
    calls.clear()
    reused = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_transcribe_resume",
        source_identity=src_id,
    )
    assert calls == []
    assert [s.original_text for s in reused.segments] == [f"Seg chunk {i}" for i in range(total_chunks)]


def test_transcription_checkpoint_invalidates_corrupt_incomplete_source_and_config_mismatch(tmp_path: Path) -> None:
    import json
    import numpy as np
    import soundfile as sf

    from dubflow.pipeline.transcriber import WhisperEngine, iter_audio_chunks, transcribe_audio_chunks

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "clip.wav"
    _write_synth_wav(wav_path, seconds=4.0)
    ckpt_dir = paths.chunks / "job_invalidation"
    src_id = build_source_identity(str(wav_path), source_type="wav", file_path=wav_path, include_sha256=True)
    chunks = list(iter_audio_chunks(wav_path, max_chunk_seconds=2))
    total_chunks = len(chunks)
    assert total_chunks >= 2

    call_count = {"n": 0}

    class DeterministicModel:
        def transcribe(self, samples, **kwargs):
            call_count["n"] += 1
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"call-{call_count['n']}")]), _FakeInfo("en", 0.98)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: DeterministicModel())

    # Fresh run caches all chunks.
    transcribe_audio_chunks(
        chunks,
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_invalidation",
        source_identity=src_id,
    )
    assert call_count["n"] == total_chunks

    # 1) Corrupt chunk 0 and mark chunk 1 as incomplete -> only those 2 reprocess.
    (ckpt_dir / "transcribe_chunk_0000.json").write_text("{corrupt", encoding="utf-8")
    ckpt1_path = ckpt_dir / "transcribe_chunk_0001.json"
    ckpt1_data = json.loads(ckpt1_path.read_text(encoding="utf-8"))
    ckpt1_data["status"] = "in_progress"
    ckpt1_path.write_text(json.dumps(ckpt1_data), encoding="utf-8")

    call_count["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_invalidation",
        source_identity=src_id,
    )
    assert call_count["n"] == 2

    # 2) Config mismatch (different beam_size) invalidates all chunks.
    call_count["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        beam_size=3,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_invalidation",
        source_identity=src_id,
    )
    assert call_count["n"] == total_chunks

    # 3) Source identity mismatch (modified audio content / sha256) invalidates all chunks.
    t = np.linspace(0, 4.0, 4 * 16000, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.25 * np.sin(2 * np.pi * 660.0 * t).astype(np.float32), 16000, subtype="PCM_16")
    new_src_id = build_source_identity(str(wav_path), source_type="wav", file_path=wav_path, include_sha256=True)
    assert new_src_id.sha256 != src_id.sha256

    call_count["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        beam_size=3,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_invalidation",
        source_identity=new_src_id,
    )
    assert call_count["n"] == total_chunks


def test_interrupted_checkpoint_write_preserves_prior_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from dubflow.pipeline.transcriber import WhisperEngine, iter_audio_chunks, transcribe_audio_chunks

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "write_fail.wav"
    _write_synth_wav(wav_path, seconds=4.0)
    ckpt_dir = paths.chunks / "job_write_fail"

    class SimpleModel:
        def transcribe(self, samples, **kwargs):
            return iter([_FakeSegment(start=0.1, end=0.8, text="Hello")]), _FakeInfo("en", 0.99)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: SimpleModel())
    real_replace = os.replace
    replace_calls = {"n": 0}

    def fail_on_second_chunk_replace(src: str, dst: str) -> None:
        replace_calls["n"] += 1
        if replace_calls["n"] == 2:
            raise OSError("Simulated disk I/O error during chunk 1 checkpoint replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_second_chunk_replace)

    with pytest.raises(AtomicWriteError, match="Simulated disk I/O error"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=4.0,
            engine=engine,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_write_fail",
        )

    # Chunk 0 remained intact and valid; chunk 1 did not leave a partial or .tmp file.
    chunk0 = json.loads((ckpt_dir / "transcribe_chunk_0000.json").read_text(encoding="utf-8"))
    assert chunk0["status"] == "completed"
    assert not (ckpt_dir / "transcribe_chunk_0001.json").exists()
    assert not list(ckpt_dir.glob("*.tmp"))


def test_translation_checkpoints_resume_alignment_and_unaligned_empty(tmp_path: Path) -> None:
    from dubflow.pipeline.speech import process_audio_speech
    from dubflow.pipeline.transcriber import SpeechProgress, WhisperEngine, iter_audio_chunks
    from dubflow.pipeline.translator import TranslationError, translate_audio_chunks

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "hindi_long.wav"
    _write_synth_wav(wav_path, seconds=4.0)
    ckpt_dir = paths.chunks / "job_translate_resume"
    total_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))
    assert total_chunks >= 2

    transcribe_calls = {"n": 0}
    translate_calls: list[int] = []
    translate_idx = {"n": 0}
    fail_translate_chunk_1 = {"enabled": True}

    class BilingualModel:
        def transcribe(self, samples, **kwargs):
            if kwargs["task"] == "transcribe":
                idx = transcribe_calls["n"]
                transcribe_calls["n"] += 1
                if idx == 1:
                    # Chunk 1 has two segments; translation omits the second to test unaligned_empty.
                    return (
                        iter(
                            [
                                _FakeSegment(start=0.1, end=0.5, text="Kya haal"),
                                _FakeSegment(start=0.6, end=1.0, text="Sab theek"),
                            ]
                        ),
                        _FakeInfo("hi", 0.96),
                    )
                return iter([_FakeSegment(start=0.1, end=0.8, text=f"Hindi-{idx}")]), _FakeInfo("hi", 0.96)

            idx = translate_idx["n"]
            translate_idx["n"] += 1
            translate_calls.append(idx)
            if idx == 1 and fail_translate_chunk_1["enabled"]:
                raise RuntimeError("Simulated translation crash on chunk 1")
            if idx == 1:
                # Only translates first segment of chunk 1; second remains unaligned_empty without fabrication.
                return iter([_FakeSegment(start=0.1, end=0.5, text="How are you")]), _FakeInfo("hi", 0.96)
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"English-{idx}")]), _FakeInfo("hi", 0.96)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: BilingualModel())

    # 1) Interrupted run: transcription completes all chunks, translation saves chunk 0 then fails on chunk 1.
    with pytest.raises(TranslationError, match="English translation failed on chunk 1"):
        process_audio_speech(
            wav_path,
            cache_paths=paths,
            max_chunk_seconds=2,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_translate_resume",
            engine=engine,
        )

    for i in range(total_chunks):
        assert (ckpt_dir / f"transcribe_chunk_{i:04d}.json").exists()
    assert (ckpt_dir / "translate_chunk_0000.json").exists()
    assert not (ckpt_dir / "translate_chunk_0001.json").exists()

    # 2) Resume run: 0 transcribe calls, chunk 0 translation reused, remaining chunks translated.
    transcribe_calls["n"] = 0
    translate_calls.clear()
    translate_idx["n"] = 1
    fail_translate_chunk_1["enabled"] = False
    events: list[SpeechProgress] = []

    resumed = process_audio_speech(
        wav_path,
        cache_paths=paths,
        max_chunk_seconds=2,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_translate_resume",
        engine=engine,
        progress_callback=events.append,
    )

    assert transcribe_calls["n"] == 0
    assert translate_calls == list(range(1, total_chunks))
    for i in range(total_chunks):
        assert (ckpt_dir / f"translate_chunk_{i:04d}.json").exists()

    assert [s.index for s in resumed.transcription.segments] == list(range(total_chunks + 1))
    assert resumed.transcription.segments[0].english_text == "English-0"
    assert resumed.transcription.segments[0].translation_status == "ok"
    assert resumed.transcription.segments[1].english_text == "How are you"
    assert resumed.transcription.segments[1].translation_status == "ok"
    assert resumed.transcription.segments[2].english_text == ""
    assert resumed.transcription.segments[2].translation_status == "unaligned_empty"

    translate_events = [e for e in events if e.stage == "translate"]
    assert translate_events[0].cached_chunk is True
    assert all(e.cached_chunk is False for e in translate_events[1:])
    assert [e.completed_chunks for e in translate_events] == list(range(1, total_chunks + 1))

    # 3) Second full resume run reuses all transcription and translation chunks with zero model calls.
    transcribe_calls["n"] = 0
    translate_calls.clear()
    events_again: list[SpeechProgress] = []
    resumed_again = process_audio_speech(
        wav_path,
        cache_paths=paths,
        max_chunk_seconds=2,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_translate_resume",
        engine=engine,
        progress_callback=events_again.append,
    )
    assert transcribe_calls["n"] == 0
    assert translate_calls == []
    assert [s.translation_status for s in resumed_again.transcription.segments[:3]] == ["ok", "ok", "unaligned_empty"]
    assert len(resumed_again.translation.segments) == total_chunks
    assert all(e.cached_chunk is True for e in events_again)


def test_language_detection_delays_lock_on_silent_or_low_conf_chunks_and_supports_override(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import (
        TranscriptionError,
        WhisperEngine,
        iter_audio_chunks,
        transcribe_audio_chunks,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "intro_music_then_hindi.wav"
    _write_synth_wav(wav_path, seconds=6.0)
    total_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))
    assert total_chunks >= 3

    # Case A: Chunk 0 is music/silence (0 segments, low-prob false "en"), chunk 1 has clear Hindi speech.
    # Language must NOT lock to "en" on chunk 0; chunk 1 locks "hi" and remaining chunks use "hi".
    seen_langs_a: list[str | None] = []
    call_idx_a = {"n": 0}

    class SilentIntroModel:
        def transcribe(self, samples, **kwargs):
            idx = call_idx_a["n"]
            call_idx_a["n"] += 1
            seen_langs_a.append(kwargs.get("language"))
            if idx == 0:
                return iter([]), _FakeInfo("en", 0.32)
            if idx == 1:
                return iter([_FakeSegment(start=0.2, end=0.9, text="Namaste")]), _FakeInfo("hi", 0.94)
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"Hi-{idx}")]), _FakeInfo("hi", 0.95)

    engine_a = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: SilentIntroModel())
    res_a = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_a,
    )
    assert seen_langs_a == [None, None] + (["hi"] * (total_chunks - 2))
    assert res_a.language_detection.language == "hi"
    assert res_a.language_detection.language_probability == pytest.approx(0.94)
    assert res_a.segments[0].original_text == "Namaste"
    assert len(res_a.segments) == total_chunks - 1

    # Case B: Chunk 0 has ambiguous low-confidence speech, chunk 1 reliably locks "hi" -> chunk 0 is re-transcribed.
    seen_calls_b: list[tuple[int, str | None]] = []

    class AmbiguousThenConfidentModel:
        def __init__(self) -> None:
            self.seq = 0

        def transcribe(self, samples, **kwargs):
            self.seq += 1
            lang_arg = kwargs.get("language")
            seen_calls_b.append((self.seq, lang_arg))
            if self.seq == 1:
                return iter([_FakeSegment(start=0.1, end=0.8, text="uncertain")]), _FakeInfo("en", 0.35)
            if self.seq == 2:
                return iter([_FakeSegment(start=0.1, end=0.8, text="Namaste")]), _FakeInfo("hi", 0.93)
            if self.seq == 3:
                # Re-transcription of tentative chunk 0 with locked language="hi"
                assert lang_arg == "hi"
                return iter([_FakeSegment(start=0.1, end=0.8, text="Pranam")]), _FakeInfo("hi", 0.93)
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"Chunk-{self.seq}")]), _FakeInfo("hi", 0.93)

    engine_b = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: AmbiguousThenConfidentModel(),
    )
    res_b = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_b,
    )
    assert res_b.language_detection.language == "hi"
    assert res_b.segments[0].original_text == "Pranam"
    assert res_b.segments[1].original_text == "Namaste"
    assert seen_calls_b[2][1] == "hi"
    assert seen_calls_b[3][1] == "hi"

    # Case C: All chunks low-confidence -> warning in non-strict mode, error in strict mode.
    class AlwaysLowConfidenceModel:
        def transcribe(self, samples, **kwargs):
            return iter([_FakeSegment(start=0.1, end=0.8, text="hmm")]), _FakeInfo("nn", 0.25)

    engine_c = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: AlwaysLowConfidenceModel(),
    )
    with pytest.warns(UserWarning, match="Low-confidence language detection"):
        res_c = transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine_c,
        )
    assert res_c.language_detection.language == "nn"

    with pytest.raises(TranscriptionError, match="Low-confidence language detection"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine_c,
            strict_language_detection=True,
        )

    # Case D: Explicit user language locks immediately across all chunks.
    seen_langs_d: list[str | None] = []

    class ExplicitLangModel:
        def transcribe(self, samples, **kwargs):
            seen_langs_d.append(kwargs.get("language"))
            return iter([_FakeSegment(start=0.1, end=0.8, text="Hola")]), _FakeInfo("es", 0.99)

    engine_d = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: ExplicitLangModel())
    res_d = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_d,
        language="es",
    )
    assert seen_langs_d == ["es"] * total_chunks
    assert res_d.language_detection.language == "es"
    assert res_d.language_detection.language_probability is None


def test_transcribe_without_checkpoint_dir_preserves_legacy_behavior(tmp_path: Path) -> None:
    from dubflow.pipeline.speech import process_audio_speech
    from dubflow.pipeline.transcriber import SpeechProgress, WhisperEngine, iter_audio_chunks

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "legacy.wav"
    _write_synth_wav(wav_path, seconds=4.0)
    expected_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))

    class LegacyModel:
        def transcribe(self, samples, **kwargs):
            return iter([_FakeSegment(start=0.1, end=0.8, text="Hello world")]), _FakeInfo("en", 0.99)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: LegacyModel())
    events: list[SpeechProgress] = []
    res = process_audio_speech(
        wav_path,
        cache_paths=paths,
        max_chunk_seconds=2,
        engine=engine,
        progress_callback=events.append,
    )

    assert res.transcription.language_detection.language == "en"
    assert len(res.transcription.segments) == expected_chunks
    assert list(paths.chunks.iterdir()) == []
    assert all(e.cached_chunk is False for e in events)
    transcribe_events = [e for e in events if e.stage == "transcribe"]
    assert len(transcribe_events) == expected_chunks
    assert transcribe_events[-1].completed_chunks == transcribe_events[-1].total_chunks == expected_chunks
    assert events[-1].stage == "translate"


def test_missing_language_probability_does_not_lock_and_respects_override(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import (
        TranscriptionError,
        WhisperEngine,
        iter_audio_chunks,
        transcribe_audio_chunks,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "missing_prob.wav"
    _write_synth_wav(wav_path, seconds=6.0)
    total_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))
    assert total_chunks >= 3

    # 1) Speech chunk 0 has language_probability=None -> MUST NOT lock; chunk 1 locks "hi" & re-transcribes chunk 0.
    seen_calls_speech_none: list[tuple[int, str | None]] = []

    class SpeechMissingProbThenConfidentModel:
        def __init__(self) -> None:
            self.seq = 0

        def transcribe(self, samples, **kwargs):
            self.seq += 1
            lang_arg = kwargs.get("language")
            seen_calls_speech_none.append((self.seq, lang_arg))
            if self.seq == 1:
                return iter([_FakeSegment(start=0.1, end=0.8, text="ambiguous")]), _FakeInfo("en", None)  # type: ignore[arg-type]
            if self.seq == 2:
                return iter([_FakeSegment(start=0.1, end=0.8, text="Namaste")]), _FakeInfo("hi", 0.94)
            if self.seq == 3:
                assert lang_arg == "hi"
                return iter([_FakeSegment(start=0.1, end=0.8, text="Pranam")]), _FakeInfo("hi", 0.94)
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"Seg-{self.seq}")]), _FakeInfo("hi", 0.94)

    engine_1 = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: SpeechMissingProbThenConfidentModel(),
    )
    res_1 = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_1,
    )
    assert seen_calls_speech_none[:3] == [(1, None), (2, None), (3, "hi")]
    assert res_1.language_detection.language == "hi"
    assert res_1.language_detection.language_probability == pytest.approx(0.94)
    assert res_1.segments[0].original_text == "Pranam"
    assert res_1.segments[1].original_text == "Namaste"

    # 2) Silent chunk 0 with language_probability=None (even when cached in checkpoint) MUST NOT lock;
    # later chunk 1 reliably locks "hi" cleanly on both fresh run and resumed run.
    ckpt_dir = paths.chunks / "job_silent_none_prob"
    seen_langs_silent: list[str | None] = []
    call_idx_silent = {"n": 0}
    fail_chunk_2 = {"enabled": True}

    class SilentMissingProbThenReliableModel:
        def transcribe(self, samples, **kwargs):
            idx = call_idx_silent["n"]
            call_idx_silent["n"] += 1
            seen_langs_silent.append(kwargs.get("language"))
            if idx == 0:
                return iter([]), _FakeInfo("en", None)  # type: ignore[arg-type]
            if idx == 1:
                return iter([_FakeSegment(start=0.1, end=0.8, text="Namaste")]), _FakeInfo("hi", 0.95)
            if idx == 2 and fail_chunk_2["enabled"]:
                raise RuntimeError("Interrupt before chunk 2")
            return iter([_FakeSegment(start=0.1, end=0.8, text=f"Hi-{idx}")]), _FakeInfo("hi", 0.95)

    engine_2 = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: SilentMissingProbThenReliableModel(),
    )
    with pytest.raises(TranscriptionError, match="chunk 2"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine_2,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_silent_none_prob",
        )
    assert seen_langs_silent == [None, None, "hi"]

    # Resume: chunk 0 (silent, prob=None) and chunk 1 (speech, prob=0.95) are cached;
    # chunk 2 receives locked "hi" (NOT "en" from chunk 0).
    seen_langs_silent.clear()
    call_idx_silent["n"] = 2
    fail_chunk_2["enabled"] = False
    res_2 = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_2,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_silent_none_prob",
    )
    assert seen_langs_silent == ["hi"] * (total_chunks - 2)
    assert res_2.language_detection.language == "hi"
    assert res_2.language_detection.language_probability == pytest.approx(0.95)

    # 3) All speech chunks have missing probability -> non-strict warns without fabricating prob; strict raises.
    class AlwaysNoneProbModel:
        def transcribe(self, samples, **kwargs):
            return iter([_FakeSegment(start=0.1, end=0.8, text="hmm")]), _FakeInfo("en", None)  # type: ignore[arg-type]

    engine_3 = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: AlwaysNoneProbModel(),
    )
    with pytest.warns(UserWarning, match="unavailable probability"):
        res_3 = transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine_3,
        )
    assert res_3.language_detection.language == "en"
    assert res_3.language_detection.language_probability is None

    with pytest.raises(TranscriptionError, match="unavailable probability"):
        transcribe_audio_chunks(
            iter_audio_chunks(wav_path, max_chunk_seconds=2),
            audio_path=wav_path,
            total_duration_seconds=6.0,
            engine=engine_3,
            strict_language_detection=True,
        )

    # 4) Explicit override locks language immediately even when info.language_probability is None & strict=True.
    seen_langs_override: list[str | None] = []

    class OverrideMissingProbModel:
        def transcribe(self, samples, **kwargs):
            seen_langs_override.append(kwargs.get("language"))
            return iter([_FakeSegment(start=0.1, end=0.8, text="Bonjour")]), _FakeInfo("fr", None)  # type: ignore[arg-type]

    engine_4 = WhisperEngine(
        model_size="small",
        cache_paths=paths,
        model_factory=lambda *a, **k: OverrideMissingProbModel(),
    )
    res_4 = transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=6.0,
        engine=engine_4,
        language="fr",
        strict_language_detection=True,
    )
    assert seen_langs_override == ["fr"] * total_chunks
    assert res_4.language_detection.language == "fr"
    assert res_4.language_detection.language_probability is None


def test_transcribe_fingerprint_invalidates_language_settings_and_reuses_identical(tmp_path: Path) -> None:
    from dubflow.pipeline.transcriber import (
        WhisperEngine,
        _build_transcribe_fingerprint,
        iter_audio_chunks,
        transcribe_audio_chunks,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "fp_test.wav"
    _write_synth_wav(wav_path, seconds=4.0)
    ckpt_dir = paths.chunks / "job_fp_validation"
    total_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))
    assert total_chunks >= 2

    calls = {"n": 0}

    class CountingModel:
        def transcribe(self, samples, **kwargs):
            calls["n"] += 1
            lang = kwargs.get("language") or "hi"
            return iter([_FakeSegment(start=0.1, end=0.8, text="text")]), _FakeInfo(lang, 0.92)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: CountingModel())

    # Direct fingerprint coverage across all required parameters.
    base_fp = _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        WhisperEngine(model_size="medium", cache_paths=paths),
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        WhisperEngine(model_size="small", compute_type="float32", cache_paths=paths),
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=False,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=True,
        beam_size=3,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language="hi",
        min_language_probability=0.50,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.75,
        strict_language_detection=False,
    )
    assert base_fp != _build_transcribe_fingerprint(
        engine,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        explicit_language=None,
        min_language_probability=0.50,
        strict_language_detection=True,
    )

    # 1) Fresh run -> all chunks executed.
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.50,
        strict_language_detection=False,
        language=None,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == total_chunks

    # 2) Identical settings -> reuses all checkpoints (0 model calls).
    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.50,
        strict_language_detection=False,
        language=None,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == 0

    # 3) Changing min_language_probability -> invalidates and reprocesses.
    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.75,
        strict_language_detection=False,
        language=None,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == total_chunks

    # 4) Changing strict_language_detection -> invalidates and reprocesses.
    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.75,
        strict_language_detection=True,
        language=None,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == total_chunks

    # 5) Changing explicit language override (None -> "hi" -> "es") -> invalidates each time, reuses identical.
    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.75,
        strict_language_detection=True,
        language="hi",
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == total_chunks

    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.75,
        strict_language_detection=True,
        language="hi",
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == 0

    calls["n"] = 0
    transcribe_audio_chunks(
        iter_audio_chunks(wav_path, max_chunk_seconds=2),
        audio_path=wav_path,
        total_duration_seconds=4.0,
        engine=engine,
        min_language_probability=0.75,
        strict_language_detection=True,
        language="es",
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_fp_validation",
    )
    assert calls["n"] == total_chunks


def test_progress_callback_compatibility_and_bounds_across_cached_and_fresh_chunks(tmp_path: Path) -> None:
    from dubflow.pipeline.speech import process_audio_speech
    from dubflow.pipeline.transcriber import SpeechProgress, WhisperEngine, iter_audio_chunks

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    wav_path = paths.audio / "progress_compat.wav"
    _write_synth_wav(wav_path, seconds=6.0)
    ckpt_dir = paths.chunks / "job_progress"
    total_chunks = len(list(iter_audio_chunks(wav_path, max_chunk_seconds=2)))
    assert total_chunks >= 3

    fail_transcribe_at_2 = {"enabled": True}

    class ProgressModel:
        def transcribe(self, samples, **kwargs):
            if kwargs["task"] == "transcribe" and fail_transcribe_at_2["enabled"]:
                # Fail on the 3rd invocation (chunk 2) so chunks 0 & 1 cache while remaining fail.
                if not hasattr(self, "count"):
                    self.count = 0
                self.count += 1
                if self.count == 3:
                    raise RuntimeError("Stop after two chunks")
            return iter([_FakeSegment(start=0.1, end=0.9, text="Line")]), _FakeInfo("hi", 0.96)

    engine = WhisperEngine(model_size="small", cache_paths=paths, model_factory=lambda *a, **k: ProgressModel())
    legacy_log: list[tuple[str, int, int, float, float, float]] = []
    full_events: list[SpeechProgress] = []

    def legacy_consumer(progress: SpeechProgress) -> None:
        # Verifies callers inspecting only original Phase 3 fields continue working unchanged.
        legacy_log.append(
            (
                progress.stage,
                progress.chunk_index,
                progress.total_chunks,
                progress.processed_seconds,
                progress.total_seconds,
                progress.percent,
            )
        )
        full_events.append(progress)

    with pytest.raises(Exception, match="Stop after two chunks"):
        process_audio_speech(
            wav_path,
            cache_paths=paths,
            max_chunk_seconds=2,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_progress",
            engine=engine,
            progress_callback=legacy_consumer,
        )

    assert len(full_events) == 2
    assert all(e.cached_chunk is False for e in full_events)
    assert [e.completed_chunks for e in full_events] == [1, 2]
    assert all(e.completed_chunks <= e.total_chunks for e in full_events)

    # Resume: first 2 transcribe chunks cached, remaining transcribe + all translate chunks fresh.
    legacy_log.clear()
    full_events.clear()
    fail_transcribe_at_2["enabled"] = False
    process_audio_speech(
        wav_path,
        cache_paths=paths,
        max_chunk_seconds=2,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_progress",
        engine=engine,
        progress_callback=legacy_consumer,
    )

    transcribe_ev = [e for e in full_events if e.stage == "transcribe"]
    translate_ev = [e for e in full_events if e.stage == "translate"]
    assert len(transcribe_ev) == total_chunks
    assert len(translate_ev) == total_chunks
    assert [e.cached_chunk for e in transcribe_ev[:2]] == [True, True]
    assert all(e.cached_chunk is False for e in transcribe_ev[2:])
    assert all(e.cached_chunk is False for e in translate_ev)
    assert [e.completed_chunks for e in transcribe_ev] == list(range(1, total_chunks + 1))
    assert [e.completed_chunks for e in translate_ev] == list(range(1, total_chunks + 1))
    for ev in full_events:
        assert 1 <= ev.completed_chunks <= ev.total_chunks
        assert 0.0 < ev.percent <= 100.0
        assert ev.segments_in_chunk == 1
    assert len(legacy_log) == 2 * total_chunks
