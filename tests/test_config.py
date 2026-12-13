"""Tests for DubFlow AI configuration and storage safety."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dubflow.config import DEFAULT_CACHE_ROOT, CachePaths, RuntimeSettings, get_cache_paths
from dubflow.utils.storage import safe_cleanup_dir


def test_default_cache_paths_use_d_drive() -> None:
    paths = get_cache_paths(cache_root=DEFAULT_CACHE_ROOT)
    assert paths.root == Path(r"D:\DubFlow_Cache")
    assert paths.downloads == Path(r"D:\DubFlow_Cache\Downloads")
    assert paths.audio == Path(r"D:\DubFlow_Cache\Audio")
    assert paths.chunks == Path(r"D:\DubFlow_Cache\Chunks")
    assert paths.models == Path(r"D:\DubFlow_Cache\Models")
    assert paths.huggingface_models == Path(r"D:\DubFlow_Cache\Models\huggingface")
    assert paths.piper_models == Path(r"D:\DubFlow_Cache\Models\piper")
    assert paths.output == Path(r"D:\DubFlow_Cache\Output")
    assert paths.transcripts == Path(r"D:\DubFlow_Cache\Transcripts")
    assert paths.temp == Path(r"D:\DubFlow_Cache\Temp")


def test_configure_process_env_sets_hf_and_piper_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "PIPER_CACHE_DIR", "TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(key, raising=False)

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    env_map = paths.configure_process_env()

    assert Path(os.environ["HF_HOME"]) == paths.huggingface_models
    assert Path(os.environ["HUGGINGFACE_HUB_CACHE"]) == paths.huggingface_models
    assert Path(os.environ["PIPER_CACHE_DIR"]) == paths.piper_models
    assert Path(os.environ["TEMP"]) == paths.temp
    assert env_map["DUBFLOW_CACHE_ROOT"] == str(paths.root)


def test_safe_cleanup_refuses_protected_directories(tmp_path: Path) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    source_file = paths.downloads / "source.mp4"
    output_file = paths.output / "dubbed.mp4"
    temp_file = paths.temp / "work.tmp"
    source_file.write_text("video", encoding="utf-8")
    output_file.write_text("output", encoding="utf-8")
    temp_file.write_text("temp", encoding="utf-8")

    protected = (paths.downloads, paths.output)
    with pytest.raises(ValueError, match="protected directory"):
        safe_cleanup_dir(paths.downloads, protected)
    with pytest.raises(ValueError, match="protected directory"):
        safe_cleanup_dir(paths.output, protected)

    nested_protected = paths.downloads / "nested"
    nested_protected.mkdir(parents=True, exist_ok=True)
    nested_file = nested_protected / "chunk.bin"
    nested_file.write_text("nested", encoding="utf-8")
    with pytest.raises(ValueError, match="protected directory"):
        safe_cleanup_dir(nested_protected, protected)

    with pytest.raises(ValueError, match="protected directory"):
        safe_cleanup_dir(paths.root, protected)

    removed = safe_cleanup_dir(paths.temp, protected)
    assert removed == 1
    assert source_file.exists()
    assert nested_file.exists()
    assert output_file.exists()
    assert not temp_file.exists()


def test_safe_cleanup_rejects_grandparent_and_preserves_missing_or_contained_paths(tmp_path: Path) -> None:
    from dubflow.utils.storage import StorageSafetyError, ensure_within_directory

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    deep_protected = paths.downloads / "channel" / "episode"
    deep_protected.mkdir(parents=True, exist_ok=True)
    protected_file = deep_protected / "source.mp4"
    protected_file.write_text("video", encoding="utf-8")

    # Reject grandparent directory overlapping deep protected directory without touching files
    with pytest.raises(ValueError, match="protected directory"):
        safe_cleanup_dir(paths.root, (deep_protected,))
    assert protected_file.exists()

    # Non-existent permitted target returns 0 cleanly
    assert safe_cleanup_dir(paths.temp / "does_not_exist", (deep_protected,)) == 0

    # Existing containment check remains unchanged
    with pytest.raises(StorageSafetyError, match="escapes allowed directory"):
        ensure_within_directory(tmp_path / "outside.txt", paths.root)


def test_canonical_storage_helpers_unlink_ancestor_and_protected_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.utils.storage import (
        StorageSafetyError,
        assert_not_protected,
        find_existing_ancestor,
        unlink_if_exists,
    )

    # 1) unlink_if_exists: missing file no-op, existing file deletion, and OSError suppression
    missing = tmp_path / "does_not_exist.tmp"
    unlink_if_exists(missing)

    target = tmp_path / "removable.tmp"
    target.write_text("temp", encoding="utf-8")
    unlink_if_exists(target)
    assert not target.exists()

    locked = tmp_path / "locked.tmp"
    locked.write_text("locked", encoding="utf-8")
    monkeypatch.setattr(Path, "unlink", lambda self: (_ for _ in ()).throw(PermissionError("locked")))
    unlink_if_exists(locked)
    assert locked.exists()

    # 2) find_existing_ancestor: existing path returns itself; nested missing path resolves nearest ancestor
    existing_dir = tmp_path / "base"
    existing_dir.mkdir()
    assert find_existing_ancestor(existing_dir) == existing_dir.resolve()
    nested_missing = existing_dir / "a" / "b" / "c.txt"
    assert find_existing_ancestor(nested_missing) == existing_dir.resolve()

    # 3) assert_not_protected: rejects equal or child targets, permits sibling target
    protected = (tmp_path / "Downloads", tmp_path / "Output")
    with pytest.raises(StorageSafetyError, match="protected path"):
        assert_not_protected(tmp_path / "Downloads", protected)
    with pytest.raises(StorageSafetyError, match="protected path"):
        assert_not_protected(tmp_path / "Output" / "clip.mp4", protected)
    assert_not_protected(tmp_path / "Temp" / "work.tmp", protected)


def test_runtime_settings_cpu_int8_defaults() -> None:
    settings = RuntimeSettings()
    assert settings.whisper_device == "cpu"
    assert settings.whisper_compute_type == "int8"
    assert settings.preserve_source_and_output is True
    assert settings.whisper_word_timestamps is False
    assert settings.whisper_condition_on_previous_text is False
    assert settings.whisper_no_repeat_ngram_size == 3
    assert settings.whisper_repetition_penalty == pytest.approx(1.1)
    assert settings.whisper_hallucination_silence_threshold is None
    assert settings.whisper_initial_prompt is None
    assert settings.whisper_vad_parameters is None
    assert not hasattr(settings, "cleanup_temp_on_success")
    assert settings.tts_voice == "en-US-AndrewMultilingualNeural"
    assert settings.tts_circuit_breaker_threshold == 5
    assert settings.sync_max_tempo == pytest.approx(1.35)
    assert settings.sync_min_gap_seconds == pytest.approx(0.05)
    assert settings.sync_use_rubberband is True
    assert settings.export_audio_codec == "aac"
    assert settings.export_duration_tolerance_seconds == pytest.approx(0.10)
