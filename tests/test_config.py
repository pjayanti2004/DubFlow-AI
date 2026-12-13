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

    removed = safe_cleanup_dir(paths.temp, protected)
    assert removed == 1
    assert source_file.exists()
    assert output_file.exists()
    assert not temp_file.exists()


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
