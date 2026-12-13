"""Configuration and D:-drive cache path management for DubFlow AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CACHE_ROOT = Path(r"D:\DubFlow_Cache")


@dataclass(frozen=True)
class CachePaths:
    """Resolved media, model cache, temporary, and output directories."""

    root: Path = DEFAULT_CACHE_ROOT

    @property
    def downloads(self) -> Path:
        return self.root / "Downloads"

    @property
    def audio(self) -> Path:
        return self.root / "Audio"

    @property
    def chunks(self) -> Path:
        return self.root / "Chunks"

    @property
    def models(self) -> Path:
        return self.root / "Models"

    @property
    def huggingface_models(self) -> Path:
        return self.models / "huggingface"

    @property
    def piper_models(self) -> Path:
        return self.models / "piper"

    @property
    def output(self) -> Path:
        return self.root / "Output"

    @property
    def transcripts(self) -> Path:
        return self.root / "Transcripts"

    @property
    def temp(self) -> Path:
        return self.root / "Temp"

    def all_directories(self) -> tuple[Path, ...]:
        """Return all cache directories managed by DubFlow AI."""
        return (
            self.root,
            self.downloads,
            self.audio,
            self.chunks,
            self.models,
            self.huggingface_models,
            self.piper_models,
            self.output,
            self.transcripts,
            self.temp,
        )

    def ensure_dirs(self) -> None:
        """Create all configured cache subdirectories if they do not exist."""
        for directory in self.all_directories():
            directory.mkdir(parents=True, exist_ok=True)

    def model_env_vars(self) -> dict[str, str]:
        """Return process environment variables routing model and temp caches to D:."""
        hf_cache = str(self.huggingface_models)
        piper_cache = str(self.piper_models)
        temp_dir = str(self.temp)
        return {
            "DUBFLOW_CACHE_ROOT": str(self.root),
            "HF_HOME": hf_cache,
            "HUGGINGFACE_HUB_CACHE": hf_cache,
            "HF_HUB_CACHE": hf_cache,
            "PIPER_CACHE_DIR": piper_cache,
            "TMPDIR": temp_dir,
            "TEMP": temp_dir,
            "TMP": temp_dir,
        }

    def configure_process_env(self, overwrite: bool = True) -> dict[str, str]:
        """Apply cache environment variables to the current Python process."""
        env_map = self.model_env_vars()
        for key, value in env_map.items():
            if overwrite or key not in os.environ:
                os.environ[key] = value
        return env_map


@dataclass(frozen=True)
class RuntimeSettings:
    """CPU-only and memory-safe runtime defaults for 16 GB RAM machines."""

    whisper_model_size: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = 6
    whisper_beam_size: int = 5
    whisper_word_timestamps: bool = False
    whisper_condition_on_previous_text: bool = False
    whisper_no_repeat_ngram_size: int = 3
    whisper_repetition_penalty: float = 1.1
    whisper_hallucination_silence_threshold: float | None = None
    whisper_initial_prompt: str | None = None
    whisper_vad_parameters: dict[str, Any] | None = None
    max_chunk_seconds: int = 600
    cleanup_temp_on_success: bool = True
    preserve_source_and_output: bool = True
    tts_voice: str = "en-US-AndrewMultilingualNeural"
    tts_rate: str = "+0%"
    tts_volume: str = "+0%"
    tts_pitch: str = "+0Hz"
    tts_sample_rate: int = 24_000
    tts_channels: int = 1
    tts_max_retries: int = 3
    tts_retry_base_delay: float = 1.5
    tts_retry_max_delay: float = 15.0
    tts_circuit_breaker_threshold: int = 5
    sync_max_tempo: float = 1.35
    sync_min_gap_seconds: float = 0.05
    sync_use_rubberband: bool = True
    export_audio_codec: str = "aac"
    export_audio_bitrate: str = "192k"
    export_audio_sample_rate: int = 48_000
    export_audio_channels: int = 1
    export_duration_tolerance_seconds: float = 0.10


def get_cache_paths(cache_root: Path | str | None = None) -> CachePaths:
    """Build CachePaths from an explicit path, DUBFLOW_CACHE_ROOT, or D:\\DubFlow_Cache."""
    if cache_root is not None:
        return CachePaths(root=Path(cache_root))
    env_root = os.environ.get("DUBFLOW_CACHE_ROOT")
    if env_root:
        return CachePaths(root=Path(env_root))
    return CachePaths(root=DEFAULT_CACHE_ROOT)
