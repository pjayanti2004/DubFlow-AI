"""Atomic job and chunk checkpoint models and validation for DubFlow AI."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dubflow.config import CachePaths, get_cache_paths
from dubflow.utils.storage import (
    StorageSafetyError,
    atomic_write_json,
    ensure_within_directory,
)

CHECKPOINT_SCHEMA_VERSION = 1
_VALID_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,95}$")
_VALID_STATUSES = frozenset({"pending", "in_progress", "completed", "failed"})


class CheckpointError(RuntimeError):
    """Base error for checkpoint persistence and validation."""


class CheckpointNotFoundError(CheckpointError):
    """Raised when an expected checkpoint file does not exist."""


class CheckpointCorruptedError(CheckpointError):
    """Raised when a checkpoint file contains invalid JSON or malformed structure."""


class CheckpointValidationError(CheckpointError):
    """Raised when a checkpoint fails job ID, path, source, or config validation."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def validate_job_id(job_id: str) -> str:
    """Validate that ``job_id`` is a safe single path segment without traversal characters."""
    if not isinstance(job_id, str) or not _VALID_JOB_ID_RE.match(job_id):
        raise CheckpointValidationError(
            f"Invalid job_id '{job_id}': must match {_VALID_JOB_ID_RE.pattern}."
        )
    return job_id


def derive_stable_job_id(source_uri: str, *, prefix: str = "job") -> str:
    """Derive a deterministic, path-safe job ID from a canonical source URI."""
    cleaned_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix).strip("_-") or "job"
    digest = hashlib.sha256(source_uri.strip().encode("utf-8")).hexdigest()[:16]
    return validate_job_id(f"{cleaned_prefix[:32]}_{digest}")


def protected_cache_dirs(cache_paths: CachePaths) -> tuple[Path, ...]:
    """Return protected media/output directories that checkpointing must never overwrite."""
    return (
        cache_paths.downloads,
        cache_paths.output,
        cache_paths.transcripts,
        cache_paths.models,
        cache_paths.audio,
    )


def resolve_job_dir(cache_paths: CachePaths, job_id: str) -> Path:
    """Resolve ``D:\\DubFlow_Cache\\Chunks\\<job_id>`` safely inside ``cache_paths.chunks``."""
    safe_id = validate_job_id(job_id)
    candidate = cache_paths.chunks / safe_id
    try:
        ensure_within_directory(candidate, cache_paths.chunks)
        return ensure_within_directory(candidate, cache_paths.root)
    except StorageSafetyError as exc:
        raise CheckpointValidationError(str(exc)) from exc


def job_checkpoint_path(cache_paths: CachePaths, job_id: str) -> Path:
    """Return validated ``D:\\DubFlow_Cache\\Chunks\\<job_id>\\job.json`` path."""
    job_dir = resolve_job_dir(cache_paths, job_id)
    path = job_dir / "job.json"
    try:
        return ensure_within_directory(path, job_dir)
    except StorageSafetyError as exc:
        raise CheckpointValidationError(str(exc)) from exc


def chunk_checkpoint_path(cache_paths: CachePaths, job_id: str, chunk_index: int) -> Path:
    """Return validated ``D:\\DubFlow_Cache\\Chunks\\<job_id>\\chunk_XXXX.json`` path."""
    if chunk_index < 0:
        raise CheckpointValidationError(f"chunk_index must be >= 0, got {chunk_index}.")
    job_dir = resolve_job_dir(cache_paths, job_id)
    path = job_dir / f"chunk_{chunk_index:04d}.json"
    try:
        return ensure_within_directory(path, job_dir)
    except StorageSafetyError as exc:
        raise CheckpointValidationError(str(exc)) from exc


def compute_file_sha256(file_path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of ``file_path`` via bounded streaming reads."""
    if not file_path.exists() or not file_path.is_file():
        raise CheckpointValidationError(f"Cannot hash missing file: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


@dataclass(frozen=True)
class SourceIdentity:
    """Immutable identity of the input URL or local media file for cache validation."""

    source_type: str
    source_uri: str
    file_path: str | None = None
    file_size_bytes: int | None = None
    mtime_ns: int | None = None
    sha256: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceIdentity:
        try:
            return cls(
                source_type=str(data["source_type"]),
                source_uri=str(data["source_uri"]),
                file_path=str(data["file_path"]) if data.get("file_path") is not None else None,
                file_size_bytes=(
                    int(data["file_size_bytes"]) if data.get("file_size_bytes") is not None else None
                ),
                mtime_ns=int(data["mtime_ns"]) if data.get("mtime_ns") is not None else None,
                sha256=str(data["sha256"]) if data.get("sha256") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptedError(f"Malformed source_identity block: {exc}") from exc


def build_source_identity(
    source_uri: str,
    *,
    source_type: str,
    file_path: Path | None = None,
    include_sha256: bool = False,
) -> SourceIdentity:
    """Build a ``SourceIdentity`` capturing URI plus optional file size, mtime, and SHA-256."""
    if not source_uri or not source_uri.strip():
        raise CheckpointValidationError("source_uri cannot be empty.")

    size: int | None = None
    mtime_ns: int | None = None
    digest: str | None = None
    resolved_str: str | None = None

    if file_path is not None:
        if not file_path.exists() or not file_path.is_file():
            raise CheckpointValidationError(f"Source file does not exist: {file_path}")
        stat = file_path.stat()
        resolved_str = str(file_path.resolve())
        size = int(stat.st_size)
        mtime_ns = int(stat.st_mtime_ns)
        if include_sha256:
            digest = compute_file_sha256(file_path)

    return SourceIdentity(
        source_type=source_type,
        source_uri=source_uri.strip(),
        file_path=resolved_str,
        file_size_bytes=size,
        mtime_ns=mtime_ns,
        sha256=digest,
    )


def verify_source_identity(expected: SourceIdentity, actual: SourceIdentity) -> None:
    """Raise ``CheckpointValidationError`` if source identity changed since checkpoint creation."""
    if expected.source_type != actual.source_type or expected.source_uri != actual.source_uri:
        raise CheckpointValidationError(
            f"Source mismatch: expected ({expected.source_type}, {expected.source_uri}), "
            f"found ({actual.source_type}, {actual.source_uri})."
        )
    if (
        expected.file_size_bytes is not None
        and actual.file_size_bytes is not None
        and expected.file_size_bytes != actual.file_size_bytes
    ):
        raise CheckpointValidationError(
            f"Source file size mismatch: expected {expected.file_size_bytes} bytes, "
            f"found {actual.file_size_bytes} bytes."
        )
    if (
        expected.mtime_ns is not None
        and actual.mtime_ns is not None
        and expected.mtime_ns != actual.mtime_ns
    ):
        raise CheckpointValidationError(
            f"Source file mtime mismatch: expected {expected.mtime_ns}, found {actual.mtime_ns}."
        )
    if expected.sha256 is not None and actual.sha256 is not None and expected.sha256 != actual.sha256:
        raise CheckpointValidationError(
            f"Source file SHA-256 mismatch: expected {expected.sha256}, found {actual.sha256}."
        )


def compute_config_fingerprint(
    *,
    model_name: str,
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
    word_timestamps: bool = True,
    beam_size: int = 5,
    max_chunk_seconds: int = 600,
    source_language: str | None = None,
    target_language: str = "en",
    tts_voice: str | None = None,
    tts_rate: str | None = None,
    tts_pitch: str | None = None,
    tts_sample_rate: int | None = None,
    sync_max_tempo: float | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of all relevant pipeline settings."""
    payload = {
        "model_name": model_name,
        "device": device,
        "compute_type": compute_type,
        "vad_filter": vad_filter,
        "word_timestamps": word_timestamps,
        "beam_size": beam_size,
        "max_chunk_seconds": max_chunk_seconds,
        "source_language": source_language,
        "target_language": target_language,
        "tts_voice": tts_voice,
        "tts_rate": tts_rate,
        "tts_pitch": tts_pitch,
        "tts_sample_rate": tts_sample_rate,
        "sync_max_tempo": sync_max_tempo,
        "extra": extra or {},
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StageState:
    """Checkpoint state for one pipeline stage inside ``JobCheckpoint``."""

    stage_name: str
    status: str = "pending"
    completed_units: int = 0
    total_units: int = 0
    output_paths: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    retry_count: int = 0
    started_at: str | None = None
    updated_at: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise CheckpointValidationError(f"Invalid stage status '{self.status}'.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageState:
        try:
            return cls(
                stage_name=str(data["stage_name"]),
                status=str(data["status"]),
                completed_units=int(data.get("completed_units", 0)),
                total_units=int(data.get("total_units", 0)),
                output_paths={str(k): str(v) for k, v in (data.get("output_paths") or {}).items()},
                error=str(data["error"]) if data.get("error") is not None else None,
                retry_count=int(data.get("retry_count", 0)),
                started_at=str(data["started_at"]) if data.get("started_at") is not None else None,
                updated_at=str(data["updated_at"]) if data.get("updated_at") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptedError(f"Malformed stage state: {exc}") from exc


@dataclass(frozen=True)
class ChunkCheckpoint:
    """Persistent checkpoint for an individual audio chunk (``chunk_XXXX.json``)."""

    job_id: str
    stage: str
    chunk_index: int
    start_seconds: float
    end_seconds: float
    status: str
    model_name: str
    config_fingerprint: str
    source_identity: SourceIdentity
    detected_language: str | None = None
    language_probability: float | None = None
    target_language: str = "en"
    segments: list[dict[str, Any]] = field(default_factory=list)
    retry_count: int = 0
    error: str | None = None
    schema_version: int = CHECKPOINT_SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        validate_job_id(self.job_id)
        if self.chunk_index < 0:
            raise CheckpointValidationError("chunk_index must be >= 0.")
        if self.start_seconds < 0 or self.end_seconds < self.start_seconds:
            raise CheckpointValidationError("Chunk timestamps must satisfy 0 <= start <= end.")
        if self.status not in _VALID_STATUSES:
            raise CheckpointValidationError(f"Invalid chunk status '{self.status}'.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkCheckpoint:
        try:
            version = int(data.get("schema_version", 0))
            if version != CHECKPOINT_SCHEMA_VERSION:
                raise CheckpointCorruptedError(f"Unsupported chunk checkpoint version: {version}")
            return cls(
                schema_version=version,
                job_id=str(data["job_id"]),
                stage=str(data["stage"]),
                chunk_index=int(data["chunk_index"]),
                start_seconds=float(data["start_seconds"]),
                end_seconds=float(data["end_seconds"]),
                status=str(data["status"]),
                model_name=str(data["model_name"]),
                config_fingerprint=str(data["config_fingerprint"]),
                source_identity=SourceIdentity.from_dict(data["source_identity"]),
                detected_language=(
                    str(data["detected_language"]) if data.get("detected_language") is not None else None
                ),
                language_probability=(
                    float(data["language_probability"])
                    if data.get("language_probability") is not None
                    else None
                ),
                target_language=str(data.get("target_language", "en")),
                segments=list(data.get("segments") or []),
                retry_count=int(data.get("retry_count", 0)),
                error=str(data["error"]) if data.get("error") is not None else None,
                created_at=str(data.get("created_at") or utc_now_iso()),
                updated_at=str(data.get("updated_at") or utc_now_iso()),
            )
        except CheckpointError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptedError(f"Malformed chunk checkpoint: {exc}") from exc


@dataclass(frozen=True)
class JobCheckpoint:
    """Top-level persistent checkpoint for a dubbing job (``job.json``)."""

    job_id: str
    source_identity: SourceIdentity
    config_fingerprint: str
    model_name: str
    source_language: str | None = None
    target_language: str = "en"
    status: str = "pending"
    stages: dict[str, StageState] = field(default_factory=dict)
    completed_chunks: dict[str, list[int]] = field(default_factory=dict)
    pending_chunks: dict[str, list[int]] = field(default_factory=dict)
    retry_count: int = 0
    last_error: str | None = None
    active_temp_files: list[str] = field(default_factory=list)
    schema_version: int = CHECKPOINT_SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_job_id(self.job_id)
        if self.status not in _VALID_STATUSES:
            raise CheckpointValidationError(f"Invalid job status '{self.status}'.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobCheckpoint:
        try:
            version = int(data.get("schema_version", 0))
            if version != CHECKPOINT_SCHEMA_VERSION:
                raise CheckpointCorruptedError(f"Unsupported job checkpoint version: {version}")
            raw_stages = data.get("stages") or {}
            stages = {str(k): StageState.from_dict(v) for k, v in raw_stages.items()}
            completed_chunks = {
                str(k): [int(i) for i in v] for k, v in (data.get("completed_chunks") or {}).items()
            }
            pending_chunks = {
                str(k): [int(i) for i in v] for k, v in (data.get("pending_chunks") or {}).items()
            }
            return cls(
                schema_version=version,
                job_id=str(data["job_id"]),
                source_identity=SourceIdentity.from_dict(data["source_identity"]),
                config_fingerprint=str(data["config_fingerprint"]),
                model_name=str(data["model_name"]),
                source_language=(
                    str(data["source_language"]) if data.get("source_language") is not None else None
                ),
                target_language=str(data.get("target_language", "en")),
                status=str(data.get("status", "pending")),
                stages=stages,
                completed_chunks=completed_chunks,
                pending_chunks=pending_chunks,
                retry_count=int(data.get("retry_count", 0)),
                last_error=str(data["last_error"]) if data.get("last_error") is not None else None,
                active_temp_files=[str(p) for p in (data.get("active_temp_files") or [])],
                created_at=str(data.get("created_at") or utc_now_iso()),
                updated_at=str(data.get("updated_at") or utc_now_iso()),
                extra=dict(data.get("extra") or {}),
            )
        except CheckpointError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptedError(f"Malformed job checkpoint: {exc}") from exc


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise CheckpointNotFoundError(f"Checkpoint file does not exist: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointCorruptedError(f"Corrupted checkpoint file '{path.name}': {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointCorruptedError(f"Checkpoint root in '{path.name}' must be a JSON object.")
    return data


def save_job_checkpoint(
    checkpoint: JobCheckpoint,
    cache_paths: CachePaths | None = None,
) -> Path:
    """Persist ``JobCheckpoint`` atomically to ``D:\\DubFlow_Cache\\Chunks\\<job_id>\\job.json``."""
    paths = cache_paths or get_cache_paths()
    target = job_checkpoint_path(paths, checkpoint.job_id)
    payload = checkpoint.to_dict()
    payload["updated_at"] = utc_now_iso()
    return atomic_write_json(target, payload, protected_dirs=protected_cache_dirs(paths))


def load_job_checkpoint(
    job_id: str,
    cache_paths: CachePaths | None = None,
    *,
    expected_source: SourceIdentity | None = None,
    expected_config_fingerprint: str | None = None,
) -> JobCheckpoint:
    """Load and validate ``job.json`` against optional source and config expectations."""
    paths = cache_paths or get_cache_paths()
    target = job_checkpoint_path(paths, job_id)
    data = _read_json_dict(target)
    cp = JobCheckpoint.from_dict(data)

    if cp.job_id != job_id:
        raise CheckpointValidationError(
            f"Checkpoint job_id '{cp.job_id}' does not match expected '{job_id}'."
        )
    if expected_source is not None:
        verify_source_identity(expected_source, cp.source_identity)
    if expected_config_fingerprint is not None and cp.config_fingerprint != expected_config_fingerprint:
        raise CheckpointValidationError(
            "Checkpoint configuration fingerprint mismatch: settings changed since checkpoint creation."
        )
    return cp


def save_chunk_checkpoint(
    chunk: ChunkCheckpoint,
    cache_paths: CachePaths | None = None,
) -> Path:
    """Persist ``ChunkCheckpoint`` atomically to ``...\\<job_id>\\chunk_XXXX.json``."""
    paths = cache_paths or get_cache_paths()
    target = chunk_checkpoint_path(paths, chunk.job_id, chunk.chunk_index)
    payload = chunk.to_dict()
    payload["updated_at"] = utc_now_iso()
    return atomic_write_json(target, payload, protected_dirs=protected_cache_dirs(paths))


def load_chunk_checkpoint(
    job_id: str,
    chunk_index: int,
    cache_paths: CachePaths | None = None,
    *,
    expected_source: SourceIdentity | None = None,
    expected_config_fingerprint: str | None = None,
    expected_stage: str | None = None,
) -> ChunkCheckpoint:
    """Load and validate ``chunk_XXXX.json`` against source, config, and stage."""
    paths = cache_paths or get_cache_paths()
    target = chunk_checkpoint_path(paths, job_id, chunk_index)
    data = _read_json_dict(target)
    cp = ChunkCheckpoint.from_dict(data)

    if cp.job_id != job_id or cp.chunk_index != chunk_index:
        raise CheckpointValidationError(
            f"Chunk checkpoint identity ({cp.job_id}, {cp.chunk_index}) "
            f"does not match ({job_id}, {chunk_index})."
        )
    if expected_stage is not None and cp.stage != expected_stage:
        raise CheckpointValidationError(
            f"Chunk stage '{cp.stage}' does not match expected '{expected_stage}'."
        )
    if expected_source is not None:
        verify_source_identity(expected_source, cp.source_identity)
    if expected_config_fingerprint is not None and cp.config_fingerprint != expected_config_fingerprint:
        raise CheckpointValidationError(
            f"Chunk {chunk_index} configuration fingerprint mismatch."
        )
    return cp
