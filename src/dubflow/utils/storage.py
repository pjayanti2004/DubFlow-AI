"""Storage safety helpers enforcing DubFlow AI retention and cleanup rules."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class StorageSafetyError(ValueError):
    """Raised when an operation violates protected-path or boundary safeguards."""


class AtomicWriteError(OSError):
    """Raised when an atomic JSON write fails while preserving any prior file."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when available filesystem space is below required estimate plus margin."""

    def __init__(
        self,
        *,
        target_path: Path,
        estimated_bytes: int,
        safety_margin_bytes: int,
        required_bytes: int,
        available_bytes: int,
    ) -> None:
        self.target_path = target_path
        self.estimated_bytes = estimated_bytes
        self.safety_margin_bytes = safety_margin_bytes
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        req_mib = required_bytes / (1024**2)
        avail_mib = available_bytes / (1024**2)
        margin_mib = safety_margin_bytes / (1024**2)
        super().__init__(
            f"Insufficient disk space for '{target_path}': "
            f"required {required_bytes} bytes ({req_mib:.2f} MiB, includes "
            f"{margin_mib:.2f} MiB safety margin), available {available_bytes} bytes ({avail_mib:.2f} MiB)."
        )


@dataclass(frozen=True)
class DiskSpaceCheckResult:
    """Result of a non-destructive disk-space preflight check."""

    target_path: Path
    estimated_bytes: int
    safety_margin_bytes: int
    required_bytes: int
    available_bytes: int
    sufficient: bool


@dataclass(frozen=True)
class StaleTempCleanupReport:
    """Summary of stale temporary file inspection or cleanup."""

    temp_dir: Path
    dry_run: bool
    min_age_seconds: float
    candidates: tuple[Path, ...]
    deleted: tuple[Path, ...]
    skipped_active: tuple[Path, ...]
    reclaimed_bytes: int


def get_drive_free_bytes(path: Path | str) -> int:
    """Return free bytes on the filesystem containing ``path``."""
    return shutil.disk_usage(Path(path)).free


def ensure_within_directory(path: Path, root_dir: Path) -> Path:
    """Verify ``path`` resolves inside ``root_dir`` and return the resolved path."""
    resolved_root = root_dir.resolve()
    resolved_path = path.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise StorageSafetyError(
            f"Path '{path}' escapes allowed directory '{root_dir}'."
        )
    return resolved_path


def unlink_if_exists(path: Path) -> None:
    """Best-effort file removal without raising if missing or locked."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def assert_not_protected(target_path: Path, protected_dirs: tuple[Path, ...]) -> None:
    """Raise ``StorageSafetyError`` if ``target_path`` equals or lies inside ``protected_dirs``."""
    resolved_target = target_path.resolve()
    for protected in protected_dirs:
        resolved_protected = protected.resolve()
        if resolved_target == resolved_protected or resolved_protected in resolved_target.parents:
            raise StorageSafetyError(
                f"Refusing to modify protected path '{target_path}' inside '{protected}'."
            )


_assert_not_protected = assert_not_protected


def safe_cleanup_dir(target_dir: Path, protected_dirs: tuple[Path, ...]) -> int:
    """Remove files inside ``target_dir`` while refusing to touch protected directories.

    Returns the number of deleted top-level entries inside ``target_dir``.
    """
    resolved_target = target_dir.resolve()
    for protected in protected_dirs:
        resolved_protected = protected.resolve()
        if (
            resolved_target == resolved_protected
            or resolved_protected in resolved_target.parents
            or resolved_target in resolved_protected.parents
        ):
            raise ValueError(f"Refusing to clean protected directory: {target_dir}")

    if not resolved_target.exists():
        return 0

    removed = 0
    for entry in resolved_target.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed += 1
    return removed


def atomic_write_json(
    target_path: Path,
    payload: Any,
    *,
    indent: int = 2,
    protected_dirs: tuple[Path, ...] = (),
) -> Path:
    """Atomically write JSON to ``target_path`` via a same-directory temp file and ``os.replace``."""
    if protected_dirs:
        assert_not_protected(target_path, protected_dirs)

    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    temp_path: Path | None = None
    try:
        serialized = json.dumps(payload, indent=indent, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent_dir),
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(str(temp_path), str(target_path))
        temp_path = None
        return target_path
    except Exception as exc:  # noqa: BLE001
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise AtomicWriteError(f"Atomic JSON write failed for '{target_path}': {exc}") from exc


def find_existing_ancestor(path: Path) -> Path:
    """Return ``path`` if it exists, otherwise its nearest existing ancestor directory."""
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate.exists():
            return candidate
    return Path(resolved.anchor or ".")


_find_existing_ancestor = find_existing_ancestor


def require_free_space(
    path: Path,
    estimated_bytes: int,
    *,
    safety_margin_bytes: int = 0,
    safety_margin_ratio: float = 0.15,
) -> DiskSpaceCheckResult:
    """Verify sufficient filesystem space without deleting or modifying any files."""
    if estimated_bytes < 0:
        raise ValueError("estimated_bytes must be non-negative.")
    if safety_margin_bytes < 0 or safety_margin_ratio < 0.0:
        raise ValueError("Safety margin values must be non-negative.")

    computed_margin = max(safety_margin_bytes, int(round(estimated_bytes * safety_margin_ratio)))
    required_bytes = estimated_bytes + computed_margin
    probe_path = find_existing_ancestor(path)
    available_bytes = get_drive_free_bytes(probe_path)

    if available_bytes < required_bytes:
        raise InsufficientDiskSpaceError(
            target_path=path,
            estimated_bytes=estimated_bytes,
            safety_margin_bytes=computed_margin,
            required_bytes=required_bytes,
            available_bytes=available_bytes,
        )

    return DiskSpaceCheckResult(
        target_path=path,
        estimated_bytes=estimated_bytes,
        safety_margin_bytes=computed_margin,
        required_bytes=required_bytes,
        available_bytes=available_bytes,
        sufficient=True,
    )


def _is_active_path(entry: Path, resolved_active: tuple[Path, ...]) -> bool:
    resolved_entry = entry.resolve()
    for active in resolved_active:
        if resolved_entry == active or active in resolved_entry.parents or resolved_entry in active.parents:
            return True
    return False


def cleanup_stale_temp_files(
    temp_dir: Path,
    *,
    approved_temp_dirs: tuple[Path, ...],
    protected_dirs: tuple[Path, ...],
    min_age_seconds: float = 3600.0,
    active_paths: tuple[Path, ...] = (),
    dry_run: bool = True,
    authorize_delete: bool = False,
    now_timestamp: float | None = None,
) -> StaleTempCleanupReport:
    """Inspect or delete stale files strictly inside an explicitly approved temp directory."""
    if min_age_seconds < 0:
        raise ValueError("min_age_seconds must be non-negative.")
    if not dry_run and not authorize_delete:
        raise StorageSafetyError(
            "Explicit authorization (authorize_delete=True) is required to delete temp files."
        )

    resolved_target = temp_dir.resolve()
    approved_resolved = tuple(p.resolve() for p in approved_temp_dirs)
    if resolved_target not in approved_resolved:
        raise StorageSafetyError(
            f"Directory '{temp_dir}' is not in approved temporary directories."
        )

    for protected in protected_dirs:
        resolved_protected = protected.resolve()
        if (
            resolved_target == resolved_protected
            or resolved_protected in resolved_target.parents
            or resolved_target in resolved_protected.parents
        ):
            raise StorageSafetyError(
                f"Refusing temp cleanup overlapping protected directory '{protected}'."
            )

    if not resolved_target.exists():
        return StaleTempCleanupReport(
            temp_dir=resolved_target,
            dry_run=dry_run,
            min_age_seconds=min_age_seconds,
            candidates=(),
            deleted=(),
            skipped_active=(),
            reclaimed_bytes=0,
        )

    now = time.time() if now_timestamp is None else float(now_timestamp)
    resolved_active = tuple(p.resolve() for p in active_paths)

    candidates: list[Path] = []
    skipped_active: list[Path] = []
    deleted: list[Path] = []
    reclaimed = 0

    for entry in sorted(resolved_target.rglob("*")):
        if not entry.is_file():
            continue
        ensure_within_directory(entry, resolved_target)
        if _is_active_path(entry, resolved_active):
            skipped_active.append(entry)
            continue

        stat = entry.stat()
        age_seconds = now - stat.st_mtime
        if age_seconds < min_age_seconds:
            continue

        candidates.append(entry)
        reclaimed += stat.st_size
        if not dry_run and authorize_delete:
            entry.unlink()
            deleted.append(entry)

    return StaleTempCleanupReport(
        temp_dir=resolved_target,
        dry_run=dry_run,
        min_age_seconds=min_age_seconds,
        candidates=tuple(candidates),
        deleted=tuple(deleted),
        skipped_active=tuple(skipped_active),
        reclaimed_bytes=reclaimed,
    )
