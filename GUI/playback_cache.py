"""Bounded, persistent storage for plot frames decoded from source files."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

GB = 1_000_000_000
MIB = 1024 * 1024
DEFAULT_DISK_GB = 5
PROFILES = {
    "eco": {
        "ramGB": 1.5, "pythonMiB": 96, "frameMiB": 144, "textureMiB": 96,
        "workers": 1, "decodeThreads": 2, "fps": 24, "bufferSecs": 0.75,
    },
    "balanced": {
        "ramGB": 3, "pythonMiB": 192, "frameMiB": 256, "textureMiB": 160,
        "workers": 2, "decodeThreads": 6, "fps": 45, "bufferSecs": 1.5,
    },
    "performance": {
        "ramGB": 6, "pythonMiB": 320, "frameMiB": 512, "textureMiB": 256,
        "workers": 4, "decodeThreads": 10, "fps": 60, "bufferSecs": 2,
    },
}

logger = logging.getLogger(__name__)


def disk_limit_gb(value: Any) -> int:
    """Normalize a setting read from the preset store, including old backups."""
    try:
        return min(100, max(1, int(value)))
    except (ValueError, TypeError, OverflowError):
        return DEFAULT_DISK_GB


class PlaybackDiskCache:
    """Store one packed payload and JSON header per file, evicted by last use."""

    def __init__(self, directory: Path, *, background_writes: bool = False) -> None:
        self.directory = directory
        self._lock = threading.Lock()
        self._entries: OrderedDict[Path, int] | None = None
        self._bytes = 0
        self._limit = DEFAULT_DISK_GB * GB
        self._generation = 0
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="plot-cache") if background_writes else None
        self._pending: dict[tuple[int, str], int] = {}
        self._pending_lock = threading.Lock()
        self._last_touch: dict[Path, float] = {}

    def shutdown(self) -> None:
        """Stop the optional background writer thread cleanly."""
        writer = self._writer
        self._writer = None
        if writer is not None:
            try:
                writer.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def configure(self, limit: int) -> None:
        """Update the limit; zero disables reads and writes."""
        with self._lock:
            if limit == self._limit:
                return
            self._limit = limit
            if not limit:
                self._generation += 1
            elif self._ensure_index():
                self._trim(limit)

    def clear(self) -> None:
        """Remove playback entries, including entries from previous sessions."""
        with self._lock:
            self._generation += 1
            if not self._ensure_index() or not self._trim(0):
                raise OSError("Some playback cache files could not be removed.")

    @property
    def generation(self) -> int:
        return self._generation

    @staticmethod
    def key(*parts: Any) -> str:
        """Hash source identity, selection and packing format version."""
        return hashlib.sha256(repr((2, parts)).encode("utf-8")).hexdigest()

    def _ensure_index(self) -> bool:
        if self._entries is not None:
            return True
        try:
            entries = []
            for path in self.directory.glob("*.frame"):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                entries.append((stat.st_mtime_ns, path, stat.st_size))
            self._entries = OrderedDict((path, size) for _, path, size in sorted(entries))
            self._bytes = sum(self._entries.values())
            if self._limit:
                self._trim(self._limit)
        except OSError as exc:
            logger.debug("Playback cache index unavailable: %s", exc)
            return False
        return True

    def _drop(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        self._bytes -= self._entries.pop(path, 0)

    def _trim(self, limit: int) -> bool:
        if self._bytes <= limit:
            return True
        for path in list(self._entries):
            if self._bytes <= limit:
                break
            try:
                self._drop(path)
            except OSError as exc:
                logger.debug("Could not evict playback cache file %s: %s", path, exc)
        return self._bytes <= limit

    def has(self, key: str) -> bool:
        """Return True if key is present in the disk cache index without reading disk."""
        with self._lock:
            if not self._limit or not self._ensure_index():
                return False
            return (self.directory / f"{key}.frame") in self._entries

    def put_sync(self, key: str, frame: tuple[bytes, dict[str, Any]], generation: int) -> None:
        """Write one frame synchronously for low-priority background pre-warming."""
        if not self._limit or generation != self._generation:
            return
        self._write(key, frame, generation)

    def get(self, key: str) -> tuple[bytes, dict[str, Any]] | None:
        with self._lock:
            if not self._limit or not self._ensure_index():
                return None
            path = self.directory / f"{key}.frame"
            if path not in self._entries:
                return None
            self._entries.move_to_end(path)
            now = time.monotonic()
            should_touch = (now - self._last_touch.get(path, 0.0)) > 60.0
            if should_touch:
                self._last_touch[path] = now

        try:
            with path.open("rb") as stream:
                header_size, = struct.unpack("<I", stream.read(4))
                if not 0 < header_size <= 64 * 1024:
                    raise ValueError("Invalid playback frame header")
                meta = json.loads(stream.read(header_size))
                payload = stream.read()
            item_size = {"uint16": 2, "float32": 4, "rgba8": 4}[meta["dtype"]]
            if len(payload) != meta["width"] * meta["height"] * item_size:
                raise ValueError("Invalid playback frame size")
        except (OSError, ValueError, TypeError, KeyError, struct.error):
            with self._lock:
                try:
                    self._drop(path)
                except OSError:
                    pass
            return None

        if should_touch:
            try:
                os.utime(path, None)
            except OSError:
                pass
        return payload, meta

    def put(self, key: str, frame: tuple[bytes, dict[str, Any]], generation: int) -> None:
        """Never queue more than four optional writes or pin more than 32 MiB."""
        if not self._limit or generation != self._generation:
            return
        if self._writer is None:
            self._write(key, frame, generation)
            return
        token = (generation, key)
        with self._pending_lock:
            size = len(frame[0])
            if token in self._pending or len(self._pending) >= 4 or sum(self._pending.values()) + size > 32 * MIB:
                return
            self._pending[token] = size
            try:
                self._writer.submit(self._write_pending, key, frame, generation)
            except RuntimeError:
                self._pending.pop(token)

    def _write_pending(self, key: str, frame: tuple[bytes, dict[str, Any]], generation: int) -> None:
        try:
            self._write(key, frame, generation)
        finally:
            with self._pending_lock:
                self._pending.pop((generation, key))

    def _write(self, key: str, frame: tuple[bytes, dict[str, Any]], generation: int) -> None:
        """Stage payloads outside the index lock; revalidate before atomic publication."""
        payload, meta = frame
        header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        size = 4 + len(header) + len(payload)
        if generation != self._generation or size > self._limit:
            return
        path = self.directory / f"{key}.frame"
        temp = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(struct.pack("<I", len(header)))
                stream.write(header)
                stream.write(payload)
            with self._lock:
                if generation != self._generation or size > self._limit or not self._ensure_index():
                    return
                if path in self._entries or not self._trim(self._limit - size):
                    return
                temp.replace(path)
                temp = None
                self._entries[path] = size
                self._bytes += size
        except OSError as exc:
            logger.debug("Could not cache playback frame: %s", exc)
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
