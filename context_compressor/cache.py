"""Simple in-memory cache for compressed context results."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class _CacheEntry:
    value: Any
    created_at: float


class CompressionCache:
    """Thread-safe, TTL-based in-memory cache for compression results.

    Parameters
    ----------
    max_size : int
        Maximum number of entries to keep.  Oldest entries are evicted
        when the limit is reached (simple FIFO).
    ttl_seconds : float
        Time-to-live for each entry in seconds.  Set to ``0`` to disable
        expiry (entries live until evicted by *max_size*).
    """

    def __init__(self, max_size: int = 256, ttl_seconds: float = 600.0) -> None:
        self._store: dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()
        self.max_size = max_size
        self.ttl = ttl_seconds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def make_key(*parts: str) -> str:
        """Deterministic cache key from one or more string parts."""
        blob = "\x00".join(parts).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """Return cached value or ``None`` on miss / expiry."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if self.ttl > 0 and (time.monotonic() - entry.created_at) > self.ttl:
                del self._store[key]
                return None
            return entry.value

    def put(self, key: str, value: Any) -> None:
        """Store *value* under *key*, evicting oldest if full."""
        with self._lock:
            # Evict oldest entries when at capacity
            while len(self._store) >= self.max_size:
                oldest_key = next(iter(self._store))
                del self._store[oldest_key]
            self._store[key] = _CacheEntry(value=value, created_at=time.monotonic())

    def clear(self) -> None:
        """Remove all entries."""
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)
