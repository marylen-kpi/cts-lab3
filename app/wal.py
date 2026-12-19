from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.models import WALEntry, WALOp

logger = logging.getLogger("wal")


class AppendOnlyWAL:
    """Append-only JSONL replication log with fsync and strictly monotonic offsets."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._last_offset = 0
        self._last_ts_ms = 0
        self._scan_existing()

    def _scan_existing(self) -> None:
        if not self._path.exists():
            self._path.touch()
            return
        with self._path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = WALEntry.model_validate_json(line)
                except (ValidationError, ValueError):
                    logger.warning(
                        "Skipping corrupted WAL line",
                        extra={"fields": {"event": "wal_corrupted_line", "line_no": line_no, "path": str(self._path)}},
                    )
                    continue
                if entry.offset > self._last_offset:
                    self._last_offset = entry.offset
                if entry.version_ts_ms > self._last_ts_ms:
                    self._last_ts_ms = entry.version_ts_ms

    @property
    def last_offset(self) -> int:
        with self._lock:
            return self._last_offset

    @property
    def last_ts_ms(self) -> int:
        with self._lock:
            return self._last_ts_ms

    def append(
        self,
        op: WALOp,
        table_name: str,
        partition_key: str,
        sort_key: str,
        value: Any,
        trace_id: str,
    ) -> WALEntry:
        with self._lock:
            next_offset = self._last_offset + 1
            now_ms = int(time.time() * 1000)
            version_ts_ms = max(now_ms, self._last_ts_ms)
            entry = WALEntry(
                offset=next_offset,
                version_ts_ms=version_ts_ms,
                version_seq=next_offset,
                op=op,
                table_name=table_name,
                partition_key=partition_key,
                sort_key=sort_key,
                value=value,
                trace_id=trace_id,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            encoded = entry.model_dump_json() + "\n"
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            self._last_offset = next_offset
            self._last_ts_ms = version_ts_ms
            return entry

    def read_from(self, from_offset: int, limit: int = 100) -> list[WALEntry]:
        target = max(1, from_offset)
        results: list[WALEntry] = []
        with self._lock:
            if not self._path.exists():
                return results
            with self._path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except ValueError:
                        continue
                    if int(parsed.get("offset", 0)) < target:
                        continue
                    try:
                        results.append(WALEntry.model_validate(parsed))
                    except ValidationError:
                        continue
                    if len(results) >= limit:
                        break
        return results