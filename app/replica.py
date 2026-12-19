from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response

from app.config import ReplicaSettings, load_replica_settings
from app.logging_utils import configure_logging, get_trace_id, set_trace_id, trace_id_var
from app.models import (
    FollowerRegistration,
    InternalQueryEntry,
    InternalQueryResponse,
    InternalReadResponse,
    InternalWriteRequest,
    InternalWriteResponse,
    WALApplyResponse,
    WALEntry,
    WALOp,
    WALReadResponse,
)
from app.storage import ItemAlreadyExistsError, ItemNotFoundError, SQLiteStorage
from app.wal import AppendOnlyWAL

logger = logging.getLogger("replica")


def create_replica_app(settings: ReplicaSettings | None = None) -> FastAPI:
    cfg = settings or load_replica_settings()
    configure_logging(service=f"replica-{cfg.role}", replica_id=cfg.replica_id)

    storage = SQLiteStorage(cfg.db_path)
    wal: AppendOnlyWAL | None = AppendOnlyWAL(cfg.wal_path) if cfg.role == "leader" else None

    if wal is not None:
        # Crash recovery: replay any WAL entries missing from SQLite
        db_offset = storage.get_wal_offset()
        if wal.last_offset > db_offset:
            replayed = 0
            while True:
                batch = wal.read_from(storage.get_wal_offset() + 1, limit=200)
                if not batch:
                    break
                for entry in batch:
                    if storage.apply_wal_entry(entry):
                        replayed += 1
            logger.info(
                "Leader WAL replay complete",
                extra={"fields": {"event": "leader_wal_replay", "replayed": replayed, "offset": storage.get_wal_offset()}},
            )

    write_lock = threading.RLock()
    sync_lock = asyncio.Lock()

    def _get_client(app: FastAPI) -> httpx.AsyncClient:
        client = app.state.http_client
        if client is None:
            raise HTTPException(status_code=503, detail="HTTP client not initialized")
        return client

    async def _register_with_coordinator(app: FastAPI) -> None:
        endpoint = f"{cfg.coordinator_url}/shards/register"
        payload = {
            "shard_id": cfg.shard_id,
            "replica_id": cfg.replica_id,
            "role": cfg.role,
            "url": cfg.advertise_url,
        }
        client = _get_client(app)
        for attempt in range(1, cfg.register_max_attempts + 1):
            try:
                resp = await client.post(endpoint, json=payload)
                if resp.status_code < 300:
                    logger.info(
                        "Registered replica with coordinator",
                        extra={"fields": {"event": "replica_registered", "shard_id": cfg.shard_id, "attempt": attempt}},
                    )
                    return
                logger.warning(
                    "Coordinator registration returned non-2xx",
                    extra={"fields": {"event": "replica_register_retry", "status_code": resp.status_code, "attempt": attempt}},
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "Coordinator registration error",
                    extra={"fields": {"event": "replica_register_error", "error": str(exc), "attempt": attempt}},
                )
            await asyncio.sleep(cfg.register_retry_seconds)

    async def _register_with_leader(app: FastAPI) -> None:
        if cfg.role != "follower" or cfg.leader_url is None:
            return
        endpoint = f"{cfg.leader_url}/internal/followers/register"
        payload = {"replica_id": cfg.replica_id, "url": cfg.advertise_url}
        client = _get_client(app)
        for attempt in range(1, cfg.register_max_attempts + 1):
            try:
                resp = await client.post(endpoint, json=payload)
                if resp.status_code < 300:
                    logger.info(
                        "Registered follower with leader",
                        extra={"fields": {"event": "follower_registered", "leader_url": cfg.leader_url, "attempt": attempt}},
                    )
                    return
            except httpx.HTTPError as exc:
                logger.warning(
                    "Leader registration error",
                    extra={"fields": {"event": "follower_register_error", "error": str(exc), "attempt": attempt}},
                )
            await asyncio.sleep(cfg.register_retry_seconds)

    async def catch_up_from_leader(app: FastAPI, target_offset: int | None = None) -> int:
        """Pull missing WAL entries sequentially starting from saved offset + 1."""
        if cfg.role != "follower" or cfg.leader_url is None:
            return storage.get_wal_offset()

        start_offset = storage.get_wal_offset()
        applied_count = 0
        client = _get_client(app)

        while True:
            next_offset = storage.get_wal_offset() + 1
            resp = await client.get(
                f"{cfg.leader_url}/internal/wal",
                params={
                    "from_offset": next_offset,
                    "limit": 100,
                    "follower_id": cfg.replica_id,
                    "follower_url": cfg.advertise_url,
                },
                headers={"X-Trace-Id": get_trace_id()},
            )
            resp.raise_for_status()
            data = WALReadResponse.model_validate(resp.json())

            app.state.known_leader_offset = data.leader_offset
            app.state.known_leader_ts_ms = data.leader_last_ts_ms

            if not data.entries:
                break

            for entry in data.entries:
                if storage.apply_wal_entry(entry):
                    applied_count += 1

            current = storage.get_wal_offset()
            if current >= data.leader_offset:
                break
            if target_offset is not None and current >= target_offset:
                break

        current_offset = storage.get_wal_offset()
        app.state.lag_entries = max(0, app.state.known_leader_offset - current_offset)
        if app.state.lag_entries == 0:
            app.state.lag_seconds = 0.0
        else:
            applied_ts = storage.get_last_applied_ts_ms()
            diff_ms = max(0, app.state.known_leader_ts_ms - applied_ts)
            app.state.lag_seconds = round(diff_ms / 1000.0, 3)

        if applied_count > 0:
            logger.info(
                "Follower caught up from WAL",
                extra={
                    "fields": {
                        "event": "follower_caught_up",
                        "from_offset": start_offset + 1,
                        "to_offset": current_offset,
                        "applied_entries": applied_count,
                    }
                },
            )
        return applied_count

    async def _follower_sync_loop(app: FastAPI) -> None:
        initial_offset = storage.get_wal_offset()
        logger.info(
            "Follower resuming replication from saved offset",
            extra={"fields": {"event": "follower_resuming_from_offset", "saved_offset": initial_offset, "leader_url": cfg.leader_url}},
        )
        while True:
            try:
                async with sync_lock:
                    await catch_up_from_leader(app)
            except asyncio.CancelledError:
                raise
            except httpx.HTTPError as exc:
                logger.warning(
                    "Follower WAL poll failed",
                    extra={"fields": {"event": "follower_sync_error", "error": str(exc)}},
                )
            await asyncio.sleep(cfg.sync_interval_seconds)

    async def _replicate_to_followers(app: FastAPI, entry: WALEntry, required_w: int, trace_id: str) -> int:
        acks = 1  # Leader persisted entry to WAL and SQLite
        if required_w <= 1:
            return acks

        followers = dict(app.state.followers)
        if not followers:
            return acks

        client = _get_client(app)

        async def _push(fid: str, url: str) -> tuple[str, bool, int]:
            try:
                resp = await client.post(
                    f"{url}/internal/wal/apply",
                    json=entry.model_dump(),
                    headers={"X-Trace-Id": trace_id},
                )
                if resp.status_code == 200:
                    payload = WALApplyResponse.model_validate(resp.json())
                    return fid, payload.acked, payload.applied_offset
                logger.warning(
                    "Follower rejected WAL apply",
                    extra={"fields": {"event": "follower_apply_rejected", "follower_id": fid, "status_code": resp.status_code, "offset": entry.offset}},
                )
                return fid, False, 0
            except httpx.HTTPError as exc:
                logger.warning(
                    "Follower unreachable during quorum write",
                    extra={"fields": {"event": "follower_apply_error", "follower_id": fid, "error": str(exc), "offset": entry.offset}},
                )
                return fid, False, 0

        results = await asyncio.gather(*(_push(fid, url) for fid, url in followers.items()))
        for fid, acked, applied_offset in results:
            if acked:
                acks += 1
                app.state.follower_offsets[fid] = max(app.state.follower_offsets.get(fid, 0), applied_offset)
        return acks

    def _commit_leader_write(
        op: WALOp,
        table_name: str,
        partition_key: str,
        sort_key: str,
        value: Any,
        trace_id: str,
    ) -> WALEntry:
        assert wal is not None
        with write_lock:
            existing = storage.get_item_meta(table_name, partition_key, sort_key)
            if op == "CREATE" and existing.exists:
                raise ItemAlreadyExistsError("Item already exists")
            if op in {"UPDATE", "DELETE"} and not existing.exists:
                raise ItemNotFoundError("Item not found")
            entry = wal.append(
                op=op,
                table_name=table_name,
                partition_key=partition_key,
                sort_key=sort_key,
                value=value,
                trace_id=trace_id,
            )
            storage.apply_wal_entry(entry)
            return entry

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.http_client = httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
        tasks: list[asyncio.Task[None]] = []
        if cfg.enable_background_tasks:
            tasks.append(asyncio.create_task(_register_with_coordinator(app)))
            if cfg.role == "follower":
                tasks.append(asyncio.create_task(_register_with_leader(app)))
                tasks.append(asyncio.create_task(_follower_sync_loop(app)))
        logger.info(
            "Replica started",
            extra={
                "fields": {
                    "event": "replica_started",
                    "shard_id": cfg.shard_id,
                    "role": cfg.role,
                    "saved_offset": storage.get_wal_offset(),
                }
            },
        )
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            await app.state.http_client.aclose()
            storage.close()

    app = FastAPI(
        title=f"KV Replica ({cfg.replica_id}, {cfg.role})",
        version=cfg.app_version,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.storage = storage
    app.state.wal = wal
    app.state.sync_lock = sync_lock
    app.state.followers: dict[str, str] = {}
    app.state.follower_offsets: dict[str, int] = {}
    app.state.known_leader_offset: int = storage.get_wal_offset()
    app.state.known_leader_ts_ms: int = storage.get_last_applied_ts_ms()
    app.state.lag_entries: int = 0
    app.state.lag_seconds: float = 0.0
    app.state.started_at: float = time.time()
    app.state.http_client = None
    app.state.catch_up_from_leader = lambda target=None: catch_up_from_leader(app, target)

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next: Any) -> Response:
        trace_id, token = set_trace_id(request.headers.get("X-Trace-Id"))
        try:
            response = await call_next(request)
            response.headers["X-Trace-Id"] = trace_id
            response.headers["X-Replica-Id"] = cfg.replica_id
            return response
        finally:
            trace_id_var.reset(token)

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        applied = storage.get_wal_offset()
        leader_off = wal.last_offset if wal is not None else app.state.known_leader_offset
        lag_entries = 0 if cfg.role == "leader" else max(0, leader_off - applied)
        lag_seconds = 0.0 if cfg.role == "leader" or lag_entries == 0 else app.state.lag_seconds
        return {
            "status": "ok",
            "shard_id": cfg.shard_id,
            "replica_id": cfg.replica_id,
            "role": cfg.role,
            "wal_offset": leader_off,
            "applied_offset": applied,
            "lag_entries": lag_entries,
            "lag_seconds": lag_seconds,
            "items_count": storage.count_active_items(),
            "build_version": cfg.app_version,
            "uptime_seconds": round(time.time() - app.state.started_at, 1),
        }

    @app.get("/version", tags=["system"])
    def version() -> dict[str, str]:
        return {
            "service": f"replica-{cfg.role}",
            "shard_id": cfg.shard_id,
            "replica_id": cfg.replica_id,
            "build_version": cfg.app_version,
            "git_sha": cfg.git_sha,
        }

    @app.post("/internal/followers/register", tags=["replication"])
    def register_follower(payload: FollowerRegistration) -> dict[str, Any]:
        if cfg.role != "leader":
            raise HTTPException(status_code=409, detail="Only leader accepts follower registrations")
        app.state.followers[payload.replica_id] = payload.url
        logger.info(
            "Leader registered follower",
            extra={"fields": {"event": "leader_registered_follower", "follower_id": payload.replica_id, "url": payload.url}},
        )
        return {"registered": True, "follower_id": payload.replica_id, "followers_count": len(app.state.followers)}

    @app.get("/internal/wal", response_model=WALReadResponse, tags=["replication"])
    def read_wal(
        from_offset: int = Query(1, ge=1),
        limit: int = Query(100, ge=1, le=1000),
        follower_id: str | None = Query(default=None),
        follower_url: str | None = Query(default=None),
    ) -> WALReadResponse:
        if wal is None:
            raise HTTPException(status_code=409, detail="Only leader serves WAL")
        if follower_id and follower_url:
            app.state.followers[follower_id] = follower_url.rstrip("/")
            app.state.follower_offsets[follower_id] = max(0, from_offset - 1)
        entries = wal.read_from(from_offset=from_offset, limit=limit)
        return WALReadResponse(
            leader_offset=wal.last_offset,
            leader_last_ts_ms=wal.last_ts_ms,
            entries=entries,
        )

    @app.post("/internal/wal/apply", response_model=WALApplyResponse, tags=["replication"])
    async def apply_wal(entry: WALEntry) -> WALApplyResponse:
        if cfg.role != "follower":
            raise HTTPException(status_code=409, detail="Only followers accept WAL push")
        async with sync_lock:
            current = storage.get_wal_offset()
            if entry.offset <= current:
                return WALApplyResponse(
                    acked=True,
                    replica_id=cfg.replica_id,
                    applied_offset=current,
                    duplicate=True,
                )
            if entry.offset > current + 1:
                try:
                    await catch_up_from_leader(app, target_offset=entry.offset)
                except httpx.HTTPError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Failed to catch up WAL gap: {exc}",
                    ) from exc
                updated = storage.get_wal_offset()
                if updated < entry.offset:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Follower offset {updated} still behind {entry.offset}",
                    )
                return WALApplyResponse(
                    acked=True,
                    replica_id=cfg.replica_id,
                    applied_offset=updated,
                    caught_up=True,
                )

            storage.apply_wal_entry(entry)
            updated = storage.get_wal_offset()
            if updated > app.state.known_leader_offset:
                app.state.known_leader_offset = updated
            app.state.lag_entries = max(0, app.state.known_leader_offset - updated)
            if app.state.lag_entries == 0:
                app.state.lag_seconds = 0.0
            logger.info(
                "Follower applied pushed WAL entry",
                extra={"fields": {"event": "follower_wal_applied", "offset": entry.offset, "op": entry.op}},
            )
            return WALApplyResponse(
                acked=True,
                replica_id=cfg.replica_id,
                applied_offset=updated,
            )

    @app.post("/internal/items", response_model=InternalWriteResponse, status_code=201, tags=["internal"])
    async def create_item(item: InternalWriteRequest) -> InternalWriteResponse:
        if cfg.role != "leader":
            raise HTTPException(status_code=409, detail="Writes are accepted only by leader")
        required_w = item.w if item.w is not None else cfg.default_quorum_w
        trace_id = get_trace_id()
        try:
            entry = _commit_leader_write("CREATE", item.table_name, item.partition_key, item.sort_key, item.value, trace_id)
        except ItemAlreadyExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        acks = await _replicate_to_followers(app, entry, required_w, trace_id)
        if acks < required_w:
            logger.warning(
                "Write quorum not reached on CREATE",
                extra={"fields": {"event": "write_quorum_failed", "acks": acks, "required_w": required_w, "offset": entry.offset}},
            )
            raise HTTPException(
                status_code=503,
                detail={"message": "Write quorum not met", "acks": acks, "required_w": required_w, "wal_offset": entry.offset},
            )
        return InternalWriteResponse(
            table_name=item.table_name,
            partition_key=item.partition_key,
            sort_key=item.sort_key,
            value=item.value,
            version_ts_ms=entry.version_ts_ms,
            version_seq=entry.version_seq,
            wal_offset=entry.offset,
            acks=acks,
            required_w=required_w,
            replica_id=cfg.replica_id,
        )

    @app.put("/internal/items", response_model=InternalWriteResponse, tags=["internal"])
    async def update_item(item: InternalWriteRequest) -> InternalWriteResponse:
        if cfg.role != "leader":
            raise HTTPException(status_code=409, detail="Writes are accepted only by leader")
        required_w = item.w if item.w is not None else cfg.default_quorum_w
        trace_id = get_trace_id()
        try:
            entry = _commit_leader_write("UPDATE", item.table_name, item.partition_key, item.sort_key, item.value, trace_id)
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        acks = await _replicate_to_followers(app, entry, required_w, trace_id)
        if acks < required_w:
            logger.warning(
                "Write quorum not reached on UPDATE",
                extra={"fields": {"event": "write_quorum_failed", "acks": acks, "required_w": required_w, "offset": entry.offset}},
            )
            raise HTTPException(
                status_code=503,
                detail={"message": "Write quorum not met", "acks": acks, "required_w": required_w, "wal_offset": entry.offset},
            )
        return InternalWriteResponse(
            table_name=item.table_name,
            partition_key=item.partition_key,
            sort_key=item.sort_key,
            value=item.value,
            version_ts_ms=entry.version_ts_ms,
            version_seq=entry.version_seq,
            wal_offset=entry.offset,
            acks=acks,
            required_w=required_w,
            replica_id=cfg.replica_id,
        )

    @app.delete("/internal/items", response_model=InternalWriteResponse, tags=["internal"])
    async def delete_item(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        sort_key: str = Query(default=""),
        w: int | None = Query(default=None, ge=1, le=15),
    ) -> InternalWriteResponse:
        if cfg.role != "leader":
            raise HTTPException(status_code=409, detail="Writes are accepted only by leader")
        required_w = w if w is not None else cfg.default_quorum_w
        trace_id = get_trace_id()
        try:
            entry = _commit_leader_write("DELETE", table_name, partition_key, sort_key, None, trace_id)
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        acks = await _replicate_to_followers(app, entry, required_w, trace_id)
        if acks < required_w:
            logger.warning(
                "Write quorum not reached on DELETE",
                extra={"fields": {"event": "write_quorum_failed", "acks": acks, "required_w": required_w, "offset": entry.offset}},
            )
            raise HTTPException(
                status_code=503,
                detail={"message": "Write quorum not met", "acks": acks, "required_w": required_w, "wal_offset": entry.offset},
            )
        return InternalWriteResponse(
            table_name=table_name,
            partition_key=partition_key,
            sort_key=sort_key,
            value=None,
            version_ts_ms=entry.version_ts_ms,
            version_seq=entry.version_seq,
            wal_offset=entry.offset,
            acks=acks,
            required_w=required_w,
            replica_id=cfg.replica_id,
        )

    @app.get("/internal/items", response_model=InternalReadResponse, tags=["internal"])
    def read_item(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        sort_key: str = Query(default=""),
    ) -> InternalReadResponse:
        meta = storage.get_item_meta(table_name, partition_key, sort_key)
        return InternalReadResponse(
            found=meta.exists,
            is_deleted=meta.is_deleted,
            value=meta.value,
            version_ts_ms=meta.version_ts_ms,
            version_seq=meta.version_seq,
            replica_id=cfg.replica_id,
            role=cfg.role,
            applied_offset=storage.get_wal_offset(),
        )

    @app.get("/internal/items/query", response_model=InternalQueryResponse, tags=["internal"])
    def query_partition(
        table_name: str = Query(..., min_length=1),
        partition_key: str = Query(..., min_length=1),
        include_deleted: bool = Query(default=False),
    ) -> InternalQueryResponse:
        rows = storage.query_partition(table_name, partition_key, include_deleted=include_deleted)
        return InternalQueryResponse(
            replica_id=cfg.replica_id,
            role=cfg.role,
            applied_offset=storage.get_wal_offset(),
            items=[
                InternalQueryEntry(
                    sort_key=sk,
                    is_deleted=is_del,
                    value=val,
                    version_ts_ms=ts_ms,
                    version_seq=seq,
                )
                for sk, is_del, val, ts_ms, seq in rows
            ],
        )

    return app