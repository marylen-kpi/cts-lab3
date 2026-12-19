from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response

from app.config import CoordinatorSettings, load_coordinator_settings
from app.hashring import (
    ConsistentHashRouter,
    ModuloRouter,
    NoShardsAvailableError,
    ShardRouter,
)
from app.logging_utils import configure_logging, get_trace_id, set_trace_id, trace_id_var
from app.models import (
    ClusterStatusResponse,
    DeleteResponse,
    ExistsResponse,
    InternalQueryEntry,
    InternalQueryResponse,
    InternalReadResponse,
    InternalWriteRequest,
    InternalWriteResponse,
    ItemCreate,
    ItemResponse,
    ItemUpdate,
    QueryItem,
    QueryResponse,
    ReplicaRegistration,
    ReplicaStatus,
    ShardGroupStatus,
    ShardInfo,
    TableCreate,
    TableInfo,
)
from app.storage import (
    ItemAlreadyExistsError,
    ItemNotFoundError,
    SQLiteStorage,
    TableAlreadyExistsError,
    TableNotFoundError,
)

logger = logging.getLogger("coordinator")


class ReplicaRegistry:
    """Tracks leader and follower replicas per shard with round-robin selection."""

    def __init__(self, router: ShardRouter) -> None:
        self._lock = threading.RLock()
        self._router = router
        self._replicas: dict[str, dict[str, ReplicaStatus]] = {}
        self._rr_counters: dict[str, int] = {}

    def register(self, reg: ReplicaRegistration) -> ReplicaStatus:
        with self._lock:
            now_ms = int(time.time() * 1000)
            shard_map = self._replicas.setdefault(reg.shard_id, {})
            status = ReplicaStatus(
                shard_id=reg.shard_id,
                replica_id=reg.replica_id,
                role=reg.role,
                url=reg.url,
                alive=True,
                applied_offset=0,
                leader_offset=0,
                lag_entries=0,
                lag_seconds=0.0,
                items_count=0,
                last_seen_ts_ms=now_ms,
                last_error=None,
            )
            shard_map[reg.replica_id] = status
            if reg.role == "leader" or not self._router.list_shards() or all(
                s.shard_id != reg.shard_id for s in self._router.list_shards()
            ):
                self._router.register_shard(reg.shard_id, reg.url)
            return status

    def list_all(self) -> list[ReplicaStatus]:
        with self._lock:
            items: list[ReplicaStatus] = []
            for shard_id in sorted(self._replicas.keys()):
                for rid in sorted(self._replicas[shard_id].keys()):
                    items.append(self._replicas[shard_id][rid].model_copy())
            return items

    def list_shards_status(self) -> list[ShardGroupStatus]:
        with self._lock:
            groups: list[ShardGroupStatus] = []
            for shard_id in sorted(self._replicas.keys()):
                reps = [
                    self._replicas[shard_id][rid].model_copy()
                    for rid in sorted(self._replicas[shard_id].keys())
                ]
                leader_id = next((r.replica_id for r in reps if r.role == "leader"), None)
                alive_count = sum(1 for r in reps if r.alive)
                groups.append(
                    ShardGroupStatus(
                        shard_id=shard_id,
                        leader_id=leader_id,
                        alive_replicas=alive_count,
                        total_replicas=len(reps),
                        replicas=reps,
                    )
                )
            return groups

    def get_leader(self, shard_id: str) -> ReplicaStatus | None:
        with self._lock:
            shard_map = self._replicas.get(shard_id, {})
            for rep in shard_map.values():
                if rep.role == "leader":
                    return rep.model_copy()
            return None

    def get_read_candidates(self, shard_id: str) -> list[ReplicaStatus]:
        with self._lock:
            shard_map = self._replicas.get(shard_id, {})
            alive = [shard_map[rid].model_copy() for rid in sorted(shard_map.keys()) if shard_map[rid].alive]
            if not alive:
                return []
            start = self._rr_counters.get(shard_id, 0) % len(alive)
            self._rr_counters[shard_id] = start + 1
            return [alive[(start + i) % len(alive)] for i in range(len(alive))]

    def mark_alive(self, shard_id: str, replica_id: str, health: dict[str, Any] | None = None) -> None:
        with self._lock:
            rep = self._replicas.get(shard_id, {}).get(replica_id)
            if rep is None:
                return
            rep.alive = True
            rep.last_seen_ts_ms = int(time.time() * 1000)
            rep.last_error = None
            if health is not None:
                rep.applied_offset = int(health.get("applied_offset", rep.applied_offset))
                rep.leader_offset = int(health.get("wal_offset", rep.leader_offset))
                rep.lag_entries = int(health.get("lag_entries", rep.lag_entries))
                rep.lag_seconds = float(health.get("lag_seconds", rep.lag_seconds))
                rep.items_count = int(health.get("items_count", rep.items_count))

    def mark_dead(self, shard_id: str, replica_id: str, error: str) -> None:
        with self._lock:
            rep = self._replicas.get(shard_id, {}).get(replica_id)
            if rep is None:
                return
            was_alive = rep.alive
            rep.alive = False
            rep.last_error = error
            if was_alive:
                logger.warning(
                    "Replica marked unavailable",
                    extra={"fields": {"event": "replica_down", "shard_id": shard_id, "replica_id": replica_id, "error": error}},
                )


def _build_router(settings: CoordinatorSettings) -> ShardRouter | None:
    if settings.sharding_mode == "single":
        return None
    if settings.sharding_mode == "modulo":
        return ModuloRouter()
    return ConsistentHashRouter(virtual_nodes=settings.virtual_nodes)


def _normalize_sort_key(table: TableInfo, sort_key: str | None) -> str:
    if table.sort_key_name is not None:
        if sort_key is None or sort_key == "":
            raise HTTPException(
                status_code=422,
                detail=f"Table '{table.name}' requires sort_key '{table.sort_key_name}'",
            )
        return sort_key
    if sort_key is not None and sort_key != "":
        raise HTTPException(
            status_code=422,
            detail=f"Table '{table.name}' does not define a sort_key",
        )
    return ""


def _public_sort_key(table: TableInfo, raw_sort_key: str) -> str | None:
    return raw_sort_key if table.sort_key_name is not None else None


def _routing_key(table_name: str, partition_key: str) -> str:
    return f"{table_name}:{partition_key}"


def create_coordinator_app(settings: CoordinatorSettings | None = None) -> FastAPI:
    cfg = settings or load_coordinator_settings()
    configure_logging(service="coordinator", replica_id="coordinator")

    storage = SQLiteStorage(cfg.db_path)
    router = _build_router(cfg)
    registry = ReplicaRegistry(router) if router is not None else None

    def _get_client(app: FastAPI) -> httpx.AsyncClient:
        client = app.state.http_client
        if client is None:
            raise HTTPException(status_code=503, detail="HTTP client not initialized")
        return client

    async def _health_check_loop(app: FastAPI) -> None:
        assert registry is not None
        while True:
            try:
                replicas = registry.list_all()
                client = _get_client(app)

                async def _probe(rep: ReplicaStatus) -> None:
                    try:
                        resp = await client.get(f"{rep.url}/health", timeout=2.0)
                        if resp.status_code == 200:
                            registry.mark_alive(rep.shard_id, rep.replica_id, resp.json())
                        else:
                            registry.mark_dead(rep.shard_id, rep.replica_id, f"HTTP {resp.status_code}")
                    except httpx.HTTPError as exc:
                        registry.mark_dead(rep.shard_id, rep.replica_id, str(exc))

                if replicas:
                    await asyncio.gather(*(_probe(r) for r in replicas))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("Health check loop error", extra={"fields": {"event": "health_loop_error", "error": str(exc)}})
            await asyncio.sleep(cfg.health_check_interval_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.http_client = httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
        tasks: list[asyncio.Task[None]] = []
        if registry is not None and cfg.enable_background_tasks:
            tasks.append(asyncio.create_task(_health_check_loop(app)))
        logger.info(
            "Coordinator started",
            extra={
                "fields": {
                    "event": "coordinator_started",
                    "mode": cfg.sharding_mode,
                    "quorum_n": cfg.quorum_n,
                    "quorum_w": cfg.quorum_w,
                    "quorum_r": cfg.quorum_r,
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
        title="Sharded Replicated KV Coordinator API",
        version=cfg.app_version,
        description="Coordinator with leader-follower WAL replication, round-robin reads, R+W>N quorums, composite keys, and trace IDs.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.storage = storage
    app.state.router = router
    app.state.registry = registry
    app.state.started_at = time.time()
    app.state.http_client = None

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next: Any) -> Response:
        trace_id, token = set_trace_id(request.headers.get("X-Trace-Id"))
        try:
            response = await call_next(request)
            response.headers["X-Trace-Id"] = trace_id
            return response
        finally:
            trace_id_var.reset(token)

    def _get_table_or_404(table_name: str) -> TableInfo:
        try:
            return storage.get_table(table_name)
        except TableNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _resolve_shard_id(table_name: str, partition_key: str) -> str:
        if router is None:
            return "local"
        try:
            shard_id, _ = router.get_shard(_routing_key(table_name, partition_key))
            return shard_id
        except NoShardsAvailableError as exc:
            raise HTTPException(status_code=503, detail="No shards registered in coordinator") from exc

    async def _quorum_read_item(
        shard_id: str,
        table: str,
        partition_key: str,
        sort_key: str,
        required_r: int,
    ) -> tuple[InternalReadResponse, list[str]]:
        assert registry is not None
        candidates = registry.get_read_candidates(shard_id)
        if len(candidates) < required_r:
            raise HTTPException(
                status_code=503,
                detail=f"Not enough alive replicas for shard {shard_id}: have {len(candidates)}, need R={required_r}",
            )

        client = _get_client(app)
        trace_id = get_trace_id()
        responses: list[InternalReadResponse] = []
        idx = 0

        while len(responses) < required_r and idx < len(candidates):
            batch_size = required_r - len(responses)
            batch = candidates[idx : idx + batch_size]
            idx += len(batch)

            async def _fetch(rep: ReplicaStatus) -> tuple[ReplicaStatus, InternalReadResponse | None, str | None]:
                try:
                    resp = await client.get(
                        f"{rep.url}/internal/items",
                        params={"table_name": table, "partition_key": partition_key, "sort_key": sort_key},
                        headers={"X-Trace-Id": trace_id},
                    )
                    resp.raise_for_status()
                    parsed = InternalReadResponse.model_validate(resp.json())
                    registry.mark_alive(rep.shard_id, rep.replica_id)
                    return rep, parsed, None
                except httpx.HTTPError as exc:
                    registry.mark_dead(rep.shard_id, rep.replica_id, str(exc))
                    return rep, None, str(exc)

            results = await asyncio.gather(*(_fetch(rep) for rep in batch))
            for _rep, parsed, _err in results:
                if parsed is not None:
                    responses.append(parsed)

        if len(responses) < required_r:
            raise HTTPException(
                status_code=503,
                detail=f"Read quorum not met for shard {shard_id}: got {len(responses)}, need R={required_r}",
            )

        winner = max(responses, key=lambda r: (r.version_ts_ms, r.version_seq))
        served_by = [r.replica_id for r in responses]
        return winner, served_by

    async def _quorum_query_partition(
        shard_id: str,
        table: str,
        partition_key: str,
        required_r: int,
    ) -> tuple[list[InternalQueryEntry], list[str]]:
        assert registry is not None
        candidates = registry.get_read_candidates(shard_id)
        if len(candidates) < required_r:
            raise HTTPException(
                status_code=503,
                detail=f"Not enough alive replicas for shard {shard_id}: have {len(candidates)}, need R={required_r}",
            )

        client = _get_client(app)
        trace_id = get_trace_id()
        responses: list[InternalQueryResponse] = []
        idx = 0

        while len(responses) < required_r and idx < len(candidates):
            batch_size = required_r - len(responses)
            batch = candidates[idx : idx + batch_size]
            idx += len(batch)

            async def _fetch(rep: ReplicaStatus) -> InternalQueryResponse | None:
                try:
                    resp = await client.get(
                        f"{rep.url}/internal/items/query",
                        params={
                            "table_name": table,
                            "partition_key": partition_key,
                            "include_deleted": "true",
                        },
                        headers={"X-Trace-Id": trace_id},
                    )
                    resp.raise_for_status()
                    registry.mark_alive(rep.shard_id, rep.replica_id)
                    return InternalQueryResponse.model_validate(resp.json())
                except httpx.HTTPError as exc:
                    registry.mark_dead(rep.shard_id, rep.replica_id, str(exc))
                    return None

            results = await asyncio.gather(*(_fetch(rep) for rep in batch))
            responses.extend(r for r in results if r is not None)

        if len(responses) < required_r:
            raise HTTPException(
                status_code=503,
                detail=f"Read quorum not met for query on shard {shard_id}: got {len(responses)}, need R={required_r}",
            )

        merged: dict[str, InternalQueryEntry] = {}
        for resp in responses:
            for entry in resp.items:
                prev = merged.get(entry.sort_key)
                if prev is None or (entry.version_ts_ms, entry.version_seq) > (prev.version_ts_ms, prev.version_seq):
                    merged[entry.sort_key] = entry

        active = [e for _, e in sorted(merged.items(), key=lambda kv: kv[0]) if not e.is_deleted]
        return active, [r.replica_id for r in responses]

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        shards_count = 1 if router is None else len(router.list_shards())
        return {
            "status": "ok",
            "mode": cfg.sharding_mode,
            "shards_count": shards_count,
            "quorum_n": cfg.quorum_n,
            "quorum_w": cfg.quorum_w,
            "quorum_r": cfg.quorum_r,
            "items_count": storage.count_active_items() if router is None else None,
            "build_version": cfg.app_version,
            "uptime_seconds": round(time.time() - app.state.started_at, 1),
        }

    @app.get("/version", tags=["system"])
    def version() -> dict[str, str]:
        return {
            "service": "coordinator",
            "build_version": cfg.app_version,
            "git_sha": cfg.git_sha,
        }

    @app.get("/cluster/status", response_model=ClusterStatusResponse, tags=["cluster"])
    def cluster_status() -> ClusterStatusResponse:
        shards = [] if registry is None else registry.list_shards_status()
        return ClusterStatusResponse(
            mode=cfg.sharding_mode,
            quorum_n=cfg.quorum_n,
            quorum_w=cfg.quorum_w,
            quorum_r=cfg.quorum_r,
            quorum_consistent=(cfg.quorum_r + cfg.quorum_w) > cfg.quorum_n,
            shards=shards,
        )

    @app.post("/shards/register", response_model=ReplicaStatus, tags=["cluster"])
    def register_replica(payload: ReplicaRegistration) -> ReplicaStatus:
        if registry is None:
            raise HTTPException(status_code=409, detail="Replica registration is disabled in single mode")
        status = registry.register(payload)
        logger.info(
            "Registered replica",
            extra={
                "fields": {
                    "event": "replica_registered",
                    "shard_id": payload.shard_id,
                    "replica_id": payload.replica_id,
                    "role": payload.role,
                    "url": payload.url,
                }
            },
        )
        return status

    @app.get("/shards", response_model=list[ShardInfo], tags=["cluster"])
    def list_shards() -> list[ShardInfo]:
        if router is None:
            return [ShardInfo(shard_id="local", url="in-process", virtual_nodes=1)]
        return router.list_shards()

    @app.post("/tables", response_model=TableInfo, status_code=201, tags=["tables"])
    def create_table(spec: TableCreate) -> TableInfo:
        try:
            return storage.create_table(spec)
        except TableAlreadyExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/tables", response_model=list[TableInfo], tags=["tables"])
    def list_tables() -> list[TableInfo]:
        return storage.list_tables()

    @app.get("/tables/{table}", response_model=TableInfo, tags=["tables"])
    def get_table(table: str) -> TableInfo:
        return _get_table_or_404(table)

    @app.get("/tables/{table}/items/exists", response_model=ExistsResponse, tags=["items"])
    async def exists_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
        r: int | None = Query(default=None, ge=1, le=15),
    ) -> ExistsResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        trace_id = get_trace_id()
        if router is None:
            meta = storage.get_item_meta(table, partition_key, sk)
            return ExistsResponse(
                exists=meta.exists,
                shard_id="local",
                served_by=["local"],
                version_ts_ms=meta.version_ts_ms,
                version_seq=meta.version_seq,
                quorum_r=1,
                trace_id=trace_id,
            )

        required_r = r if r is not None else cfg.quorum_r
        shard_id = _resolve_shard_id(table, partition_key)
        winner, served_by = await _quorum_read_item(shard_id, table, partition_key, sk, required_r)
        return ExistsResponse(
            exists=winner.found,
            shard_id=shard_id,
            served_by=served_by,
            version_ts_ms=winner.version_ts_ms,
            version_seq=winner.version_seq,
            quorum_r=required_r,
            trace_id=trace_id,
        )

    @app.head("/tables/{table}/items", tags=["items"])
    async def head_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
        r: int | None = Query(default=None, ge=1, le=15),
    ) -> Response:
        result = await exists_item(table=table, partition_key=partition_key, sort_key=sort_key, r=r)
        code = 200 if result.exists else 404
        return Response(
            status_code=code,
            headers={
                "X-Shard-Id": result.shard_id,
                "X-Served-By": ",".join(result.served_by),
                "X-Trace-Id": result.trace_id,
            },
        )

    @app.get("/tables/{table}/items/query", response_model=QueryResponse, tags=["items"])
    async def query_partition(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        r: int | None = Query(default=None, ge=1, le=15),
    ) -> QueryResponse:
        table_info = _get_table_or_404(table)
        trace_id = get_trace_id()
        if router is None:
            rows = storage.query_partition(table, partition_key, include_deleted=False)
            return QueryResponse(
                table=table,
                partition_key=partition_key,
                shard_id="local",
                served_by=["local"],
                quorum_r=1,
                items=[
                    QueryItem(
                        sort_key=_public_sort_key(table_info, r_sk),
                        value=val,
                        version_ts_ms=ts_ms,
                        version_seq=seq,
                    )
                    for r_sk, _del, val, ts_ms, seq in rows
                ],
                trace_id=trace_id,
            )

        required_r = r if r is not None else cfg.quorum_r
        shard_id = _resolve_shard_id(table, partition_key)
        entries, served_by = await _quorum_query_partition(shard_id, table, partition_key, required_r)
        return QueryResponse(
            table=table,
            partition_key=partition_key,
            shard_id=shard_id,
            served_by=served_by,
            quorum_r=required_r,
            items=[
                QueryItem(
                    sort_key=_public_sort_key(table_info, entry.sort_key),
                    value=entry.value,
                    version_ts_ms=entry.version_ts_ms,
                    version_seq=entry.version_seq,
                )
                for entry in entries
            ],
            trace_id=trace_id,
        )

    @app.post("/tables/{table}/items", response_model=ItemResponse, status_code=201, tags=["items"])
    async def create_item(
        table: str,
        item: ItemCreate,
        w: int | None = Query(default=None, ge=1, le=15),
    ) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, item.sort_key)
        trace_id = get_trace_id()
        if router is None:
            try:
                ts_ms, seq = storage.create_item_local(table, item.partition_key, sk, item.value)
            except ItemAlreadyExistsError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return ItemResponse(
                table=table,
                partition_key=item.partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=item.value,
                shard_id="local",
                served_by="local",
                version_ts_ms=ts_ms,
                version_seq=seq,
                acks=1,
                quorum_w=1,
                trace_id=trace_id,
            )

        assert registry is not None
        shard_id = _resolve_shard_id(table, item.partition_key)
        leader = registry.get_leader(shard_id)
        if leader is None:
            raise HTTPException(status_code=503, detail=f"No leader registered for shard {shard_id}")
        required_w = w if w is not None else cfg.quorum_w
        body = InternalWriteRequest(
            table_name=table,
            partition_key=item.partition_key,
            sort_key=sk,
            value=item.value,
            w=required_w,
        )
        try:
            resp = await _get_client(app).post(
                f"{leader.url}/internal/items",
                json=body.model_dump(),
                headers={"X-Trace-Id": trace_id},
            )
        except httpx.HTTPError as exc:
            registry.mark_dead(shard_id, leader.replica_id, str(exc))
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} unreachable") from exc

        if resp.status_code == 409:
            raise HTTPException(status_code=409, detail="Item already exists")
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail=resp.json().get("detail", "Write quorum not met"))
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} returned {resp.status_code}")

        registry.mark_alive(shard_id, leader.replica_id)
        result = InternalWriteResponse.model_validate(resp.json())
        return ItemResponse(
            table=table,
            partition_key=item.partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=item.value,
            shard_id=shard_id,
            served_by=result.replica_id,
            version_ts_ms=result.version_ts_ms,
            version_seq=result.version_seq,
            wal_offset=result.wal_offset,
            acks=result.acks,
            quorum_w=result.required_w,
            trace_id=trace_id,
        )

    @app.get("/tables/{table}/items", response_model=ItemResponse, tags=["items"])
    async def read_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
        r: int | None = Query(default=None, ge=1, le=15),
    ) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        trace_id = get_trace_id()
        if router is None:
            meta = storage.get_item_meta(table, partition_key, sk)
            if not meta.exists:
                raise HTTPException(status_code=404, detail="Item not found")
            return ItemResponse(
                table=table,
                partition_key=partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=meta.value,
                shard_id="local",
                served_by="local",
                version_ts_ms=meta.version_ts_ms,
                version_seq=meta.version_seq,
                quorum_r=1,
                trace_id=trace_id,
            )

        required_r = r if r is not None else cfg.quorum_r
        shard_id = _resolve_shard_id(table, partition_key)
        winner, served_by = await _quorum_read_item(shard_id, table, partition_key, sk, required_r)
        if not winner.found:
            raise HTTPException(status_code=404, detail="Item not found")
        return ItemResponse(
            table=table,
            partition_key=partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=winner.value,
            shard_id=shard_id,
            served_by=",".join(served_by),
            version_ts_ms=winner.version_ts_ms,
            version_seq=winner.version_seq,
            quorum_r=required_r,
            trace_id=trace_id,
        )

    @app.put("/tables/{table}/items", response_model=ItemResponse, tags=["items"])
    async def update_item(
        table: str,
        item: ItemUpdate,
        w: int | None = Query(default=None, ge=1, le=15),
    ) -> ItemResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, item.sort_key)
        trace_id = get_trace_id()
        if router is None:
            try:
                ts_ms, seq = storage.update_item_local(table, item.partition_key, sk, item.value)
            except ItemNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return ItemResponse(
                table=table,
                partition_key=item.partition_key,
                sort_key=_public_sort_key(table_info, sk),
                value=item.value,
                shard_id="local",
                served_by="local",
                version_ts_ms=ts_ms,
                version_seq=seq,
                acks=1,
                quorum_w=1,
                trace_id=trace_id,
            )

        assert registry is not None
        shard_id = _resolve_shard_id(table, item.partition_key)
        leader = registry.get_leader(shard_id)
        if leader is None:
            raise HTTPException(status_code=503, detail=f"No leader registered for shard {shard_id}")
        required_w = w if w is not None else cfg.quorum_w
        body = InternalWriteRequest(
            table_name=table,
            partition_key=item.partition_key,
            sort_key=sk,
            value=item.value,
            w=required_w,
        )
        try:
            resp = await _get_client(app).put(
                f"{leader.url}/internal/items",
                json=body.model_dump(),
                headers={"X-Trace-Id": trace_id},
            )
        except httpx.HTTPError as exc:
            registry.mark_dead(shard_id, leader.replica_id, str(exc))
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} unreachable") from exc

        if resp.status_code == 404:
            raise HTTPException(status_code=404, detail="Item not found")
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail=resp.json().get("detail", "Write quorum not met"))
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} returned {resp.status_code}")

        registry.mark_alive(shard_id, leader.replica_id)
        result = InternalWriteResponse.model_validate(resp.json())
        return ItemResponse(
            table=table,
            partition_key=item.partition_key,
            sort_key=_public_sort_key(table_info, sk),
            value=item.value,
            shard_id=shard_id,
            served_by=result.replica_id,
            version_ts_ms=result.version_ts_ms,
            version_seq=result.version_seq,
            wal_offset=result.wal_offset,
            acks=result.acks,
            quorum_w=result.required_w,
            trace_id=trace_id,
        )

    @app.delete("/tables/{table}/items", response_model=DeleteResponse, tags=["items"])
    async def delete_item(
        table: str,
        partition_key: str = Query(..., min_length=1, max_length=256),
        sort_key: str | None = Query(default=None, max_length=256),
        w: int | None = Query(default=None, ge=1, le=15),
    ) -> DeleteResponse:
        table_info = _get_table_or_404(table)
        sk = _normalize_sort_key(table_info, sort_key)
        trace_id = get_trace_id()
        if router is None:
            try:
                ts_ms, seq = storage.delete_item_local(table, partition_key, sk)
            except ItemNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return DeleteResponse(
                deleted=True,
                shard_id="local",
                served_by="local",
                version_ts_ms=ts_ms,
                version_seq=seq,
                acks=1,
                quorum_w=1,
                trace_id=trace_id,
            )

        assert registry is not None
        shard_id = _resolve_shard_id(table, partition_key)
        leader = registry.get_leader(shard_id)
        if leader is None:
            raise HTTPException(status_code=503, detail=f"No leader registered for shard {shard_id}")
        required_w = w if w is not None else cfg.quorum_w
        try:
            resp = await _get_client(app).delete(
                f"{leader.url}/internal/items",
                params={"table_name": table, "partition_key": partition_key, "sort_key": sk, "w": required_w},
                headers={"X-Trace-Id": trace_id},
            )
        except httpx.HTTPError as exc:
            registry.mark_dead(shard_id, leader.replica_id, str(exc))
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} unreachable") from exc

        if resp.status_code == 404:
            raise HTTPException(status_code=404, detail="Item not found")
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail=resp.json().get("detail", "Write quorum not met"))
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Leader {leader.replica_id} returned {resp.status_code}")

        registry.mark_alive(shard_id, leader.replica_id)
        result = InternalWriteResponse.model_validate(resp.json())
        return DeleteResponse(
            deleted=True,
            shard_id=shard_id,
            served_by=result.replica_id,
            version_ts_ms=result.version_ts_ms,
            version_seq=result.version_seq,
            wal_offset=result.wal_offset,
            acks=result.acks,
            quorum_w=result.required_w,
            trace_id=trace_id,
        )

    return app