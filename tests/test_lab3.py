from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import CoordinatorSettings, ReplicaSettings
from app.coordinator import create_coordinator_app
from app.models import ReplicaRegistration, WALEntry
from app.replica import create_replica_app
from app.wal import AppendOnlyWAL


class RoutingTransport(httpx.AsyncBaseTransport):
    def __init__(self, mapping: dict[str, httpx.AsyncBaseTransport]) -> None:
        self._mapping = mapping
        self.disabled_origins: set[str] = set()
        self.blocked_writes: set[str] = set()
        self.wal_requests: list[tuple[str, int]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        if origin in self.disabled_origins:
            raise httpx.ConnectError(f"Simulated outage for {origin}", request=request)
        if request.url.path == "/internal/wal/apply" and origin in self.blocked_writes:
            raise httpx.ConnectError(f"Simulated write block for {origin}", request=request)
        if request.url.path == "/internal/wal":
            from_offset = int(request.url.params.get("from_offset", "1"))
            self.wal_requests.append((origin, from_offset))
        return await self._mapping[origin].handle_async_request(request)


def test_wal_append_monotonic_and_recovery(tmp_path: Path) -> None:
    wal_file = tmp_path / "shard-1.jsonl"
    wal = AppendOnlyWAL(str(wal_file))
    e1 = wal.append("CREATE", "orders", "u1", "2026-12-19", {"sum": 100}, "trace-a")
    e2 = wal.append("UPDATE", "orders", "u1", "2026-12-19", {"sum": 150}, "trace-b")
    assert e1.offset == 1 and e2.offset == 2
    assert (e2.version_ts_ms, e2.version_seq) > (e1.version_ts_ms, e1.version_seq)

    # Simulate partial corrupted trailing write on crash
    with wal_file.open("a", encoding="utf-8") as fh:
        fh.write('{"offset": 3, "broken": ')

    reopened = AppendOnlyWAL(str(wal_file))
    assert reopened.last_offset == 2
    delta = reopened.read_from(2)
    assert [e.offset for e in delta] == [2]
    assert delta[0].trace_id == "trace-b"


def test_follower_offset_persistence_and_delta_catch_up(tmp_path: Path) -> None:
    leader_app = create_replica_app(
        ReplicaSettings(
            shard_id="shard-1",
            replica_id="shard-1-r1",
            role="leader",
            coordinator_url="http://coord:8000",
            advertise_url="http://r1:8001",
            db_path=str(tmp_path / "r1.db"),
            wal_path=str(tmp_path / "r1.jsonl"),
            default_quorum_w=1,
            enable_background_tasks=False,
        )
    )
    follower_db = str(tmp_path / "r2.db")
    follower_settings = ReplicaSettings(
        shard_id="shard-1",
        replica_id="shard-1-r2",
        role="follower",
        coordinator_url="http://coord:8000",
        advertise_url="http://r2:8001",
        leader_url="http://r1:8001",
        db_path=follower_db,
        wal_path=str(tmp_path / "r2.jsonl"),
        enable_background_tasks=False,
    )
    transport = RoutingTransport({"http://r1:8001": httpx.ASGITransport(app=leader_app)})

    with TestClient(leader_app) as leader_client:
        for i in range(1, 4):
            resp = leader_client.post(
                "/internal/items",
                json={"table_name": "kv", "partition_key": f"k{i}", "value": i, "w": 1},
                headers={"X-Trace-Id": f"trace-{i}"},
            )
            assert resp.status_code == 201

        # First follower run syncs offsets 1..3
        follower_1 = create_replica_app(follower_settings)
        with TestClient(follower_1) as f1:
            follower_1.state.http_client = httpx.AsyncClient(transport=transport)
            applied = asyncio.run(follower_1.state.catch_up_from_leader())
            assert applied == 3
            assert f1.get("/health").json()["applied_offset"] == 3

        # Leader receives offsets 4..5 while follower is down
        for i in range(4, 6):
            resp = leader_client.post(
                "/internal/items",
                json={"table_name": "kv", "partition_key": f"k{i}", "value": i, "w": 1},
            )
            assert resp.status_code == 201

        # Restart follower using same SQLite DB; verify delta sync starts at offset 4
        transport.wal_requests.clear()
        follower_2 = create_replica_app(follower_settings)
        with TestClient(follower_2) as f2:
            follower_2.state.http_client = httpx.AsyncClient(transport=transport)
            assert f2.get("/health").json()["applied_offset"] == 3
            applied = asyncio.run(follower_2.state.catch_up_from_leader())
            assert applied == 2
            assert transport.wal_requests[0] == ("http://r1:8001", 4)
            assert f2.get("/health").json()["applied_offset"] == 5
            assert f2.get("/internal/items", params={"table_name": "kv", "partition_key": "k5"}).json()["value"] == 5


def test_quorum_round_robin_and_tombstone_consistency(tmp_path: Path) -> None:
    coord_app = create_coordinator_app(
        CoordinatorSettings(
            sharding_mode="consistent",
            db_path=str(tmp_path / "coord.db"),
            quorum_n=3,
            quorum_w=2,
            quorum_r=2,
            enable_background_tasks=False,
        )
    )
    r1 = create_replica_app(
        ReplicaSettings(
            shard_id="shard-1",
            replica_id="shard-1-r1",
            role="leader",
            coordinator_url="http://coord:8000",
            advertise_url="http://r1:8001",
            db_path=str(tmp_path / "r1.db"),
            wal_path=str(tmp_path / "r1.jsonl"),
            default_quorum_w=2,
            enable_background_tasks=False,
        )
    )
    r2 = create_replica_app(
        ReplicaSettings(
            shard_id="shard-1",
            replica_id="shard-1-r2",
            role="follower",
            coordinator_url="http://coord:8000",
            advertise_url="http://r2:8001",
            leader_url="http://r1:8001",
            db_path=str(tmp_path / "r2.db"),
            wal_path=str(tmp_path / "r2.jsonl"),
            enable_background_tasks=False,
        )
    )
    r3 = create_replica_app(
        ReplicaSettings(
            shard_id="shard-1",
            replica_id="shard-1-r3",
            role="follower",
            coordinator_url="http://coord:8000",
            advertise_url="http://r3:8001",
            leader_url="http://r1:8001",
            db_path=str(tmp_path / "r3.db"),
            wal_path=str(tmp_path / "r3.jsonl"),
            enable_background_tasks=False,
        )
    )

    transport = RoutingTransport(
        {
            "http://r1:8001": httpx.ASGITransport(app=r1),
            "http://r2:8001": httpx.ASGITransport(app=r2),
            "http://r3:8001": httpx.ASGITransport(app=r3),
        }
    )

    with TestClient(coord_app) as c, TestClient(r1), TestClient(r2), TestClient(r3):
        shared_client = httpx.AsyncClient(transport=transport)
        coord_app.state.http_client = shared_client
        r1.state.http_client = shared_client
        r2.state.http_client = shared_client
        r3.state.http_client = shared_client

        r1.state.followers = {"shard-1-r2": "http://r2:8001", "shard-1-r3": "http://r3:8001"}
        for rid, role, url in (
            ("shard-1-r1", "leader", "http://r1:8001"),
            ("shard-1-r2", "follower", "http://r2:8001"),
            ("shard-1-r3", "follower", "http://r3:8001"),
        ):
            reg = ReplicaRegistration(shard_id="shard-1", replica_id=rid, role=role, url=url)
            assert c.post("/shards/register", json=reg.model_dump()).status_code == 200

        assert c.post("/tables", json={"name": "users", "partition_key_name": "user_id"}).status_code == 201

        # Strong write W=3 reaches all replicas
        wr = c.post(
            "/tables/users/items",
            params={"w": 3},
            json={"partition_key": "u1", "value": {"name": "Mariia"}},
            headers={"X-Trace-Id": "custom-trace-123"},
        )
        assert wr.status_code == 201
        assert wr.json()["acks"] == 3
        assert wr.headers["X-Trace-Id"] == "custom-trace-123"
        assert wr.json()["trace_id"] == "custom-trace-123"

        # Round-robin R=1 reads distribute across all 3 alive replicas
        seen_replicas = set()
        for _ in range(3):
            rd = c.get("/tables/users/items", params={"partition_key": "u1", "r": 1})
            assert rd.status_code == 200
            seen_replicas.add(rd.json()["served_by"])
        assert seen_replicas == {"shard-1-r1", "shard-1-r2", "shard-1-r3"}

        # Block writes to r3 (simulates lag), then verify W=3 fails and W=2 succeeds
        transport.blocked_writes.add("http://r3:8001")
        assert c.put("/tables/users/items", params={"w": 3}, json={"partition_key": "u1", "value": {"name": "v2"}}).status_code == 503
        deleted = c.delete("/tables/users/items", params={"partition_key": "u1", "w": 2})
        assert deleted.status_code == 200
        assert deleted.json()["acks"] == 2

        # Quorum read R=2 returns 404 (tombstone beats r3 stale v1) on every pair
        for _ in range(6):
            check = c.get("/tables/users/items", params={"partition_key": "u1", "r": 2})
            assert check.status_code == 404
            ex = c.get("/tables/users/items/exists", params={"partition_key": "u1", "r": 2})
            assert ex.status_code == 200
            assert ex.json()["exists"] is False

        # Verify /version and /cluster/status hooks for Lab 4
        assert c.get("/version").json()["build_version"] == "3.0.0"
        st = c.get("/cluster/status").json()
        assert st["quorum_consistent"] is True
        assert st["shards"][0]["total_replicas"] == 3