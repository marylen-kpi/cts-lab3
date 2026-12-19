from __future__ import annotations

import bisect
import hashlib
import threading
from abc import ABC, abstractmethod

from pydantic import validate_call

from app.models import ShardInfo


class NoShardsAvailableError(RuntimeError):
    """Raised when a routing decision is requested without registered shards."""


def stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


class ShardRouter(ABC):
    @abstractmethod
    def register_shard(self, shard_id: str, url: str) -> ShardInfo:
        raise NotImplementedError

    @abstractmethod
    def get_shard(self, routing_key: str) -> tuple[str, str]:
        raise NotImplementedError

    @abstractmethod
    def list_shards(self) -> list[ShardInfo]:
        raise NotImplementedError


class ModuloRouter(ShardRouter):
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._shards: dict[str, str] = {}

    @validate_call
    def register_shard(self, shard_id: str, url: str) -> ShardInfo:
        with self._lock:
            self._shards[shard_id] = url
            return ShardInfo(shard_id=shard_id, url=url, virtual_nodes=1)

    @validate_call
    def get_shard(self, routing_key: str) -> tuple[str, str]:
        with self._lock:
            if not self._shards:
                raise NoShardsAvailableError("No shards registered")
            ordered_ids = sorted(self._shards.keys())
            index = stable_hash(routing_key) % len(ordered_ids)
            shard_id = ordered_ids[index]
            return shard_id, self._shards[shard_id]

    def list_shards(self) -> list[ShardInfo]:
        with self._lock:
            return [
                ShardInfo(shard_id=sid, url=self._shards[sid], virtual_nodes=1)
                for sid in sorted(self._shards.keys())
            ]


class ConsistentHashRouter(ShardRouter):
    @validate_call
    def __init__(self, virtual_nodes: int = 150) -> None:
        if virtual_nodes < 1:
            raise ValueError("virtual_nodes must be >= 1")
        self._lock = threading.RLock()
        self._virtual_nodes = virtual_nodes
        self._shards: dict[str, str] = {}
        self._hashes: list[int] = []
        self._owners: list[str] = []

    def _rebuild_ring(self) -> None:
        entries: list[tuple[int, str]] = []
        for shard_id in sorted(self._shards.keys()):
            for vnode in range(self._virtual_nodes):
                ring_pos = stable_hash(f"{shard_id}#vnode-{vnode}")
                entries.append((ring_pos, shard_id))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._hashes = [entry[0] for entry in entries]
        self._owners = [entry[1] for entry in entries]

    @validate_call
    def register_shard(self, shard_id: str, url: str) -> ShardInfo:
        with self._lock:
            previous_url = self._shards.get(shard_id)
            self._shards[shard_id] = url
            if previous_url is None:
                self._rebuild_ring()
            return ShardInfo(
                shard_id=shard_id,
                url=url,
                virtual_nodes=self._virtual_nodes,
            )

    @validate_call
    def get_shard(self, routing_key: str) -> tuple[str, str]:
        with self._lock:
            if not self._hashes:
                raise NoShardsAvailableError("No shards registered")
            key_hash = stable_hash(routing_key)
            idx = bisect.bisect_left(self._hashes, key_hash)
            if idx == len(self._hashes):
                idx = 0
            shard_id = self._owners[idx]
            return shard_id, self._shards[shard_id]

    def list_shards(self) -> list[ShardInfo]:
        with self._lock:
            return [
                ShardInfo(
                    shard_id=sid,
                    url=self._shards[sid],
                    virtual_nodes=self._virtual_nodes,
                )
                for sid in sorted(self._shards.keys())
            ]