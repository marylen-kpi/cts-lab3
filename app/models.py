from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ReplicaRole = Literal["leader", "follower"]
WALOp = Literal["CREATE", "UPDATE", "DELETE"]


class TableCreate(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    partition_key_name: str = Field(min_length=1, max_length=64)
    sort_key_name: str | None = Field(default=None, min_length=1, max_length=64)
    description: str = Field(default="", max_length=256)


class TableInfo(TableCreate):
    pass


class ItemCreate(BaseModel):
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str | None = Field(default=None, max_length=256)
    value: Any


class ItemUpdate(BaseModel):
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str | None = Field(default=None, max_length=256)
    value: Any


class ItemResponse(BaseModel):
    table: str
    partition_key: str
    sort_key: str | None = None
    value: Any
    shard_id: str
    served_by: str
    version_ts_ms: int
    version_seq: int
    wal_offset: int | None = None
    acks: int | None = None
    quorum_w: int | None = None
    quorum_r: int | None = None
    trace_id: str = "-"


class ExistsResponse(BaseModel):
    exists: bool
    shard_id: str
    served_by: list[str]
    version_ts_ms: int
    version_seq: int
    quorum_r: int
    trace_id: str = "-"


class DeleteResponse(BaseModel):
    deleted: bool
    shard_id: str
    served_by: str
    version_ts_ms: int
    version_seq: int
    wal_offset: int | None = None
    acks: int | None = None
    quorum_w: int | None = None
    trace_id: str = "-"


class QueryItem(BaseModel):
    sort_key: str | None = None
    value: Any
    version_ts_ms: int
    version_seq: int


class QueryResponse(BaseModel):
    table: str
    partition_key: str
    shard_id: str
    served_by: list[str]
    quorum_r: int
    items: list[QueryItem]
    trace_id: str = "-"


class ShardInfo(BaseModel):
    shard_id: str
    url: str
    virtual_nodes: int


class ReplicaRegistration(BaseModel):
    shard_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    replica_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    role: ReplicaRole
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Replica URL must start with http:// or https://")
        return cleaned


class FollowerRegistration(BaseModel):
    replica_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Follower URL must start with http:// or https://")
        return cleaned


class ReplicaStatus(BaseModel):
    shard_id: str
    replica_id: str
    role: ReplicaRole
    url: str
    alive: bool
    applied_offset: int
    leader_offset: int
    lag_entries: int
    lag_seconds: float
    items_count: int
    last_seen_ts_ms: int
    last_error: str | None = None


class ShardGroupStatus(BaseModel):
    shard_id: str
    leader_id: str | None
    alive_replicas: int
    total_replicas: int
    replicas: list[ReplicaStatus]


class ClusterStatusResponse(BaseModel):
    mode: str
    quorum_n: int
    quorum_w: int
    quorum_r: int
    quorum_consistent: bool
    shards: list[ShardGroupStatus]


class WALEntry(BaseModel):
    offset: int = Field(ge=1)
    version_ts_ms: int = Field(ge=0)
    version_seq: int = Field(ge=1)
    op: WALOp
    table_name: str
    partition_key: str
    sort_key: str = ""
    value: Any = None
    trace_id: str = "-"
    created_at: str


class WALReadResponse(BaseModel):
    leader_offset: int
    leader_last_ts_ms: int
    entries: list[WALEntry]


class WALApplyResponse(BaseModel):
    acked: bool
    replica_id: str
    applied_offset: int
    duplicate: bool = False
    caught_up: bool = False


class InternalWriteRequest(BaseModel):
    table_name: str = Field(min_length=1, max_length=64)
    partition_key: str = Field(min_length=1, max_length=256)
    sort_key: str = Field(default="", max_length=256)
    value: Any
    w: int | None = Field(default=None, ge=1, le=15)


class InternalWriteResponse(BaseModel):
    table_name: str
    partition_key: str
    sort_key: str
    value: Any = None
    version_ts_ms: int
    version_seq: int
    wal_offset: int
    acks: int
    required_w: int
    replica_id: str


class InternalReadResponse(BaseModel):
    found: bool
    is_deleted: bool
    value: Any = None
    version_ts_ms: int
    version_seq: int
    replica_id: str
    role: ReplicaRole
    applied_offset: int


class InternalQueryEntry(BaseModel):
    sort_key: str
    is_deleted: bool
    value: Any = None
    version_ts_ms: int
    version_seq: int


class InternalQueryResponse(BaseModel):
    replica_id: str
    role: ReplicaRole
    applied_offset: int
    items: list[InternalQueryEntry]