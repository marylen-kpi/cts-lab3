from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ShardingMode = Literal["single", "modulo", "consistent"]
ReplicaRole = Literal["leader", "follower"]


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class CoordinatorSettings(BaseModel):
    sharding_mode: ShardingMode = "consistent"
    virtual_nodes: int = Field(default=150, ge=1, le=2000)
    db_path: str = "./data/coordinator.db"
    http_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    quorum_n: int = Field(default=3, ge=1, le=15)
    quorum_w: int = Field(default=2, ge=1, le=15)
    quorum_r: int = Field(default=2, ge=1, le=15)
    health_check_interval_seconds: float = Field(default=3.0, gt=0.2, le=60.0)
    enable_background_tasks: bool = True
    app_version: str = "3.0.0"
    git_sha: str = "dev"

    @model_validator(mode="after")
    def validate_quorum_bounds(self) -> CoordinatorSettings:
        if self.quorum_w > self.quorum_n:
            raise ValueError("quorum_w cannot exceed quorum_n")
        if self.quorum_r > self.quorum_n:
            raise ValueError("quorum_r cannot exceed quorum_n")
        return self


class ReplicaSettings(BaseModel):
    shard_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    replica_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    role: ReplicaRole = "leader"
    coordinator_url: str
    advertise_url: str
    leader_url: str | None = None
    db_path: str = "./data/replica.db"
    wal_path: str = "./data/wal.jsonl"
    sync_interval_seconds: float = Field(default=0.5, gt=0.05, le=30.0)
    register_max_attempts: int = Field(default=40, ge=1, le=120)
    register_retry_seconds: float = Field(default=0.5, gt=0.05, le=15.0)
    http_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    default_quorum_w: int = Field(default=2, ge=1, le=15)
    enable_background_tasks: bool = True
    app_version: str = "3.0.0"
    git_sha: str = "dev"

    @field_validator("coordinator_url", "advertise_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return cleaned

    @field_validator("leader_url")
    @classmethod
    def validate_leader_url(cls, value: str | None) -> str | None:
        if value is None or value.strip() == "":
            return None
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("leader_url must start with http:// or https://")
        return cleaned

    @model_validator(mode="after")
    def validate_role_requirements(self) -> ReplicaSettings:
        if self.role == "follower" and self.leader_url is None:
            raise ValueError("leader_url is required when role='follower'")
        return self


def load_coordinator_settings() -> CoordinatorSettings:
    return CoordinatorSettings(
        sharding_mode=os.getenv("SHARDING_MODE", "consistent").lower(),  # type: ignore[arg-type]
        virtual_nodes=int(os.getenv("VIRTUAL_NODES", "150")),
        db_path=os.getenv("COORDINATOR_DB_PATH", "./data/coordinator.db"),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "5.0")),
        quorum_n=int(os.getenv("QUORUM_N", "3")),
        quorum_w=int(os.getenv("QUORUM_W", "2")),
        quorum_r=int(os.getenv("QUORUM_R", "2")),
        health_check_interval_seconds=float(os.getenv("HEALTH_CHECK_INTERVAL_SECONDS", "3.0")),
        enable_background_tasks=_parse_bool(os.getenv("ENABLE_BACKGROUND_TASKS", "true")),
        app_version=os.getenv("APP_VERSION", "3.0.0"),
        git_sha=os.getenv("GIT_SHA", "dev"),
    )


def load_replica_settings() -> ReplicaSettings:
    return ReplicaSettings(
        shard_id=os.getenv("SHARD_ID", ""),
        replica_id=os.getenv("REPLICA_ID", ""),
        role=os.getenv("REPLICA_ROLE", "leader").lower(),  # type: ignore[arg-type]
        coordinator_url=os.getenv("COORDINATOR_URL", ""),
        advertise_url=os.getenv("REPLICA_ADVERTISE_URL", ""),
        leader_url=os.getenv("LEADER_URL"),
        db_path=os.getenv("REPLICA_DB_PATH", "./data/replica.db"),
        wal_path=os.getenv("WAL_PATH", "./data/wal.jsonl"),
        sync_interval_seconds=float(os.getenv("SYNC_INTERVAL_SECONDS", "0.5")),
        register_max_attempts=int(os.getenv("REGISTER_MAX_ATTEMPTS", "40")),
        register_retry_seconds=float(os.getenv("REGISTER_RETRY_SECONDS", "0.5")),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "5.0")),
        default_quorum_w=int(os.getenv("QUORUM_W", "2")),
        enable_background_tasks=_parse_bool(os.getenv("ENABLE_BACKGROUND_TASKS", "true")),
        app_version=os.getenv("APP_VERSION", "3.0.0"),
        git_sha=os.getenv("GIT_SHA", "dev"),
    )