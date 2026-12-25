"""基于 PostgreSQL 的 LangGraph Checkpointer，支持模拟面试状态持久化与跨进程断点恢复。"""

from collections.abc import Iterator, Sequence
import threading
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

from app.core.db import get_connection


class PostgresInterviewCheckpointer(BaseCheckpointSaver[str]):
    """将模拟面试工作流的快照与挂起写入落库到 PostgreSQL，避免进程重启丢失进度。"""

    def __init__(self) -> None:
        super().__init__()
        # LangGraph 并行分支会在工作线程同时调用 put/put_writes；加锁保证共享连接或高并发写入不乱序。
        self._lock = threading.Lock()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if not thread_id:
            return None
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock, get_connection() as connection:
            if checkpoint_id:
                row = connection.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM interview_checkpoints
                    WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM interview_checkpoints
                    WHERE thread_id = %s AND checkpoint_ns = %s
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()
            if row is None:
                return None

            saved_id, parent_id, cp_type, cp_blob, meta_type, meta_blob = row
            write_rows = connection.execute(
                """
                SELECT task_id, channel, type, blob
                FROM interview_checkpoint_writes
                WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
                ORDER BY task_id, idx
                """,
                (thread_id, checkpoint_ns, saved_id),
            ).fetchall()

        checkpoint = self.serde.loads_typed((cp_type, bytes(cp_blob)))
        metadata = self.serde.loads_typed((meta_type, bytes(meta_blob)))
        pending_writes = [
            (task_id, channel, self.serde.loads_typed((w_type, bytes(w_blob))))
            for task_id, channel, w_type, w_blob in write_rows
        ]
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": saved_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        conditions: list[str] = []
        params: list[Any] = []
        if config:
            configurable = config.get("configurable", {})
            if thread_id := configurable.get("thread_id"):
                conditions.append("thread_id = %s")
                params.append(thread_id)
            if "checkpoint_ns" in configurable:
                conditions.append("checkpoint_ns = %s")
                params.append(configurable["checkpoint_ns"])
            if checkpoint_id := get_checkpoint_id(config):
                conditions.append("checkpoint_id = %s")
                params.append(checkpoint_id)
        if before and (before_id := get_checkpoint_id(before)):
            conditions.append("checkpoint_id < %s")
            params.append(before_id)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "type, checkpoint, metadata_type, metadata "
            f"FROM interview_checkpoints {where_clause} ORDER BY checkpoint_id DESC"
        )
        if limit is not None and not filter:
            sql += " LIMIT %s"
            params.append(limit)

        with self._lock, get_connection() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()

        yielded = 0
        for thread_id, checkpoint_ns, saved_id, parent_id, cp_type, cp_blob, meta_type, meta_blob in rows:
            metadata = self.serde.loads_typed((meta_type, bytes(meta_blob)))
            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue
            checkpoint = self.serde.loads_typed((cp_type, bytes(cp_blob)))
            with self._lock, get_connection() as connection:
                write_rows = connection.execute(
                    """
                    SELECT task_id, channel, type, blob
                    FROM interview_checkpoint_writes
                    WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
                    ORDER BY task_id, idx
                    """,
                    (thread_id, checkpoint_ns, saved_id),
                ).fetchall()
            pending_writes = [
                (task_id, channel, self.serde.loads_typed((w_type, bytes(w_blob))))
                for task_id, channel, w_type, w_blob in write_rows
            ]
            parent_config: RunnableConfig | None = (
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            )
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": saved_id,
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=parent_config,
                pending_writes=pending_writes,
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_checkpoint_id = configurable.get("checkpoint_id")

        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        meta_type, meta_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        with self._lock, get_connection() as connection:
            connection.execute(
                """
                INSERT INTO interview_checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    type, checkpoint, metadata_type, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                    parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                    type = EXCLUDED.type,
                    checkpoint = EXCLUDED.checkpoint,
                    metadata_type = EXCLUDED.metadata_type,
                    metadata = EXCLUDED.metadata
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    parent_checkpoint_id,
                    cp_type,
                    cp_blob,
                    meta_type,
                    meta_blob,
                ),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable["checkpoint_id"]

        if not writes:
            return

        with self._lock, get_connection() as connection:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                w_type, w_blob = self.serde.dumps_typed(value)
                # 负索引代表中断/错误/调度等系统写入，允许幂等覆盖；普通通道写入保留首次结果。
                conflict_action = (
                    "DO UPDATE SET channel = EXCLUDED.channel, type = EXCLUDED.type, "
                    "blob = EXCLUDED.blob, task_path = EXCLUDED.task_path"
                    if mapped_idx < 0
                    else "DO NOTHING"
                )
                connection.execute(
                    f"""
                    INSERT INTO interview_checkpoint_writes (
                        thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                        channel, type, blob, task_path
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                    {conflict_action}
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        mapped_idx,
                        channel,
                        w_type,
                        w_blob,
                        task_path,
                    ),
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, get_connection() as connection:
            connection.execute("DELETE FROM interview_checkpoint_writes WHERE thread_id = %s", (thread_id,))
            connection.execute("DELETE FROM interview_checkpoints WHERE thread_id = %s", (thread_id,))
