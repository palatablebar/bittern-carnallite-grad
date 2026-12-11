"""SQLite WAL persistence engine with optimistic concurrency and rollback fencing."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    CommitReceipt,
    ConcurrencyConflictError,
    IdempotencyConflictError,
    PondRevision,
    WithdrawalReceipt,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pond_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation INTEGER NOT NULL UNIQUE,
    baseline_version INTEGER NOT NULL,
    batch_key TEXT NOT NULL UNIQUE,
    payload_hash TEXT NOT NULL,
    weights_json TEXT NOT NULL,
    anchor_json TEXT NOT NULL,
    drift_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS salinity_ledger (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    revision_id INTEGER NOT NULL,
    batch_key TEXT NOT NULL,
    pond_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    contribution_json TEXT NOT NULL,
    active_flag INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY(revision_id) REFERENCES pond_revisions(revision_id)
);
CREATE TABLE IF NOT EXISTS withdrawn_ponds (
    withdrawal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id TEXT NOT NULL,
    batch_key TEXT NOT NULL,
    reason TEXT NOT NULL,
    retracted_at TEXT NOT NULL,
    target_generation INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_fence (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_generation INTEGER NOT NULL,
    active_revision_id INTEGER NOT NULL
);
INSERT OR IGNORE INTO ledger_fence (id, active_generation, active_revision_id) VALUES (1, 0, 0);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PondLedgerWalService:
    """Thread-safe SQLite WAL ledger managing revisions, withdrawals, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in (
                "PRAGMA journal_mode=WAL",
                "PRAGMA synchronous=NORMAL",
                "PRAGMA busy_timeout=5000",
                "PRAGMA foreign_keys=ON",
            ):
                self._conn.execute(pragma)
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def current_fence(self) -> tuple[int, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_generation, active_revision_id FROM ledger_fence WHERE id = 1"
            ).fetchone()
            return int(row["active_generation"]), int(row["active_revision_id"])

    def _to_revision(self, row: sqlite3.Row) -> PondRevision:
        return PondRevision(
            revision_id=int(row["revision_id"]),
            generation=int(row["generation"]),
            baseline_version=int(row["baseline_version"]),
            batch_key=str(row["batch_key"]),
            payload_hash=str(row["payload_hash"]),
            weights_state=json.loads(str(row["weights_json"])),
            anchor_snapshot=json.loads(str(row["anchor_json"])),
            drift_state=json.loads(str(row["drift_json"])),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
        )

    def commit_revision(
        self,
        *,
        batch_key: str,
        payload_hash: str,
        expected_generation: int,
        baseline_version: int,
        weights_state: dict[str, Any],
        anchor_snapshot: dict[str, Any],
        drift_state: dict[str, Any],
        ledger_entries: Sequence[dict[str, Any]] = (),
    ) -> CommitReceipt:
        """Atomically persist a revision with idempotency and optimistic fencing."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM pond_revisions WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                cur_gen = int(
                    self._conn.execute("SELECT active_generation FROM ledger_fence WHERE id = 1").fetchone()[0]
                )
                if existing is not None:
                    if str(existing["payload_hash"]) != payload_hash:
                        raise IdempotencyConflictError(f"Conflicting payload_hash for batch_key '{batch_key}'")
                    self._conn.execute("COMMIT")
                    return CommitReceipt(self._to_revision(existing), True, cur_gen)

                if expected_generation != cur_gen:
                    raise ConcurrencyConflictError(f"Expected generation {expected_generation}, active is {cur_gen}")

                next_gen = cur_gen + 1
                cur = self._conn.execute(
                    "INSERT INTO pond_revisions (generation, baseline_version, batch_key, payload_hash, "
                    "weights_json, anchor_json, drift_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (
                        next_gen,
                        baseline_version,
                        batch_key,
                        payload_hash,
                        json.dumps(weights_state, sort_keys=True),
                        json.dumps(anchor_snapshot, sort_keys=True),
                        json.dumps(drift_state, sort_keys=True),
                        _utc_now(),
                    ),
                )
                rev_id = int(cur.lastrowid)
                if ledger_entries:
                    self._conn.executemany(
                        "INSERT INTO salinity_ledger (revision_id, batch_key, pond_id, sample_id, contribution_json, active_flag) "
                        "VALUES (?, ?, ?, ?, ?, 1)",
                        [
                            (rev_id, batch_key, str(e["pond_id"]), str(e["sample_id"]), json.dumps(e, sort_keys=True))
                            for e in ledger_entries
                        ],
                    )
                self._conn.execute(
                    "UPDATE ledger_fence SET active_generation = ?, active_revision_id = ? WHERE id = 1",
                    (next_gen, rev_id),
                )
                row = self._conn.execute("SELECT * FROM pond_revisions WHERE revision_id = ?", (rev_id,)).fetchone()
                self._conn.execute("COMMIT")
                return CommitReceipt(self._to_revision(row), False, next_gen)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def withdraw_pond(
        self,
        *,
        pond_id: str,
        batch_key: str,
        reason: str,
        expected_generation: int,
    ) -> WithdrawalReceipt:
        """Retract active ledger entries for a pond and advance the fence generation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_gen = int(
                    self._conn.execute("SELECT active_generation FROM ledger_fence WHERE id = 1").fetchone()[0]
                )
                if expected_generation != cur_gen:
                    raise ConcurrencyConflictError(f"Expected generation {expected_generation}, active is {cur_gen}")
                next_gen = cur_gen + 1
                upd = self._conn.execute(
                    "UPDATE salinity_ledger SET active_flag = 0 WHERE pond_id = ? AND batch_key = ? AND active_flag = 1",
                    (pond_id, batch_key),
                )
                ts = _utc_now()
                ins = self._conn.execute(
                    "INSERT INTO withdrawn_ponds (pond_id, batch_key, reason, retracted_at, target_generation) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (pond_id, batch_key, reason, ts, next_gen),
                )
                self._conn.execute("UPDATE ledger_fence SET active_generation = ? WHERE id = 1", (next_gen,))
                self._conn.execute("COMMIT")
                return WithdrawalReceipt(int(ins.lastrowid), pond_id, batch_key, reason, int(upd.rowcount), next_gen, ts)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_revision(
        self,
        target_revision_id: int,
        expected_generation: int | None = None,
    ) -> tuple[PondRevision, int]:
        """Mark revisions after target as ROLLED_BACK and advance monotonic generation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_gen = int(
                    self._conn.execute("SELECT active_generation FROM ledger_fence WHERE id = 1").fetchone()[0]
                )
                if expected_generation is not None and expected_generation != cur_gen:
                    raise ConcurrencyConflictError(f"Expected generation {expected_generation}, active is {cur_gen}")
                target = self._conn.execute(
                    "SELECT * FROM pond_revisions WHERE revision_id = ?", (target_revision_id,)
                ).fetchone()
                if target is None:
                    raise KeyError(f"Revision {target_revision_id} does not exist")
                self._conn.execute("UPDATE pond_revisions SET status = 'ROLLED_BACK' WHERE revision_id > ?", (target_revision_id,))
                self._conn.execute("UPDATE pond_revisions SET status = 'ACTIVE' WHERE revision_id = ?", (target_revision_id,))
                self._conn.execute("UPDATE salinity_ledger SET active_flag = 0 WHERE revision_id > ?", (target_revision_id,))
                next_gen = cur_gen + 1
                self._conn.execute(
                    "UPDATE ledger_fence SET active_generation = ?, active_revision_id = ? WHERE id = 1",
                    (next_gen, target_revision_id),
                )
                refreshed = self._conn.execute(
                    "SELECT * FROM pond_revisions WHERE revision_id = ?", (target_revision_id,)
                ).fetchone()
                self._conn.execute("COMMIT")
                return self._to_revision(refreshed), next_gen
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_active_revision(self) -> PondRevision | None:
        with self._lock:
            _, rev_id = self.current_fence()
            if rev_id == 0:
                return None
            row = self._conn.execute("SELECT * FROM pond_revisions WHERE revision_id = ?", (rev_id,)).fetchone()
            return self._to_revision(row) if row else None

    def list_revisions(self) -> tuple[PondRevision, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM pond_revisions ORDER BY revision_id ASC").fetchall()
            return tuple(self._to_revision(r) for r in rows)

    def active_ledger_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM salinity_ledger WHERE active_flag = 1").fetchone()
            return int(row[0])
