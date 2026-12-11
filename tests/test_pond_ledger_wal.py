"""Unit tests for pond_ledger_wal SQLite WAL persistence, concurrency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bittern_carnallite_grad.pond_ledger_wal import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    PondLedgerWalService,
)


def _dummy_state(step: int) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    weights = {"weights": ["0.1", "0.2", "0.0", "0.1"], "bias": "0.05", "step": step, "generation": step, "baseline_version": 1}
    anchor = {"baseline_version": 1, "feature_names": ["baume_density", "mg_k_ratio", "brine_depth_cm", "wind_evap_index"], "anchors": ["29", "15", "24", "4"], "means": ["29", "15", "24", "4"], "variances": ["1", "1", "1", "1"], "scales": ["1", "1", "1", "1"], "zero_variance_flags": [False, False, False, False], "sample_count": 4, "total_weight": "4", "is_empty": False}
    drift = {"baseline_version": 1, "quarantined_ponds": [], "last_drift_score": 0.05, "evaluated_batches": step}
    return weights, anchor, drift


class TestPondLedgerWal(unittest.TestCase):
    """Tests for WAL mode, optimistic generation fencing, idempotency, withdrawal, and rollback."""

    def test_file_backed_database_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "ledger.sqlite3"
            svc = PondLedgerWalService(db_file)
            try:
                self.assertEqual(svc.journal_mode(), "wal")
                w, a, d = _dummy_state(1)
                rc = svc.commit_revision(
                    batch_key="wal-b1",
                    payload_hash="h1",
                    expected_generation=0,
                    baseline_version=1,
                    weights_state=w,
                    anchor_snapshot=a,
                    drift_state=d,
                )
                self.assertEqual(rc.active_generation, 1)
            finally:
                svc.close()

    def test_optimistic_concurrency_rejects_stale_generation(self) -> None:
        svc = PondLedgerWalService(":memory:")
        try:
            w, a, d = _dummy_state(1)
            svc.commit_revision(
                batch_key="b1", payload_hash="h1", expected_generation=0, baseline_version=1,
                weights_state=w, anchor_snapshot=a, drift_state=d,
            )
            with self.assertRaises(ConcurrencyConflictError):
                svc.commit_revision(
                    batch_key="b2", payload_hash="h2", expected_generation=0, baseline_version=1,
                    weights_state=w, anchor_snapshot=a, drift_state=d,
                )
        finally:
            svc.close()

    def test_idempotent_batch_key_replay_and_payload_mismatch_rejection(self) -> None:
        svc = PondLedgerWalService(":memory:")
        try:
            w, a, d = _dummy_state(1)
            first = svc.commit_revision(
                batch_key="idem-k1", payload_hash="digest-abc", expected_generation=0, baseline_version=1,
                weights_state=w, anchor_snapshot=a, drift_state=d,
            )
            self.assertFalse(first.idempotent_replay)
            replay = svc.commit_revision(
                batch_key="idem-k1", payload_hash="digest-abc", expected_generation=0, baseline_version=1,
                weights_state=w, anchor_snapshot=a, drift_state=d,
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.revision.revision_id, first.revision.revision_id)
            with self.assertRaises(IdempotencyConflictError):
                svc.commit_revision(
                    batch_key="idem-k1", payload_hash="digest-tampered", expected_generation=1, baseline_version=1,
                    weights_state=w, anchor_snapshot=a, drift_state=d,
                )
        finally:
            svc.close()

    def test_late_pond_withdrawal_deactivates_entries_and_advances_generation(self) -> None:
        svc = PondLedgerWalService(":memory:")
        try:
            w, a, d = _dummy_state(1)
            entries = [
                {"pond_id": "pond-e01", "sample_id": "s1", "weight": "1.0"},
                {"pond_id": "pond-e01", "sample_id": "s2", "weight": "1.0"},
                {"pond_id": "pond-w01", "sample_id": "s3", "weight": "1.0"},
            ]
            svc.commit_revision(
                batch_key="wb1", payload_hash="hw1", expected_generation=0, baseline_version=1,
                weights_state=w, anchor_snapshot=a, drift_state=d, ledger_entries=entries,
            )
            self.assertEqual(svc.active_ledger_count(), 3)
            wr = svc.withdraw_pond(
                pond_id="pond-e01", batch_key="wb1", reason="halite-contamination", expected_generation=1
            )
            self.assertEqual(wr.retracted_entries, 2)
            self.assertEqual(wr.new_generation, 2)
            self.assertEqual(svc.active_ledger_count(), 1)
        finally:
            svc.close()

    def test_rollback_marks_newer_revisions_and_increments_fence_generation(self) -> None:
        svc = PondLedgerWalService(":memory:")
        try:
            w1, a1, d1 = _dummy_state(1)
            w2, a2, d2 = _dummy_state(2)
            c1 = svc.commit_revision(
                batch_key="rb1", payload_hash="h1", expected_generation=0, baseline_version=1,
                weights_state=w1, anchor_snapshot=a1, drift_state=d1,
                ledger_entries=[{"pond_id": "p1", "sample_id": "s1"}],
            )
            svc.commit_revision(
                batch_key="rb2", payload_hash="h2", expected_generation=1, baseline_version=1,
                weights_state=w2, anchor_snapshot=a2, drift_state=d2,
                ledger_entries=[{"pond_id": "p2", "sample_id": "s2"}],
            )
            self.assertEqual(svc.active_ledger_count(), 2)
            restored, fenced_gen = svc.rollback_to_revision(c1.revision.revision_id, expected_generation=2)
            self.assertEqual(restored.revision_id, c1.revision.revision_id)
            self.assertEqual(fenced_gen, 3)
            self.assertEqual(svc.active_ledger_count(), 1)
            revs = svc.list_revisions()
            self.assertEqual([r.status for r in revs], ["ACTIVE", "ROLLED_BACK"])
        finally:
            svc.close()

    def test_rollback_unknown_revision_raises_key_error(self) -> None:
        svc = PondLedgerWalService(":memory:")
        try:
            with self.assertRaises(KeyError):
                svc.rollback_to_revision(999)
            self.assertIsNone(svc.get_active_revision())
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
