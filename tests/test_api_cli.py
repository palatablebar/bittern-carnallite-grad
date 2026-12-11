"""Unit tests for HTTP dispatcher, ephemeral-port HTTP smoke test, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import Request, urlopen

from bittern_carnallite_grad.brine_parity_bench import generate_synthetic_pond_samples
from bittern_carnallite_grad.cli import main as cli_main
from bittern_carnallite_grad.http_api import BrineApiDispatcher, create_http_server
from bittern_carnallite_grad.pipeline import BitternGradPipeline, PipelineConfig


class TestApiAndCli(unittest.TestCase):
    """Tests covering direct HTTP dispatch, live socket smoke test, and CLI subcommands."""

    def setUp(self) -> None:
        self.pipeline = BitternGradPipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = BrineApiDispatcher(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_direct_dispatch(self) -> None:
        code_h, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_generation"], 0)

        code_r, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = [r["path"] for r in routes["routes"]]
        self.assertIn("/api/v1/brine/batches", paths)
        self.assertIn("/api/v1/brine/rollback", paths)
        self.assertIn("/api/v1/brine/parity", paths)

    def test_submit_batch_status_and_rollback_direct_dispatch(self) -> None:
        samples = [s.to_dict() for s in generate_synthetic_pond_samples(count=12, seed=4)]
        b1_body = json.dumps({"batch_key": "api-b1", "samples": samples[:6], "expected_generation": 0}).encode()
        code1, res1 = self.dispatcher.dispatch("POST", "/api/v1/brine/batches", b1_body)
        self.assertEqual(code1, 200)
        self.assertEqual(res1["generation"], 1)

        b2_body = json.dumps({"batch_key": "api-b2", "samples": samples[6:], "expected_generation": 1}).encode()
        code2, res2 = self.dispatcher.dispatch("POST", "/api/v1/brine/batches", b2_body)
        self.assertEqual(code2, 200)
        self.assertEqual(res2["generation"], 2)

        rb_body = json.dumps({"target_revision_id": res1["revision_id"], "expected_generation": 2}).encode()
        code_rb, rb = self.dispatcher.dispatch("POST", "/api/v1/brine/rollback", rb_body)
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["fenced_generation"], 3)

        code_st, st = self.dispatcher.dispatch("GET", "/api/v1/brine/status")
        self.assertEqual(code_st, 200)
        self.assertEqual(st["active_generation"], 3)

    def test_conflict_and_validation_error_status_codes(self) -> None:
        samples = [s.to_dict() for s in generate_synthetic_pond_samples(count=4, seed=6)]
        body = json.dumps({"batch_key": "err-b1", "samples": samples, "expected_generation": 99}).encode()
        code_conflict, err = self.dispatcher.dispatch("POST", "/api/v1/brine/batches", body)
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["code"], "ConcurrencyConflictError")

        code_bad, _ = self.dispatcher.dispatch("POST", "/api/v1/brine/batches", b"{bad json")
        self.assertEqual(code_bad, 400)

        code_404, _ = self.dispatcher.dispatch("GET", "/nonexistent")
        self.assertEqual(code_404, 404)

    def test_parity_endpoint_direct_dispatch(self) -> None:
        code, payload = self.dispatcher.dispatch("POST", "/api/v1/brine/parity", json.dumps({"seed": 12}).encode())
        self.assertEqual(code, 200)
        self.assertTrue(payload["all_modes_exact"])
        self.assertEqual(payload["max_weight_delta"], 0.0)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/brine/parity",
                data=json.dumps({"seed": 8}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                parity = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(parity["all_modes_exact"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_fault_replay(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["command"], "demo")
        self.assertEqual(demo_out["rollback"]["fenced_generation"], 3)

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay", "--samples", "14"])
        self.assertEqual(rc_fault, 0)
        fault_out = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_out["passed"])

    def test_cli_bench_outputs_valid_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "60", "--batches", "4", "--seed", "5"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["command"], "bench")
        self.assertEqual(out["total_items"], 60)
        self.assertGreater(out["throughput_items_per_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
