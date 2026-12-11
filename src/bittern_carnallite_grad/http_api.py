"""Standard-library ThreadingHTTPServer API and direct-dispatch handler."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .brine_parity_bench.service import BrineParityBenchService
from .brine_pond_ingest.contracts import BrineSample
from .carnallite_accum.contracts import GenerationFenceError
from .pipeline import BitternGradPipeline
from .pond_ledger_wal.contracts import ConcurrencyConflictError, IdempotencyConflictError

ROUTE_SPECS: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active generation fence"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "GET", "path": "/api/v1/brine/status", "summary": "Query active checkpoint and WAL state"},
    {"method": "POST", "path": "/api/v1/brine/batches", "summary": "Ingest and commit a solar pond micro-batch"},
    {"method": "POST", "path": "/api/v1/brine/rollback", "summary": "Roll back ledger and fence downstream modules"},
    {"method": "POST", "path": "/api/v1/brine/parity", "summary": "Run six-mode numerical parity audit"},
)


class BrineApiDispatcher:
    """Socket-free HTTP request dispatcher testable directly or via ThreadingHTTPServer."""

    def __init__(self, pipeline: BitternGradPipeline, shard_count: int = 4) -> None:
        self._pipeline = pipeline
        self._bench = BrineParityBenchService(shard_count=shard_count)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                status = self._pipeline.status()
                return 200, {
                    "status": "ok",
                    "service": "bittern_carnallite_grad",
                    "active_generation": status["active_generation"],
                    "baseline_version": status["baseline_version"],
                }

            if verb == "GET" and path == "/routes":
                return 200, {"routes": list(ROUTE_SPECS)}

            if verb == "GET" and path == "/api/v1/brine/status":
                return 200, self._pipeline.status()

            if verb == "POST" and path == "/api/v1/brine/batches":
                payload = self._decode_json(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                raw_samples = payload.get("samples")
                if not batch_key or not isinstance(raw_samples, list):
                    return 400, {"error": "batch_key (str) and samples (list) are required"}
                samples = [BrineSample.from_dict(item) for item in raw_samples]
                exp_gen = payload.get("expected_generation")
                cutoff = payload.get("cutoff_solar_ts")
                result = self._pipeline.submit_batch(
                    batch_key=batch_key,
                    samples=samples,
                    expected_generation=int(exp_gen) if exp_gen is not None else None,
                    cutoff_solar_ts=int(cutoff) if cutoff is not None else None,
                    recalibrate_baseline=bool(payload.get("recalibrate_baseline", False)),
                )
                return 200, result

            if verb == "POST" and path == "/api/v1/brine/rollback":
                payload = self._decode_json(body_bytes)
                if "target_revision_id" not in payload:
                    return 400, {"error": "target_revision_id is required"}
                exp_gen = payload.get("expected_generation")
                result = self._pipeline.rollback(
                    target_revision_id=int(payload["target_revision_id"]),
                    expected_generation=int(exp_gen) if exp_gen is not None else None,
                )
                return 200, result

            if verb == "POST" and path == "/api/v1/brine/parity":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                raw_samples = payload.get("samples")
                samples = (
                    [BrineSample.from_dict(item) for item in raw_samples]
                    if isinstance(raw_samples, list) and raw_samples
                    else None
                )
                micro_size = int(payload.get("micro_size", 3))
                seed = int(payload.get("seed", 99))
                report = self._bench.run_six_mode_parity(
                    samples=samples,
                    micro_size=micro_size,
                    seed=seed,
                )
                return 200, report.to_dict()

            return 404, {"error": f"Unknown route: {verb} {path}"}

        except (ConcurrencyConflictError, IdempotencyConflictError, GenerationFenceError) as exc:
            return 409, {"error": str(exc), "code": exc.__class__.__name__}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "code": exc.__class__.__name__}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes.strip():
            raise ValueError("Request body must be a JSON object")
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded


def create_http_server(
    pipeline: BitternGradPipeline,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to (host, port) backed by BrineApiDispatcher."""
    dispatcher = BrineApiDispatcher(pipeline)

    class _BrineRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            code, payload = dispatcher.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _BrineRequestHandler)
