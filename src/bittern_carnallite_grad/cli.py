"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .brine_parity_bench.service import BrineParityBenchService, generate_synthetic_pond_samples
from .http_api import create_http_server
from .pipeline import BitternGradPipeline, PipelineConfig


def _load_config(config_path: str | None, db_path: str) -> PipelineConfig:
    if config_path:
        return PipelineConfig.from_json_file(config_path, db_path=db_path)
    default_cfg = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if default_cfg.exists():
        return PipelineConfig.from_json_file(default_cfg, db_path=db_path)
    return PipelineConfig(db_path=db_path)


def run_demo(config: PipelineConfig) -> dict[str, object]:
    """Run an end-to-end multi-batch demo with rollback verification."""
    pipeline = BitternGradPipeline(config)
    try:
        samples = generate_synthetic_pond_samples(count=18, seed=21)
        b1 = pipeline.submit_batch(
            batch_key="demo-solar-batch-01",
            samples=samples[:9],
            expected_generation=0,
            recalibrate_baseline=True,
        )
        b2 = pipeline.submit_batch(
            batch_key="demo-solar-batch-02",
            samples=samples[9:],
            expected_generation=b1["generation"],
            recalibrate_baseline=False,
        )
        rolled = pipeline.rollback(
            target_revision_id=b1["revision_id"],
            expected_generation=b2["generation"],
        )
        final_status = pipeline.status()
        return {
            "command": "demo",
            "batch_1": {
                "revision_id": b1["revision_id"],
                "generation": b1["generation"],
                "reduction_digest": b1["reduction_digest"],
            },
            "batch_2": {
                "revision_id": b2["revision_id"],
                "generation": b2["generation"],
                "reduction_digest": b2["reduction_digest"],
            },
            "rollback": rolled,
            "status": final_status,
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bittern_carnallite_grad",
        description="Solar bittern carnallite micro-batch gradient alignment CLI",
    )
    parser.add_argument("--config", default=None, help="Optional JSON config path")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run multi-batch demo with rollback")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite ledger path")

    bench_cmd = sub.add_parser("bench", help="Run O(N) memory and latency benchmark")
    bench_cmd.add_argument("--items", type=int, default=240, help="Total synthetic samples")
    bench_cmd.add_argument("--batches", type=int, default=8, help="Number of streaming batches")
    bench_cmd.add_argument("--seed", type=int, default=17, help="Deterministic RNG seed")

    fault_cmd = sub.add_parser("fault-replay", help="Run 6-mode parity and rollback fault replay")
    fault_cmd.add_argument("--samples", type=int, default=18, help="Number of samples to replay")
    fault_cmd.add_argument("--seed", type=int, default=13, help="Deterministic RNG seed")

    serve_cmd = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_cmd.add_argument(
        "--db",
        default=os.environ.get("BITTERN_DB_PATH", ":memory:"),
        help="SQLite ledger file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        cfg = _load_config(args.config, db_path=args.db)
        print(json.dumps(run_demo(cfg), indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        bench = BrineParityBenchService()
        metrics = bench.run_memory_latency_bench(
            items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        print(json.dumps({"command": "bench", **metrics.to_dict()}, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        bench = BrineParityBenchService()
        samples = generate_synthetic_pond_samples(count=args.samples, seed=args.seed)
        report = bench.run_fault_replay(samples=samples)
        print(json.dumps({"command": "fault-replay", **report.to_dict()}, indent=2, sort_keys=True))
        return 0 if report.passed else 1

    if args.command == "serve":
        cfg = _load_config(args.config, db_path=args.db)
        pipeline = BitternGradPipeline(cfg)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
