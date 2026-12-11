"""Package execution entrypoint for `python3 -m bittern_carnallite_grad`."""

from __future__ import annotations

import sys
from typing import Sequence

from .cli import main


def run_module_cli(argv: Sequence[str] | None = None) -> int:
    """Invoke the package CLI and return its integer exit code."""
    try:
        return main(argv)
    except ValueError as exc:
        sys.stderr.write(f"argument error: {exc}\n")
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run_module_cli())
