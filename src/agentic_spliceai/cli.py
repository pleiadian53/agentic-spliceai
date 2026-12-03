"""Main command: dispatches to the project's command-line tools.

Examples:
    agentic-spliceai predict --genes BRCA1 TP53
    agentic-spliceai server --port 8004
"""

from __future__ import annotations

import importlib
import sys
from typing import Optional, Sequence

# command -> (module with a ``main(argv)``, one-line description)
COMMANDS: dict[str, tuple[str, str]] = {
    "predict": ("agentic_spliceai.splice_engine.cli.predict", "predict splice sites"),
    "prepare": ("agentic_spliceai.splice_engine.cli.prepare", "prepare genomic data"),
    "base": ("agentic_spliceai.applications.base_layer.cli", "run base-layer predictors"),
    "ingest": ("agentic_spliceai.applications.data_preparation.cli", "ingest reference data"),
    "features": ("agentic_spliceai.applications.multimodal_features.cli", "build features"),
    "server": ("agentic_spliceai.server.splice_service", "start the splice analysis service"),
}


def _usage() -> str:
    lines = ["usage: agentic-spliceai <command> [options]", "", "commands:"]
    lines += [f"  {name:<10} {about}" for name, (_, about) in COMMANDS.items()]
    return "\n".join([*lines, "", "agentic-spliceai <command> --help shows a command's options."])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run one command. Returns a process exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        sys.stdout.write(_usage() + "\n")
        return 0
    name, rest = args[0], args[1:]
    if name not in COMMANDS:
        sys.stderr.write(f"agentic-spliceai: unknown command '{name}'\n\n{_usage()}\n")
        return 2
    sys.argv[0] = f"agentic-spliceai {name}"
    return importlib.import_module(COMMANDS[name][0]).main(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
