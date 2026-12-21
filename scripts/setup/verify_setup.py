#!/usr/bin/env python
"""Check that an Agentic-SpliceAI install can run a prediction.

Four groups of checks, in the order a new install fails in practice:

1. **Environment**: Python version, the package itself, and the libraries a prediction imports.
2. **Commands**: the console entry points are on ``PATH``.
3. **Reference data**: the genome, annotation and weights for a base model are where the
   resource registry looks for them.
4. **API keys**: reported, never required. Prediction needs none; the agents do.

A missing item in groups 1 to 3 is a failure and sets a non-zero exit code. Group 4 only warns.

Examples:
    python scripts/setup/verify_setup.py
    python scripts/setup/verify_setup.py --base-model spliceai
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import shutil
import sys
from pathlib import Path

log = logging.getLogger("verify_setup")

REQUIRED_MODULES = [
    ("agentic_spliceai", "this package (run: pip install -e \".[dev]\")"),
    ("numpy", "arrays"),
    ("polars", "tables"),
    ("pandas", "tables"),
    ("pysam", "alignment and FASTA access"),
    ("pyfaidx", "FASTA slicing"),
    ("fastapi", "local services"),
]
# The framework a base model runs on; only the selected model's framework is required.
MODEL_FRAMEWORK = {"openspliceai": "torch", "spliceai": "tensorflow"}
COMMANDS = ["agentic-spliceai", "agentic-spliceai-predict", "agentic-spliceai-prepare", "nexus"]
API_KEYS = [
    ("OPENAI_API_KEY", "analysis agents and the Nexus research agent"),
    ("ANTHROPIC_API_KEY", "optional, Claude models"),
    ("TAVILY_API_KEY", "optional, web search in the research agent"),
]


class Report:
    """Collects check outcomes and prints them as they arrive."""

    def __init__(self) -> None:
        self.failed = 0
        self.warned = 0

    def section(self, title: str) -> None:
        log.info("\n%s", title)

    def ok(self, item: str, detail: str = "") -> None:
        log.info("  ok    %-28s %s", item, detail)

    def fail(self, item: str, detail: str = "") -> None:
        self.failed += 1
        log.info("  FAIL  %-28s %s", item, detail)

    def warn(self, item: str, detail: str = "") -> None:
        self.warned += 1
        log.info("  warn  %-28s %s", item, detail)


def check_environment(report: Report, base_model: str) -> None:
    """Python version and importable libraries."""
    report.section("Environment")
    version = ".".join(str(v) for v in sys.version_info[:3])
    if sys.version_info >= (3, 11):  # noqa: UP036 (the point is to test the running interpreter)
        report.ok("python", version)
    else:
        report.fail("python", f"{version}; 3.11 or later is required")

    modules = REQUIRED_MODULES + [(MODEL_FRAMEWORK[base_model], f"runs {base_model}")]
    for name, purpose in modules:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # an import can fail for reasons other than absence
            report.fail(name, f"{type(exc).__name__}: {str(exc).splitlines()[0][:70]} ({purpose})")
        else:
            report.ok(name, str(getattr(module, "__version__", "")))


def check_commands(report: Report) -> None:
    """Console entry points installed by ``pip install -e``."""
    report.section("Commands")
    beside_python = Path(sys.executable).parent
    for command in COMMANDS:
        if shutil.which(command):
            report.ok(command)
        elif (beside_python / command).exists():
            # Installed, but this interpreter was called by path without activating its environment.
            report.ok(command, "installed; activate the environment to put it on PATH")
        else:
            report.fail(command, "not installed; run: pip install -e \".[dev]\"")


def check_reference_data(report: Report, base_model: str) -> None:
    """Genome, annotation and weights for one base model, as the registry resolves them."""
    report.section(f"Reference data for {base_model}")
    try:
        from agentic_spliceai.splice_engine.resources.model_resources import get_model_resources

        registry = get_model_resources(base_model).get_registry()
    except Exception as exc:
        report.fail("resource registry", f"{type(exc).__name__}: {str(exc).splitlines()[0][:80]}")
        return

    for label, getter in (("genome FASTA", registry.get_fasta_path),
                          ("annotation GTF", registry.get_gtf_path)):
        path = getter(validate=False)
        if path is not None and Path(path).exists():
            report.ok(label, str(path))
        else:
            report.fail(label, f"expected at {path}")

    weights = Path(registry.get_model_weights_dir(base_model))
    files = [p for p in weights.glob("*") if p.suffix in {".pt", ".h5"}] if weights.is_dir() else []
    if files:
        report.ok("model weights", f"{len(files)} files in {weights}")
    elif base_model == "spliceai":
        report.warn("model weights", f"none in {weights}; the spliceai package's bundled weights are used")
    else:
        report.fail("model weights", f"no .pt files in {weights}")


def check_api_keys(report: Report) -> None:
    """Keys for the agent features. Missing keys never fail the check."""
    report.section("API keys (prediction needs none)")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    for key, purpose in API_KEYS:
        if os.getenv(key):
            report.ok(key, "set")
        else:
            report.warn(key, f"not set ({purpose})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", choices=sorted(MODEL_FRAMEWORK), default="openspliceai",
                        help="which base model's framework, genome and weights to check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    report = Report()
    check_environment(report, args.base_model)
    check_commands(report)
    check_reference_data(report, args.base_model)
    check_api_keys(report)

    log.info("")
    if report.failed:
        log.info("%d check(s) failed. See docs/SETUP.md for where each item comes from.", report.failed)
        return 1
    log.info("Ready to predict%s.", f" ({report.warned} optional item(s) not set)" if report.warned else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
