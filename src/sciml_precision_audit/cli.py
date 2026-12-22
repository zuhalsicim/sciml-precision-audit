# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for sciml-precision-audit."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from typing import TYPE_CHECKING, Any, Sequence

from ._constants import AVAILABLE_PRESETS, VALID_QUANTIZATION_MODES, resolve_lazy_export
from .gate import (
    GateAuditResult,
    GateThresholds,
    audit_json_file,
    evaluate_gate,
    format_gate_report,
    write_github_output,
    write_github_step_summary,
)

if TYPE_CHECKING:
    from .demo import (
        DemoAuditResult,
        MultiScaleAeroSurrogate,
        build_demo_inputs,
        format_demo_report,
        run_demo,
    )
    from .presets import run_esm2_8m_preset

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DemoAuditResult": (".demo", "DemoAuditResult"),
    "MultiScaleAeroSurrogate": (".demo", "MultiScaleAeroSurrogate"),
    "build_demo_inputs": (".demo", "build_demo_inputs"),
    "format_demo_report": (".demo", "format_demo_report"),
    "run_demo": (".demo", "run_demo"),
    "run_esm2_8m_preset": (".presets", "run_esm2_8m_preset"),
}


def __getattr__(name: str) -> Any:
    return resolve_lazy_export(name, __package__, globals(), _LAZY_EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sciml-audit",
        description=(
            "Audit numerical invariants, attribute quantization drift by submodule group, "
            "and verify selective fp32 guards for scientific machine learning surrogates."
        ),
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--audit-json",
        default=None,
        help="Path to a JSON file containing sweep and/or ranking arrays to audit without PyTorch.",
    )
    source_group.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in multi-scale [AoA, Mach] surrogate precision audit.",
    )
    source_group.add_argument(
        "--preset",
        choices=AVAILABLE_PRESETS,
        default=None,
        help="Run a live Hugging Face foundation-model precision audit preset (requires [hf] extra).",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_QUANTIZATION_MODES,
        default="dynamic",
        help="Linear quantization mode used during --demo or --preset (default: dynamic).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device used during --preset runs (default: cpu).",
    )
    parser.add_argument(
        "--max-monotonicity-violations",
        type=int,
        default=0,
        help="Maximum allowed monotonicity violations on the sweep (default: 0).",
    )
    parser.add_argument(
        "--max-plateaus",
        type=int,
        default=0,
        help="Maximum allowed zero-step plateaus on the sweep (default: 0).",
    )
    parser.add_argument(
        "--max-drift",
        type=float,
        default=None,
        help="Optional maximum allowed pointwise absolute drift on the sweep.",
    )
    parser.add_argument(
        "--min-kendall-tau",
        type=float,
        default=0.95,
        help="Minimum required tie-adjusted Kendall tau-b for ranking fidelity (default: 0.95).",
    )
    parser.add_argument(
        "--require-top1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require every item the candidate ranks first to also be ranked first by the fp32 reference "
            "(default: enabled). A new tie at the top fails; keeping only some of several tied winners passes."
        ),
    )
    parser.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Print structured JSON output to stdout.",
    )
    parser.add_argument(
        "--github-output",
        nargs="?",
        const="",
        default=None,
        help="Write GitHub Actions outputs to the given path or $GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--github-step-summary",
        nargs="?",
        const="",
        default=None,
        help="Write a Markdown summary table to the given path or $GITHUB_STEP_SUMMARY.",
    )
    exit_group = parser.add_mutually_exclusive_group()
    exit_group.add_argument(
        "--fail-on-violation",
        dest="fail_on_violation",
        action="store_true",
        default=None,
        help="Exit 1 when any invariant threshold fails (default for --audit-json).",
    )
    exit_group.add_argument(
        "--warn-only",
        dest="fail_on_violation",
        action="store_false",
        help="Report invariant threshold failures without exiting non-zero (default for --demo).",
    )
    return parser


def _build_thresholds(args: argparse.Namespace) -> GateThresholds:
    return GateThresholds(
        max_monotonicity_violations=args.max_monotonicity_violations,
        max_plateaus=args.max_plateaus,
        max_drift=args.max_drift,
        min_kendall_tau=args.min_kendall_tau,
        require_top1=args.require_top1,
    )


def _emit_github_artifacts(args: argparse.Namespace, gate_result: GateAuditResult) -> None:
    if args.github_output is not None:
        out_path = args.github_output or os.environ.get("GITHUB_OUTPUT", "")
        if out_path:
            write_github_output(gate_result, out_path)
    if args.github_step_summary is not None:
        summary_path = args.github_step_summary or os.environ.get("GITHUB_STEP_SUMMARY", "")
        if summary_path:
            write_github_step_summary(gate_result, summary_path)


def _run_audit_json_command(args: argparse.Namespace) -> int:
    thresholds = _build_thresholds(args)
    try:
        gate_result = audit_json_file(args.audit_json, thresholds=thresholds)
    except (FileNotFoundError, OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _emit_github_artifacts(args, gate_result)
    if args.output_json:
        print(json.dumps(gate_result.to_dict(), indent=2))
    else:
        print(format_gate_report(gate_result))

    should_fail = True if args.fail_on_violation is None else args.fail_on_violation
    return 0 if (gate_result.passed or not should_fail) else 1


def _run_demo_command(args: argparse.Namespace) -> int:
    try:
        demo_mod = importlib.import_module(".demo", __package__)
    except ImportError as exc:
        print(
            f"Error: --demo requires PyTorch ({exc}). Install it with: pip install torch",
            file=sys.stderr,
        )
        return 1

    thresholds = _build_thresholds(args)
    try:
        result = demo_mod.run_demo(mode=args.mode)
        gate_result = evaluate_gate(
            sweep=result.guarded_sweep,
            ranking=result.guarded_ranking,
            thresholds=thresholds,
        )
    except (ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _emit_github_artifacts(args, gate_result)
    if args.output_json:
        payload = gate_result.to_dict()
        payload["mode"] = result.mode
        payload["top_culprit"] = result.attribution[0].group
        print(json.dumps(payload, indent=2))
    else:
        print(demo_mod.format_demo_report(result))

    should_fail = False if args.fail_on_violation is None else args.fail_on_violation
    return 0 if (gate_result.passed or not should_fail) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the sciml-audit console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.audit_json is not None:
        return _run_audit_json_command(args)
    if args.preset == "esm2-8m":
        try:
            presets_mod = importlib.import_module(".presets", __package__)
            preset_result = presets_mod.run_esm2_8m_preset(device=args.device, mode=args.mode)
        except ImportError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(presets_mod.format_esm2_preset_report(preset_result))
        return 0
    if args.demo:
        return _run_demo_command(args)
    parser.print_help()
    return 0


__all__ = [
    "DemoAuditResult",
    "MultiScaleAeroSurrogate",
    "build_demo_inputs",
    "build_parser",
    "format_demo_report",
    "main",
    "run_demo",
    "run_esm2_8m_preset",
]


if __name__ == "__main__":
    raise SystemExit(main())
