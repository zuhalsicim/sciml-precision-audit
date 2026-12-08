"""Threshold evaluation and JSON audit gate using only the Python standard library."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Mapping

from .invariants import (
    RankingFidelityReport,
    SweepMonotonicityReport,
    ranking_fidelity_audit,
    sweep_monotonicity_audit,
)


@dataclass(frozen=True)
class GateThresholds:
    """Acceptance thresholds for sweep monotonicity and ranking fidelity audits."""

    max_monotonicity_violations: int = 0
    max_plateaus: int = 0
    max_drift: float | None = None
    min_kendall_tau: float = 0.95
    require_top1: bool = True


@dataclass(frozen=True)
class GateAuditResult:
    """Combined gate outcome for sweep and/or ranking invariant audits."""

    passed: bool
    status: str
    summary: str
    failures: tuple[str, ...]
    thresholds: GateThresholds
    sweep: SweepMonotonicityReport | None = None
    ranking: RankingFidelityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the gate result."""
        return {
            "status": self.status,
            "passed": self.passed,
            "summary": self.summary,
            "failures": list(self.failures),
            "thresholds": asdict(self.thresholds),
            "sweep": _sanitize_report_dict(self.sweep.to_dict()) if self.sweep is not None else None,
            "ranking": _sanitize_report_dict(self.ranking.to_dict()) if self.ranking is not None else None,
        }

    def github_outputs(self) -> dict[str, str]:
        """Return key-value pairs formatted for GITHUB_OUTPUT."""
        return {
            "status": self.status,
            "passed": "true" if self.passed else "false",
            "monotonicity_violations": "" if self.sweep is None else str(self.sweep.violations),
            "plateau_count": "" if self.sweep is None else str(self.sweep.zero_step_plateaus),
            "kendall_tau": "" if self.ranking is None else f"{self.ranking.kendall_tau_b:.6f}",
            "top1_preserved": "" if self.ranking is None else ("true" if self.ranking.top1_preserved else "false"),
            "summary": _single_line(self.summary),
        }


def _single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _sanitize_report_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, float) and not math.isfinite(value):
            cleaned[key] = "inf" if value > 0 else ("-inf" if value < 0 else "nan")
        else:
            cleaned[key] = value
    return cleaned


def validate_thresholds(thresholds: GateThresholds) -> None:
    """Validate gate threshold ranges."""
    if isinstance(thresholds.max_monotonicity_violations, bool) or thresholds.max_monotonicity_violations < 0:
        raise ValueError(
            "max_monotonicity_violations must be an integer >= 0, "
            f"got {thresholds.max_monotonicity_violations!r}."
        )
    if isinstance(thresholds.max_plateaus, bool) or thresholds.max_plateaus < 0:
        raise ValueError(
            f"max_plateaus must be an integer >= 0, got {thresholds.max_plateaus!r}."
        )
    if thresholds.max_drift is not None:
        if (
            isinstance(thresholds.max_drift, bool)
            or not math.isfinite(thresholds.max_drift)
            or thresholds.max_drift < 0.0
        ):
            raise ValueError(
                f"max_drift must be a finite float >= 0.0, got {thresholds.max_drift!r}."
            )
    if (
        isinstance(thresholds.min_kendall_tau, bool)
        or not math.isfinite(thresholds.min_kendall_tau)
        or thresholds.min_kendall_tau < -1.0
        or thresholds.min_kendall_tau > 1.0
    ):
        raise ValueError(
            f"min_kendall_tau must be a finite float in [-1.0, 1.0], got {thresholds.min_kendall_tau!r}."
        )


def _extract_numeric_list(container: Mapping[str, Any], key: str, section: str) -> List[float]:
    if key not in container:
        raise ValueError(f"Missing required field '{section}.{key}' in audit JSON.")
    raw = container[key]
    if not isinstance(raw, list):
        raise ValueError(f"Field '{section}.{key}' must be a JSON array of numbers.")
    result: List[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"Field '{section}.{key}[{idx}]' must be a finite number, got {type(item).__name__}."
            )
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"Field '{section}.{key}[{idx}]' must be finite, got {val}.")
        result.append(val)
    return result


def evaluate_gate(
    sweep: SweepMonotonicityReport | None,
    ranking: RankingFidelityReport | None,
    thresholds: GateThresholds | None = None,
) -> GateAuditResult:
    """Evaluate sweep and/or ranking reports against invariant gate thresholds."""
    if sweep is None and ranking is None:
        raise ValueError("At least one of sweep or ranking must be provided.")
    active = thresholds if thresholds is not None else GateThresholds()
    validate_thresholds(active)

    failures: List[str] = []
    if sweep is not None:
        if sweep.violations > active.max_monotonicity_violations:
            failures.append(
                f"monotonicity violations {sweep.violations} > max {active.max_monotonicity_violations}"
            )
        if sweep.zero_step_plateaus > active.max_plateaus:
            failures.append(
                f"zero-step plateaus {sweep.zero_step_plateaus} > max {active.max_plateaus}"
            )
        if active.max_drift is not None and sweep.max_abs_drift > active.max_drift:
            failures.append(
                f"max abs drift {sweep.max_abs_drift:.6g} > max {active.max_drift:.6g}"
            )

    if ranking is not None:
        if ranking.kendall_tau_b < active.min_kendall_tau:
            failures.append(
                f"kendall tau-b {ranking.kendall_tau_b:.4f} < min {active.min_kendall_tau:.4f}"
            )
        if active.require_top1 and not ranking.top1_preserved:
            failures.append("top-1 design not preserved")

    passed = len(failures) == 0
    status = "pass" if passed else "fail"
    if passed:
        parts: List[str] = []
        if sweep is not None:
            parts.append(
                f"sweep ({sweep.violations} violations, {sweep.zero_step_plateaus} plateaus, "
                f"max drift {sweep.max_abs_drift:.6g})"
            )
        if ranking is not None:
            top1_label = "top-1 preserved" if ranking.top1_preserved else "top-1 changed"
            parts.append(f"ranking (tau-b {ranking.kendall_tau_b:.4f}, {top1_label})")
        summary = "PASS: " + ", ".join(parts)
    else:
        summary = "FAIL: " + "; ".join(failures)

    return GateAuditResult(
        passed=passed,
        status=status,
        summary=summary,
        failures=tuple(failures),
        thresholds=active,
        sweep=sweep,
        ranking=ranking,
    )


def audit_json_file(
    path: str | Path,
    thresholds: GateThresholds | None = None,
) -> GateAuditResult:
    """Load an audit JSON file and evaluate sweep and/or ranking invariants."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audit JSON file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8-sig")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {file_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Audit JSON root in {file_path} must be a JSON object.")

    sweep_raw = payload.get("sweep")
    ranking_raw = payload.get("ranking")
    if sweep_raw is None and ranking_raw is None:
        raise ValueError("Audit JSON must contain at least one of 'sweep' or 'ranking'.")

    sweep_report: SweepMonotonicityReport | None = None
    if sweep_raw is not None:
        if not isinstance(sweep_raw, dict):
            raise ValueError("Field 'sweep' must be a JSON object.")
        x_vals = _extract_numeric_list(sweep_raw, "x", "sweep")
        fp32_vals = _extract_numeric_list(sweep_raw, "fp32", "sweep")
        quant_vals = _extract_numeric_list(sweep_raw, "quantized", "sweep")

        direction = sweep_raw.get("expected_direction", "increasing")
        if not isinstance(direction, str):
            raise ValueError("Field 'sweep.expected_direction' must be a string.")
        flat_tol = sweep_raw.get("flat_tol", 1e-9)
        if isinstance(flat_tol, bool) or not isinstance(flat_tol, (int, float)):
            raise ValueError("Field 'sweep.flat_tol' must be a non-negative float.")

        sweep_report = sweep_monotonicity_audit(
            x_grid=x_vals,
            y_ref=fp32_vals,
            y_cand=quant_vals,
            expected_direction=direction,
            flat_tol=float(flat_tol),
        )

    ranking_report: RankingFidelityReport | None = None
    if ranking_raw is not None:
        if not isinstance(ranking_raw, dict):
            raise ValueError("Field 'ranking' must be a JSON object.")
        ref_scores = _extract_numeric_list(ranking_raw, "fp32", "ranking")
        cand_scores = _extract_numeric_list(ranking_raw, "quantized", "ranking")

        lower_is_better = ranking_raw.get("lower_is_better", True)
        if not isinstance(lower_is_better, bool):
            raise ValueError("Field 'ranking.lower_is_better' must be a boolean.")

        ranking_report = ranking_fidelity_audit(
            ref_scores=ref_scores,
            cand_scores=cand_scores,
            lower_is_better=lower_is_better,
        )

    return evaluate_gate(sweep=sweep_report, ranking=ranking_report, thresholds=thresholds)


def format_gate_report(result: GateAuditResult) -> str:
    """Format a GateAuditResult as plain aligned text."""
    lines: List[str] = [f"sciml-precision-audit gate: {result.status.upper()}"]
    if result.sweep is not None:
        sweep = result.sweep
        lines.append("")
        lines.append("Sweep Monotonicity")
        lines.append(f"  Steps:                    {sweep.n_steps}")
        lines.append(
            f"  Monotonicity violations:  {sweep.violations} "
            f"(max {result.thresholds.max_monotonicity_violations})"
        )
        lines.append(
            f"  Zero-step plateaus:       {sweep.zero_step_plateaus} "
            f"(max {result.thresholds.max_plateaus})"
        )
        drift_limit = (
            f"max {result.thresholds.max_drift:.6g}"
            if result.thresholds.max_drift is not None
            else "no limit"
        )
        lines.append(f"  Max abs drift:            {sweep.max_abs_drift:.6f} ({drift_limit})")
        lines.append(f"  Mean abs drift:           {sweep.mean_abs_drift:.6f}")
        lines.append(f"  Derivative rel MAE:       {sweep.derivative_rel_mae:.4f}")

    if result.ranking is not None:
        ranking = result.ranking
        lines.append("")
        lines.append("Ranking Fidelity")
        lines.append(
            f"  Kendall tau-b:            {ranking.kendall_tau_b:.4f} "
            f"(min {result.thresholds.min_kendall_tau:.4f})"
        )
        lines.append(
            f"  Top-1 preserved:          {ranking.top1_preserved} "
            f"(required {result.thresholds.require_top1})"
        )
        lines.append(
            f"  Pairwise inversions:      {ranking.pairwise_inversions}/{ranking.total_pairs}"
        )
        lines.append(f"  Spearman rho:             {ranking.spearman_rho:.4f}")

    lines.append("")
    lines.append(f"Summary: {result.summary}")
    return "\n".join(lines)


def format_github_step_summary(result: GateAuditResult) -> str:
    """Format a GateAuditResult as a GitHub Actions Markdown step summary."""
    lines: List[str] = [
        f"## SciML Precision Audit Gate: {result.status.upper()}",
        "",
        "| Section | Metric | Value | Threshold | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    if result.sweep is not None:
        sweep = result.sweep
        viol_ok = sweep.violations <= result.thresholds.max_monotonicity_violations
        plat_ok = sweep.zero_step_plateaus <= result.thresholds.max_plateaus
        drift_ok = (
            True
            if result.thresholds.max_drift is None
            else sweep.max_abs_drift <= result.thresholds.max_drift
        )
        drift_thr = (
            "none"
            if result.thresholds.max_drift is None
            else f"`<= {result.thresholds.max_drift:.6g}`"
        )
        lines.append(
            f"| Sweep | Monotonicity violations | `{sweep.violations}` | "
            f"`<= {result.thresholds.max_monotonicity_violations}` | {'pass' if viol_ok else 'fail'} |"
        )
        lines.append(
            f"| Sweep | Zero-step plateaus | `{sweep.zero_step_plateaus}` | "
            f"`<= {result.thresholds.max_plateaus}` | {'pass' if plat_ok else 'fail'} |"
        )
        lines.append(
            f"| Sweep | Max abs drift | `{sweep.max_abs_drift:.6f}` | "
            f"{drift_thr} | {'pass' if drift_ok else 'fail'} |"
        )
        lines.append(
            f"| Sweep | Mean abs drift | `{sweep.mean_abs_drift:.6f}` | - | info |"
        )
        lines.append(
            f"| Sweep | Derivative rel MAE | `{sweep.derivative_rel_mae:.4f}` | - | info |"
        )

    if result.ranking is not None:
        ranking = result.ranking
        tau_ok = ranking.kendall_tau_b >= result.thresholds.min_kendall_tau
        top1_ok = (not result.thresholds.require_top1) or ranking.top1_preserved
        lines.append(
            f"| Ranking | Kendall tau-b | `{ranking.kendall_tau_b:.4f}` | "
            f"`>= {result.thresholds.min_kendall_tau:.4f}` | {'pass' if tau_ok else 'fail'} |"
        )
        lines.append(
            f"| Ranking | Top-1 preserved | `{'true' if ranking.top1_preserved else 'false'}` | "
            f"`{'true' if result.thresholds.require_top1 else 'optional'}` | {'pass' if top1_ok else 'fail'} |"
        )
        lines.append(
            f"| Ranking | Pairwise inversions | `{ranking.pairwise_inversions}/{ranking.total_pairs}` | - | info |"
        )

    lines.append("")
    lines.append(f"Summary: {result.summary}")
    return "\n".join(lines) + "\n"


def write_github_output(result: GateAuditResult, output_path: str | Path) -> None:
    """Append gate outputs to a GITHUB_OUTPUT file."""
    target = Path(output_path)
    lines = [f"{key}={value}\n" for key, value in result.github_outputs().items()]
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)


def write_github_step_summary(result: GateAuditResult, summary_path: str | Path) -> None:
    """Append Markdown summary to a GITHUB_STEP_SUMMARY file."""
    target = Path(summary_path)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(format_github_step_summary(result))


__all__ = [
    "GateAuditResult",
    "GateThresholds",
    "audit_json_file",
    "evaluate_gate",
    "format_gate_report",
    "format_github_step_summary",
    "validate_thresholds",
    "write_github_output",
    "write_github_step_summary",
]
