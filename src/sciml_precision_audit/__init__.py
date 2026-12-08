"""Numerical invariant auditing and selective fp32 guarding for SciML surrogates."""

from __future__ import annotations

from typing import Any

from ._constants import VALID_QUANTIZATION_MODES, resolve_lazy_export
from .gate import (
    GateAuditResult,
    GateThresholds,
    audit_json_file,
    evaluate_gate,
)
from .invariants import (
    RankingFidelityReport,
    SweepMonotonicityReport,
    ranking_fidelity_audit,
    sweep_monotonicity_audit,
)

__version__ = "0.2.2"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Esm2PresetResult": (".presets", "Esm2PresetResult"),
    "Esm2RegimeMetrics": (".presets", "Esm2RegimeMetrics"),
    "LayerGroupAuditEntry": (".attribution", "LayerGroupAuditEntry"),
    "QuantizedLinear": (".guard", "QuantizedLinear"),
    "format_esm2_preset_report": (".presets", "format_esm2_preset_report"),
    "layer_group_quantization_audit": (".attribution", "layer_group_quantization_audit"),
    "quantize_linear_module": (".guard", "quantize_linear_module"),
    "run_esm2_8m_preset": (".presets", "run_esm2_8m_preset"),
    "selective_fp32_guard": (".guard", "selective_fp32_guard"),
}


def __getattr__(name: str) -> Any:
    return resolve_lazy_export(name, __name__, globals(), _LAZY_EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "Esm2PresetResult",
    "Esm2RegimeMetrics",
    "GateAuditResult",
    "GateThresholds",
    "LayerGroupAuditEntry",
    "QuantizedLinear",
    "RankingFidelityReport",
    "SweepMonotonicityReport",
    "VALID_QUANTIZATION_MODES",
    "audit_json_file",
    "evaluate_gate",
    "format_esm2_preset_report",
    "layer_group_quantization_audit",
    "quantize_linear_module",
    "ranking_fidelity_audit",
    "run_esm2_8m_preset",
    "selective_fp32_guard",
    "sweep_monotonicity_audit",
]
