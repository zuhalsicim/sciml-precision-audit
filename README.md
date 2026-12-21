# sciml-precision-audit

**6 linear layers out of 139 broke quantized AeroTransformer (48 of 54 drag-rise steps collapsed flat).** Find which layer group breaks physical invariants under quantization, and keep only that prefix in `fp32`.

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/"><img src="docs/aerotransformer-hero.png" alt="AeroTransformer transonic drag-rise collapse in int8 dynamic and layer-group attribution isolating 63.4 drag counts to 6 c_embedder linear layers" width="100%"></a>
</p>

<p>
  <a href="https://pypi.org/project/sciml-precision-audit/"><img src="https://img.shields.io/pypi/v/sciml-precision-audit" alt="PyPI"></a>
  <a href="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952426"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952426.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0"></a>
</p>

```bash
pip install sciml-precision-audit
sciml-audit --demo
```

Pointwise metrics such as global MAE can look small while a quantized physics surrogate collapses fine coordinate sweeps into flat staircase plateaus or inverts design rankings. `sciml-precision-audit` measures those physical failures directly, isolates which submodule group causes the drift, and keeps only that sensitive prefix in fp32 while quantizing the rest of the network. Also available as a [GitHub Marketplace Action](https://github.com/marketplace/actions/sciml-precision-audit-gate), with full write-ups for [AeroTransformer](https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/), [ESM-2](https://zuhalsicimkaradavut.com/blog/esm2-precision-audit/), and the [5-domain preprint](https://doi.org/10.5281/zenodo.24952062).

## Installation

```bash
pip install sciml-precision-audit
```

To run the live Hugging Face foundation-model presets (such as ESM-2), install the optional `[hf]` extra:

```bash
pip install "sciml-precision-audit[hf]"
```

For local development from source:

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import torch
from sciml_precision_audit import (
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)

entries = layer_group_quantization_audit(model, eval_sweep, mode="dynamic")
guarded = selective_fp32_guard(model, keep_fp32_prefixes=[entries[0].group], mode="dynamic")
sweep = sweep_monotonicity_audit(mach_grid, eval_sweep(model), eval_sweep(guarded))
ranking = ranking_fidelity_audit(eval_designs(model), eval_designs(guarded))
print(entries[0].group, sweep.zero_step_plateaus, ranking.kendall_tau_b)
```

Run the built-in multi-scale `[AoA, Mach]` surrogate audit from the command line:

```bash
sciml-audit --demo
```

Run a live Hugging Face checkpoint audit on `facebook/esm2_t6_8M_UR50D` (Human Ubiquitin 76 aa and Human Insulin B-chain 30 aa, 8 curated missense mutations), comparing masked PPPL drift against mutation Kendall tau and long-range Top-L contact Jaccard across `fp32`, `int8_dynamic`, `only contact_head`, and `selective_fp32_guard`:

```bash
sciml-audit --preset esm2-8m
```

## GitHub Action

You can run the invariant gate directly in GitHub Actions without installing PyTorch by passing a JSON file with your fp32 and quantized predictions:

```yaml
- name: Audit quantized surrogate invariants
  id: precision_gate
  uses: zuhalsicim/sciml-precision-audit@v0
  with:
    audit-json: artifacts/surrogate_audit.json
    max-monotonicity-violations: "0"
    max-plateaus: "0"
    min-kendall-tau: "0.95"
    require-top1: "true"
    fail-on-violation: "true"
```

### Input JSON Format

Provide `sweep`, `ranking`, or both. Optional keys `expected_direction` (`"increasing"` or `"decreasing"`), `flat_tol` (default `1e-9`), and `lower_is_better` (default `true`) override defaults per section.

```json
{
  "sweep": {
    "x": [0.68, 0.72, 0.76, 0.80],
    "fp32": [0.012, 0.018, 0.031, 0.054],
    "quantized": [0.0125, 0.0185, 0.0315, 0.0545]
  },
  "ranking": {
    "fp32": [0.10, 0.20, 0.30, 0.40],
    "quantized": [0.11, 0.21, 0.31, 0.41]
  }
}
```

### Action Inputs

| Input | Default | Description |
| --- | --- | --- |
| `audit-json` | `""` | Path to the JSON file with `sweep` and/or `ranking` arrays (required when `mode` is `json`). |
| `mode` | `json` | `json` (pure Python, no PyTorch) or `demo` (runs the built-in PyTorch surrogate demo). |
| `max-monotonicity-violations` | `"0"` | Maximum allowed direction reversals on the sweep. |
| `max-plateaus` | `"0"` | Maximum allowed zero-step plateaus on the sweep. |
| `max-drift` | `""` | Optional upper limit on pointwise absolute drift on the sweep. |
| `min-kendall-tau` | `"0.95"` | Minimum required tie-adjusted Kendall tau-b for ranking fidelity. |
| `require-top1` | `"true"` | Require the candidate top-1 item to match the fp32 reference. |
| `fail-on-violation` | `"true"` | Exit non-zero when any threshold fails. |

### Action Outputs

| Output | Description |
| --- | --- |
| `status` | `pass` or `fail`. |
| `passed` | `true` or `false`. |
| `monotonicity_violations` | Sweep monotonicity violation count (empty if no sweep was audited). |
| `plateau_count` | Sweep zero-step plateau count (empty if no sweep was audited). |
| `kendall_tau` | Tie-adjusted Kendall tau-b (empty if no ranking was audited). |
| `top1_preserved` | `true` or `false` (empty if no ranking was audited). |
| `summary` | Single-line summary of the gate outcome. |

## API Reference

### `sweep_monotonicity_audit(x_grid, y_ref, y_cand, expected_direction="increasing", flat_tol=1e-9)`

Checks a 1D parameter sweep for direction reversals, flat staircase plateaus (`|dy_cand| <= flat_tol`), finite-difference derivative relative MAE (`sum(|d_cand - d_ref|) / sum(|d_ref|)`), and pointwise drift. Returns a `SweepMonotonicityReport` with:

- `n_steps`: number of sweep intervals
- `violations`: count of intervals moving opposite to `expected_direction` beyond `flat_tol`
- `violation_rate`: `violations / n_steps`
- `zero_step_plateaus`: count of intervals where `|dy_cand| <= flat_tol`
- `derivative_rel_mae`: relative L1 error of interval slopes against `y_ref`
- `max_abs_drift`: maximum pointwise absolute error
- `mean_abs_drift`: mean pointwise absolute error

### `ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=True)`

Computes exact rank-order agreement in pure Python with zero SciPy or NumPy dependency. Returns a `RankingFidelityReport` with:

- `kendall_tau_a`: untied Kendall tau-a
- `kendall_tau_b`: tie-adjusted Kendall tau-b
- `pairwise_inversions`: count of discordant pairs
- `total_pairs`: `n * (n - 1) // 2`
- `inversion_rate`: `pairwise_inversions / total_pairs`
- `top1_preserved`: whether the candidate best set is a subset of the reference best set
- `spearman_rho`: tie-adjusted Spearman rank correlation

### `layer_group_quantization_audit(model, eval_fn, group_fn=None, mode="weight_only")`

Deep-copies `model`, evaluates `eval_fn(fp32_model)`, then quantizes one submodule group at a time using pure-PyTorch deterministic int8 linear layers (`mode="weight_only"` for symmetric per-channel W8A32, or `mode="dynamic"` for symmetric per-tensor activation + per-channel weight W8A8). Returns a list of `LayerGroupAuditEntry` objects sorted descending by mean absolute `drift`.

### `selective_fp32_guard(model, keep_fp32_prefixes, mode="weight_only")`

Returns a deep copy of `model` where every `nn.Linear` whose qualified name starts with any prefix in `keep_fp32_prefixes` stays in exact `fp32` while every other `nn.Linear` layer is replaced by `QuantizedLinear`.

### `run_esm2_8m_preset(device="cpu", mode="dynamic")`

Lazily imports `transformers`, loads `facebook/esm2_t6_8M_UR50D`, and evaluates Human Ubiquitin (76 aa) and Human Insulin B-chain (30 aa) across 8 curated missense mutations under `fp32`, full int8 quantization, isolated `esm.contact_head.regression` quantization, and `selective_fp32_guard(model, ["lm_head", "esm.contact_head"], mode=mode)`. Returns an `Esm2PresetResult` suitable for programmatic inspection or formatting with `format_esm2_preset_report`.

## Building and Publishing to PyPI

Build the source distribution and wheel:

```bash
python -m build
```

Verify package metadata and upload to PyPI:

```bash
twine check dist/*
twine upload dist/*
```

## Related Work

- [AeroTransformer precision audit write-up](https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/) (6 linear layers behind 40x drag-ranking loss under int8 quantization)
- [`esm2-precision-audit`](https://github.com/zuhalsicim/esm2-precision-audit): protein language model contact-head audit on ESM-2 (Zenodo DOI [10.5281/zenodo.24952003](https://doi.org/10.5281/zenodo.24952003))
- [`cooling-surrogate`](https://github.com/zuhalsicim/cooling-surrogate): verified finite-volume thermal solver and physics release gate
- [`sim-tools-mcp`](https://github.com/zuhalsicim/sim-tools-mcp): physics-gated MCP server wrapping the solver and surrogate

## Citation

Metadata is provided in [CITATION.cff](CITATION.cff) (ORCID: `0009-0008-0228-3282`).

- Software archive (`v0.2.0`): [10.5281/zenodo.24952426](https://doi.org/10.5281/zenodo.24952426)
- Companion 5-domain preprint: [10.5281/zenodo.24952062](https://doi.org/10.5281/zenodo.24952062)

## License

Apache-2.0 License. Copyright (c) 2026 Zuhal Karadavut.

## Related Verification & Scientific Computing Suites

- **Formal Verification (Lean 4 & Safe Rust):** [prob-consistency-guard](https://github.com/zuhalsicim/prob-consistency-guard) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) ([Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [clawvm-lean4-audit](https://github.com/zuhalsicim/clawvm-lean4-audit) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([Interactive WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [Scientia Finita](https://scientia-finita.github.io)
- **Numerical Reliability & Physics Simulation:** [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) ([Float32 Microscope](https://zuhalsicimkaradavut.com/float32/)) · [cooling-surrogate](https://github.com/zuhalsicim/cooling-surrogate) · [dynamics-release-gate](https://github.com/zuhalsicim/dynamics-release-gate)
- **Inverse Problems, CompBio & Scientific Imaging:** [differentiable-optics](https://github.com/zuhalsicim/differentiable-optics) · [sparse-tomography-lab](https://github.com/zuhalsicim/sparse-tomography-lab) · [inverse-uq-bench](https://github.com/zuhalsicim/inverse-uq-bench) · [geo-med-vision](https://github.com/zuhalsicim/geo-med-vision) · [esm2-precision-audit](https://github.com/zuhalsicim/esm2-precision-audit)
- **Database Security & Production Verification Gates:** [tenant-guard](https://github.com/zuhalsicim/tenant-guard) · [sim-tools-mcp](https://github.com/zuhalsicim/sim-tools-mcp) · [release-gate](https://github.com/zuhalsicim/release-gate) · [resumable-eval](https://github.com/zuhalsicim/resumable-eval) · [how-many-questions](https://github.com/zuhalsicim/how-many-questions)
