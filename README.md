# sciml-precision-audit

**6 linear layers out of 139 broke quantized AeroTransformer (48 of 54 drag-rise steps collapsed flat).** Find which layer group breaks physical invariants under quantization, and keep only that prefix in `fp32`.

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/"><img src="docs/aerotransformer-hero.png" alt="AeroTransformer transonic drag-rise collapse in int8 dynamic and layer-group attribution isolating 63.4 drag counts to 6 c_embedder linear layers" width="100%"></a>
</p>

<p>
  <a href="https://github.com/marketplace/actions/sciml-precision-audit-gate"><img src="https://img.shields.io/badge/GitHub%20Marketplace-SciML%20Precision%20Audit%20Gate-blue?logo=github" alt="GitHub Marketplace"></a>
  <a href="https://pypi.org/project/sciml-precision-audit/"><img src="https://img.shields.io/pypi/v/sciml-precision-audit" alt="PyPI"></a>
  <a href="https://pypi.org/project/sciml-precision-audit/"><img src="https://img.shields.io/pypi/dm/sciml-precision-audit" alt="PyPI Downloads"></a>
  <a href="https://github.com/zuhalsicim/sciml-precision-audit/releases/latest"><img src="https://img.shields.io/github/v/release/zuhalsicim/sciml-precision-audit" alt="Latest Release"></a>
  <a href="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952426"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952426.svg" alt="DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952062"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952062.svg" alt="Preprint DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0"></a>
  <a href="https://pypi.org/project/sciml-precision-audit/"><img src="https://img.shields.io/pypi/pyversions/sciml-precision-audit" alt="Python Versions"></a>
  <a href="https://zuhalsicimkaradavut.com"><img src="https://img.shields.io/badge/Author-zuhalsicimkaradavut.com-2C3E50.svg" alt="Author"></a>
  <a href="https://codecov.io/gh/zuhalsicim/sciml-precision-audit"><img src="https://codecov.io/gh/zuhalsicim/sciml-precision-audit/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/sciml-precision-audit"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
</p>

Pointwise metrics such as global MAE can look small while a quantized physics or protein surrogate collapses fine coordinate sweeps into flat staircase plateaus or inverts candidate design rankings. `sciml-precision-audit` measures those physical and ordinal failures directly, isolates which PyTorch submodule group causes the drift, and keeps only that sensitive prefix in `fp32` while quantizing the rest of the network.

**Install:** `pip install sciml-precision-audit` · **Browser WASM checks:** [Invaria Interactive Lab](https://zuhalsicimkaradavut.com/invaria/) · **Visual trace debugger:** [PhysDeck (`v1.2.0`)](https://zuhalsicimkaradavut.com/physdeck/) · **Write-ups:** [AeroTransformer](https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/) · [ESM-2](https://zuhalsicimkaradavut.com/blog/esm2-precision-audit/)

## What it is for

- **Aerodynamic and CFD surrogate deployment:** Catch transonic Mach or angle-of-attack sweeps collapsing into zero-step int8 staircase plateaus when unnormalized physical coordinates share an embedding layer, and keep only the conditioning prefix in `fp32`.
- **Protein foundation-model compression:** Audit `facebook/esm2_t6_8M_UR50D` and similar checkpoints where full `W8A8` quantization leaves masked pseudo-perplexity nearly unchanged while degrading long-range Top-L contact Jaccard and missense mutation rankings.
- **Neural thermal and climate operator export:** Pinpoint ill-conditioned residual or readout projections before shipping mixed-precision checkpoints to CPU or edge inference services.
- **PyTorch-free CI release gating:** Gate pull requests on serialized `fp32` versus quantized sweep and ranking JSON fixtures in GitHub Actions without installing PyTorch on the CI runner.

## How it compares to existing tools

| Approach | Catches sweep staircase plateaus | Catches top-1 & pairwise rank flips | Pinpoints culprit submodule group | Runs CI gate without PyTorch |
| :--- | :--- | :--- | :--- | :--- |
| Scalar MAE / RMSE threshold | No (averages hide local flat steps) | No (small shifts still swap close candidates) | No | Yes |
| `pytest.approx` / `torch.testing.assert_close` | Only via brittle elementwise tolerances | No ordinal or Kendall tau-b check | No | `pytest.approx` yes; `torch.testing` no |
| Uniform dynamic `int8` (`torch.ao` / `torchao`) | Introduces plateaus on multi-scale inputs | Can invert design and mutation orderings | No attribution pass | No |
| **`sciml-precision-audit`** | **Yes (`zero_step_plateaus`, slope MAE)** | **Yes (`kendall_tau_b`, `top1_preserved`)** | **Yes (`layer_group_quantization_audit`)** | **Yes (`sciml-audit --audit-json`)** |

## Drop into your codebase in 3 lines

```python
from sciml_precision_audit import layer_group_quantization_audit, selective_fp32_guard, sweep_monotonicity_audit

entries = layer_group_quantization_audit(model, eval_sweep, mode="dynamic")
guarded = selective_fp32_guard(model, keep_fp32_prefixes=[entries[0].group], mode="dynamic")
print(entries[0].group, sweep_monotonicity_audit(mach_grid, eval_sweep(model), eval_sweep(guarded)).zero_step_plateaus)
```

For broader multi-domain checks across 22 precision, PDE conservation, geometry, optics, quantum, and statistical gates, use the unified [`invaria`](https://github.com/zuhalsicim/invaria) package and inspect failing traces visually in [`physdeck`](https://github.com/zuhalsicim/physdeck) (`v1.2.0`).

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

## Quickstart & Runnable Examples

```python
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

Run the self-contained examples (executed on every push in CI):

```bash
python examples/01_quickstart.py
python examples/02_custom_array_audit.py
```

Run the built-in multi-scale `[AoA, Mach]` surrogate audit from the command line:

```bash
sciml-audit --demo
```

Run a live Hugging Face checkpoint audit on `facebook/esm2_t6_8M_UR50D` (Human Ubiquitin 76 aa and Human Insulin B-chain 30 aa, 8 curated missense mutations), comparing masked PPPL drift against mutation Kendall tau and long-range Top-L contact Jaccard across `fp32`, `int8_dynamic`, `only contact_head`, and `selective_fp32_guard`:

```bash
sciml-audit --preset esm2-8m
```

For single-card Blackwell (`NVIDIA RTX PRO 6000`, `sm_120`) measurements scaling from `ESM-2 650M` and `3B` up to `15B` (`48` layers, `56` UniProt missense mutations) alongside all-atom 3D `ESMFold` (`facebook/esmfold_v1`) Kabsch `C-alpha` RMSD and overconfident `pLDDT` drift under `W8A8 INT8` versus `FP8 E4M3`, see [docs/blackwell-esm2-15b-and-esmfold3d.md](docs/blackwell-esm2-15b-and-esmfold3d.md) and [docs/artifacts/blackwell_esm2_15b_and_esmfold3d.json](docs/artifacts/blackwell_esm2_15b_and_esmfold3d.json).

For the companion 3-vendor cross-silicon baselines extending this methodology to **AMD Instinct MI300X (`gfx942`, ROCm 7.14)** and **Tenstorrent Blackhole P150B (`Arch.BLACKHOLE`, `BFP8_B`/`BFP4_B`)**, see [`docs/artifacts/tenstorrent_blackhole_p150b_2026_12_29.json`](docs/artifacts/tenstorrent_blackhole_p150b_2026_12_29.json), the live interactive explorer at [invaria.zuhal.dev](https://invaria.zuhal.dev), and [`invaria`](https://github.com/zuhalsicim/invaria/blob/main/benchmarks/BLACKHOLE_P150B_PRECISION_STUDY.md).

## GitHub Action

Run the invariant gate directly in GitHub Actions without installing PyTorch by passing a JSON file with your `fp32` and quantized predictions:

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
| `require-top1` | `"true"` | Require every item the candidate ranks first to also be ranked first by the fp32 reference. A new tie at the top fails; keeping only some of several tied winners passes. |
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

Checks a 1D parameter sweep for direction reversals, flat staircase plateaus (`|dy_cand| <= flat_tol`), finite-difference derivative relative MAE (`sum(|d_cand - d_ref|) / sum(|d_ref|)`), and pointwise drift. Returns a `SweepMonotonicityReport` with `n_steps`, `violations`, `violation_rate`, `zero_step_plateaus`, `derivative_rel_mae`, `max_abs_drift`, and `mean_abs_drift`.

### `ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=True)`

Computes exact rank-order agreement in pure Python with zero SciPy or NumPy dependency. Returns a `RankingFidelityReport` with `kendall_tau_a`, `kendall_tau_b`, `pairwise_inversions`, `total_pairs`, `inversion_rate`, `top1_preserved`, and `spearman_rho`.

### `layer_group_quantization_audit(model, eval_fn, group_fn=None, mode="weight_only")`

Deep-copies `model`, evaluates `eval_fn(fp32_model)`, then quantizes one submodule group at a time using pure-PyTorch deterministic int8 linear layers (`mode="weight_only"` for symmetric per-channel `W8A32`, or `mode="dynamic"` for symmetric per-tensor activation + per-channel weight `W8A8`). Returns a list of `LayerGroupAuditEntry` objects sorted descending by mean absolute `drift`.

### `selective_fp32_guard(model, keep_fp32_prefixes, mode="weight_only")`

Returns a deep copy of `model` where every `nn.Linear` whose qualified name starts with any prefix in `keep_fp32_prefixes` stays in exact `fp32` while every other `nn.Linear` layer is replaced by `QuantizedLinear`.

### `run_esm2_8m_preset(device="cpu", mode="dynamic")`

Lazily imports `transformers`, loads `facebook/esm2_t6_8M_UR50D`, and evaluates Human Ubiquitin (76 aa) and Human Insulin B-chain (30 aa) across 8 curated missense mutations under `fp32`, full int8 quantization, isolated `esm.contact_head.regression` quantization, and `selective_fp32_guard(model, ["lm_head", "esm.contact_head"], mode=mode)`.

## Architecture, Reproduce, and Scope/Limits

- **Architecture:** Pure-stdlib invariant and JSON gate modules (`invariants.py`, `gate.py`, `cli.py`) are decoupled via `PEP 562` lazy exports from PyTorch quantization and attribution modules (`guard.py`, `attribution.py`, `demo.py`, `presets.py`). See [ARCHITECTURE.md](ARCHITECTURE.md) for the dataflow diagram and extension guide.
- **Reproduce locally:**
  ```bash
  pip install -e ".[dev]"
  python scripts/check_spdx.py
  pytest -v
  python examples/01_quickstart.py
  python examples/02_custom_array_audit.py
  sciml-audit --demo
  ```
- **Scope and limits:**
  - `QuantizedLinear` targets `torch.nn.Linear` projections (`W8A32` per-channel weight-only and `W8A8` dynamic per-tensor activation + per-channel weight); convolutional, non-linear attention softmax, and custom CUDA int4/fp8 kernels are not replaced by `selective_fp32_guard`.
  - `layer_group_quantization_audit` measures single-group main effects one group at a time; pairwise interaction drift across two simultaneously quantized groups should be checked with `selective_fp32_guard` on the final candidate set.
  - `sweep_monotonicity_audit` evaluates 1D ordered parameter sweeps; multi-dimensional PDE conservation and stencil underflow checks live in [`cooling-surrogate`](https://github.com/zuhalsicim/cooling-surrogate), [`mixed-precision-stencils`](https://github.com/zuhalsicim/mixed-precision-stencils), and [`invaria`](https://github.com/zuhalsicim/invaria).

## Citation & License

Metadata is provided in [CITATION.cff](CITATION.cff) (ORCID: `0009-0008-0228-3282`).

- Software archive (`v0.2.0`): [10.5281/zenodo.24952426](https://doi.org/10.5281/zenodo.24952426)
- Companion 5-domain preprint: [10.5281/zenodo.24952062](https://doi.org/10.5281/zenodo.24952062)
- Apache-2.0 License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Related Verification & Scientific Computing Suites

- **Blackwell `sm_120` Precision Atlas & Interactive Browser Labs:** [Blackwell sm_120 Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) · [Raw HF Dataset](https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench) · [All Interactive Labs & Portfolio](https://zuhalsicimkaradavut.com/)
- **Unified Gates & Visual Debugging:** [invaria](https://github.com/zuhalsicim/invaria) ([Interactive WASM Lab](https://zuhalsicimkaradavut.com/invaria/)) · [physdeck](https://github.com/zuhalsicim/physdeck) ([Live Browser Lab `v1.2.0`](https://zuhalsicimkaradavut.com/physdeck/))
- **Formal Verification (Lean 4 & Safe Rust):** [prob-consistency-guard](https://github.com/zuhalsicim/prob-consistency-guard) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) ([Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [clawvm-lean4-audit](https://github.com/zuhalsicim/clawvm-lean4-audit) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([Interactive WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [Scientia Finita](https://scientia-finita.github.io)
- **Numerical Reliability & Physics Simulation:** [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) ([Float32 Microscope](https://zuhalsicimkaradavut.com/float32/)) · [cooling-surrogate](https://github.com/zuhalsicim/cooling-surrogate) · [dynamics-release-gate](https://github.com/zuhalsicim/dynamics-release-gate)
- **Inverse Problems, CompBio & Scientific Imaging:** [differentiable-optics](https://github.com/zuhalsicim/differentiable-optics) · [sparse-tomography-lab](https://github.com/zuhalsicim/sparse-tomography-lab) · [inverse-uq-bench](https://github.com/zuhalsicim/inverse-uq-bench) · [geo-med-vision](https://github.com/zuhalsicim/geo-med-vision) · [esm2-precision-audit](https://github.com/zuhalsicim/esm2-precision-audit)
- **Database Security & Production Verification Gates:** [tenant-guard](https://github.com/zuhalsicim/tenant-guard) · [sim-tools-mcp](https://github.com/zuhalsicim/sim-tools-mcp) · [release-gate](https://github.com/zuhalsicim/release-gate) · [resumable-eval](https://github.com/zuhalsicim/resumable-eval) · [how-many-questions](https://github.com/zuhalsicim/how-many-questions)

If this project helped catch a silent bug or inspired a check in your workflow, starring the repository helps others find it. More interactive labs and write-ups live at [zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com/).
