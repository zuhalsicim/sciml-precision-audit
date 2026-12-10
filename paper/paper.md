---
title: 'sciml-precision-audit: Invariant auditing, layer-group quantization attribution, and selective fp32 guarding for PyTorch scientific surrogates'
tags:
  - Python
  - PyTorch
  - scientific machine learning
  - numerical precision
  - quantization
  - physical invariants
authors:
  - name: Zuhal Karadavut
    orcid: 0009-0008-0228-3282
    affiliation: 1
affiliations:
  - name: Independent Researcher, Kirchhain, Hesse, Germany
    index: 1
date: 10 December 2026
bibliography: paper.bib
---

# Summary

Neural surrogates trained on partial differential equation (PDE) solvers, aerodynamic fields, and molecular structures are increasingly quantized to 8-bit integers (`int8`) or low-precision floating-point formats to accelerate design sweeps and inference [@raissi2019physics; @lin2023evolutionary]. Standard post-training quantization workflows evaluate compressed checkpoints using aggregate pointwise error metrics such as mean absolute error (MAE), root-mean-square error (RMSE), or masked pseudo-perplexity. Across multi-scale scientific regimes, however, small aggregate error frequently coexists with broken physical and decision-relevant invariants: fine parameter sweeps collapse into flat staircase plateaus, local finite-difference derivatives invert sign, candidate design rankings scramble, or long-range protein contact maps degrade.

`sciml-precision-audit` is an open-source Python package, command-line tool, and zero-dependency GitHub Action that audits reduced-precision PyTorch [@paszke2019pytorch] scientific models directly against domain invariants, attributes invariant loss to individual submodule groups, and applies selective `fp32` precision guards to only the sensitive layers while quantizing the remainder of the network.

# Statement of need

Scientific machine learning practitioners routinely rely on neural surrogates inside optimization loops, inverse-problem solvers, and ranking pipelines where relative ordering, local monotonicity, and conservation laws govern downstream validity [@higham2002accuracy]. While general-purpose quantization toolkits optimize tensor-level reconstruction error, they do not test whether a quantized surrogate preserves physical sweep derivatives or candidate rankings, nor do they automate isolating the minimal set of linear layers whose rounding error drives those structural failures.

`sciml-precision-audit` addresses three practical gaps for computational scientists and research software engineers:

1. **Invariant-level failure detection:** Measuring sweep direction reversals, zero-step quantization plateaus, finite-difference slope error, and tie-adjusted Kendall $\tau_b$ [@kendall1945treatment] and top-1 ranking preservation alongside pointwise drift.
2. **Automated layer-group attribution:** Identifying which specific submodule prefix (such as a final regression head, contact-prediction head, or multi-scale coordinate projection) dominates invariant degradation under weight-only (`W8A32`) or dynamic (`W8A8`) `int8` quantization.
3. **Continuous integration gating without heavy dependencies:** Providing a standalone `action.yml` GitHub Action that gates pull requests on sweep monotonicity and ranking fidelity using Python's standard library when given serialized `fp32` and quantized predictions.

# State of the field

Existing quantization frameworks inside PyTorch (`torch.ao.quantization` and `torchao`), Hugging Face `optimum`, and ONNX Runtime provide calibration routines and per-layer signal-to-quantization-noise ratio (SQNR) diagnostics [@paszke2019pytorch]. Those diagnostics measure activation or weight tensor discrepancy in $L_2$ norm rather than domain invariants such as physical monotonicity, conservation residuals, or mutational rank order. Conversely, domain-specific benchmarks in computational fluid dynamics and protein language modeling [@lin2023evolutionary] evaluate full-precision accuracy without providing a reusable library for layer-wise precision attribution and selective mixed-precision repair. `sciml-precision-audit` bridges these two layers by coupling pure-PyTorch deterministic `int8` linear operators with invariant-driven attribution and selective `fp32` restoration.

# Software design

`sciml-precision-audit` separates dependency-free invariant metrics from PyTorch module instrumentation so both lightweight CI runners and GPU research workflows share identical verification logic:

- **Sweep monotonicity and derivative auditing (`sweep_monotonicity_audit`):** Evaluates 1D parameter sweeps for direction reversals against an expected physical trend, counts staircase plateaus (`|dy| <= flat_tol`), and computes relative $L_1$ finite-difference slope error against the `fp32` reference curve.
- **Exact rank-order auditing (`ranking_fidelity_audit`):** Computes untied Kendall $\tau_a$, tie-adjusted Kendall $\tau_b$ [@kendall1945treatment], discordant pair rates, tie-adjusted Spearman $\rho$, and top-1 candidate set preservation in pure Python without requiring SciPy or NumPy at gate-evaluation time.
- **Layer-group quantization attribution (`layer_group_quantization_audit`):** Deep-copies a `torch.nn.Module`, applies deterministic symmetric per-channel weight-only (`W8A32`) or dynamic activation-plus-weight (`W8A8`) quantization to one submodule prefix at a time, evaluates a user-supplied domain callback, and ranks module groups by induced drift.
- **Selective mixed-precision guarding (`selective_fp32_guard`):** Replaces non-sensitive `torch.nn.Linear` layers with deterministic `QuantizedLinear` modules while retaining exact `fp32` execution on sensitive prefixes identified by the attribution pass.

# Research impact statement

`sciml-precision-audit` has been applied across five scientific machine learning workloads documented in the companion empirical study [@karadavut2026preprint] and archived on Zenodo [@karadavut2026software], including multi-scale aerodynamic `[AoA, Mach]` drag surrogates, thermal conservation gates, and Meta's `ESM-2` (`8M` and `35M`) protein language models [@lin2023evolutionary]. On `facebook/esm2_t6_8M_UR50D`, full dynamic `int8` quantization shifts masked pseudo-perplexity by less than 2% on Human Ubiquitin and Human Insulin B-chain while degrading mutational rank agreement and Top-$L$ long-range contact precision; `selective_fp32_guard` keeping only `lm_head` and `esm.contact_head` in `fp32` restores ranking and contact-map fidelity while leaving the transformer backbone quantized. The package is published on PyPI (`sciml-precision-audit`), distributed on GitHub Marketplace (`SciML Precision Audit Gate`), and paired with an interactive Hugging Face Space workbench.

# References
