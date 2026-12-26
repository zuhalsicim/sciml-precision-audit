# Single-Card Blackwell ESM-2 (650M to 15B) and ESMFold 3D Precision Study

- **Author:** Zuhal Karadavut ([zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com), `Apache-2.0`)
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `torch 2.13.0+cu130`, single-GPU unsharded) and `NVIDIA Tesla T4` (`sm_75`, `torch 2.14.1+cu130` for 3D `ESMFold` coordinate verification)
- **Raw JSON measurements:** [docs/artifacts/blackwell_esm2_15b_and_esmfold3d.json](artifacts/blackwell_esm2_15b_and_esmfold3d.json)

## 1. Three-Scale ESM-2 Trunk Audit (`650M` to `15B`, `56` UniProt Missense Mutations Across `7` Proteins)

Evaluating `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t36_3B_UR50D`, and `facebook/esm2_t48_15B_UR50D` (`48` layers, `30 GB` unsharded `bf16` reference) on the same `56` curated UniProt missense mutations (`644` residues across Human Ubiquitin, Proinsulin, Cytochrome C, Lysozyme C, p53 DBD, Hemoglobin Alpha, and GFP) exposes how deep-layer hidden-channel activation outliers invert low-precision format rankings at `15B`:

| Checkpoint (`Parameters`, `Layers`) | Precision Regime | Missense Spearman `rho` | Pairwise Inversions | Long-Range Contact Top-`L` Jaccard | Max Layer Outlier / RMS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp32` | `1.0000` | `0.00%` | `1.0000` | `70.45x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `bf16` | `0.9997` | `0.26%` | `0.9875` | `70.47x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp16` | `1.0000` | `0.00%` | `1.0000` | `70.45x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp8_e4m3` | `0.9885` | `3.18%` | `0.8885` | `70.40x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `w8a16_int8` | `0.9993` | `0.58%` | `0.9692` | `70.44x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `w8a8_int8` | `0.9903` | `2.92%` | `0.8711` | `69.90x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `fp32` | `1.0000` | `0.00%` | `1.0000` | `115.06x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `bf16` | `0.9995` | `0.39%` | `0.9623` | `114.63x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `fp16` | `1.0000` | `0.00%` | `0.9940` | `114.87x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `fp8_e4m3` | `0.9971` | `1.62%` | `0.9015` | `113.79x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `w8a16_int8` | `0.9995` | `0.45%` | `0.9571` | `114.43x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `w8a8_int8` | `0.9895` | `3.51%` | `0.7433` | `114.94x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `bf16` (`30 GB` ref) | `1.0000` | `0.00%` | `1.0000` | `171.23x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `fp16` | `0.9975` | `1.43%` | `0.8889` | `172.13x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `fp8_e4m3` | `0.9963` | `1.75%` | `0.9126` | `171.66x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a16_int8` | `0.9995` | `0.45%` | `0.9521` | `171.94x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a8_int8` | `0.9963` | `2.01%` | `0.8782` | `170.62x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a8_surgical_guard` | `0.9962` | `1.95%` | `0.8891` | `170.62x` |

### Core Mechanism

Hidden-channel FFN outlier ratios grow monotonically with model scale (`70.45x` RMS at `650M`, `115.06x` at `3B`, `171.23x` at `15B`). At `3B`, uniform linear `W8A8 INT8` dynamic activation quantization loses `25.7%` of long-range Top-`L` contacts (`0.7433` Jaccard), whereas logarithmic per-channel `FP8 E4M3` retains `0.9015`. At `15B`, the `171.23x` RMS spikes push unscaled `FP16` (`0.8889` Contact Top-`L` Jaccard, `1.43%` mutation inversions) below per-channel scaled `FP8 E4M3` (`0.9126`) and `W8A16 INT8` (`0.9521`, `0.45%` inversions).

## 2. All-Atom 3D `ESMFold` (`facebook/esmfold_v1`) Kabsch `C-alpha` RMSD and `pLDDT` Audit

Propagating stem quantization through the full `Evoformer` and `InvariantPointAttention` 3D structure trunk on Human Ubiquitin (`1UBQ`, `76 aa`) and the Human p53 DNA-binding domain (`2OCJ`, `101 aa`) reveals two failure modes that sequence-level perplexity cannot detect:

| 3D Folding Regime (`facebook/esmfold_v1`) | Peak VRAM | Ubiquitin (`76 aa`) `CA` RMSD (`A`) | Ubiquitin Mean `pLDDT` | p53 DBD (`101 aa`) `CA` RMSD (`A`) | p53 DBD Mean `pLDDT` (`Drift`) | D-Chiral Flips / Clashes |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `fp32` (`esm=fp32, trunk=fp32`) | `13.23 GB` | `0.00000` | `0.90476` | `0.00000` | `0.72611` (`0.00000`) | `0 / 0` |
| `esm_fp16_trunk_fp32` (`fp16_esm=True`) | `7.88 GB` | `0.00583` | `0.90474` | `0.03688` | `0.72620` (`+0.00009`) | `0 / 0` |
| `bf16` (`esm=bf16, trunk=bf16`) | `6.63 GB` | `0.03155` | `0.90250` | `0.15400` | `0.73196` (`+0.00585`) | `0 / 0` |
| `esm_fp8_e4m3_trunk_fp32` | `8.72 GB` | `0.03959` | `0.90499` | `0.82375` | `0.72156` (`-0.00455`) | `0 / 0` |
| `esm_w8a8_int8_trunk_fp32` | `8.16 GB` | `0.45479` | `0.90518` | `1.94054` | `0.82145` (`+0.09534`) | `0 / 0` |
| `fp16_full_naive` (`esm=fp16, trunk=fp16`) | `7.00 GB` | `NaN / Crash` | `NaN` | `NaN / Crash` | `IndexError` in `compute_tm` | `FAIL` |

1. **Overconfident structural distortion under `W8A8 INT8`:** On `Human_p53_DBD_Hotspot`, `W8A8 INT8` quantization of the `3B` stem degrades 3D backbone `C-alpha` RMSD to `1.941 A` (`2.36x` larger than `FP8 E4M3` at `0.824 A` and `11.5x` larger on Ubiquitin at `0.455 A` versus `0.040 A`) while falsely inflating predicted `pLDDT` confidence from `0.726` to `0.821` (`+9.5` percentage points). Filtering candidate designs solely by `pLDDT >= 0.80` without a reference RMSD gate would preferentially select the distorted `W8A8` fold over the `fp32` fold.
2. **Mask-bias `fp16` overflow in `EsmFoldingTrunk`:** Casting the full `EsmForProteinFolding` model to `float16` overflows `TriangularSelfAttention`'s `self.inf = 1e9` constant beyond `float16` max (`65504`) to `+inf`, producing `+inf * (mask - 1) = NaN` on every unmasked residue and raising an unhandled `IndexError` in `openfold_utils/loss.py:103` (`compute_tm`). Keeping `trunk` in `float32` (`esm_fp16_trunk_fp32`) or running full `bfloat16` avoids the overflow.
