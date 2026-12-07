# Covariance-aware flux verification reshapes creditable removals in forest carbon registries

| Mass-Conserving Temporal Flux Architecture (`Figure 1`) | Registry Credit Retention & MRV Frontier (`Figure 2`) |
| :---: | :---: |
| ![Mass-conserving temporal flux architecture](figures/Fig1.png) | ![Flux MRV cost-certainty Pareto frontier and registry retention](figures/Fig2.png) |

*Left (`Figure 1`): Coordinate-free mass-conserving temporal flux architecture (`Causal TCN`, `Fourier ResNet`, and `Vector GBDT` fused via `⅓Σ`) enforcing `P ≥ 0`, `M ≥ 0`, `Net = P − M`, and `Turnover = P + M` at `λ = 0.25`. Right (`Figure 2`): Annualized monitoring cost vs. landscape flux certainty (`85.0%` at `USD 0.10 ha⁻¹ yr⁻¹`) and covariance-aware creditable 5-year removals under `ART TREES v2.0` (`81.0%`) and `Verra VM0047 v1.1` (`50.5%`, versus `0.0%` for static stock differencing).*

Reproducible coordinate-free, mass-conserving temporal modeling pipelines (coupled multi-output gradient-boosted trees, Fourier ResNet, and 16-year causal TCN), six-tier spatial aggregation and Haversine residual semivariogram scripts, carbon-registry MRV cost–certainty Pareto frontier calculations (`ART TREES v2.0` and `Verra VM0047 v1.1`), dated AlphaEarth and NEON matched-support sensitivity audits, audited summary tables, and `159.20 mm` unified Times New Roman publication figures for:

> **Wang, C.** (2026). *Covariance-aware flux verification reshapes creditable removals in forest carbon registries*. Zenodo Preprint, version 1.3.0. Concept DOI: https://doi.org/10.5281/zenodo.24891501

Companion static biomass study:
> **Wang, C.** (2026). *Physics-factorized carbon distillation and the appropriate-technology Pareto frontier for forest carbon monitoring*. Zenodo Preprint, version 1.3.0. Concept DOI: https://doi.org/10.5281/zenodo.24837438

## What Changed in Software v1.2.0 / Preprint v1.3.0 (2026-12-07)
- **Carbon-registry verification framing & reordered exhibit architecture (`Fig. 1–8`, `ED Fig. 1–2`)**: Promoted the 3D+2D mass-conserving temporal architecture plate directly into Main Text as **`Figure 1`**, elevated the `10,000 ha` registry credit-retention and MRV Pareto frontier to **`Figure 2`**, paired spatial error covariance (`646 vs 295 km`, `270×` false precision) as **`Figure 3`**, continental L2-SP onboarding budgets and extreme-mortality buffer risk as **`Figure 4`**, and global hidden turnover, stock-differencing collapse, disturbance lags, and FLUXNET/Hubau corroboration as **`Figures 5–8`** (retaining `Extended Data Figures 1–2` in Supplementary Information with zero duplicate plates).
- **Unified Times New Roman `159.20 mm` figure suite**: All 10 locked publication PDFs and 600-DPI RGB PNGs updated to unified Times New Roman TrueType typography (`9` pure-vector figures + `Figure 1` embedding 7 authentic `0.5°` Eastern North America spatial thumbnails).

## Key Audited Findings
- **Registry credit retention & low-cost MRV Pareto knee (`Fig. 2`, 5-yr cycle at `10,000 ha`)**: Under published covariance-aware deduction formulas (`ART TREES v2.0 §8`, `Verra VM0047 v1.1 §8.5`), two-date stock differencing retains **`0.0%`** under Verra VM0047 (`60.4%` ART TREES), whereas coupled temporal modeling unlocks **`50.5%`** (Verra) and **`81.0%`** (ART TREES) at **`USD 0.10 ha⁻¹ yr⁻¹`** (`85.0%` certainty), rising to `60.0%` / `84.1%` with 20 local calibration plots (`USD 1.30 ha⁻¹ yr⁻¹`). By contrast, naive independent-plot formulas falsely inflate retention above `99%` even for failed baselines.
- **Spatial aggregation & `270×` covariance-aware uncertainty gap (`Fig. 3`, `3.67 million` landscape pairs)**: Net `R²` climbs from `0.24` at plot scale (`~0.1 ha`) to `0.84` at `2.0°` (`0.15 → 0.65` in Eastern North America; `0.72 → 0.95` in Central & Northern Europe), yet Haversine semivariograms show mortality errors remain correlated across **`646 km`** versus **`295 km`** for growth, understating naive jurisdictional uncertainty **`270×`** at `100,000 ha`.
- **Continental onboarding budgets & extreme-mortality buffer risk (`Fig. 4`)**: Zero-shot cross-continent transfer collapses (`R² = -0.036`; Eurasia `-0.204`), ruling out zero-shot continental eligibility; pretrained L2-SP adaptation on `50` target `2°` blocks recovers **`92.7%`** of multi-continent skill in Eurasia (`k = 4` in Oceania). Spread-adaptive split-conformal bounds preserve `89.7–90.1%` marginal coverage yet cover only `45.9–52.2%` of extreme top-10% mortality pulses even at `1.0°–2.0°`, proving why dedicated carbon buffer pools must price extreme mortality tails.
- **Global hidden turnover & stock-differencing collapse (`Figs. 5–6`, `476,326` clean intervals; `17,264` landscape-years)**: Enforcing exact balance (`Net = P − M`) at `λ = 0.25` cuts net MAE by **`40–52%`** (`1.549`, `1.900`, `2.084 Mg ha⁻¹ yr⁻¹`) over differencing (`R² = -0.191` to `-2.173`), wins on **`78.5%`** of `2,848` global `0.5°` landscapes, and isolates `393` hidden-turnover hotspots under near-zero net balance (`AUROC = 0.913` spatial, `0.910` forward, `0.868` double holdout).
- **Delayed disturbance lags & independent external corroboration (`Figs. 7–8`, `ED Fig. 1`)**: Controlled impulse shocks recover `1–5`-year mortality waves after canopy loss and delayed `3–8`-year peaks after fire or hot drought. Independent audits across **`151` eddy-covariance towers** (`120` multi-year) and **`514` pantropical plots** (`Hubau et al. 2020`) corroborate regional sink regimes, growth anomalies, and `>92%` hidden Amazonian turnover, while `134` matched NEON timely 1-m repeat-ALS pairs (`R² = +0.234` vs `-0.025` satellite hurdle) and `972` omit-2022 checks bound satellite eligibility strictly to landscape scales (`0.1°–2.0°`).

![Figure 5 — Global coupled biomass fluxes, hidden turnover, and spatial error reduction](figures/Fig5.png)

## Repository Layout
- `figures/` — Locked `159.20 mm` Times New Roman publication PDFs and 600-DPI RGB PNGs for `Fig. 1–8` and `Extended Data Fig. 1–2` (`9` pure-vector figures + `Fig. 1` architecture plate with 7 authentic `0.5°` spatial forcing/flux thumbnails), plus `LOCKED_FIGURES_AUDIT.json`.
- `results/` — Frozen audited CSV and JSON tables across Stage 0, Phase 1/1b/1c, Phase 2 multiscale geostatistics & MRV Pareto, Track B external validation, and `audit_v1_2/` methodological sensitivity archives.
- `scripts/pipeline/` — End-to-end GEE extraction, coupled GPU training (`XGBoost`, `Fourier ResNet`, `16-yr Causal TCN`), external FLUXNET/Hubau audits, multiscale covariance scaling, MRV Pareto evaluation, and `10_run_v1_2_methodological_sensitivity.py`.
- `scripts/figures/` — Publication Matplotlib figure generation and PyMuPDF figure-hygiene audit scripts.
- `verify_replication_package.py` & `SHA256SUMS.json` — Offline cryptographic digest and numerical parity verifier.

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Xishuangbanna 666303, China; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation, Menglun 666303, China; University of Chinese Academy of Sciences, Beijing 100049, China.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code and verification scripts are released under the **MIT License** (`LICENSE`); author-created figures, tables, and documentation are licensed under **CC BY 4.0**.
