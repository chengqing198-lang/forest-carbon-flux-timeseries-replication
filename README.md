# Mass-conserving temporal modeling exposes hidden forest carbon turnover and delayed mortality

| Mass-Conserving Temporal Flux Architecture (`Extended Data Fig. 3`) | Flux MRV Cost–Certainty Pareto Frontier (`Figure 7`) |
| :---: | :---: |
| ![Mass-conserving temporal flux architecture](figures/ED_Fig3.png) | ![Flux MRV cost-certainty Pareto frontier](figures/Fig7.png) |

*Left (`Extended Data Fig. 3`): Coordinate-free mass-conserving temporal flux architecture (`Causal TCN`, `Fourier ResNet`, and `Vector GBDT` fused via `⅓Σ`) enforcing `P ≥ 0`, `M ≥ 0`, `Net = P − M`, and `Turnover = P + M` at `λ = 0.25`. Right (`Figure 7`): Annualized monitoring cost vs. landscape flux certainty (`85.0%` at `USD 0.10 ha⁻¹ yr⁻¹`) and ART TREES v2.0 / Verra VM0047 creditable removals.*

Reproducible coordinate-free, mass-conserving temporal modeling pipelines (coupled multi-output gradient-boosted trees, Fourier ResNet, and 16-year causal TCN), six-tier spatial aggregation and residual semivariogram scripts, dated AlphaEarth and NEON matched-support sensitivity audits, flux MRV cost–certainty Pareto frontier calculations (`ART TREES v2.0` and `Verra VM0047 v1.1`), audited summary tables, and `159.20 mm` publication figures for:

> **Wang, C.** (2026). *Mass-conserving temporal modeling exposes hidden forest carbon turnover and delayed mortality*. Zenodo Preprint, version 1.2.1. https://doi.org/10.5281/zenodo.24918996 (Concept DOI: https://doi.org/10.5281/zenodo.24891501)

Companion static biomass study:
> **Wang, C.** (2026). *Physics-factorized carbon distillation and the appropriate-technology Pareto frontier for forest carbon monitoring*. Zenodo Preprint, version 1.2.1. https://doi.org/10.5281/zenodo.24920374 (Concept DOI: https://doi.org/10.5281/zenodo.24837438)

## Key Audited Findings
- **Mass-conserving temporal coupling eliminates stock-differencing collapse (`476,326` clean intervals; `474,221` forcing-matched; `366,710` aggregated into `17,264` landscape-years across `2,848` `0.5°` landscapes)**: Static biomass mapping reaches `R² = 0.658`, yet two-date stock differencing collapses under spatial (`R² = -0.191`), forward `≥ 2017` (`-1.968`), double-holdout (`-2.173`), and cross-continent (`-1.015`) tests. Enforcing exact balance (`Net = P - M`) at the interior Pareto optimum (`λ = 0.25`) cuts net MAE by `40–52%` (`1.549`, `1.900`, `2.084 Mg ha⁻¹ yr⁻¹`) and outperforms stock differencing on **`78.5%`** of global forested landscapes (median gain `+0.62 Mg ha⁻¹ yr⁻¹`).
- **Hidden demographic turnover exposed (`393` high-turnover near-zero-net landscapes)**: Under near-zero net balance (`|Net| ≤ 1.0 Mg ha⁻¹ yr⁻¹`), the coupled temporal ensemble separates high-turnover from low-turnover landscapes at **`AUROC = 0.913`** (`2°` spatial CV), **`0.910`** (forward `≥ 2017`), and **`0.868`** (double holdout).
- **Spatial aggregation & `270×` covariance-aware uncertainty gap (`3.67 million` landscape pairs)**: Net `R²` climbs from `0.24` at plot scale to `0.84` at `2.0°` (`0.15 → 0.65` in Eastern North America; `0.72 → 0.95` in Central & Northern Europe). Yet empirical Haversine semivariograms reveal mortality errors remain spatially correlated across **`646 km`**—more than twice the **`295 km`** range of growth errors—so ignoring spatial covariance understates jurisdictional uncertainty **`270×`** at `100,000 ha`.
- **Delayed disturbance memory & independent cross-network validation**: Controlled impulse-response tests on the 16-year causal TCN uncover `1–5`-year mortality waves after canopy loss and delayed mortality peaks `3–8` years after wildfire or hot drought. Zero-shot audits against **`151` eddy-covariance towers** (`1,143` site-years) and **`514` pantropical permanent plots** (`Hubau et al. 2020`) corroborate regional sink regimes, within-site growth anomalies, and hidden Amazonian turnover exceeding `92%`.
- **Methodological sensitivity audits (`results/audit_v1_2/`)**: Dated 2017/2021 AlphaEarth spatial ablations (`n = 1,076` eligible landscape-years; excluding 104 closing-2022 outcomes `n = 972` reverses the gain: Poisson `R² 0.092 → 0.068`, L2 `0.106 → 0.105`), NEON 2021–22 embedding increment removal (`R² -0.044 → -0.035`), and exact common-support NEON evaluation across `134` timely 1-m repeat-ALS pairs (satellite hurdle `R² = -0.025` vs repeat ALS `+0.234`).
- **Flux MRV Cost–Certainty Pareto Frontier (`Fig. 7`, 5-yr cycle at `10,000 ha`)**: Coupled temporal modeling establishes a sharp low-cost frontier knee at **`USD 0.10 ha⁻¹ yr⁻¹`** (**`85.0%`** landscape flux certainty; **`81.0%`** creditable under `ART TREES v2.0`, **`50.5%`** under `Verra VM0047 v1.1`), strictly dominating two-date stock differencing (`68.6%` certainty, `0.0%` Verra eligibility) and reaching `87.4%` certainty (`60.0%` Verra) with 20 local calibration plots (`USD 1.30 ha⁻¹ yr⁻¹`).

![Figure 1 — Global coupled biomass fluxes, hidden turnover, and spatial error reduction](figures/Fig1.png)

## Repository Layout
- `figures/` — Locked `159.20 mm` publication PDFs and 600-DPI RGB PNGs for `Fig. 1–7` and `Extended Data Fig. 1–3` (pure vector on `Fig. 1–7` and `ED Fig. 1–2`; 7 authentic `0.5°` spatial forcing/flux thumbnails in `ED Fig. 3`), plus `LOCKED_FIGURES_AUDIT.json`.
- `results/` — Frozen audited CSV and JSON tables across Stage 0, Phase 1/1b/1c, Phase 2 multiscale geostatistics & MRV Pareto, Track B external validation, and `audit_v1_2/` methodological sensitivity archives.
- `scripts/pipeline/` — End-to-end GEE extraction, coupled GPU training (`XGBoost`, `Fourier ResNet`, `16-yr Causal TCN`), external FLUXNET/Hubau audits, multiscale covariance scaling, MRV Pareto evaluation, and `10_run_v1_2_methodological_sensitivity.py`.
- `scripts/figures/` — Publication Matplotlib figure generation (`make_ed_fig3_architecture.py` + `map_tiles.py` for 3D+2D architecture synthesis) and PyMuPDF figure-hygiene audit scripts.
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
