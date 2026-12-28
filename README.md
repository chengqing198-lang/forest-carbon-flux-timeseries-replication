
# Spatial dependence in forest biomass flux errors and its implications for uncertainty deductions

Paper 11 · Chenchen Wang · Release 1.6.0 · 2026-12-28

This archive supports offline verification of held-out forest biomass flux estimates, spatial covariance and uncertainty deductions. Release 1.6.0 adds a three-seed P4 benchmark of five training schemes across seven sample-covered eco-climatic zones and a California forest offset buffer stress test.

## Verify the archive

From the extracted repository, in a Python environment with `requirements.txt` installed, run

```sh
python -B verify_replication_package.py
python -B -m pytest -q -p no:cacheprovider
```

The verifier checks the complete SHA-256 manifest, the six original holdouts and the P4 extension. The tests recompute key P4 estimates from held-out rows and check the archived summaries, fold support, label-flip audit and CARB outcomes.

## Data and scripts

- `results/v1_4_0/` holds the original fold assignments, six out-of-fold prediction archives, training receipt and derived results for the spatial covariance, calibration and deduction analyses. The original analysis and figure scripts are in `scripts/pipeline/` and `scripts/figures/`.
- `results/v1_6_0/` holds P4 out-of-fold predictions for regional 2°, size-matched 5° and 5° with at least 500 km separation. It also includes fit logs, fold support, zone and cell summaries, matched-support decomposition and the frozen 2019 CARB portfolio stress-test results.
- `scripts/v1_6_0/` holds the training, summarization and Figure 2 rendering programs. For a P4-only summary from the public predictions, run `python -B scripts/v1_6_0/summarize_p11_v1_6_p4_cloud.py --summary-dir p4_recomputed`. The archived summary tables also include base-arm results. Regenerating those rows requires the matching base-arm predictions. Model fitting requires the two derived GFB3 input parquets, PyTorch and XGBoost. Rendering Figure 2 requires Times New Roman, PyProj, Shapely and Natural Earth 1:110m land polygons supplied with `--land-geojson`.

## Figure filenames

Each stem under `figures/` is available as PDF and PNG.

| Manuscript figure | File stem |
| --- | --- |
| Figure 1 | `Fig1_Sampling_Map_and_Architecture` |
| Figure 2 | `Fig2_Realm_Stratification_Map_and_Stats` |
| Figure 3 | `Fig2` |
| Figure 4 | `Fig3` |
| Figure 5 | `Fig4` |
| Figure 6 | `Fig5` |
| Figure 7 | `Fig6` |
| Figure 8 | `Fig8` |
| Extended Data Figure 1 | `ED_Fig1` |
| Extended Data Figure 2 | `ED_Fig2` |
| Supplementary Figure S1 | `Fig7` |

## Citation and licensing

Cite the software Concept DOI [10.5281/zenodo.24898174](https://doi.org/10.5281/zenodo.24898174) and the preprint Concept DOI [10.5281/zenodo.24891501](https://doi.org/10.5281/zenodo.24891501). Author ORCID [0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861).

Code and tests are MIT. Original derived data and figures are CC BY 4.0. See `DATA_SOURCES.md` for third-party attribution and terms.

