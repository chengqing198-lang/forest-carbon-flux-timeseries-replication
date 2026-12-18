# Spatial dependence in forest biomass flux errors and its implications for uncertainty deductions

Chenchen Wang · Release 1.4.0

The archive contains all six held-out prediction sets, their fold assignments, the original training receipt and the analysis inputs. The default analysis runs on CPU. From the extracted repository, in an environment with the packages in requirements.txt, run

```
python -B verify_replication_package.py
python -B -m pytest -q -p no:cacheprovider
python -B scripts/pipeline/run_v1_4_0_downstream_recompute.py
python -B scripts/figures/plates.py
```

Verify the unmodified download first. The last two commands regenerate outputs in place. PDF creation timestamps and numerical libraries can change file digests. Figure generation requires Times New Roman. All paths are resolved relative to the scripts.

## Inputs and reconstruction

Files in results/v1_4_0 are identified by the release manifest. FULL_RECEIPT.json records the original training environment, 342 model archives and hashes of the original exports. The original code hash predates documentation cleanup and the optional tree-library import. The release manifest authenticates the distributed source. Training is separate from prediction analysis. The training receipt includes a hash for an interval-level file replaced in this distribution by block sufficient statistics.

The six NPZ files include aligned predictions, outcomes and panel keys. The first two dimensions of interest are observation and target. Targets are gain, mortality, net and turnover. B1 and B2 contain only net. Protocol aliases regional, forward, double, control, buffer and LOCO identify 2° spatial, post-2016 closure, joint holdout, size-matched 5°, 500 km exclusion and withheld continent. Rows labelled buffer_remote_cal apply the same distance restriction to calibration outcomes.

For independent input reconstruction, supply the original two derived GFB3 Parquets and the original training outputs to the downstream script with --data DATA_DIR --bundle BUNDLE_DIR. It validates the original SHA-256 digests, rebuilds inventory.json and signals.csv and reduces the 474,221-row ladder to ladder_blocks.csv. The two file names are recorded under config.data_sha256. The optional disturbance.py DATA_DIR command rebuilds pulse.parquet using PyTorch on CPU. That separate sequence experiment uses 32 channels. Its block sums allow recomputing clustered standard errors without fitting a network. The unified training program documents its own training options and requires PyTorch and XGBoost. The original run used PyTorch 2.14.1 and XGBoost 3.4.1. Raw inputs and training weights are outside this archive.

## Table and figure guide

* metrics, paired, auroc and strict_post2016_start contain net comparisons and intervals. The metric file also includes each available component. Binned and window-specific analyses use scales and windows.
* variograms and ranges include pair counts and bootstrap fits. The area calculation combines plot reference error with P4 block means and within-block variation. The reported ratio is conditional on that model. deductions and mrv_pareto_v1_4_0 describe sensitivity scenarios. The costs and multipliers are assumptions. Only the first six designs have held-out errors.
* coverage, block_map, reserve and exposure use disjoint calibration and evaluation blocks. The trigger reads contemporaneous signals with validity masks, predictions and architecture spread. The high-mortality label is used only for evaluation. The exposure charge is varied separately from the triggered share.
* map and hotspots distinguish the prediction-only rule from selection on observed net magnitude. Natural Earth public-domain outlines are simplified in land.json. Seven illustrative eastern North America image tiles accompany the network schematic.
* tower contains centred exchange and archived woody estimates. fluxnet resamples towers. hubau, selva, neon, adapt, drivers and sweep are separate benchmark tables. The sweep is a single-seed historical comparison. No model in these tables substitutes for the six current test sets.

See DATA_SOURCES.md for attribution. Code is released under MIT. Original derived data and figures use CC BY 4.0. Third-party source materials retain their respective terms.
