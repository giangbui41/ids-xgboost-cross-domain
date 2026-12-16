# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research codebase (v0.4.0, Python package `ids_xgb` in `src/`) asking: with very few labeled IoT flows, does combining CIC-IDS2017/2018 source data with those labels help XGBoost detect attacks on CICIoT2023? Experiments are numbered stages E0–E8. README and `docs/` are written in Vietnamese; keep user-facing docs in Vietnamese when editing them. `docs/ANALYSIS_PLAN.md` is the pre-registered analysis plan: change it only with an entry in its change log.

## Commands (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"      # add ".[hybrid]" for torch/DANN (E8 hybrid only)

.\.venv\Scripts\python.exe -m pytest -q                       # ~50s; uses synthetic data in tmp dirs, never real data
.\.venv\Scripts\python.exe -m pytest tests/test_protocol.py::test_prepare_iot_creates_disjoint_split -q

# Run a stage (each script = `python -m ids_xgb.pipeline run --stage EN`, default config config/EN_*.json)
.\.venv\Scripts\python.exe scripts/E4_fewshot.py --config config/E4_fewshot_smoke.json --data-dir data/processed
.\.venv\Scripts\python.exe scripts/E8_improvements.py --config config/E8_smoke.json --data-dir data/processed

.\.venv\Scripts\python.exe -m ids_xgb.pipeline list                                   # registry of runs
.\.venv\Scripts\python.exe -m ids_xgb.pipeline rollback --stage E4 --run-id <run-id>  # repoint results/current/E4.csv
.\.venv\Scripts\python.exe -m ids_xgb.validate_mapping                                # check feature-mapping distributions

# Post-hoc analysis of saved predictions (no training); --out must be a new directory
.\.venv\Scripts\python.exe scripts/analyze_predictions.py --run results_colab/runs/<E4-run> --run results_colab/runs/<E8-run> --baseline E4:target_only --out results/analysis/<name>
```

Skipped tests are the torch-dependent hybrid tests. Full E1–E6/E8 configs run seeds 42/43/44 and take many minutes; use `*_smoke.json` configs for integration checks. There is no linter configured.

## Architecture

- **`pipeline.py`** is the orchestrator. `run_stage` validates config, SHA-256-hashes the actual inputs + all source code, runs `_produce` in a `results/runs/.running_<stage>_*` temp dir, re-hashes inputs/code (aborts if anything changed mid-run), writes `summary.csv`, `aggregate.csv`, `manifest.json`, then atomically renames to `results/runs/<run-id>/` and updates `results/registry.json` + `results/current/<stage>.csv` under `.registry.lock`. Snapshots are immutable; never overwrite them.
- **`_produce` dispatch** — the important branching:
  - E0 → `cli.audit`; E1–E3 → `matrix.run_one` over `SCENARIOS`.
  - E4 **with** a `feature_engineering` key in config → `fewshot.run_fewshot_improvements` → the shared `improvements.run_improvements` runner (same runner as E8). E4 configs **without** that key, plus E5/E6, use the legacy `fewshot.evaluate_fewshot` path. The two protocols must not be mixed in one experiment/table.
  - E7 → legacy `fit_fewshot` + evaluation on IoT SUPPLEMENTARY (only the four original methods / raw features).
- **`fewshot.prepare_fewshot`** builds the per-seed split: stratified IoT DEV → 60% adaptation pool / 40% holdout; `target_sample(k)` picks K benign + K attack, nested across budgets (small-K samples ⊂ large-K). All methods/sources/budgets for one seed share the same holdout.
- **`data.py`** loads only the mapped columns via `config/feature_mapping.json` (7 candidate CICFlowMeter↔CICIoT2023 mappings, grouped e.g. `seven`, `without_backward`, `length_only`), renames to canonical names, `Label` 0=benign / >0=attack. Data file names live in `matrix.DATA_FILES`.
- Improvement modules used by the shared runner: `features.FeatureEngineer`, `adaptation` (adaptive source weights, `self_train`, entropy TTA), `calibration` (sigmoid on prefit), `explanations` (native XGBoost TreeSHAP → CSV/HTML, no `shap` dependency), `hybrid` (optional DANN, torch), `experiment.metrics*` (cost `100·FP + FN` by default).
- **`analysis.py`** reads `predictions.npz` + `summary.csv` of improved-runner snapshots (verifying manifest hashes; legacy runs have no predictions), computes ranking vs. operating-point metrics (cost at the run's threshold, oracle cost, FNR@FPR) over a prevalence × FP:FN grid, and pairs methods by seed against a baseline only on identical holdout rows and the same evaluation role. Oracle/known-prevalence costs are diagnostics, never method results. Adding any `src/ids_xgb/*.py` changes the code hash recorded in manifests.
- `cli.py` (`ids-xgb` entry point) holds older/standalone commands: `prepare-source`, `prepare-iot` (creates a *new* DEV/SUPPLEMENTARY split, optional `--deduplicate`), `audit`, `train`, `freeze`, `evaluate-final`, etc.

## Data and protocol invariants (do not break)

- Inputs in `data/processed/` (gitignored, not shipped): `cicids2017_balanced_77feats.csv`, `cleaned_data_sampled.csv`, `ciciot2023_dev.csv`, and `ciciot2023_supplementary_test.csv` (formerly `ciciot2023_final_test.csv`; the code expects the new name).
- **E0–E6 and E8 must never read the SUPPLEMENTARY file.** It is not an independent holdout (it was studied in a prior project); call it SUPPLEMENTARY, never "final holdout".
- **E7** refuses `UNSET` config values and requires `pipeline lock-final --config ... --reason ...` first (writes `.lock.json` with code/data hashes). Each attempt writes a `.final_evaluation_<sha256>.json` marker next to the data that blocks re-evaluation; do not delete these markers or edit `config/E7_final_evaluation.json`. E7 does not support improved E4/E8 models.
- Never use holdout labels to choose thresholds, alpha, calibration, or hyperparameters. Main configs use fixed threshold 0.5; cost-based thresholds come only from budget validation labels.
- Methods using holdout features (TTA, `tta != "none"`) are tagged `transductive_holdout` and must only be compared with other transductive variants. Plain `self_training` uses only the unlabeled adaptation pool (`independent_holdout`).
- `weighted_calibrated` reserves `ceil(0.3·K)` of the 2K labels for calibration — same label budget, fewer training labels.
- Median imputation is fit on source train only (or target train labels for `target_only`).
- Don't edit a config after running it and treat results as the same experiment; copy it to a new file. Report unfavorable results (e.g. `target_only` beating `weighted`) honestly.
- `pyproject.toml` version and `ids_xgb.__version__` must stay in sync.
