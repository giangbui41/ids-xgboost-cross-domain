# Cross-Domain Intrusion Detection with XGBoost and Few IoT Labels
## Project Summary for Professor Presentation

*All numbers below come from the Colab runs in `results_colab/` (3 seeds: 42, 43, 44) and from `scripts/analyze_predictions.py` (2026-12-08). They are descriptive: three seeds are too few for significance tests (see `docs/ANALYSIS_PLAN.md`).*

---

## 1. Research question

With only a handful of labeled IoT flows (K benign + K attack), does adding labeled enterprise traffic (CIC-IDS2017 / CIC-IDS2018) help XGBoost detect attacks on IoT traffic (CICIoT2023)? And if it helps, is the gain in **ranking** (separating benign from attack) or only in the **operating point** (where the decision threshold lands)?

- Source and target use different feature extractors (CICFlowMeter vs. the CICIoT2023 extractor); only **7 candidate feature pairs** are mapped by name.
- The IoT DEV set is **97.65% attack**; benign traffic is the minority.

---

## 2. The seven mapped features (`config/feature_mapping.json`)

| Canonical name | CIC-IDS2017 | CIC-IDS2018 | CICIoT2023 |
|---|---|---|---|
| `flow_packets_per_second` | `Flow_Packets/s` | `Flow Pkts/s` | `Rate` |
| `forward_packets_per_second` | `Fwd_Packets/s` | `Fwd Pkts/s` | `Srate` |
| `backward_packets_per_second` | `Bwd_Packets/s` | `Bwd Pkts/s` | `Drate` |
| `packet_length_min` | `Min_Packet_Length` | `Pkt Len Min` | `Min` |
| `packet_length_mean` | `Packet_Length_Mean` | `Pkt Len Mean` | `AVG` |
| `packet_length_max` | `Max_Packet_Length` | `Pkt Len Max` | `Max` |
| `packet_length_std` | `Packet_Length_Std` | `Pkt Len Std` | `Std` |

**Audit finding: the mapping is semantically weak.**
- IoT packet lengths are full frame sizes (minimum 42 B for UDP, 54 B for TCP); CIC lengths are payload only (median 0 B in 2018). The four length features differ by a header offset.
- `Drate` is 0 in every IoT row checked; `Rate` and `Srate` have identical quantiles. In practice the target sees about 5 distinct features.
- Other candidates (`Number`, `Weight`, `IAT`, `Header_Length`, `flow_duration`) are constant, artefactual or defined differently in CICIoT2023, so they were not added.

This explains the zero-shot failure in E3 (below).

---

## 3. Protocol

- **IoT DEV split per seed:** stratified 60% adaptation pool / 40% holdout. All methods, sources and budgets of a seed share the same holdout.
- **Label budget:** K benign + K attack from the pool (K = 10, 50, 200), nested across K. `source_only` uses no IoT labels.
- **Threshold:** fixed at 0.5 in the main configs; never tuned on holdout labels.
- **Cost:** FP = 100, FN = 1. This ratio is an assumption of the study, not a measured operational cost.
- **SUPPLEMENTARY set** (`ciciot2023_supplementary_test.csv`): never read by E0–E6/E8. Used once by E7 after locking the configuration with code/data hashes. It was examined in a previous project, so E7 is **supplementary evidence, not an independent holdout**.
- **Provenance:** every run is an immutable snapshot with SHA-256 of inputs, code, config, CSVs and predictions; `results/current/<stage>.csv` can be rolled back.
- **Known limitation:** splits are by row, not by device/session/time; flows of one attack session can appear in both pool and holdout.

---

## 4. Stages (E0–E8)

| Stage | Purpose |
|---|---|
| E0 | Data audit: mapped features and label prevalence |
| E1 | In-domain baselines (2017, 2018, IoT DEV) with LR, RF, XGBoost |
| E2 | Related-domain transfer 2017 → 2018 and 2018 → 2017 |
| E3 | Zero-shot 2017 → IoT and 2018 → IoT |
| **E4** | **Main study:** K labels per class; `source_only`, `target_only`, `pooled`, `weighted`, `weighted_adaptive`, `self_training`, `weighted_calibrated` |
| E5 | Sensitivity to the IoT weight α in `weighted` (2018, K = 50) |
| E6 | Measurement-drift stress test: rate/length features × (1 ± ε) (not an adversarial attack) |
| E7 | One locked evaluation on IoT SUPPLEMENTARY (legacy methods only) |
| E8 | Ablations: feature engineering, adaptive weighting, self-training, shallower XGBoost; optional DANN hybrid |

Methods:
- `weighted`: class balance within each domain, then the IoT labels receive a fixed share α = 0.5 of the total weight.
- `weighted_adaptive`: also reweights source rows by a target-budget uncertainty heuristic (or a logistic domain-discriminator density ratio in E8).
- `self_training`: adds confident pseudo-labels from the unlabeled adaptation pool (not from the holdout).
- `weighted_calibrated`: reserves ⌈0.3·K⌉ labels per class for sigmoid calibration.

---

## 5. Results

### 5.1 Context (E1–E3, XGBoost, mean of 3 seeds)

| Scenario | Macro-F1 | AUROC | Reading |
|---|---:|---:|---|
| E1 in-domain 2017 / 2018 / IoT | 0.999 / 0.882 / 0.964 | 1.000 / 0.986 / 1.000 | Each domain is learnable with its own labels |
| E2 2017 → 2018 / 2018 → 2017 | 0.188 / 0.478 | 0.693 / 0.551 | Even related CIC datasets transfer poorly |
| E3 2017 → IoT / 2018 → IoT | 0.026 / 0.363 | 0.623 / **0.258** | Zero-shot fails; 2018 → IoT ranking is *inverted* |

### 5.2 Main study E4 (source 2018; expected cost per 1,000 flows at 97.65% attack prevalence, FP:FN = 100:1)

"Oracle" is the cost at the best threshold chosen *with holdout labels*. It is a diagnostic of ranking quality, not a result any method can achieve. The best constant policy (flag everything) costs 976.5.

| K | Method | AUROC | FPR @0.5 | Cost @0.5 | Cost @oracle |
|---:|---|---:|---:|---:|---:|
| 10 | `target_only` | 0.929 | 19.7% | 562.2 | 232.8 |
| 10 | `weighted` | 0.953 | 2.7% | **248.2** | 239.5 |
| 50 | `target_only` | 0.975 | 3.7% | 164.4 | 113.2 |
| 50 | `weighted` | 0.983 | 1.0% | **114.9** | 111.1 |
| 200 | `target_only` | 0.988 | 2.5% | 100.5 | 72.7 |
| 200 | `weighted` | 0.988 | 1.3% | **76.0** | 69.6 |

With source 2017, `weighted` costs 335.9 / 133.1 / 86.5 at K = 10 / 50 / 200 (oracle 250.0 / 117.0 / 78.3).

**Main finding: the source data mainly moves the operating point.**
- At the fixed 0.5 threshold, `weighted` cuts cost versus `target_only` by 24–56% with source 2018 and 14–40% with source 2017, mostly by cutting false alarms.
- At the oracle threshold the two are within 8% at every K; with source 2017 `target_only` is slightly better at every K. Twenty IoT labels already rank almost as well as twenty labels plus a full source dataset.
- The sign of the "benefit" depends on the deployment assumptions. At the same prevalence but FP:FN = 1:1, `weighted` is *worse* than `target_only` at 0.5 (+81 per 1,000 flows at K = 10), and neither beats flagging everything (23.5).

**Other E4/E8 observations**
- `pooled` (no domain balancing) is much worse: 778.9 at K = 10 with source 2018, because the source dominates.
- `self_training` and `weighted_adaptive` track `weighted` closely, with no consistent gain.
- A shallower `target_only` (E8: depth 3, 200 trees) beats the default (depth 6, 500 trees): 500.8 vs. 562.2 at K = 10. The default baseline is over-fitted at small K, so baselines need tuning before claiming a gain.
- Engineered features gave mixed results in E8. They were better for source 2017 at K = 10 (216.2 vs. 371.8, only 2 seeds available) and worse or equal elsewhere (for example 380.8 vs. 279.1 for 2018 at K = 10).
- 13 of 246 Colab runs (1 in E4, 12 in E8) lack `predictions.npz` in the local copy of `results_colab/`; the analysis skips them and lists them in `analysis_manifest.json`.

### 5.3 E5 – E7

- **E5 (2018, K = 50):** cost decreases as the IoT share α grows (16,117 → 13,833 total cost for α = 0.10 → 0.75). Source data helps less as it gets more weight.
- **E6 (2018, K = 50):** `weighted` is more fragile to measurement drift than `target_only`. Macro-F1 falls 0.648 → 0.184 for +20% drift, versus 0.671 → 0.457.
- **E7 (SUPPLEMENTARY, one run, seed 42, 2018, `weighted`, K = 50):** Macro-F1 0.647, AUROC 0.981, FPR 0.9%, FNR 9.1%. This is a single seed on a non-independent set, so it is supplementary only.

---

## 6. Contribution (as currently supported)

1. **A reproducible few-label cross-domain IDS protocol**: nested label budgets, shared holdouts, cost-based reporting, hashed snapshots and a locked one-shot evaluation.
2. **An audit of name-based feature mapping** between CICFlowMeter and CICIoT2023: payload vs. frame length, dead and duplicate features. This explains zero-shot failure.
3. **A decomposition of transfer gain into ranking and operating point**, showing that the apparent benefit of enterprise data at a fixed threshold is mostly an operating-point effect.

Not claimed: a new adaptation algorithm. The adaptation methods used are standard and none improved consistently on `weighted`.

---

## 7. Next steps (before the final report)

- 10 seeds and K = 5/10/20/50/100/200, with paired Wilcoxon tests and Holm correction (pre-registered in `docs/ANALYSIS_PLAN.md`).
- Fair baselines: a small-K-tuned `target_only` and XGBoost fine-tuning (source model, then boosting on IoT labels).
- A threshold policy that uses only the label budget: estimate the IoT attack prevalence from unlabeled flows, then set the Bayes threshold for the chosen costs.
- Longer term: re-extract all datasets from PCAP with one extractor, and split by device and time.

---

## 8. How to run

```powershell
python -m pip install -e ".[test]"
python -m pytest -q

python scripts/E0_data_audit.py --data-dir data/processed
python scripts/E4_fewshot.py --data-dir data/processed            # likewise E1–E6, E8
python -m ids_xgb.pipeline list                                    # run registry

# Post-hoc analysis of saved predictions (no training)
python scripts/analyze_predictions.py --run results_colab/runs/<E4-run> --run results_colab/runs/<E8-run> `
    --baseline E4:target_only --out results/analysis/<name>

# E7 only after locking the configuration
python -m ids_xgb.pipeline lock-final --config config/E7_final_evaluation_locked.json --data-dir data/processed --reason "..."
python scripts/E7_final.py --config config/E7_final_evaluation_locked.json --data-dir data/processed
```

---

## 9. Key files

- `config/feature_mapping.json`: the 7 candidate mappings
- `src/ids_xgb/pipeline.py`: stage orchestration, hashing, registry, E7 lock
- `src/ids_xgb/fewshot.py`: split and nested label budgets
- `src/ids_xgb/improvements.py`: shared E4/E8 runner
- `src/ids_xgb/analysis.py`: ranking vs. operating-point analysis
- `docs/ANALYSIS_PLAN.md`: pre-registered analysis plan

*Updated 2026-12-08.*
