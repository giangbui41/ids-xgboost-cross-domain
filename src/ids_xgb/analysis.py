"""Post-hoc analysis of saved holdout predictions; never trains or reads raw data.

Implements docs/ANALYSIS_PLAN.md: ranking vs. operating-point decomposition,
FNR at fixed FPR, and expected cost under alternative deployment prevalences
and FP:FN cost ratios. Oracle and known-prevalence Bayes thresholds use holdout
information and are diagnostics only, never results of a method.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import sha256

MAIN_SCENARIO = (0.9765, 100.0)
DEFAULT_PREVALENCES = (0.10, 0.50, 0.90, 0.9765)
DEFAULT_COST_RATIOS = (1.0, 10.0, 100.0)
FPR_LIMITS = (0.001, 0.01)
SCALE = 1000.0  # report expected cost per 1,000 flows


@dataclass
class Record:
    label: str          # "<run label>:<variant>", e.g. "E4:weighted"
    run_label: str
    run_id: str
    variant: str
    method: str
    source: str
    seed: int
    k: int
    role: str
    threshold: float
    y: np.ndarray
    score: np.ndarray
    rows_sha: str


def load_run(run_dir: Path, label: str | None = None, *, verify: bool = True,
             skipped: list | None = None) -> list[Record]:
    """Load the predictions of an improved-runner (E4 with feature_engineering, E8) snapshot.

    Metadata come from summary.csv; each ``predictions.npz`` and summary.csv must
    match the SHA-256 in manifest.json when ``verify``. Rows whose prediction file
    is absent (e.g. an incomplete copy) are appended to ``skipped``, never guessed.
    """
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest.get("artifact_sha256", {})
    if verify and manifest.get("summary_sha256") != sha256(run_dir / "summary.csv"):
        raise ValueError(f"{run_dir}: summary.csv does not match manifest.json")
    summary = pd.read_csv(run_dir / "summary.csv", dtype={"source": str})
    if "variant" not in summary:
        raise ValueError(f"{run_dir}: legacy run without variants/predictions")
    label = label or manifest["stage"]
    records = []
    for meta in summary.to_dict("records"):
        name = f"{meta['variant']}_{meta['source']}_s{meta['seed']}_k{meta['k_per_class']}"
        path = run_dir / name / "predictions.npz"
        if not path.is_file():
            if skipped is not None:
                skipped.append({"run": str(run_dir), "label": label, "seed": int(meta["seed"]),
                                "missing": f"{name}/predictions.npz"})
            continue
        # Manifests written on Windows use backslashes in artifact keys.
        recorded = hashes.get(f"{name}/predictions.npz", hashes.get(f"{name}\\predictions.npz"))
        if verify and recorded != sha256(path):
            raise ValueError(f"{path}: SHA-256 does not match manifest.json")
        with np.load(path) as z:
            y, score, rows = z["y"].astype(np.int8), z["score"].astype(float), z["row_id"]
        records.append(Record(
            label=f"{label}:{meta['variant']}", run_label=label, run_id=manifest["run_id"],
            variant=meta["variant"], method=meta["method"], source=str(meta["source"]),
            seed=int(meta["seed"]), k=int(meta["k_per_class"]), role=meta["evaluation_role"],
            threshold=float(meta["threshold"]), y=y, score=score,
            rows_sha=hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()))
    if not records:
        raise ValueError(f"{run_dir}: no predictions.npz found")
    return records


def error_curve(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All operating points of the rule ``score >= t``.

    Returns (thresholds, fpr, fnr); the first point (t = inf) predicts all benign.
    """
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    if not positives or not negatives:
        raise ValueError("Both classes are required")
    order = np.argsort(-score, kind="stable")
    s, labels = score[order], y[order]
    tp, fp = np.cumsum(labels == 1), np.cumsum(labels == 0)
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    thresholds = np.r_[np.inf, s[ends]]
    fpr = np.r_[0.0, fp[ends] / negatives]
    fnr = np.r_[1.0, 1 - tp[ends] / positives]
    return thresholds, fpr, fnr


def expected_cost(fpr, fnr, prevalence: float, cost_ratio: float, fn_cost: float = 1.0):
    """Expected cost per 1,000 flows; ``cost_ratio`` = c_FP / c_FN."""
    if not 0 < prevalence < 1 or cost_ratio <= 0:
        raise ValueError("prevalence must lie in (0,1) and cost_ratio must be positive")
    return SCALE * fn_cost * (cost_ratio * (1 - prevalence) * np.asarray(fpr) + prevalence * np.asarray(fnr))


def rates_at(y: np.ndarray, score: np.ndarray, threshold: float) -> tuple[float, float]:
    predicted = np.asarray(score) >= threshold
    y = np.asarray(y)
    return float(predicted[y == 0].mean()), float((~predicted[y == 1]).mean())


def bayes_threshold(prevalence: float, cost_ratio: float) -> float:
    """Cost-optimal threshold for a score that is a posterior under a 50/50 prior.

    Class-balanced training approximates that prior. Predict attack when
    s/(1-s) > cost_ratio * (1-prevalence) / prevalence.
    """
    odds = cost_ratio * (1 - prevalence) / prevalence
    return odds / (1 + odds)


def fnr_at_fpr(fpr: np.ndarray, fnr: np.ndarray, limit: float) -> float:
    return float(fnr[fpr <= limit].min())


def analyze(records: list[Record], prevalences=DEFAULT_PREVALENCES,
            cost_ratios=DEFAULT_COST_RATIOS) -> pd.DataFrame:
    """One row per record x (prevalence, cost ratio)."""
    rows = []
    for r in records:
        _, fpr, fnr = error_curve(r.y, r.score)
        base = {"label": r.label, "run_label": r.run_label, "run_id": r.run_id, "variant": r.variant,
                "method": r.method, "source": r.source, "seed": r.seed, "k_per_class": r.k,
                "evaluation_role": r.role, "rows_sha": r.rows_sha, "n": len(r.y),
                "auroc": float(roc_auc_score(r.y, r.score)),
                **{f"fnr_at_fpr_{limit:g}": fnr_at_fpr(fpr, fnr, limit) for limit in FPR_LIMITS}}
        own_fpr, own_fnr = rates_at(r.y, r.score, r.threshold)
        for pi in prevalences:
            for ratio in cost_ratios:
                curve_cost = expected_cost(fpr, fnr, pi, ratio)
                oracle = int(np.argmin(curve_cost))
                bayes_fpr, bayes_fnr = rates_at(r.y, r.score, bayes_threshold(pi, ratio))
                cost_own = float(expected_cost(own_fpr, own_fnr, pi, ratio))
                rows.append({**base, "prevalence": pi, "cost_ratio": ratio,
                             "threshold": r.threshold, "fpr": own_fpr, "fnr": own_fnr,
                             "cost": cost_own,
                             "cost_oracle": float(curve_cost[oracle]),
                             "operating_gap": cost_own - float(curve_cost[oracle]),
                             "cost_bayes_known_prevalence": float(expected_cost(bayes_fpr, bayes_fnr, pi, ratio)),
                             "bayes_threshold": bayes_threshold(pi, ratio),
                             "cost_best_constant": SCALE * min(pi, ratio * (1 - pi))})
    return pd.DataFrame(rows)


BOOTSTRAP_RESAMPLES = 10_000
PAIRED_METRICS = ("cost", "cost_oracle", "operating_gap", "auroc", "fnr_at_fpr_0.001", "fnr_at_fpr_0.01")
LOWER_IS_BETTER = {"cost": True, "cost_oracle": True, "operating_gap": True, "auroc": False,
                   "fnr_at_fpr_0.001": True, "fnr_at_fpr_0.01": True}


def paired(frame: pd.DataFrame, baseline: str, min_seeds_for_test: int = 6) -> pd.DataFrame:
    """Per-seed differences (label - baseline) on identical holdout rows.

    Pairs only rows with the baseline's evaluation role, so transductive variants
    are never compared with inductive baselines. Wilcoxon p-values (Holm-corrected
    across source x K within each label/scenario/metric) only with enough seeds.
    """
    from scipy.stats import wilcoxon

    keys = ["source", "seed", "k_per_class", "prevalence", "cost_ratio"]
    base = frame[frame.label == baseline]
    if base.empty:
        raise ValueError(f"Baseline {baseline} not found")
    roles = base.evaluation_role.unique()
    others = frame[(frame.label != baseline) & frame.evaluation_role.isin(roles)]
    merged = others.merge(base[keys + ["rows_sha", *PAIRED_METRICS]], on=keys, suffixes=("", "_base"))
    if (merged.rows_sha != merged.rows_sha_base).any():
        raise ValueError("Paired rows use different holdout rows; refusing to compare")
    out = []
    group_keys = ["label", "source", "k_per_class", "prevalence", "cost_ratio"]
    rng = np.random.default_rng(0)
    for key, group in merged.groupby(group_keys, sort=True):
        for metric in PAIRED_METRICS:
            diff = (group[metric] - group[metric + "_base"]).to_numpy()
            better = diff < 0 if LOWER_IS_BETTER[metric] else diff > 0
            p = low = high = np.nan
            if len(diff) >= min_seeds_for_test:
                # Percentile bootstrap over seeds, the independent unit.
                means = diff[rng.integers(0, len(diff), (BOOTSTRAP_RESAMPLES, len(diff)))].mean(axis=1)
                low, high = (float(v) for v in np.percentile(means, [2.5, 97.5]))
                if np.any(diff != 0):
                    p = float(wilcoxon(diff).pvalue)
            out.append({**dict(zip(group_keys, key)), "baseline": baseline, "metric": metric,
                        "n_seeds": len(diff), "mean_diff": float(diff.mean()),
                        "ci95_low": low, "ci95_high": high,
                        "mean_method": float(group[metric].mean()), "mean_baseline": float(group[metric + "_base"].mean()),
                        "seeds_better": int(better.sum()), "p_wilcoxon": p})
    result = pd.DataFrame(out)
    if not result.empty:
        result["p_holm"] = result.groupby(["label", "prevalence", "cost_ratio", "metric"]).p_wilcoxon.transform(_holm)
    return result


def _holm(p: pd.Series) -> pd.Series:
    values = p.to_numpy(dtype=float)
    mask = np.isfinite(values)
    adjusted = np.full(len(values), np.nan)
    if mask.any():
        finite = values[mask]
        order = np.argsort(finite)
        m = len(finite)
        scaled = np.maximum.accumulate((m - np.arange(m)) * finite[order])
        result = np.empty(m)
        result[order] = np.minimum(scaled, 1.0)
        adjusted[mask] = result
    return pd.Series(adjusted, index=p.index)


def summarize(frame: pd.DataFrame, prevalence: float, cost_ratio: float) -> pd.DataFrame:
    """Seed means at one scenario, for the headline table."""
    one = frame[np.isclose(frame.prevalence, prevalence) & np.isclose(frame.cost_ratio, cost_ratio)]
    columns = ["auroc", "fnr_at_fpr_0.001", "fnr_at_fpr_0.01", "fpr", "fnr", "cost", "cost_oracle",
               "operating_gap", "cost_bayes_known_prevalence", "cost_best_constant"]
    grouped = one.groupby(["label", "evaluation_role", "source", "k_per_class"])
    table = grouped[columns].mean()
    table.insert(0, "n_seeds", grouped.size())
    return table.reset_index()


def run_analysis(run_dirs: list[Path], out: Path, baselines, labels: list[str] | None = None,
                 seeds: list[int] | None = None) -> dict:
    """Write metrics, the main-scenario summary and paired tests to a new directory.

    ``seeds`` restricts the analysis (e.g. to seeds never inspected before).
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; analysis outputs are not overwritten")
    baselines = [baselines] if isinstance(baselines, str) else list(baselines)
    labels = labels or [None] * len(run_dirs)
    if len(labels) != len(run_dirs):
        raise ValueError("Give one label per run or none")
    skipped: list = []
    records = [r for d, label in zip(run_dirs, labels) for r in load_run(d, label, skipped=skipped)]
    if seeds is not None:
        records = [r for r in records if r.seed in set(seeds)]
        skipped = [s for s in skipped if s["seed"] in set(seeds)]
        if not records:
            raise ValueError("No records for the requested seeds")
    keys = [(r.label, r.source, r.seed, r.k) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate run labels; pass distinct --label values")
    frame = analyze(records)
    pairs = pd.concat([paired(frame, b) for b in baselines], ignore_index=True)
    out.mkdir(parents=True)
    frame.to_csv(out / "metrics_long.csv", index=False)
    summarize(frame, *MAIN_SCENARIO).to_csv(out / "summary_main_scenario.csv", index=False)
    pairs.to_csv(out / "paired_vs_baseline.csv", index=False)
    manifest = {"runs": [{"dir": str(d), "label": label, "manifest_sha256": sha256(Path(d) / "manifest.json")}
                         for d, label in zip(run_dirs, labels)],
                "baselines": baselines, "seeds": sorted({r.seed for r in records}), "main_scenario": {"prevalence": MAIN_SCENARIO[0], "cost_ratio": MAIN_SCENARIO[1]},
                "records": len(records), "skipped_missing_predictions": skipped,
                "plan": "docs/ANALYSIS_PLAN.md",
                "note": "cost_oracle, operating_gap and cost_bayes_known_prevalence use holdout information: diagnostics only."}
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
