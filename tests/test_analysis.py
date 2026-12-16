import json

import numpy as np
import pandas as pd
import pytest

from ids_xgb.analysis import (Record, analyze, bayes_threshold, error_curve, expected_cost,
                              fnr_at_fpr, load_run, paired, rates_at, run_analysis)
from ids_xgb.data import sha256


def _data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .8).astype(np.int8)
    y[:2] = [0, 1]
    score = np.clip(.5 * y + rng.normal(.25, .2, n), 0, 1).round(2)  # ties on purpose
    return y, score


def test_error_curve_matches_brute_force():
    y, score = _data()
    thresholds, fpr, fnr = error_curve(y, score)
    assert (fpr[0], fnr[0]) == (0.0, 1.0)
    for t, a, b in zip(thresholds[1:], fpr[1:], fnr[1:]):
        assert np.allclose((a, b), rates_at(y, score, t))
    # Oracle can never be beaten by any threshold, including 0.5.
    cost = expected_cost(fpr, fnr, .9, 100)
    assert cost.min() <= expected_cost(*rates_at(y, score, .5), .9, 100) + 1e-12


def test_expected_cost_and_bayes_threshold():
    assert expected_cost(.01, .1, .5, 1) == pytest.approx(1000 * (.5 * .01 + .5 * .1))
    assert bayes_threshold(.5, 1) == pytest.approx(.5)
    # IoT DEV prevalence, FP:FN = 100:1.
    assert bayes_threshold(.9765, 100) == pytest.approx(0.7065, abs=1e-3)
    with pytest.raises(ValueError):
        expected_cost(.1, .1, 1.0, 1)


def test_fnr_at_fpr_uses_only_admissible_points():
    fpr, fnr = np.array([0, .005, .02]), np.array([1, .4, .1])
    assert fnr_at_fpr(fpr, fnr, .01) == .4


def _record(label, seed, score, y, rows="a", role="independent_holdout"):
    return Record(label=label, run_label=label.split(":")[0], run_id="r", variant=label.split(":")[1],
                  method="m", source="2018", seed=seed, k=10, role=role, threshold=.5,
                  y=y, score=score, rows_sha=rows)


def test_paired_differences_and_role_filter():
    records = []
    for seed in range(6):
        y, score = _data(seed)
        records += [_record("E4:target_only", seed, score, y),
                    _record("E4:better", seed, np.clip(score + (y - .5) * .3, 0, 1), y),
                    _record("E4:tta", seed, score, y, role="transductive_holdout")]
    frame = analyze(records, prevalences=(.9,), cost_ratios=(10,))
    result = paired(frame, "E4:target_only")
    assert set(result.label) == {"E4:better"}
    auroc = result[result.metric == "auroc"].iloc[0]
    assert auroc.n_seeds == 6 and auroc.mean_diff > 0 and auroc.seeds_better == 6
    assert np.isfinite(auroc.p_wilcoxon) and auroc.p_holm >= auroc.p_wilcoxon
    assert auroc.ci95_low <= auroc.mean_diff <= auroc.ci95_high and auroc.ci95_low > 0


def test_paired_has_no_test_or_interval_with_few_seeds():
    records = []
    for seed in range(3):
        y, score = _data(seed)
        records += [_record("E4:target_only", seed, score, y), _record("E4:other", seed, score[::-1].copy(), y)]
    result = paired(analyze(records, prevalences=(.9,), cost_ratios=(10,)), "E4:target_only")
    assert result.p_wilcoxon.isna().all() and result.ci95_low.isna().all()


def test_paired_refuses_different_holdout_rows():
    y, score = _data()
    frame = analyze([_record("E4:target_only", 1, score, y, rows="a"),
                     _record("E4:other", 1, score, y, rows="b")], prevalences=(.5,), cost_ratios=(1,))
    with pytest.raises(ValueError, match="different holdout rows"):
        paired(frame, "E4:target_only")


def _snapshot(tmp_path, tamper=False, missing=False):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    hashes, rows = {}, []
    for variant in ("target_only", "weighted", "pooled"):
        rows.append({"variant": variant, "method": variant, "source": "2018", "seed": 42, "k_per_class": 10,
                     "threshold": .5, "evaluation_role": "independent_holdout"})
        if missing and variant == "pooled":
            continue  # an incomplete copy: listed in summary.csv but no predictions
        d = run / f"{variant}_2018_s42_k10"
        d.mkdir()
        y, score = _data()
        np.savez_compressed(d / "predictions.npz", row_id=np.arange(len(y)), y=y, score=score)
        hashes[f"{d.name}/predictions.npz"] = sha256(d / "predictions.npz")
    pd.DataFrame(rows).to_csv(run / "summary.csv", index=False)
    if tamper:
        hashes["weighted_2018_s42_k10/predictions.npz"] = "0" * 64
    (run / "manifest.json").write_text(json.dumps({"stage": "E4", "run_id": "x", "artifact_sha256": hashes,
                                                   "summary_sha256": sha256(run / "summary.csv")}))
    return run


def test_load_run_verifies_manifest_hash(tmp_path):
    assert len(load_run(_snapshot(tmp_path))) == 3
    with pytest.raises(ValueError, match="SHA-256"):
        load_run(_snapshot(tmp_path / "t", tamper=True))


def test_load_run_accepts_windows_manifest_keys(tmp_path):
    run = _snapshot(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["artifact_sha256"] = {k.replace("/", "\\"): v for k, v in manifest["artifact_sha256"].items()}
    (run / "manifest.json").write_text(json.dumps(manifest))
    assert len(load_run(run)) == 3


def test_load_run_reports_missing_predictions(tmp_path):
    skipped = []
    records = load_run(_snapshot(tmp_path, missing=True), skipped=skipped)
    assert len(records) == 2
    assert skipped == [{"run": str(tmp_path / "run"), "label": "E4", "seed": 42,
                        "missing": "pooled_2018_s42_k10/predictions.npz"}]


def test_run_analysis_writes_new_directory_only(tmp_path):
    run = _snapshot(tmp_path)
    out = tmp_path / "out"
    run_analysis([run], out, "E4:target_only")
    assert {p.name for p in out.iterdir()} == {"metrics_long.csv", "summary_main_scenario.csv",
                                              "paired_vs_baseline.csv", "analysis_manifest.json"}
    assert not pd.read_csv(out / "paired_vs_baseline.csv").empty
    with pytest.raises(FileExistsError):
        run_analysis([run], out, "E4:target_only")


def test_run_analysis_multiple_baselines_and_seed_filter(tmp_path):
    run = _snapshot(tmp_path)
    run_analysis([run], tmp_path / "two", ["E4:target_only", "E4:pooled"])
    pairs = pd.read_csv(tmp_path / "two" / "paired_vs_baseline.csv")
    assert set(pairs.baseline) == {"E4:target_only", "E4:pooled"}
    with pytest.raises(ValueError, match="requested seeds"):
        run_analysis([run], tmp_path / "none", "E4:target_only", seeds=[45])
