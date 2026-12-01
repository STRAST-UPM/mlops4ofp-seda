"""P05 — Modeling: split, imbalance, preprocessing, metrics, and the phase on synthetic P04 data."""
import importlib.util
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from conftest import REPO_ROOT
from mlops4ofp.tools import report as R
from mlops4ofp.tools.checks import validity

PHASE = "05_modeling"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P05 = _load(PHASE)


# ------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------

def test_blocked_split_keeps_blocks_whole_and_spreads_positive_blocks():
    day = 86400
    t0 = np.arange(0, 70 * day, 3600)                       # 70 days, one window per hour → 10 blocks
    label = np.zeros(t0.size, np.int8)
    for d in (3, 10, 17, 24, 31, 38, 45, 52, 59, 66):        # one positive in each 7-day block
        label[t0 == d * day + 12 * 3600] = 1
    part, block, assign = P05.blocked_split(t0, label, 7200, 7, {"train": 0.7, "val": 0.15, "test": 0.15}, 42)
    for p in (P05.TRAIN, P05.VAL, P05.TEST):
        assert label[part == p].sum() > 0                    # positives in every partition
    for b in np.unique(block):
        assert len(set(part[block == b]) - {P05.UNUSED}) <= 1
    start = block * 7 * day
    near = (t0 - start < 7200) | (start + 7 * day - t0 < 7200)
    assert (part[near] == P05.UNUSED).all()                 # windows near the borders are not used


def test_imbalance_changes_only_the_given_rows():
    label = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0], np.int8)
    idx = np.arange(10)
    kept, info = P05.balance_training(idx, label, "rare_events", 3, None, 0)
    assert label[kept].sum() == 2 and (label[kept] == 0).sum() == 3 and info["after"] == 5
    kept, _ = P05.balance_training(idx, label, "none", None, None, 0)
    assert kept.tolist() == idx.tolist()
    assert P05.class_weights(label) == {0: 1.0, 1: 4.0}


def test_preprocessing_from_training_only_and_empty_windows():
    lists = [[5, 6, 5], [6], [], [9, 5]]                    # event 9 only in the last (non-training) window
    arr = pa.array(lists, pa.list_(pa.int32()))
    off, vals = arr.offsets.to_numpy().astype(np.int64), arr.values.to_numpy()
    prep = P05.Preprocessing.fit("dense_bow", off, vals, np.array([0, 1, 2]))
    assert prep.vocab == [5, 6]
    assert prep.transform(off, vals, np.arange(4)).tolist() == [[2, 1], [0, 1], [0, 0], [1, 0]]
    seq = P05.Preprocessing("sequence_embedding", [5, 6], 2)
    x = seq.transform(off, vals, np.arange(4))
    assert x.tolist() == [[2, 1], [0, 2], [0, 3], [0, 1]]    # last 2 known events; empty → token 3


def test_incident_evaluation():
    t0 = np.arange(0, 100, 10)                       # 10 windows, step 10 s
    label = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], np.int8)
    episode = np.array([-1, 0, 0, -1, -1, -1, 1, -1, -1, -1], np.int32)
    pred = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 0])  # incident 0 anticipated; alarms: [2], [4,5], [8]
    r = P05.incident_evaluation(t0, label, episode, np.arange(10), pred, 10)
    assert (r["incidents"], r["anticipated"], r["alarms"], r["false_alarms"]) == (2, 1, 3, 2)
    assert r["incident_recall"] == 0.5
    assert r["days"] == 100 / 86400


def test_incident_evaluation_asynow_windows():
    """asynOW: windows only where there are events; days count the quiet time, alarms join within PW."""
    t0 = np.array([0, 10, 50, 300, 1000, 90000, 90010])      # two blocks more than a day apart
    label = np.zeros(7, np.int8)
    episode = np.full(7, -1, np.int32)
    pred = np.array([1, 1, 1, 0, 1, 1, 0])                  # alarms: [0, 10, 50], [1000], [90000]
    r = P05.incident_evaluation(t0, label, episode, np.arange(7), pred, 10, hold_s=100, cover_s=600)
    assert (r["alarms"], r["false_alarms"]) == (3, 3)
    assert r["days"] == (10 + 40 + 250 + 600 + 600 + 10 + 600) / 86400   # each window covers up to 600 s
    assert P05.cover_seconds("synchro", 10, 600) == 10 and P05.cover_seconds("asynOW", 10, 600) == 600


def test_metrics_and_baselines():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    m = P05.scores_at(y, s, 0.3)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 0, 2)
    assert P05.best_f1_threshold(y, s) == pytest.approx(0.35)
    b = P05.baselines(y, 0.5)
    assert b["always negative"]["recall"] == 0 and b["always negative"]["pr_auc"] == pytest.approx(0.5)


def test_fixed_parameters_cannot_be_changed(project, make_variant):
    (project / "executions/04_targetengineering/variants.yaml").write_text("variants:\n  v401: {}\n")
    with pytest.raises(ValueError, match="fixed for the course"):
        make_variant(PHASE, "v501", parent_variant="v401", model_family="dense_bow", seed="7")
    with pytest.raises(ValueError):
        make_variant(PHASE, "v501", parent_variant="v401", model_family="dense_bow", epochs="0")


# ------------------------------------------------------------
# The phase on synthetic P04 data (four months, learnable target)
# ------------------------------------------------------------

def _fake_p04(project):
    """A completed P04 variant v401: label = 1 when event 7 is in the OW (with some noise)."""
    rng = np.random.default_rng(1)
    t0 = 1_650_000_000 + np.arange(0, 120 * 86400, 600)       # one window every 10 minutes, 120 days
    ow = [list(rng.integers(1, 20, size=rng.integers(0, 6))) for _ in t0]
    label = np.array([1 if (7 in o and rng.random() < 0.9) else 0 for o in ow], np.int8)
    # the target event of every positive window: 30 s after its PW starts (as P04 would record it)
    target_time = np.where(label == 1, t0 + 30, -1).astype(np.int64)
    vroot = project / "executions/04_targetengineering/v401"
    vroot.mkdir(parents=True)
    pq.write_table(pa.table({"t0": t0, "OW_events": pa.array(ow, pa.list_(pa.int32())), "label": label,
                             "target_time": target_time}),
                   vroot / "04_targetengineering_dataset.parquet")
    pq.write_table(pa.table({"t": pa.array(np.sort(target_time[target_time >= 0]), pa.int64())}),
                   vroot / "04_targetengineering_target_occurrences.parquet")
    s = R.new_summary("04_targetengineering", "v401", "v301")
    s["prediction_name"] = "Synthetic_target"
    s["carried"] = {"prediction_name": "Synthetic_target", "Tu": 10.0, "OW": 6, "LT": 0, "PW": 6, "stride": 60,
                    "target_event_ids": [7], "prediction_objective": {"operator": "OR", "events": ["E7"]}}
    s["output_summary"] = [R.item("n_positive", "Positive", int(label.sum())),
                           R.item("positive_class_pct", "Positive class", 100 * float(label.mean()), "%")]
    s["quality_indicators"] = [R.item(k, k, v) for k, v in {
        "conflicting_positives_seq_pct": 5.0, "conflicting_positives_counts_pct": 5.0,
        "recall_ceiling_seq_pct": 95.0, "recall_ceiling_counts_pct": 95.0}.items()]
    s["validity_checks"].append(validity("P04-V01", "ok", True))
    R.extend_lineage(s, None, R.lineage_entry(s, "Labelled examples", int(t0.size)))
    R.finish_summary(s)
    R.write_summary(s, vroot)
    (project / "executions/04_targetengineering/variants.yaml").write_text(
        yaml.safe_dump({"variants": {"v401": {"parent_phase": "03_preparewindowsds", "parent_variant": "v301"}}}))


@pytest.mark.parametrize("family", ["dense_bow", "sequence_embedding", "cnn1d"])
def test_phase_on_synthetic_data(project, make_variant, run_script, family):
    _fake_p04(project)
    shutil.copy(REPO_ROOT / "executions" / PHASE / "thresholds.yaml", project / "executions" / PHASE)
    make_variant(PHASE, "v501", parent_variant="v401", model_family=family, imbalance_strategy="rare_events",
                 imbalance_max_majority="3000", epochs="3", max_trials="1")
    r = run_script(f"{PHASE}.py", "v501")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot = project / "executions" / PHASE / "v501"
    s = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    v = {i["key"]: i["value"] for i in s["output_summary"] + s["quality_indicators"]}
    assert R.validate_summary(s) == []
    assert all(c["passed"] for c in s["validity_checks"]), s["validity_checks"]
    assert s["prediction_name"] == "Synthetic_target"
    assert v["test_pr_auc"] > 2 * v["chance"]      # the target is learnable here
    assert v["test_incidents"] > 0 and 0 <= v["test_incident_recall"] <= 1 and v["test_false_alarms_per_day"] >= 0

    model_dir = vroot / "models" / f"{family}_v501"
    prep = json.loads((model_dir / "preprocessing.json").read_text())
    assert (model_dir / "model.keras").is_file()
    assert prep["target_event_ids"] == [7] and prep["temporal"]["OW"] == 6 and 0 < prep["threshold"] < 1
    splits = pq.read_table(vroot / f"{PHASE}_splits.parquet").to_pandas()
    assert set(splits["partition"]) <= {-1, 0, 1, 2}


def test_too_few_blocks_is_reported_not_hidden(project, make_variant, run_script):
    _fake_p04(project)
    # keep only 10 days: two blocks, so validation and test cannot all get positive blocks
    path = project / "executions/04_targetengineering/v401/04_targetengineering_dataset.parquet"
    t = pq.read_table(path)
    pq.write_table(t.slice(0, 10 * 144), path)
    make_variant(PHASE, "v501", parent_variant="v401", model_family="dense_bow", epochs="1", max_trials="1")
    r = run_script(f"{PHASE}.py", "v501")
    s = json.loads((project / "executions" / PHASE / "v501" / f"{PHASE}_summary.json").read_text())
    if r.returncode == 0:
        failed = {c["code"] for c in s["validity_checks"] if not c["passed"]}
        assert failed & {"P05-V02", "P05-V03"}
        assert R.check_variant(PHASE, "v501", project) == 1
    else:
        assert r.returncode == 2 and "no positive windows" in r.stderr
