"""P04 — Target engineering: labels, episodes, repeated/conflicting OW, objective checks, the phase."""
import importlib.util
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reference_p04_labels as ref
from conftest import REPO_ROOT
from mlops4ofp.tools import report as R

PHASE = "04_targetengineering"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P04 = _load(PHASE)


def _lists(rows):
    return pa.array(rows, pa.list_(pa.int32()))


# ------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------

def test_labels_are_the_same_as_previous_implementation():
    rng = np.random.default_rng(0)
    pw = [rng.integers(1, 30, size=rng.integers(0, 6)).tolist() for _ in range(5000)]
    targets = [3, 17]
    new = P04.label_windows(*P04.flat(_lists(pw)), targets)
    assert new.tolist() == ref.old_labels(pw, set(targets))


def test_flat_handles_sliced_arrays():
    arr = _lists([[1], [2, 3], [], [4, 5, 6]]).slice(1, 3)
    off, vals = P04.flat(arr)
    assert off.tolist() == [0, 2, 2, 5] and vals.tolist() == [2, 3, 4, 5, 6]


def test_target_time_of_every_window_and_incidents_in_p05():
    from mlops4ofp.tools.evaluation import incidents, window_incidents
    occ = np.array([100, 130, 400, 410, 2000])
    # windows: PW = [t0 + 50, t0 + 70); the first occurrence in PW, -1 if none
    t0 = np.array([40, 60, 200, 340, 1940, 3000])
    tt = P04.window_target_time(t0, occ, 50, 20)
    assert tt.tolist() == [100, -1, -1, 400, 2000, -1]   # PW [90,110) has 100; [110,130) excludes 130
    # P05 groups the occurrences with EPISODE_GAP and gives every window its incident
    assert incidents(occ, 100).tolist() == [0, 0, 1, 1, 2]
    assert incidents(occ, 1000).tolist() == [0, 0, 0, 0, 1]
    assert window_incidents(tt, occ, incidents(occ, 100)).tolist() == [0, -1, -1, 1, 2, -1]


def test_repeated_and_conflicting_ow():
    # OW: A A A B B C ; labels 0 0 1 1 1 0  -> A is in both classes, B only positive, C only negative
    ow = _lists([[1, 2], [1, 2], [1, 2], [2, 1], [2, 1], [5]])
    label = np.array([0, 0, 1, 1, 1, 0], dtype=np.int8)
    fp = P04.OWFingerprint(10)(*P04.flat(ow))
    seq = P04.duplicates_and_conflicts(fp["sequence"], label)
    cnt = P04.duplicates_and_conflicts(fp["counts"], label)
    assert seq["distinct_pct"] == pytest.approx(100 * 3 / 6)          # [1,2], [2,1], [5]
    assert seq["conflicting_positives_pct"] == pytest.approx(100 * 1 / 3)
    assert seq["recall_ceiling_pct"] == pytest.approx(100 * 2 / 3)    # only B is predicted positive
    assert cnt["distinct_pct"] == pytest.approx(100 * 2 / 6)          # order ignored: {1,2} and {5}
    assert cnt["conflicting_positives_pct"] == pytest.approx(100.0)   # 3 positives, 2 negatives with the same counts
    assert cnt["recall_ceiling_pct"] == pytest.approx(100.0)          # majority of {1,2} is positive (3 vs 2)


def test_fingerprints_do_not_depend_on_the_block():
    rows = [[1, 2, 3], [], [3, 2, 1], [7]]
    fp = P04.OWFingerprint(10)
    whole = fp(*P04.flat(_lists(rows)))
    parts = [fp(*P04.flat(_lists(rows[:2]))), fp(*P04.flat(_lists(rows[2:])))]
    for kind in ("sequence", "counts"):
        assert np.array_equal(whole[kind], np.concatenate([p[kind] for p in parts], axis=1))


# ------------------------------------------------------------
# Parameters and objective
# ------------------------------------------------------------

def test_prediction_name_is_required(project, make_variant):
    with pytest.raises(ValueError, match="prediction_name"):
        P04_params = dict(parent_variant="v301", prediction_objective="{operator: OR, events: [a]}")
        make_variant(PHASE, "v401", **P04_params)
    with pytest.raises(ValueError, match="prediction_name"):
        make_variant(PHASE, "v401", parent_variant="v301", prediction_name="'bad name'",
                     prediction_objective="{operator: OR, events: [a]}")


@pytest.fixture
def lineage(project, raw_sample_csv, make_variant, run_script):
    """P01 → P02 → P03 on the real-data sample (guide configuration, smaller windows)."""
    shutil.copy(raw_sample_csv, project / "data" / "raw.csv")
    for f in ("02_prepareeventsds", "03_preparewindowsds", PHASE):
        shutil.copy(REPO_ROOT / "executions" / f / "thresholds.yaml", project / "executions" / f)
    make_variant("01_explore", "v101", raw="data/raw.csv", cleaning_strategy="basic", nan_values="[-999999]")
    assert run_script("01_explore.py", "v101").returncode == 0
    make_variant("02_prepareeventsds", "v201", parent_variant="v101", band_thresholds_pct="[40, 60, 80]",
                 event_strategy="transitions", nan_handling="keep")
    assert run_script("02_prepareeventsds.py", "v201").returncode == 0
    make_variant("03_preparewindowsds", "v301", parent_variant="v201", OW="60", LT="30", PW="20",
                 window_strategy="synchro", nan_strategy="discard")
    assert run_script("03_preparewindowsds.py", "v301").returncode == 0
    p03 = json.loads((project / "executions/03_preparewindowsds/v301/03_preparewindowsds_summary.json").read_text())
    top_event = next(d for d in p03["diagnostics"] if d["id"] == "D5")["rows"][0][1]
    return project, top_event


def test_unknown_event_is_refused_with_suggestions(lineage, make_variant, run_script):
    project, top_event = lineage
    make_variant(PHASE, "v401", parent_variant="v301", prediction_name="x",
                 prediction_objective="{operator: OR, events: [" + top_event.replace("-to-", "-TO-") + "]}")
    r = run_script(f"{PHASE}.py", "v401")
    assert r.returncode == 1 and "did you mean" in r.stderr and top_event in r.stderr


def test_phase_on_real_sample(lineage, make_variant, run_script):
    project, top_event = lineage
    make_variant(PHASE, "v401", parent_variant="v301", prediction_name="Sample_target",
                 prediction_objective="{operator: OR, events: [" + top_event + "]}")
    r = run_script(f"{PHASE}.py", "v401")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot = project / "executions" / PHASE / "v401"
    s = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    v = {i["key"]: i["value"] for i in s["output_summary"] + s["quality_indicators"]}
    assert R.validate_summary(s) == [] and R.check_variant(PHASE, "v401", project) == 0
    assert s["prediction_name"] == "Sample_target" and s["carried"]["prediction_name"] == "Sample_target"
    assert "<th>Prediction</th>" in (vroot / f"{PHASE}_report.html").read_text()
    assert v["n_positive"] > 0 and v["n_positive"] + v["n_negative"] == v["n_examples"]
    assert [e["stage"] for e in s["lineage"]] == ["P01", "P02", "P03", "P04"]

    t = pq.read_table(vroot / f"{PHASE}_dataset.parquet")
    assert t.column_names == ["t0", "OW_events", "label", "target_time"]
    tt, lab = t.column("target_time").to_numpy(), t.column("label").to_numpy()
    occ = pq.read_table(vroot / f"{PHASE}_target_occurrences.parquet").column("t").to_numpy()
    assert ((lab == 1) == (tt >= 0)).all() and set(tt[tt >= 0]) <= set(occ)
    assert v["target_occurrences"] == occ.size
    p03 = pq.read_table(project / "executions/03_preparewindowsds/v301/03_preparewindowsds_dataset.parquet")
    expected = ref.old_labels(p03.column("PW_events").to_pylist(),
                              set(json.loads((vroot / f"{PHASE}_params.json").read_text())["target_event_ids"]))
    assert t.column("label").to_pylist() == expected
    assert t.column("OW_events").to_pylist() == p03.column("OW_events").to_pylist()
