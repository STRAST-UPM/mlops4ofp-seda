"""P02 — Prepare events: equivalence with the previous algorithm, the phase on real and synthetic data."""
import importlib.util
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import reference_p02_events as ref
from conftest import REPO_ROOT
from mlops4ofp.tools import report as R

PHASE = "02_prepareeventsds"


def _load_p02():
    """The P02 script as a module (its functions, without running the phase)."""
    spec = importlib.util.spec_from_file_location("p02", REPO_ROOT / "scripts" / f"{PHASE}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P02 = _load_p02()


def _new_events(df, variables, pct, strategy, nan_handling, tu):
    segs = df["segs"].to_numpy(dtype=np.int64)
    bands = P02.compute_bands(df, variables, pct)
    catalog = P02.build_event_catalog(bands, strategy, nan_handling)
    k = np.vstack([P02.band_index(df[c].to_numpy(dtype=float), bands[c]["cuts"], len(bands[c]["labels"]))
                   for c in variables])
    offsets, ids, _, _ = P02.generate_events(segs, k, variables, bands, catalog, strategy, nan_handling, tu)
    return bands, catalog, [ids[offsets[i]:offsets[i + 1]].tolist() for i in range(len(segs))]


def _old_events(df, variables, bands, strategy, nan_handling, tu):
    catalog = ref.build_event_catalog(bands, strategy, nan_handling)
    out = ref.fast_generate_events(df, "segs", variables, bands, catalog, strategy, nan_handling, tu)
    return catalog, [list(e) for e in out["events"]]


@pytest.fixture(scope="module")
def sample_df(raw_sample_csv):
    """The real-data sample as P01 leaves it with basic cleaning."""
    raw = pd.read_csv(raw_sample_csv)
    segs = (pd.to_datetime(raw.pop("Timestamp")) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    raw = raw.replace(-999999.0, np.nan)
    raw.insert(0, "segs", segs.astype("int64"))
    return raw


# ------------------------------------------------------------
# The vectorised events are exactly the events of the previous implementation
# ------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["transitions", "levels", "both"])
@pytest.mark.parametrize("nan_handling", ["keep", "discard"])
def test_same_events_as_previous_implementation_on_real_sample(sample_df, strategy, nan_handling):
    variables = [c for c in sample_df.columns if c != "segs"]
    bands, catalog, new = _new_events(sample_df, variables, [40, 60, 80], strategy, nan_handling, 10.0)
    old_catalog, old = _old_events(sample_df, variables, bands, strategy, nan_handling, 10.0)
    assert catalog == old_catalog
    assert new == old


def test_same_events_on_edge_cases():
    """Missing values, an interruption, a constant variable, values exactly on the limits."""
    df = pd.DataFrame({
        "segs": [0, 10, 20, 30, 40, 100, 110, 120, 130, 140],
        "A": [0.0, 50.0, 100.0, np.nan, 100.0, 0.0, 40.0, 40.0, np.nan, 60.0],
        "B": [5.0] * 10,
        "C": [np.nan, 1.0, 2.0, 3.0, np.nan, np.nan, 3.0, 1.0, 2.0, 3.0],
    })
    for strategy in ("transitions", "levels", "both"):
        for nan_handling in ("keep", "discard"):
            bands, catalog, new = _new_events(df, ["A", "B", "C"], [40, 60], strategy, nan_handling, 10.0)
            _, old = _old_events(df, ["A", "B", "C"], bands, strategy, nan_handling, 10.0)
            assert new == old, (strategy, nan_handling)


def test_bands_are_value_ranges_and_cover_min_and_max():
    df = pd.DataFrame({"segs": [0, 10, 20], "A": [0.1, 0.2, 0.3]})
    b = P02.compute_bands(df, ["A"], [40, 60, 80])["A"]
    assert b["labels"] == ["0_40", "40_60", "60_80", "80_100"]
    assert b["cuts"][0] == 0.1 and b["cuts"][-1] == 0.3        # exactly min and max
    assert b["cuts"][1] == pytest.approx(0.1 + 0.4 * 0.2)       # % of the range, not a percentile
    assert (P02.band_index(df["A"].to_numpy(), b["cuts"], 4) >= 0).all()


def test_bands_must_be_increasing_and_inside_0_100(project, make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    for bad in ("[60, 40]", "[0, 50]", "[40, 100]", "[40, 40]", "[]"):
        with pytest.raises(ValueError):
            make_variant(PHASE, "v201", parent_variant="v101", band_thresholds_pct=bad,
                         event_strategy="transitions", nan_handling="keep")
    with pytest.raises(ValueError, match="greater than 0"):
        make_variant(PHASE, "v201", parent_variant="v101", band_thresholds_pct="[40]",
                     event_strategy="transitions", nan_handling="keep", Tu="0")


# ------------------------------------------------------------
# The phase
# ------------------------------------------------------------

@pytest.fixture
def p01_parent(project, raw_sample_csv, make_variant, run_script):
    shutil.copy(raw_sample_csv, project / "data" / "raw.csv")
    make_variant("01_explore", "v101", raw="data/raw.csv", cleaning_strategy="basic", nan_values="[-999999]")
    r = run_script("01_explore.py", "v101")
    assert r.returncode == 0, r.stderr
    return project


def _results(project, variant="v201"):
    vroot = project / "executions" / PHASE / variant
    s = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    return vroot, s, {i["key"]: i["value"] for i in s["output_summary"] + s["quality_indicators"]}


def test_phase_on_real_sample(p01_parent, make_variant, run_script):
    project = p01_parent
    shutil.copy(REPO_ROOT / "executions" / PHASE / "thresholds.yaml", project / "executions" / PHASE)
    make_variant(PHASE, "v201", parent_variant="v101", band_thresholds_pct="[40, 60, 80]",
                 event_strategy="transitions", nan_handling="keep")
    r = run_script(f"{PHASE}.py", "v201")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot, s, v = _results(project)
    assert R.validate_summary(s) == []
    assert all(c["passed"] for c in s["validity_checks"]) and R.check_variant(PHASE, "v201", project) == 0
    assert v["n_observations"] == 45_000 and v["catalog_types"] == 17 * (4 * 3 + 1)
    assert v["tu"] == 10.0 and "inherited from P01 v101" in s["parent_readiness"][3]["message"]
    assert [e["stage"] for e in s["lineage"]] == ["P01", "P02"] and s["lineage"][1]["value"] == v["n_events"]
    assert s["carried"]["band_thresholds_pct"] == [40, 60, 80]
    assert set(s["carried"]["bands"]) == set(json.loads((vroot / f"{PHASE}_bands.json").read_text()))
    assert {w["code"] for w in s["warnings"]} >= {"P02-W01"}   # rare event types in 5 days
    group = next(d for d in s["diagnostics"] if d["type"] == "figure_group")
    assert len(group["items"]) == 17

    # Files read by P03 and P04
    t = pq.read_table(vroot / f"{PHASE}_dataset.parquet")
    assert t.column_names == ["segs", "events"] and t.num_rows == 45_000
    catalog = json.loads((vroot / f"{PHASE}_event_catalog.json").read_text())
    assert catalog["Battery_Active_Power_60_80-to-80_100"] > 0
    meta = json.loads((vroot / f"{PHASE}_metadata.json").read_text())
    assert meta["Tu"] == 10.0 and meta["parent_variant"] == "v101"
    html = (vroot / f"{PHASE}_report.html").read_text()
    assert html.count("<details>") >= 18 and "<script" not in html


def test_explicit_tu_is_kept(p01_parent, make_variant, run_script):
    make_variant(PHASE, "v202", parent_variant="v101", band_thresholds_pct="[50]",
                 event_strategy="transitions", nan_handling="discard", Tu="20")
    assert run_script(f"{PHASE}.py", "v202").returncode == 0
    _, s, v = _results(p01_parent, "v202")
    assert v["tu"] == 20.0 and "given explicitly" in s["parent_readiness"][3]["message"]
    assert v["n_events"] == 0          # no two observations are exactly 20 s apart


def test_parent_not_run_is_refused(project, make_variant, run_script):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    make_variant(PHASE, "v201", parent_variant="v101", band_thresholds_pct="[50]",
                 event_strategy="levels", nan_handling="keep")
    r = run_script(f"{PHASE}.py", "v201")
    assert r.returncode == 1 and "make script1-run VARIANT=v101" in r.stderr
