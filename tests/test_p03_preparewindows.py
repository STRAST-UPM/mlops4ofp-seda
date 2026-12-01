"""P03 — Prepare windows: equivalence with the previous algorithm, strategies, stride, the phase."""
import importlib.util
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import reference_p03_windows as ref
from conftest import REPO_ROOT
from mlops4ofp.tools import report as R

PHASE = "03_preparewindowsds"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P02, P03 = _load("02_prepareeventsds"), _load("03_preparewindowsds")


def _new_windows(segs, offsets, flat, catalog, tu, ow, lt, pw, strategy, nan_strategy, stride=1):
    """Windows of the vectorised implementation, as [(t0, OW events, PW events), ...]."""
    nan_codes = [c for n, c in catalog.items() if n.endswith("_NaN_NaN")]
    nan_prefix = None
    if nan_strategy == "discard":
        has_nan = np.zeros(len(segs), bool)
        has_nan[np.repeat(np.arange(len(segs)), np.diff(offsets))[np.isin(flat, nan_codes)]] = True
        nan_prefix = np.concatenate([[0], np.cumsum(has_nan)])
    b = P03.window_bounds(segs, tu, ow, lt, pw, stride)
    opened, nan_drop = P03.select_windows(b, offsets, nan_prefix, strategy)
    keep = np.flatnonzero(opened & ~nan_drop)
    oo, ov = P03.gather(flat, offsets, b["ow0"][keep], b["ow1"][keep])
    po, pv = P03.gather(flat, offsets, b["pw0"][keep], b["pw1"][keep])
    return [(float(b["t0"][k]), ov[oo[i]:oo[i + 1]].tolist(), pv[po[i]:po[i + 1]].tolist())
            for i, k in enumerate(keep)], len(b["t0"])


@pytest.fixture(scope="module")
def sample_events(raw_sample_csv):
    """Events of the real-data sample (P01 basic cleaning, P02 BANDS 40 60 80, transitions, keep)."""
    raw = pd.read_csv(raw_sample_csv)
    segs = ((pd.to_datetime(raw.pop("Timestamp")) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype("int64")
    raw = raw.replace(-999999.0, np.nan)
    variables = list(raw.columns)
    bands = P02.compute_bands(raw, variables, [40, 60, 80])
    catalog = P02.build_event_catalog(bands, "transitions", "keep")
    k = np.vstack([P02.band_index(raw[c].to_numpy(float), bands[c]["cuts"], 4) for c in variables])
    offsets, ids, _, _ = P02.generate_events(segs.to_numpy(), k, variables, bands, catalog, "transitions", "keep", 10.0)
    return segs.to_numpy(), offsets.astype(np.int64), ids.astype(np.int32), catalog


@pytest.mark.parametrize("strategy", ["synchro", "asynOW", "withinPW"])
@pytest.mark.parametrize("nan_strategy", ["preserve", "discard"])
def test_same_windows_as_previous_implementation(sample_events, strategy, nan_strategy):
    segs, offsets, flat, catalog = sample_events
    df = pd.DataFrame({"segs": segs, "events": [flat[offsets[i]:offsets[i + 1]].tolist() for i in range(len(segs))]})
    old, old_total = ref.old_windows(df, catalog, 10.0, 60, 30, 20, strategy, nan_strategy)
    new, n_cand = _new_windows(segs, offsets, flat, catalog, 10.0, 60, 30, 20, strategy, nan_strategy)
    assert new == [(float(t), o, p) for t, o, p in old]
    if strategy != "asynOW":           # asynOW counted only the windows starting with an event
        assert n_cand == old_total


def test_asynpw_opens_only_windows_whose_pw_starts_with_an_event():
    segs = np.arange(0, 200, 10, dtype=np.int64)                 # 20 observations, Tu = 10
    events = {7: [1], 12: [2]}                                    # events at t = 70 and t = 120
    lens = np.array([len(events.get(i, [])) for i in range(len(segs))])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    flat = np.array([e for i in range(len(segs)) for e in events.get(i, [])], dtype=np.int32)
    new, _ = _new_windows(segs, offsets, flat, {"A_x": 1, "B_x": 2}, 10.0, 3, 1, 2, "asynPW", "preserve")
    # PW starts at t0 + 40: windows with t0 = 30 (PW starts at 70) and t0 = 80 (PW starts at 120)
    assert [w[0] for w in new] == [30.0, 80.0]


def test_stride_keeps_one_candidate_every_stride_tu(sample_events):
    segs, offsets, flat, catalog = sample_events
    every, _ = _new_windows(segs, offsets, flat, catalog, 10.0, 60, 30, 20, "synchro", "preserve", stride=1)
    fifth, _ = _new_windows(segs, offsets, flat, catalog, 10.0, 60, 30, 20, "synchro", "preserve", stride=5)
    t_first = segs[0]
    assert fifth == [w for w in every if (w[0] - t_first) % 50 == 0]


def test_window_parameters_are_checked(project, make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    make_variant("02_prepareeventsds", "v201", parent_variant="v101", band_thresholds_pct="[50]",
                 event_strategy="transitions", nan_handling="keep")
    base = dict(parent_variant="v201", OW="60", LT="30", PW="20", window_strategy="synchro", nan_strategy="discard")
    for bad in ({"OW": "0"}, {"LT": "-1"}, {"PW": "2.5"}, {"stride": "0"}, {"window_strategy": "random"}):
        with pytest.raises(ValueError):
            make_variant(PHASE, "v301", **{k: v for k, v in {**base, **bad}.items() if v is not None})
    make_variant(PHASE, "v301", **base)       # stride defaults to 1


# ------------------------------------------------------------
# The phase on the real sample (P01 -> P02 -> P03)
# ------------------------------------------------------------

def test_phase_on_real_sample(project, raw_sample_csv, make_variant, run_script):
    shutil.copy(raw_sample_csv, project / "data" / "raw.csv")
    for f in ("02_prepareeventsds", PHASE):
        shutil.copy(REPO_ROOT / "executions" / f / "thresholds.yaml", project / "executions" / f)
    make_variant("01_explore", "v101", raw="data/raw.csv", cleaning_strategy="basic", nan_values="[-999999]")
    assert run_script("01_explore.py", "v101").returncode == 0
    make_variant("02_prepareeventsds", "v201", parent_variant="v101", band_thresholds_pct="[40, 60, 80]",
                 event_strategy="transitions", nan_handling="keep")
    assert run_script("02_prepareeventsds.py", "v201").returncode == 0
    make_variant(PHASE, "v301", parent_variant="v201", OW="600", LT="300", PW="200",
                 window_strategy="synchro", nan_strategy="discard")
    r = run_script(f"{PHASE}.py", "v301")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot = project / "executions" / PHASE / "v301"
    s = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    v = {i["key"]: i["value"] for i in s["output_summary"] + s["quality_indicators"]}
    assert R.validate_summary(s) == [] and R.check_variant(PHASE, "v301", project) == 0
    assert v["n_windows"] > 0 and v["stride"] == 1 and v["geometry_min"] == "100.0 | 50.0 | 33.3"
    assert [e["stage"] for e in s["lineage"]] == ["P01", "P02", "P03"]
    assert s["carried"]["band_thresholds_pct"] == [40, 60, 80] and s["carried"]["OW"] == 600
    assert "P03-W03" in {w["code"] for w in s["warnings"]}          # windows every Tu overlap

    t = pq.read_table(vroot / f"{PHASE}_dataset.parquet")
    assert t.column_names == ["t0", "OW_events", "PW_events"] and t.num_rows == v["n_windows"]
    meta = json.loads((vroot / f"{PHASE}_metadata.json").read_text())
    assert meta["Tu"] == 10.0 and meta["OW"] == 600 and meta["stride"] == 1 and "episode_gap" not in meta
    assert "episode_gap" not in s["carried"]
    params = json.loads((vroot / f"{PHASE}_params.json").read_text())
    assert params["parent_variant"] == "v201"
