"""P01 — Explore: the phase on a sample of the real data and on small synthetic cases."""
import json
import shutil

import pandas as pd
import pytest

from mlops4ofp.tools import report as R

PHASE = "01_explore"


def _results(project, variant="v101"):
    vroot = project / "executions" / PHASE / variant
    summary = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    return vroot, summary, {i["key"]: i["value"] for i in summary["output_summary"] + summary["quality_indicators"]}


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


@pytest.fixture
def sample_project(project, raw_sample_csv):
    shutil.copy(raw_sample_csv, project / "data" / "raw.csv")
    return project


# ------------------------------------------------------------
# Real-data sample
# ------------------------------------------------------------

def test_basic_cleaning_on_real_sample(sample_project, make_variant, run_script):
    project = sample_project
    make_variant(PHASE, "v101", raw="./data/raw.csv", cleaning_strategy="basic", nan_values="[-999999]")
    r = run_script("01_explore.py", "v101")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot, s, v = _results(project)
    assert R.validate_summary(s) == []
    assert s["execution"]["status"] == "completed"
    assert all(c["passed"] for c in s["validity_checks"]) and len(s["validity_checks"]) == 5
    assert v["n_observations"] == 45_000 and v["n_variables"] == 17 and v["tu"] == 10.0
    assert v["values_set_missing"] > 0 and v["invalid_values"] == 0
    assert v["gap_count"] == 1                       # the sample contains one interruption
    assert [d["id"] for d in s["diagnostics"]] == ["D1", "D2", "D3", "D4", "D5", "D6"]
    assert s["lineage"] == [{"stage": "P01", "variant": "v101", "label": "RAW observations", "value": 45_000}]
    assert s["parent"] is None and s["warnings"] == []

    # Dataset and metadata as P02 reads them
    df = pd.read_parquet(vroot / f"{PHASE}_dataset.parquet")
    assert list(df.columns)[0] == "segs" and df["segs"].dtype == "int64" and df["segs"].is_monotonic_increasing
    meta = json.loads((vroot / f"{PHASE}_metadata.json").read_text())
    assert meta["Tu"] == 10.0 and meta["stage"] == PHASE and meta["inputs"] == ["data/raw.csv"]
    assert meta["dataset_explored"] == "executions/01_explore/v101/01_explore_dataset.parquet"

    # No absolute paths in any generated JSON file
    for f in vroot.glob("*.json"):
        assert not [x for x in _strings(json.loads(f.read_text())) if x.startswith("/")], f.name

    assert R.check_variant(PHASE, "v101", project) == 0
    assert (vroot / f"{PHASE}_report.html").stat().st_size > 50_000   # figures embedded


def test_no_cleaning_reports_invalid_values(sample_project, make_variant, run_script):
    make_variant(PHASE, "v102", raw="data/raw.csv")                    # default: none
    assert run_script("01_explore.py", "v102").returncode == 0
    _, s, v = _results(sample_project, "v102")
    assert v["values_set_missing"] == 0 and v["invalid_values"] > 0 and v["missing_pct"] == 0
    assert any("cleaning_strategy is none" in lim for lim in s["limitations"])


# ------------------------------------------------------------
# Synthetic cases
# ------------------------------------------------------------

def _write_raw(project, rows, header="Timestamp,A,B,Label"):
    (project / "data" / "raw.csv").write_text(header + "\n" + "\n".join(rows) + "\n")


def test_full_cleaning_drops_rows_and_reports_data_problems(project, make_variant, run_script):
    _write_raw(project, [
        "2022-05-01 00:00:00,1.0,5.0,x",
        "2022-05-01 00:00:10,-999999,0.0,x",      # B=0 is an error value -> row fully missing
        "2022-05-01 00:00:20,2.0,5.0,x",
        "2022-05-01 00:00:20,3.0,5.0,x",          # duplicated timestamp
        "not a date,4.0,5.0,x",                   # unreadable timestamp
        "2022-05-01 00:01:30,5.0,5.0,x",          # interruption of 70 s
    ])
    make_variant(PHASE, "v101", raw="data/raw.csv", cleaning_strategy="full",
                 nan_values="[-999999]", error_values_by_column='{"B": [0]}')
    r = run_script("01_explore.py", "v101")
    assert r.returncode == 0, r.stderr
    _, s, v = _results(project)
    checks = {c["code"]: c["passed"] for c in s["validity_checks"]}
    assert checks["P01-V01"] is False                 # the unreadable timestamp is reported
    assert v["rows_removed"] == 2 and v["values_set_missing"] == 2
    assert v["duplicated_timestamps"] == 1 and v["gap_count"] == 1 and v["n_variables"] == 2
    lims = " ".join(s["limitations"])
    assert "Label" in lims and "B takes a single value" in lims
    assert R.check_variant(PHASE, "v101", project) == 1  # cannot be a parent


def test_missing_time_column_is_a_requirements_error(project, make_variant, run_script):
    _write_raw(project, ["1,2", "3,4"], header="A,B")
    make_variant(PHASE, "v101", raw="data/raw.csv")
    r = run_script("01_explore.py", "v101")
    assert r.returncode == 1
    assert "no time column" in r.stderr and "Traceback" not in r.stderr
    _, s, _ = _results(project)
    assert s["execution"]["status"] == "failed" and s["execution"]["failure"]["step"] == "check"


def test_raw_file_removed_after_variant_creation(project, make_variant, run_script):
    make_variant(PHASE, "v101", raw="data/raw.csv")
    (project / "data" / "raw.csv").unlink()
    r = run_script("01_explore.py", "v101")
    assert r.returncode == 1 and "RAW dataset not found" in r.stderr and "make data" in r.stderr
