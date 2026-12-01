"""P07 — Deploy-run: the phase on a real lineage (memory and HTTP), and the evaluation of an external log."""
import gzip
import json
import os

import pytest

from mlops4ofp.tools import report as R

PHASE = "07_deployrun"


@pytest.fixture
def deployed(month_lineage, make_variant, run_script):
    make_variant("06_packaging", "v601", parent_variants_f05="[v501, v502]")
    r = run_script("06_packaging.py", "v601")
    assert r.returncode == 0, r.stderr
    return month_lineage


def _summary(project, v):
    return json.loads((project / f"executions/{PHASE}/{v}/{PHASE}_summary.json").read_text())


def test_parameters_are_checked(project, make_variant):
    (project / "executions/06_packaging/variants.yaml").write_text("variants:\n  v601: {}\n")
    for bad in ({"transport": "ftp"}, {"chunk": "0"}, {"tu_real": "-1"}, {"period": "everything"}):
        with pytest.raises(ValueError):
            make_variant(PHASE, "v701", parent_variant="v601", **bad)


def test_period_all_replays_the_whole_dataset(deployed, make_variant, run_script):
    """PERIOD=all reads the raw file lazily and still reproduces the offline model on the test windows."""
    project = deployed
    make_variant(PHASE, "v702", parent_variant="v601", period="all", chunk="500", tu_real="0", transport="memory")
    r = run_script(f"{PHASE}.py", "v702")
    assert r.returncode == 0, r.stdout + r.stderr
    s = _summary(project, "v702")
    assert R.validate_summary(s) == []
    assert all(c["passed"] for c in s["validity_checks"]), s["validity_checks"]
    assert not (project / "executions" / PHASE / "v702" / f"{PHASE}_replay_rows.csv").exists()


@pytest.mark.parametrize("transport", ["memory", "http"])
def test_replay_reproduces_the_offline_model(deployed, make_variant, run_script, transport):
    project = deployed
    make_variant(PHASE, "v701", parent_variant="v601", period="test", chunk="50", tu_real="0", transport=transport)
    r = run_script(f"{PHASE}.py", "v701")
    assert r.returncode == 0, r.stdout + r.stderr
    s = _summary(project, "v701")
    assert R.validate_summary(s) == []
    assert all(c["passed"] for c in s["validity_checks"]), s["validity_checks"]
    q = {i["key"]: i["value"] for i in s["quality_indicators"]}
    # same decision on every window (one window per request vs a batch of P05)
    assert q["failed_requests"] == 0 and q["windows_changed"] == 0
    vroot = project / f"executions/{PHASE}/v701"
    for name in ("07_deployrun_replay_log.jsonl.gz", "07_deployrun_predictions.parquet", "07_deployrun_replay_rows.csv"):
        assert (vroot / name).is_file()


def test_external_log_is_evaluated_like_the_replay(deployed, make_variant, run_script):
    project = deployed
    make_variant(PHASE, "v701", parent_variant="v601", period="test", chunk="200", tu_real="0", transport="memory")
    assert run_script(f"{PHASE}.py", "v701").returncode == 0
    # a log as the curl script writes it: one line {"rows": [...], "response": {...}} per request
    log = project / "curl_log.jsonl"
    with gzip.open(project / f"executions/{PHASE}/v701/{PHASE}_replay_log.jsonl.gz", "rt") as f, open(log, "w") as out:
        for line in f:
            rec = json.loads(line)
            out.write(json.dumps({"rows": rec["rows"], "response": rec["response"]}) + "\n")
    make_variant(PHASE, "v702", parent_variant="v601", period="test", transport="memory")
    r = run_script(f"{PHASE}.py", "v702", P07_EXTERNAL_LOG=str(log))
    assert r.returncode == 0, r.stdout + r.stderr
    a, b = _summary(project, "v701"), _summary(project, "v702")
    rows = lambda s: next(d for d in s["diagnostics"] if d["id"] == "D1")["rows"]  # noqa: E731
    assert [x[:4] for x in rows(a)] == [x[:4] for x in rows(b)]
