"""Stage Report: summary schema, builders and rendering (mlops4ofp/tools/report.py)."""
import copy
import json
import re

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import readiness, validity, warning  # noqa: E402

SECTIONS = ["Output summary", "Quality indicators", "Warnings and limitations", "Diagnostics"]


def _p01_summary(project):
    """A complete P01 summary, as a phase would build it."""
    vroot = project / "executions" / "01_explore" / "v101"
    (vroot / "figures").mkdir(parents=True)
    fig = vroot / "figures" / "01_missing.png"
    plt.figure(figsize=(3, 2))
    plt.bar(["a", "b"], [1, 2])
    plt.savefig(fig)
    plt.close()

    s = R.new_summary("01_explore", "v101")
    s["inputs"].append(R.input_entry("data/raw.csv", project, "raw_dataset"))
    R.extend_lineage(s, None, R.lineage_entry(s, "RAW observations", 3887242))
    s["configuration"] = R.configuration(
        "01_explore", {"cleaning_strategy": "basic", "raw_dataset_path": "data/raw.csv"}, project)
    s["output_summary"] += [R.item("n_observations", "Observations", 3887242),
                            R.item("tu", "Sampling interval Tu", 10.0, "s")]
    s["validity_checks"].append(validity("P01-V01", "Timestamps are monotonic", True))
    s["quality_indicators"].append(R.item("missing_pct", "Missing values", 0.62345, "%"))
    s["diagnostics"] += [
        {"id": "D1", "type": "figure", "title": "Missing values", "caption": "Share per variable.",
         "path": R.artifact_entry(fig, project, "figure")["path"]},
        {"id": "D2", "type": "table", "title": "Gaps", "caption": "Largest gaps.",
         "columns": ["start", "seconds"], "rows": [["2022-05-01", 3600]]},
    ]
    s["limitations"].append("Variable X is constant.")
    s["artifacts"].append(R.artifact_entry(vroot / "figures", project, "figures"))
    R.finish_summary(s)
    return s, vroot


# ------------------------------------------------------------
# Schema
# ------------------------------------------------------------

def test_complete_summary_is_valid(project):
    s, _ = _p01_summary(project)
    assert R.validate_summary(s) == []
    assert s["parent"] is None
    assert s["stage"] == {"id": "P01", "name": "Explore", "crisp_dm": "Data Understanding",
                          "folder": "01_explore"}
    assert s["execution"]["status"] == "completed"


def test_p02_summary_has_parent():
    s = R.new_summary("02_prepareeventsds", "v201", "v101")
    assert s["parent"] == {"stage": "P01", "variant": "v101"}


@pytest.mark.parametrize("change, where", [
    (lambda s: s["inputs"].append({"role": "x", "path": "/abs/raw.csv", "bytes": 1, "sha256": None}), "inputs"),
    (lambda s: s["artifacts"].append({"role": "x", "path": "../up.csv", "bytes": 1, "format": "csv"}), "artifacts"),
    (lambda s: s["validity_checks"].append({"code": "V1", "description": "x", "passed": True}), "validity_checks"),
    (lambda s: s["execution"].update(status="good"), "execution"),
    (lambda s: s.pop("warnings"), "(root)"),
    (lambda s: s.update(extra=1), "(root)"),
    (lambda s: s["output_summary"].append({"key": "Bad Key", "label": "x", "value": 1, "unit": ""}), "output_summary"),
])
def test_invalid_summaries_are_rejected(project, change, where):
    s, _ = _p01_summary(project)
    bad = copy.deepcopy(s)
    change(bad)
    errors = R.validate_summary(bad)
    assert errors and any(e.startswith(where) for e in errors), errors


def test_write_summary_refuses_invalid(project):
    s, vroot = _p01_summary(project)
    s["inputs"][0]["path"] = "/abs/raw.csv"
    with pytest.raises(ValueError, match="stage_summary_schema"):
        R.write_summary(s, vroot)
    assert not R.summary_path(vroot).exists()


def test_write_and_load_summary(project):
    s, vroot = _p01_summary(project)
    path = R.write_summary(s, vroot)
    assert path.name == "01_explore_summary.json"
    assert R.load_summary("01_explore", "v101", project) == json.loads(path.read_text())


def test_builders_used_from_p02_onwards_are_valid():
    s = R.new_summary("03_preparewindowsds", "v301", "v201")
    s["parent_readiness"].append(readiness("P03-R01", "The parent has 412,903 events.", 412903))
    s["warnings"].append(warning("P03-W01", "3.10 % of windows were discarded (initial threshold 1 %).", 3.1, 1.0))
    R.finish_summary(s, status="failed",
                     failure={"step": "execute", "message": "x", "hint": "y"})
    assert R.validate_summary(s) == []


def test_lineage_extends_the_parent_chain():
    p1 = R.new_summary("01_explore", "v101")
    R.extend_lineage(p1, None, R.lineage_entry(p1, "RAW observations", 100))
    p2 = R.new_summary("02_prepareeventsds", "v201", "v101")
    R.extend_lineage(p2, p1, R.lineage_entry(p2, "Events", 40))
    assert [(e["stage"], e["value"]) for e in p2["lineage"]] == [("P01", 100), ("P02", 40)]


def test_configuration_marks_defaults(project):
    conf = {c["name"]: c for c in R.configuration(
        "01_explore", {"cleaning_strategy": "basic", "raw_dataset_path": "data/raw.csv"}, project)}
    assert conf["cleaning_strategy"]["default"] == "none"
    assert conf["raw_dataset_path"]["default"] == "data/raw.csv"
    assert conf["cleaning_strategy"]["usage"] == "used_here"


def test_input_entry_fingerprint(project):
    e = R.input_entry(project / "data" / "raw.csv", project, "raw")
    assert e["path"] == "data/raw.csv" and e["bytes"] > 0 and re.fullmatch(r"[0-9a-f]{64}", e["sha256"])


# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------

@pytest.mark.parametrize("value, unit, text", [
    (3887242, "", "3,887,242"),
    (0.62345, "%", "0.62 %"),
    (12.0, "%", "12.00 %"),
    (10.0, "s", "10 s"),
    (1234.567, "", "1,234.6"),
    (3.14159, "", "3.14"),
    (0.000123, "", "0.000123"),
    (None, "s", "—"),
    (True, "", "yes"),
    ([1, 2], "", "[1, 2]"),
    ("synchro", "", "synchro"),
])
def test_value_formatting(value, unit, text):
    assert R.fmt_value(value, unit) == text


def test_report_has_header_and_all_sections_in_order(project):
    s, vroot = _p01_summary(project)
    html = R.render_report(s, vroot).read_text()
    headings = re.findall(r'<h2><span class="n">(\w+)</span>(.*?)</h2>', html)
    assert headings == [(str(i), name) for i, name in enumerate(SECTIONS, start=1)] + [("A", "Details")]
    for label in ("Stage", "Variant", "Parameters", "Status"):
        assert f"<th>{label}</th>" in html
    for part in ("A1. Configuration", "A2. Inputs, lineage and parent readiness", "A3. Validity checks",
                 "A4. Generated artifacts and environment"):
        assert part in html
    assert "<th>Prediction</th>" not in html          # only from P04 onwards
    assert "3,887,242" in html and "0.62 %" in html
    assert "first stage and has no parent" in html     # P01: no readiness
    assert "has no thresholds" in html                 # P01: no warnings


def test_report_is_self_contained(project):
    s, vroot = _p01_summary(project)
    html = R.render_report(s, vroot).read_text()
    assert re.search(r'<img src="data:image/png;base64,', html)
    assert not re.search(r'(src|href)="(https?:|//|/|figures/)', html)
    assert "<link" not in html and "<script" not in html


def test_report_of_a_failed_run_shows_the_failure(project):
    s = R.new_summary("02_prepareeventsds", "v201", "v101")
    R.finish_summary(s, status="failed", failure={
        "step": "check", "message": "The parent has no results.", "hint": "Run make script1-run."})
    vroot = project / "executions" / "02_prepareeventsds" / "v201"
    vroot.mkdir()
    html = R.render_report(s, vroot).read_text()
    assert "The run failed during the “check” step." in html
    assert "Run make script1-run." in html
    assert "P01 / v101" in html


def test_missing_figure_is_reported_not_fatal(project):
    s, vroot = _p01_summary(project)
    s["diagnostics"][0]["path"] = "executions/01_explore/v101/figures/none.png"
    assert "Figure not found" in R.render_report(s, vroot).read_text()
