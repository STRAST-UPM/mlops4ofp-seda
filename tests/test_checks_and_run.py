"""Requirements, thresholds (checks.py) and the common run skeleton (run_context.run_phase)."""
import json
import subprocess
import sys
import textwrap

import pytest

from mlops4ofp.tools import report as R
from mlops4ofp.tools.checks import RequirementsError, load_thresholds, require_usable_parent, validity


def _write_parent(project, status="completed", passed=True):
    vroot = project / "executions" / "01_explore" / "v101"
    vroot.mkdir(parents=True, exist_ok=True)
    s = R.new_summary("01_explore", "v101")
    s["validity_checks"].append(validity("P01-V01", "x", passed))
    failure = None if status == "completed" else {"step": "execute", "message": "m", "hint": "h"}
    R.finish_summary(s, status=status, failure=failure)
    R.write_summary(s, vroot)


# ------------------------------------------------------------
# require_usable_parent
# ------------------------------------------------------------

def test_p01_has_no_parent_to_check(project):
    assert require_usable_parent("01_explore", None, project) is None


def test_parent_without_results_is_refused(project):
    with pytest.raises(RequirementsError, match="no results yet") as e:
        require_usable_parent("02_prepareeventsds", "v101", project)
    assert "make script1-run VARIANT=v101" in e.value.hint
    assert e.value.exit_code == 1


def test_failed_parent_is_refused(project):
    _write_parent(project, status="failed")
    with pytest.raises(RequirementsError, match="did not complete"):
        require_usable_parent("02_prepareeventsds", "v101", project)


def test_parent_with_failed_validity_check_is_refused(project):
    _write_parent(project, passed=False)
    with pytest.raises(RequirementsError, match="P01-V01"):
        require_usable_parent("02_prepareeventsds", "v101", project)


def test_usable_parent_returns_its_summary(project):
    _write_parent(project)
    assert require_usable_parent("02_prepareeventsds", "v101", project)["variant"] == "v101"


# ------------------------------------------------------------
# thresholds.yaml
# ------------------------------------------------------------

def test_thresholds(project):
    assert load_thresholds("01_explore", project) == {}
    path = project / "executions" / "03_preparewindowsds" / "thresholds.yaml"
    path.write_text("P03-W01:\n  threshold: 5.0\n  description: Discarded windows (%)\n")
    assert load_thresholds("03_preparewindowsds", project)["P03-W01"]["threshold"] == 5.0
    path.write_text("P03-W01:\n  description: no threshold\n")
    with pytest.raises(RequirementsError, match="threshold"):
        load_thresholds("03_preparewindowsds", project)


# ------------------------------------------------------------
# run_phase: exit codes, log, re-runs, reports of failed runs
# ------------------------------------------------------------

DUMMY_PHASE = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, os.getcwd())
    from mlops4ofp.tools.run_context import run_phase
    from mlops4ofp.tools.checks import RequirementsError, validity

    def main(run):
        mode = os.environ.get("MODE", "ok")
        run.step("check")
        if mode == "requirements":
            raise RequirementsError("The RAW file is empty.", "Run make data.")
        run.step("execute")
        if mode == "bug":
            1 / 0
        run.step("assess")
        run.summary["validity_checks"].append(validity("P01-V01", "Output written", True))
        run.step("document")
        (run.variant_root / "out.txt").write_text("result")

    run_phase("01_explore", main)
""")


@pytest.fixture
def run_dummy(project, make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    script = project / "dummy_phase.py"
    script.write_text(DUMMY_PHASE)

    def _run(mode="ok", variant="v101", debug=False):
        env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "MODE": mode, "DEBUG": "1" if debug else "0"}
        return subprocess.run([sys.executable, str(script), "--variant", variant],
                              cwd=project, env=env, capture_output=True, text=True)
    return _run


def _summary(project):
    return json.loads((project / "executions/01_explore/v101/01_explore_summary.json").read_text())


def test_completed_run(project, run_dummy):
    r = run_dummy()
    assert r.returncode == 0, r.stderr
    vroot = project / "executions/01_explore/v101"
    for name in ("01_explore_summary.json", "01_explore_report.html", "logs/run.log", "out.txt"):
        assert (vroot / name).exists(), name
    assert _summary(project)["execution"]["status"] == "completed"
    assert "Step 5/5" in r.stdout


def test_requirements_failure_exit_1_without_traceback(project, run_dummy):
    r = run_dummy("requirements")
    assert r.returncode == 1
    assert "What happened: The RAW file is empty." in r.stderr
    assert "What to do:    Run make data." in r.stderr
    assert "Traceback" not in r.stderr + r.stdout
    failure = _summary(project)["execution"]["failure"]
    assert failure == {"step": "check", "message": "The RAW file is empty.", "hint": "Run make data."}


def test_unexpected_error_exit_2_traceback_only_in_log(project, run_dummy):
    r = run_dummy("bug")
    assert r.returncode == 2
    assert "ZeroDivisionError" in r.stderr and "Traceback" not in r.stderr
    assert "Traceback" in (project / "executions/01_explore/v101/logs/run.log").read_text()
    assert _summary(project)["execution"]["failure"]["step"] == "execute"
    assert "Traceback" in run_dummy("bug", debug=True).stderr


def test_rerun_replaces_previous_results(project, run_dummy):
    vroot = project / "executions/01_explore/v101"
    assert run_dummy().returncode == 0
    (vroot / "published.dvc").write_text("dvc")
    r = run_dummy("requirements")
    assert "Re-run" in r.stdout and "publish it again" in r.stdout
    assert not (vroot / "out.txt").exists()          # old result removed
    assert (vroot / "params.yaml").exists() and (vroot / "published.dvc").exists()


def test_missing_variant_exit_1(run_dummy):
    r = run_dummy(variant="v199")
    assert r.returncode == 1 and "make variant1 VARIANT=v199" in r.stderr
