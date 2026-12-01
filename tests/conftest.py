"""
Shared fixtures of the platform tests (make test).

Tests never touch the real executions/: each test gets a small copy of the
project in a temporary folder (code, schemas, base parameters, empty variant
registries and a tiny RAW file).
"""
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TINY_RAW = (
    "Timestamp,Battery_Active_Power,PVPCS_Active_Power\n"
    "2022-05-01 00:00:01,0.0,1.0\n"
    "2022-05-01 00:00:11,0.5,1.5\n"
    "2022-05-01 00:00:21,1.0,2.0\n"
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An isolated copy of the project; the working directory is its root."""
    root = tmp_path / "project"
    root.mkdir()
    shutil.copytree(REPO_ROOT / "mlops4ofp", root / "mlops4ofp",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for phase_dir in sorted((REPO_ROOT / "executions").iterdir()):
        base = phase_dir / "base_params.yaml"
        if base.is_file():
            (root / "executions" / phase_dir.name).mkdir(parents=True)
            shutil.copy(base, root / "executions" / phase_dir.name / "base_params.yaml")
            (root / "executions" / phase_dir.name / "variants.yaml").write_text("variants: {}\n")
    (root / "data").mkdir()
    (root / "data" / "raw.csv").write_text(TINY_RAW)
    # Some tools resolve executions/ relative to the working directory (as with make)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def make_variant(project):
    """Create a variant as `make variantN` does: make_variant(phase, variant, raw=None, **params)."""
    from mlops4ofp.tools.params_manager import ParamsManager

    def _make(phase, variant, raw=None, **params):
        sets = [f"{k}={v}" for k, v in params.items()]
        ParamsManager(phase, project).create_named_variant(variant, raw_path_from_make=raw,
                                                           extra_params=sets)
        return project / "executions" / phase / variant
    return _make


# ------------------------------------------------------------
# Real-data sample and phase runs
# ------------------------------------------------------------

RAW_GZ = REPO_ROOT / "data" / "raw.csv.gz"
# Rows 790,000-835,000 of the RAW data (about 5 days): they include one interruption
# of the series and several runs of the invalid value -999999.
SAMPLE_FIRST_ROW, SAMPLE_ROWS = 790_000, 45_000


@pytest.fixture(scope="session")
def raw_sample_csv(tmp_path_factory):
    """A deterministic sample of the real RAW data, built from data/raw.csv.gz."""
    import pandas as pd

    if not RAW_GZ.is_file():
        pytest.fail("data/raw.csv.gz not found: put the dataset file raw.csv.gz in data/ "
                    "(the phase tests use a sample of it).")
    path = tmp_path_factory.mktemp("sample") / "raw_sample.csv"
    pd.read_csv(RAW_GZ, skiprows=range(1, SAMPLE_FIRST_ROW + 1), nrows=SAMPLE_ROWS).to_csv(path, index=False)
    return path


@pytest.fixture
def run_script(project):
    """Run scripts/<name>.py --variant V in the project copy, as make scriptN-run does."""
    import os
    import subprocess

    def _run(script, variant, **env):
        (project / "scripts").mkdir(exist_ok=True)
        shutil.copy(REPO_ROOT / "scripts" / script, project / "scripts" / script)
        full_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(project), **env}
        full_env.pop("MLFLOW_TRACKING_URI", None)  # no MLflow in tests
        return subprocess.run([sys.executable, f"scripts/{script}", "--variant", variant],
                              cwd=project, env=full_env, capture_output=True, text=True)
    return _run


# ------------------------------------------------------------
# A real lineage P01 -> P05 on one month of data (for P06 and P07)
# ------------------------------------------------------------

MONTH_FIRST_ROW, MONTH_ROWS = 790_000, 30 * 8640      # 30 days from the same point as the sample


@pytest.fixture(scope="session")
def raw_month_csv(tmp_path_factory):
    import pandas as pd

    if not RAW_GZ.is_file():
        pytest.fail("data/raw.csv.gz not found: put the dataset file raw.csv.gz in data/.")
    path = tmp_path_factory.mktemp("month") / "raw_month.csv"
    pd.read_csv(RAW_GZ, skiprows=range(1, MONTH_FIRST_ROW + 1), nrows=MONTH_ROWS).to_csv(path, index=False)
    return path


@pytest.fixture
def month_lineage(project, raw_month_csv, make_variant, run_script):
    """
    P01 v101 → P02 v201 → P03 v301 (OW 60, LT 30, PW 20, Δc 2160) → P04 v401 (the event found in
    the most prediction windows) → P05 v501 (dense_bow) and v502 (cnn1d), all on one month of real data.
    Returns the project folder.
    """
    import json

    shutil.copy(raw_month_csv, project / "data" / "raw.csv")
    for f in ("02_prepareeventsds", "03_preparewindowsds", "04_targetengineering", "05_modeling", "06_packaging"):
        shutil.copy(REPO_ROOT / "executions" / f / "thresholds.yaml", project / "executions" / f)

    def run(script, variant):
        r = run_script(script, variant)
        assert r.returncode == 0, r.stdout + r.stderr

    make_variant("01_explore", "v101", raw="data/raw.csv", cleaning_strategy="basic", nan_values="[-999999]")
    run("01_explore.py", "v101")
    make_variant("02_prepareeventsds", "v201", parent_variant="v101", band_thresholds_pct="[40, 60, 80]",
                 event_strategy="transitions", nan_handling="keep")
    run("02_prepareeventsds.py", "v201")
    make_variant("03_preparewindowsds", "v301", parent_variant="v201", OW="60", LT="30", PW="20",
                 window_strategy="synchro", nan_strategy="discard")
    run("03_preparewindowsds.py", "v301")
    p03 = json.loads((project / "executions/03_preparewindowsds/v301/03_preparewindowsds_summary.json").read_text())
    target = next(d for d in p03["diagnostics"] if d["id"] == "D5")["rows"][0][1]
    make_variant("04_targetengineering", "v401", parent_variant="v301", prediction_name="Month_target",
                 prediction_objective="{operator: OR, events: [" + target + "]}")
    run("04_targetengineering.py", "v401")
    for v, family in (("v501", "dense_bow"), ("v502", "cnn1d")):
        make_variant("05_modeling", v, parent_variant="v401", model_family=family, imbalance_strategy="rare_events",
                     imbalance_max_majority="5000", epochs="1", max_trials="1")
        run("05_modeling.py", v)
    return project
