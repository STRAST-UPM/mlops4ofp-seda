"""P06 — Packaging: parameters, a package of two models of a real lineage, models from different P03."""
import hashlib
import json

import pyarrow.parquet as pq
import pytest
import yaml

from mlops4ofp.tools import report as R

PHASE = "06_packaging"


def test_parents_must_be_a_list_of_existing_p05_variants(project, make_variant):
    (project / "executions/05_modeling/variants.yaml").write_text("variants:\n  v501: {}\n  v502: {}\n")
    with pytest.raises(ValueError, match="format"):
        make_variant(PHASE, "v601", parent_variants_f05="[v501, x502]")
    with pytest.raises(ValueError, match="do not exist"):
        make_variant(PHASE, "v601", parent_variants_f05="[v501, v509]")
    with pytest.raises(ValueError, match="Repeated"):
        make_variant(PHASE, "v601", parent_variants_f05="[v501, v501]")
    make_variant(PHASE, "v601", parent_variants_f05="[v501, v502]")
    reg = yaml.safe_load((project / f"executions/{PHASE}/variants.yaml").read_text())["variants"]["v601"]
    assert reg["parent_variants_f05"] == ["v501", "v502"]


def test_package_of_two_models(month_lineage, make_variant, run_script):
    project = month_lineage
    make_variant(PHASE, "v601", parent_variants_f05="[v501, v502]")
    r = run_script(f"{PHASE}.py", "v601")
    assert r.returncode == 0, r.stdout + r.stderr

    vroot = project / "executions" / PHASE / "v601"
    s = json.loads((vroot / f"{PHASE}_summary.json").read_text())
    assert R.validate_summary(s) == [] and R.check_variant(PHASE, "v601", project) == 0, s["validity_checks"]
    assert s["parent"] == {"stage": "P05", "variant": ["v501", "v502"]}
    assert s["prediction_name"] == "Month_target"

    pkg = vroot / "package"
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["temporal_regime"] == {"Tu": 10.0, "OW": 60, "LT": 30, "PW": 20}
    pipeline = json.loads((pkg / "pipeline.json").read_text())
    assert pipeline["lineage"] == {"P01": "v101", "P02": "v201", "P03": "v301"}
    assert len(pipeline["raw"]["variables"]) == 17 and pipeline["windows"]["t0_origin"] > 0
    assert hashlib.sha256((pkg / "pipeline.json").read_bytes()).hexdigest() == manifest["pipeline"]["sha256"]
    for m in manifest["models"]:
        for f in m["files"].values():
            assert hashlib.sha256((pkg / f["path"]).read_bytes()).hexdigest() == f["sha256"]
        replay = pq.read_table(pkg / m["files"]["replay"]["path"])
        assert replay.column_names == ["t0", "OW_events", "label", "episode"]
        splits = pq.read_table(project / f"executions/05_modeling/{m['p05_variant']}/05_modeling_splits.parquet").to_pandas()
        assert replay.num_rows == int((splits["partition"] == 2).sum())


def test_models_from_different_p03_are_refused(month_lineage, make_variant, run_script):
    project = month_lineage
    prep_path = next((project / "executions/05_modeling/v502/models").iterdir()) / "preprocessing.json"
    prep = json.loads(prep_path.read_text())
    prep["lineage"]["P03"] = "v302"
    prep_path.write_text(json.dumps(prep))
    make_variant(PHASE, "v601", parent_variants_f05="[v501, v502]")
    r = run_script(f"{PHASE}.py", "v601")
    assert r.returncode == 1 and "same P03" in r.stderr
