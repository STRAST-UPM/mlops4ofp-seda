"""
Traceability contract: the stage catalogue and `make variantN`
(params_manager.create_named_variant).
"""
import pytest
import yaml

from mlops4ofp.tools.traceability import find_children, load_stages, stage_info


# ------------------------------------------------------------
# Stage catalogue (traceability_schema.yaml → stages)
# ------------------------------------------------------------

def test_stages_are_p01_to_p07_in_order():
    stages = load_stages()
    assert [s["id"] for s in stages.values()] == [f"P0{i}" for i in range(1, 8)]
    for folder, s in stages.items():
        assert folder.startswith(s["id"][1:] + "_")
        assert s["name"] and s["crisp_dm"] and s["purpose"]


def test_p01_is_the_only_stage_without_parent():
    stages = load_stages()
    assert stages["01_explore"]["parent"] is None
    for folder, s in stages.items():
        if folder != "01_explore":
            assert s["parent"] in stages, f"{folder}: parent must be an existing stage"
            assert stage_info(s["parent"])["id"] < s["id"], "parent must be an earlier stage"


def test_unknown_phase_is_reported():
    with pytest.raises(ValueError, match="Unknown phase"):
        stage_info("99_nothing")


# ------------------------------------------------------------
# make variantN
# ------------------------------------------------------------

def _registry(project, phase):
    return yaml.safe_load((project / "executions" / phase / "variants.yaml").read_text())["variants"]


def test_p01_variant_is_created_and_registered(project, make_variant):
    vdir = make_variant("01_explore", "v101", raw="data/raw.csv")
    params = yaml.safe_load((vdir / "params.yaml").read_text())
    assert params["raw_dataset_path"] == "data/raw.csv"
    entry = _registry(project, "01_explore")["v101"]
    assert entry["params_path"] == "executions/01_explore/v101/params.yaml"
    assert "parent_variant" not in entry


def test_absolute_path_inside_project_is_stored_relative(project, make_variant):
    vdir = make_variant("01_explore", "v101", raw=str(project / "data" / "raw.csv"))
    assert yaml.safe_load((vdir / "params.yaml").read_text())["raw_dataset_path"] == "data/raw.csv"


def test_path_outside_project_is_refused(project, make_variant, tmp_path):
    outside = tmp_path / "elsewhere.csv"
    outside.write_text("x\n")
    with pytest.raises(ValueError, match="outside the project"):
        make_variant("01_explore", "v101", raw=str(outside))
    assert not (project / "executions" / "01_explore" / "v101").exists()


def test_p01_refuses_a_parent(make_variant):
    with pytest.raises(ValueError):
        make_variant("01_explore", "v101", raw="data/raw.csv", parent_variant="v100")


def test_p02_requires_a_parent(project, make_variant):
    with pytest.raises(ValueError, match="parent_variant"):
        make_variant("02_prepareeventsds", "v201")
    assert not (project / "executions" / "02_prepareeventsds" / "v201").exists()


def test_p02_parent_must_exist(project, make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    with pytest.raises(ValueError, match="do not exist"):
        make_variant("02_prepareeventsds", "v201", parent_variant="v199")
    assert not (project / "executions" / "02_prepareeventsds" / "v201").exists()


def test_parent_name_format_is_checked(make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    with pytest.raises(ValueError, match="expected format"):
        make_variant("02_prepareeventsds", "v201", parent_variant="x101")


def test_lineage_is_registered_and_children_found(project, make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    make_variant("02_prepareeventsds", "v201", parent_variant="v101")
    entry = _registry(project, "02_prepareeventsds")["v201"]
    assert entry["parent_phase"] == "01_explore"
    assert entry["parent_variant"] == "v101"
    assert find_children("01_explore", "v101") == ["02_prepareeventsds:v201"]


def test_duplicate_and_bad_names_are_refused(make_variant):
    make_variant("01_explore", "v101", raw="data/raw.csv")
    with pytest.raises(ValueError, match="already exists"):
        make_variant("01_explore", "v101", raw="data/raw.csv")
    with pytest.raises(ValueError, match="Invalid variant name"):
        make_variant("01_explore", "v1", raw="data/raw.csv")


def test_invalid_parameter_value_creates_nothing(project, make_variant):
    with pytest.raises(ValueError, match="cleaning_strategy"):
        make_variant("01_explore", "v101", raw="data/raw.csv", cleaning_strategy="everything")
    assert not (project / "executions" / "01_explore" / "v101").exists()
    assert _registry(project, "01_explore") == {}
