"""No absolute paths in generated files (run_context.rel / relativize and the shared writers)."""
import json

import pytest

from mlops4ofp.tools.artifacts import save_params_and_metadata
from mlops4ofp.tools.run_context import rel, relativize
from mlops4ofp.tools.traceability import write_metadata


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_rel(project):
    assert rel(project / "data" / "raw.csv", project) == "data/raw.csv"
    assert rel("data/raw.csv", project) == "data/raw.csv"
    assert rel("./data/../data/raw.csv", project) == "data/raw.csv"
    with pytest.raises(ValueError, match="outside the project"):
        rel("/etc/hosts", project)
    with pytest.raises(ValueError, match="outside the project"):
        rel("../x.csv", project)


def test_relativize_nested(project):
    obj = {"a": project / "x", "b": [str(project / "y"), "text"], "c": 3}
    assert relativize(obj, project) == {"a": "x", "b": ["y", "text"], "c": 3}


def test_shared_writers_store_relative_paths(project):
    vroot = project / "executions" / "01_explore" / "v101"
    vroot.mkdir()
    save_params_and_metadata(
        phase="01_explore", variant="v101", variant_root=vroot,
        raw_path=project / "data" / "raw.csv",
        gen_params={"dataset": str(vroot / "d.parquet")},
        metadata_extra={"dataset_explored": vroot / "d.parquet"},
    )
    write_metadata("02_prepareeventsds", "v201", "v101",
                   inputs=[str(vroot / "d.parquet")], outputs=[str(project / "out.parquet")],
                   params={}, metadata_path=str(project / "executions" / "02_x" / "v201" / "m.json"))

    files = [vroot / "01_explore_params.json", vroot / "01_explore_metadata.json",
             project / "executions" / "02_x" / "v201" / "m.json"]
    for f in files:
        data = json.loads(f.read_text())
        absolute = [s for s in _strings(data) if s.startswith("/")]
        assert absolute == [], f"{f.name} contains absolute paths: {absolute}"
    meta = json.loads((vroot / "01_explore_metadata.json").read_text())
    assert meta["raw_file"] == "data/raw.csv"
    assert meta["dataset_explored"] == "executions/01_explore/v101/d.parquet"
