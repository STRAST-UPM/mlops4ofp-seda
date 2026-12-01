"""P07 service: from raw measurements to the same windows and scores as the offline phases."""
import json
import threading

import numpy as np
import pyarrow.parquet as pq
import pytest

from mlops4ofp.serving.stream import PackageError, StreamService


@pytest.fixture
def package(month_lineage, make_variant, run_script):
    make_variant("06_packaging", "v601", parent_variants_f05="[v501, v502]")
    r = run_script("06_packaging.py", "v601")
    assert r.returncode == 0, r.stderr
    return month_lineage, month_lineage / "executions/06_packaging/v601/package"


def _raw_lines(project, n=None):
    lines = (project / "data" / "raw.csv").read_text().splitlines()[1:]
    return lines if n is None else lines[:n]


def _stream(service, lines, chunk):
    out = []
    for i in range(0, len(lines), chunk):
        out += service.process_csv("\n".join(lines[i:i + chunk]), detail=True)["windows"]
    return out


def test_service_rebuilds_the_windows_and_scores_of_the_offline_phases(package):
    project, pkg = package
    service = StreamService(pkg)
    windows = _stream(service, _raw_lines(project), 500)
    served = {w["t0"]: w for w in windows}

    p04 = pq.read_table(project / "executions/04_targetengineering/v401/04_targetengineering_dataset.parquet")
    t0 = p04.column("t0").to_numpy()
    inside = (t0 >= min(served)) & (t0 <= max(served))
    assert inside.sum() > 1000
    ow = p04.column("OW_events").to_pylist()
    mismatched = [int(t) for t, o, ok in zip(t0, ow, inside) if ok and served[int(t)]["ow_event_ids"] != o]
    assert mismatched == []                                       # same windows as P03/P04

    # same scores as the packaged model applied to the P04 windows
    m = service.models[0]
    rows = np.flatnonzero(inside)[:2000]
    arr = p04.column("OW_events").combine_chunks()
    off = arr.offsets.to_numpy().astype(np.int64)
    vals = arr.values.to_numpy()
    direct = np.asarray(m["model"](m["prep"].transform(off, vals, rows), training=False)).ravel()
    from_service = np.array([served[int(t0[r])]["predictions"][0]["score"] for r in rows])
    assert np.allclose(direct, from_service, atol=1e-5)


def test_rows_one_by_one_or_in_blocks_give_the_same_predictions(package):
    project, pkg = package
    lines = _raw_lines(project, 3000)
    one, block = StreamService(pkg), StreamService(pkg)
    a, b = _stream(one, lines, 1), _stream(block, lines, 700)
    # the same windows; scores equal up to rounding (a model may compute one window or a batch
    # in a different floating-point order)
    strip = lambda ws: [{k: v for k, v in w.items() if k != "predictions"} for w in ws]  # noqa: E731
    assert strip(a) == strip(b)
    sa = np.array([p["score"] for w in a for p in w["predictions"]])
    sb = np.array([p["score"] for w in b for p in w["predictions"]])
    assert np.allclose(sa, sb, atol=1e-5)


def test_http_and_memory_give_the_same_predictions(package):
    from werkzeug.serving import make_server
    import http.client

    from mlops4ofp.serving.app import create_app

    project, pkg = package
    lines = _raw_lines(project, 2500)
    memory = _stream(StreamService(pkg), lines, 250)
    server = make_server("127.0.0.1", 0, create_app(StreamService(pkg)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
    http_windows = []
    for i in range(0, len(lines), 250):
        conn.request("POST", "/predict?detail=1", body="\n".join(lines[i:i + 250]), headers={"Content-Type": "text/csv"})
        http_windows += json.loads(conn.getresponse().read())["windows"]
    conn.request("GET", "/models")
    names = {m["prediction_name"] for m in json.loads(conn.getresponse().read())["models"]}
    server.shutdown()
    assert http_windows == memory and names == {"Month_target"}


def test_bad_rows_and_modified_packages_are_refused(package):
    project, pkg = package
    service = StreamService(pkg)
    with pytest.raises(ValueError, match="values"):
        service.process_csv("2022-08-01 00:00:01,1,2,3")
    first = _raw_lines(project, 2)
    service.process_csv(first[1])
    assert service.process_csv(first[0])["rejected_rows"] == 1      # older than the last accepted row
    (pkg / "pipeline.json").write_text((pkg / "pipeline.json").read_text() + " ")
    with pytest.raises(PackageError, match="pipeline.json"):
        StreamService(pkg)
