#!/usr/bin/env python3
"""
P07 — Deploy-run (CRISP-DM: Deployment, serving and validation)

Deploys the P06 package as a prediction service and checks it with the raw
measurements, as the sensors of the microgrid would send them:

    replay client ── rows "time,value1,…" (one per Tu, at TU_REAL seconds per Tu) ──►
    Flask service (mlops4ofp/serving): cleaning (P01) → events (P02) → windows (P03)
                                       → the N packaged models → named predictions
    ◄── predictions (prediction name, score, alarm) ── saved with every request in the replay log

The windows rebuilt by the service and the predictions are then compared with the
offline phases on the same windows: the service must reproduce what the model
did in evaluation (exercise question: does the packaged prediction service
reproduce the behaviour observed during model evaluation?).

Usage (inside the container):
    make variant7 VARIANT=v701 PARENT=v601 [PERIOD=test_incidents|test|range FROM=… TO=…] \\
         [CHUNK=1] [TU_REAL=0.01] [TRANSPORT=http|memory]
    make script7-run VARIANT=v701
    make serve7 VARIANT=v701       # the service alone, port 8000, for curl from the computer
    make evaluate7 VARIANT=v701 LOG=<file>   # evaluate a replay made with curl

Steps: 1 load → 2 check (requirements, parent readiness) → 3 execute (replay)
→ 4 assess (validity, indicators, warnings) → 5 document. The common parts are
done by run_context.run_phase().
"""
import gzip
import itertools
from array import array
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # figures are written to files, no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# Make the project importable when run as `python scripts/07_deployrun.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import (  # noqa: E402
    ExecutionError, RequirementsError, load_thresholds, readiness, require_file, require_usable_parent, validity,
    warning,
)
from mlops4ofp.tools.evaluation import cover_seconds, incident_evaluation, pr_auc, scores_at  # noqa: E402
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "07_deployrun"
PARENT_PHASE = "06_packaging"
SEGMENT_GAP_S = 86400        # test windows more than a day apart belong to different test blocks


# ============================================================
# HELPERS (replay)
# ============================================================

def to_text(sec) -> str:
    return str(np.datetime64(int(sec), "s")).replace("T", " ")


def segments(t0: np.ndarray, gap_s: float) -> list:
    """Runs of window starts closer than gap_s: the test blocks of P05."""
    t0 = np.sort(np.unique(t0))
    if t0.size == 0:
        return []
    cut = np.flatnonzero(np.diff(t0) > gap_s)
    starts = np.concatenate([[0], cut + 1])
    ends = np.concatenate([cut, [t0.size - 1]])
    return [(int(t0[a]), int(t0[b])) for a, b in zip(starts, ends)]


def read_raw_rows(raw_path: Path, ranges: list) -> list:
    """
    The raw lines 'time,value1,…' whose time falls in one of the ranges [(start_text, end_text)],
    as the sensors would send them; one list of lines per range. The file is scanned once
    (times as 'YYYY-MM-DD HH:MM:SS' compare as text).
    """
    opener = gzip.open if raw_path.suffix == ".gz" else open
    out = [[] for _ in ranges]
    with opener(raw_path, "rt", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            ts = line[:19]
            for i, (a, b) in enumerate(ranges):
                if a <= ts <= b:
                    out[i].append(line.rstrip("\n"))
    return out


def iter_all_rows(raw_path: Path):
    """Every raw line 'time,value1,…' of the dataset, read lazily (PERIOD=all: the whole file does not fit in memory)."""
    opener = gzip.open if raw_path.suffix == ".gz" else open
    with opener(raw_path, "rt", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            yield line.rstrip("\n")


def batches(lines, size: int):
    """(offset, list of lines) of consecutive groups of `size` lines, from a list or a lazy iterator."""
    it, offset = iter(lines), 0
    while True:
        batch = list(itertools.islice(it, size))
        if not batch:
            return
        yield offset, batch
        offset += len(batch)


class Client:
    """Sends rows to the service, over HTTP or directly in memory; same service code in both cases."""

    def __init__(self, service, transport: str):
        self.transport, self.service, self.server = transport, service, None
        if transport == "http":
            import http.client

            from werkzeug.serving import make_server

            from mlops4ofp.serving.app import create_app

            self.server = make_server("127.0.0.1", 0, create_app(service))
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self.conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=600)

    def call(self, method: str, path: str, body: str = ""):
        """(status, response) of one request."""
        if self.transport == "memory":
            if path.startswith("/reset"):
                self.service.reset()
                return 200, {"status": "reset"}
            if path.startswith("/health"):
                return 200, {"status": "ok", "models": len(self.service.models)}
            try:
                return 200, self.service.process_csv(body, detail="detail=1" in path)
            except ValueError as e:
                return 400, {"error": str(e)}
        self.conn.request(method, path, body=body.encode(), headers={"Content-Type": "text/csv"})
        r = self.conn.getresponse()
        return r.status, json.loads(r.read())

    def close(self):
        if self.server:
            self.server.shutdown()


# ============================================================
# HELPERS (figures)
# ============================================================

def fig_timeline(served: pd.DataFrame, replay: pd.DataFrame, threshold: float, path: Path, title: str) -> None:
    """Score of every served window, threshold, alarms and the real positive windows."""
    segs = segments(served["t0"].to_numpy(), SEGMENT_GAP_S)
    fig, axes = plt.subplots(1, len(segs), figsize=(12, 3.2), squeeze=False, sharey=True)
    for ax, (a, b) in zip(axes[0], segs):
        s = served[(served.t0 >= a) & (served.t0 <= b)]
        t = pd.to_datetime(s.t0, unit="s")
        ax.plot(t, s.score, lw=0.6, color="#3b6fb6", label="score")
        ax.axhline(threshold, ls="--", lw=0.8, color="black", label="threshold")
        al = s[s.alarm]
        ax.plot(pd.to_datetime(al.t0, unit="s"), al.score, "|", color="#c0392b", ms=6, label="alarm")
        pos = replay[(replay.t0 >= a) & (replay.t0 <= b) & (replay.label == 1)]
        ax.plot(pd.to_datetime(pos.t0, unit="s"), np.full(len(pos), 1.04), "s", ms=2, color="#d08c2b",
                label="positive window (real)")
        ax.set_ylim(-0.02, 1.08)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    axes[0][0].set_ylabel("score")
    axes[0][-1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def fig_latency(lat_ms: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    if lat_ms.size:
        ax.hist(lat_ms, bins=np.logspace(np.log10(max(lat_ms.min(), 1e-3)), np.log10(lat_ms.max() + 1e-3), 60),
                color="#3b6fb6")
        ax.set_xscale("log")
        for q, ls in ((50, "-"), (95, "--")):
            ax.axvline(np.percentile(lat_ms, q), color="black", ls=ls, lw=0.8, label=f"p{q} {np.percentile(lat_ms, q):.2f} ms")
        ax.legend(fontsize=8)
    ax.set_xlabel("latency of one request (ms)")
    ax.set_ylabel("requests")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log
    external_log = os.environ.get("P07_EXTERNAL_LOG")

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant7) and the package
    # ----------------------------------------------------------
    run.step("load")
    parent = params["parent_variant"]
    chunk, tu_real, transport, period = int(params["chunk"]), float(params["tu_real"]), params["transport"], params["period"]
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements, the package, the measurements to replay
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant7 (never edit params.yaml).")
    if period == "range" and not (params.get("period_from") and params.get("period_to")):
        raise RequirementsError("PERIOD=range needs FROM and TO.", "make variant7 … PERIOD=range FROM=2022-08-01 TO=2022-08-08")
    p06 = require_usable_parent(PHASE, parent, root)
    pkg = root / "executions" / PARENT_PHASE / parent / "package"
    manifest_path = require_file(pkg / "manifest.json", root, "package manifest", f"Run P06 again: make script6-run VARIANT={parent}")
    from mlops4ofp.serving.stream import StreamService, verify_package
    bad = verify_package(pkg)
    if bad:
        raise RequirementsError(f"The package has been modified or is incomplete: {', '.join(bad)}.",
                                f"Run P06 again: make script6-run VARIANT={parent}")
    manifest = json.loads(manifest_path.read_text())
    pipeline = json.loads((pkg / "pipeline.json").read_text())
    raw_path = require_file(pipeline["raw"]["dataset"], root, "RAW dataset", "make data (or put the dataset in data/).")
    s["inputs"] += [R.input_entry(manifest_path, root, "package manifest"), R.input_entry(raw_path, root, "raw measurements", fingerprint=False)]
    s["prediction_name"] = p06.get("prediction_name")
    w = pipeline["windows"]
    tu, ow, step = float(w["Tu"]), int(w["OW"]), int(w["stride"]) * float(w["Tu"])
    hold = int(w["PW"]) * tu   # alarms: positive windows less than PW apart belong to the same alarm
    cover = cover_seconds(w.get("window_strategy"), step, ow * tu)   # days covered, for false alarms per day

    # the replay sets (test windows of P05) of every model
    replays = {}
    for m in manifest["models"]:
        t = pq.read_table(pkg / m["files"]["replay"]["path"]).to_pandas()
        replays[m["model_id"]] = t
    all_test = np.concatenate([r.t0.to_numpy() for r in replays.values()])
    with_incident = np.concatenate([r.t0.to_numpy()[r.label.to_numpy() == 1] for r in replays.values()])
    blocks = segments(all_test, SEGMENT_GAP_S)
    if period == "all":
        chosen = [(0, 2 ** 62)]          # every row of the dataset
    elif period == "test":
        chosen = blocks
    elif period == "test_incidents":
        chosen = [(a, b) for a, b in blocks if ((with_incident >= a) & (with_incident <= b)).any()]
    else:
        a = int((np.datetime64(params["period_from"]) - np.datetime64(0, "s")) / np.timedelta64(1, "s"))
        b = int((np.datetime64(params["period_to"]) - np.datetime64(0, "s")) / np.timedelta64(1, "s"))
        chosen = [(a, b)]
    if not chosen:
        raise RequirementsError(f"Nothing to replay with PERIOD={period}.", "Use PERIOD=test or PERIOD=range.")
    # rows from one Tu before the first window (transitions need the previous row) to the end of the last OW
    ranges = ([("0000-00-00 00:00:00", "9999-12-31 23:59:59")] if period == "all"
              else [(to_text(a - tu), to_text(b + ow * tu)) for a, b in chosen])
    # windows whose OW is compared with P03/P04 (V04): the test windows of the models
    test_t0 = set(int(t) for t in all_test)

    for m in manifest["models"]:
        ref = json.loads((pkg / m["files"]["reference"]["path"]).read_text())["metrics"]
        s["parent_readiness"].append(readiness(
            "P07-R01", f"{m['model_id']} ({m['prediction_name']}): offline test PR-AUC {(ref.get('test_pr_auc') or 0):.4f} "
                       f"(chance {ref['chance']:.4f}), {ref['test_incidents']} incident(s) in test, "
                       f"{(ref.get('test_incident_recall') or 0):.0%} anticipated.", ref.get("test_pr_auc"), ref["chance"]))

    # ----------------------------------------------------------
    # 3. EXECUTE: replay the measurements through the service (or read an external log)
    # ----------------------------------------------------------
    run.step("execute")
    service = StreamService(pkg, verify=False)   # verified above
    log_path = run.variant_root / f"{PHASE}_replay_log.jsonl.gz"
    # predictions kept in compact arrays (t0, model index, score, alarm), and for the test windows only a
    # fingerprint of their OW events: a long replay (PERIOD=all) must fit in the memory of a laptop
    model_ids = [m["model_id"] for m in manifest["models"]]
    model_index = {mid: i for i, mid in enumerate(model_ids)}
    p_t0, p_model, p_score, p_alarm = array("q"), array("b"), array("d"), array("b")
    ow_print = {}
    lat_ms, failures, n_requests, n_rows_sent = array("d"), 0, 0, 0

    def keep(win):
        for p in win["predictions"]:
            p_t0.append(int(win["t0"]))
            p_model.append(model_index.get(p["model"], -1))
            p_score.append(p["score"])
            p_alarm.append(bool(p["alarm"]))
        ids = win.pop("ow_event_ids", None)
        if ids is not None and int(win["t0"]) in test_t0:
            ow_print[int(win["t0"])] = hash(tuple(ids))
    t_start = time.perf_counter()
    if external_log:
        src = Path(external_log)
        if not src.is_file():
            raise RequirementsError(f"Replay log not found: {external_log}", "Give LOG=<file written by the curl replay>.")
        log.info(f"Evaluating the external replay log {external_log}")
        opener = gzip.open if src.suffix == ".gz" else open
        with opener(src, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                resp = rec.get("response", rec)
                n_requests += 1
                if "windows" not in resp:
                    failures += 1
                    continue
                for win in resp["windows"]:
                    keep(win)
        rows_per_segment = []
    else:
        if period == "all":
            # the whole dataset is read lazily while it is replayed; it is already the input of
            # scripts/stream_with_curl.sh, so no copy of the rows is written
            opener = gzip.open if raw_path.suffix == ".gz" else open
            with opener(raw_path, "rt", encoding="utf-8") as f:
                total_rows = sum(1 for _ in f) - 1
            rows_per_segment = [iter_all_rows(raw_path)]
        else:
            rows_per_segment = read_raw_rows(raw_path, ranges)
            total_rows = sum(len(r) for r in rows_per_segment)
            # the raw rows of the replay, also usable with scripts/stream_with_curl.sh
            rows_path = run.variant_root / f"{PHASE}_replay_rows.csv"
            with open(rows_path, "w", encoding="utf-8") as f:
                f.write(",".join([pipeline["raw"]["time_column"]] + pipeline["raw"]["variables"]) + "\n")
                for lines in rows_per_segment:
                    f.write("\n".join(lines) + "\n")
        log.info(f"Replaying {total_rows:,} rows in {len(ranges)} period(s) via {transport}, {chunk} row(s) per request, "
                 f"{tu_real:g} s per Tu (at least {total_rows * tu_real / 60:,.1f} min)")
        client = Client(service, transport)
        status, _ = client.call("GET", "/health")
        if status != 200:
            raise ExecutionError("The service did not start.", "Look at logs/run.log.")
        with gzip.open(log_path, "wt", encoding="utf-8") as out:
            for seg, lines in enumerate(rows_per_segment):
                client.call("POST", "/reset")
                t_seg = time.perf_counter()
                for i, batch in batches(lines, chunk):
                    body = "\n".join(batch)
                    if period == "all":
                        ranges = [((ranges[0][0] if i else batch[0][:19]), batch[-1][:19])]
                    due = t_seg + i * tu_real                     # pace: one row every tu_real seconds
                    wait = due - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    t0_req = time.perf_counter()
                    try:
                        status, resp = client.call("POST", "/predict?detail=1", body)
                    except Exception as e:                       # a failed request is counted, the replay goes on
                        status, resp = 0, {"error": f"{type(e).__name__}: {e}"}
                    lat = (time.perf_counter() - t0_req) * 1000
                    n_requests += 1
                    n_rows_sent += len(batch)
                    lat_ms.append(lat)
                    if status != 200:
                        failures += 1
                    for win in resp.get("windows", []):
                        keep(win)
                    out.write(json.dumps({"period": seg, "request": n_requests, "latency_ms": round(lat, 3),
                                          "status": status, "rows": body.split("\n"), "response": resp}) + "\n")
                    if n_requests % 20000 == 0:
                        log.info(f"  {n_rows_sent:,}/{total_rows:,} rows sent")
        client.close()
    elapsed = time.perf_counter() - t_start
    del rows_per_segment
    served = pd.DataFrame({"t0": np.frombuffer(p_t0, np.int64),
                           "model": pd.Categorical.from_codes(np.frombuffer(p_model, np.int8), categories=model_ids),
                           "score": np.frombuffer(p_score, np.float64),
                           "alarm": np.frombuffer(p_alarm, np.int8).astype(bool)})
    del p_t0, p_model, p_score, p_alarm
    if served.empty:
        raise ExecutionError("The service returned no prediction.", "Look at the replay log and logs/run.log.")
    predictions_path = run.variant_root / f"{PHASE}_predictions.parquet"
    served.to_parquet(predictions_path, index=False)
    log.info(f"{n_requests:,} requests, {failures} failed, {served.t0.nunique():,} windows predicted in {elapsed:,.1f} s")

    # ----------------------------------------------------------
    # 4. ASSESS: same windows and scores as offline; metrics; latency; warnings
    # ----------------------------------------------------------
    run.step("assess")
    results, compare_rows, group, window_ok, score_diff, coverage, changed = [], [], [], [], [], [], []
    figs = run.figures_dir
    for m in manifest["models"]:
        mid, rep = m["model_id"], replays[m["model_id"]]
        sv = served[served.model == mid].drop_duplicates("t0").set_index("t0")
        # the test windows of this model inside the replayed period
        in_period = np.zeros(len(rep), bool)
        for a, b in (chosen if not external_log else [(int(served.t0.min()), int(served.t0.max()))]):
            in_period |= (rep.t0.to_numpy() >= a) & (rep.t0.to_numpy() <= b)
        r = rep[in_period].sort_values("t0").reset_index(drop=True)
        got = r.t0.isin(sv.index).to_numpy()
        coverage.append((mid, int(got.sum()), len(r)))
        r = r[got].reset_index(drop=True)
        # windows rebuilt by the service = windows of P03/P04
        if ow_print:
            same = [ow_print.get(int(t)) == hash(tuple(int(x) for x in o)) for t, o in zip(r.t0, r.OW_events)]
            window_ok.append(all(same))
        # the offline model on the same windows
        mm = next(x for x in service.models if x["model_id"] == mid)
        arr = pa.array(r.OW_events.tolist(), pa.list_(pa.int32()))
        off, vals = arr.offsets.to_numpy().astype(np.int64), arr.values.to_numpy()
        offline_score = np.concatenate([np.asarray(mm["model"](mm["prep"].transform(off, vals, np.arange(b0, min(b0 + 4096, len(r)))),
                                                               training=False)).ravel() for b0 in range(0, len(r), 4096)]) if len(r) else np.zeros(0)
        served_score = sv.loc[r.t0, "score"].to_numpy()
        score_diff.append(float(np.abs(offline_score - served_score).max()) if len(r) else 0.0)
        y, thr_m = r.label.to_numpy().astype(int), float(m["threshold"])
        changed.append((mid, int(((offline_score >= thr_m) != (served_score >= thr_m)).sum()), len(r)))
        res = {}
        for name, sc in (("offline", offline_score), ("served", served_score)):
            res[name] = {**scores_at(y, sc, thr_m), "pr_auc": pr_auc(y, sc)}
            res[name].update(incident_evaluation(r.t0.to_numpy(), r.label.to_numpy(), r.episode.to_numpy(),
                                                 np.arange(len(r)), (sc >= thr_m).astype(int), step, hold, cover))
        ref = json.loads((pkg / m["files"]["reference"]["path"]).read_text())["metrics"]
        results.append((m, r, res, ref))
        pair = lambda key, f: " / ".join("—" if res[k].get(key) is None else f(res[k][key])  # noqa: E731
                                         for k in ("offline", "served"))
        compare_rows.append([mid, len(r), f"{res['served']['incidents']}",
                             pair("anticipated", lambda v: f"{v}"), pair("false_alarms_per_day", lambda v: f"{v:.2f}"),
                             pair("pr_auc", lambda v: f"{v:.4f}"), changed[-1][1]])
        name = f"{len(group) + 1:02d}_timeline_{mid}.png"
        fig_timeline(sv.reset_index(), r, thr_m, figs / name, f"{mid} — {m['prediction_name']}")
        group.append({"label": f"{mid} ({m['prediction_name']})", "path": run.rel(figs / name),
                      "note": f"{len(r):,} windows, {res['served']['incidents']} incident(s), "
                              f"{res['served']['anticipated']} anticipated"})

    lat = np.array(lat_ms)
    p50 = float(np.percentile(lat, 50)) if lat.size else None
    p95 = float(np.percentile(lat, 95)) if lat.size else None
    n_changed = sum(c for _, c, _ in changed)
    s["validity_checks"] += [
        validity("P07-V01", "The package is intact (sha256 of every file as in the manifest)", True),
        validity("P07-V02", "The service started and loaded every model", len(service.models) == len(manifest["models"])),
        validity("P07-V03", "Every request was answered", failures == 0, f"{failures} of {n_requests} failed" if failures else None),
        validity("P07-V04", "The service rebuilt from raw measurements the same windows as P03/P04",
                 bool(window_ok) and all(window_ok), None if window_ok else "the log has no window detail"),
        validity("P07-V05", "The served scores equal the scores of the offline model on the same windows",
                 max(score_diff) <= 1e-5, f"largest difference {max(score_diff):.2e}"),
        validity("P07-V06", "Every test window of the replayed period got a prediction",
                 all(g == n for _, g, n in coverage), "; ".join(f"{mid}: {g:,}/{n:,}" for mid, g, n in coverage)),
    ]
    s["quality_indicators"] += [
        R.item("requests", "Requests", n_requests),
        R.item("failed_requests", "Failed requests", failures),
        R.item("rows_sent", "Rows (measurements) sent", n_rows_sent),
        R.item("windows_predicted", "Windows predicted", int(served.t0.nunique())),
        R.item("latency_p50_ms", "Latency of a request, median", p50, "ms"),
        R.item("latency_p95_ms", "Latency of a request, 95th percentile", p95, "ms"),
        R.item("rows_per_second", "Rows processed per second", n_rows_sent / elapsed if elapsed else None),
        R.item("replay_minutes", "Replay duration", elapsed / 60, "min"),
        R.item("windows_changed", "Test windows with a different decision (deployed service vs offline model)", n_changed),
    ]

    th = load_thresholds(PHASE, root)
    thr = lambda code, default: float(th.get(code, {}).get("threshold", default))  # noqa: E731
    wr = s["warnings"]
    if transport == "http" and p95 is not None and p95 > thr("P07-W01", 200):
        wr.append(warning("P07-W01", f"The 95th percentile of the request latency is {p95:.1f} ms (initial threshold "
                                     f"{thr('P07-W01', 200):g} ms): at {tu_real:g} s per Tu the service may fall behind the "
                                     f"stream.", round(p95, 1), thr("P07-W01", 200)))
    for mid, c, n in changed:
        if c > thr("P07-W02", 0):
            wr.append(warning("P07-W02", f"{mid}: {c:,} of {n:,} test windows ({100 * c / n:.4f} %) get a different decision "
                                         f"from the deployed service than from the offline model (initial threshold "
                                         f"{thr('P07-W02', 0):g} windows): the service does not reproduce the evaluated model "
                                         f"exactly (see table D1).", c, thr("P07-W02", 0)))
    for m, r, res, _ in results:
        if res["served"]["incidents"] < thr("P07-W03", 5):
            wr.append(warning("P07-W03", f"{m['model_id']}: the replayed period contains {res['served']['incidents']} "
                                         f"incident(s) (initial threshold {thr('P07-W03', 5):g}): the runtime figures rest on "
                                         f"very few cases.", res["served"]["incidents"], thr("P07-W03", 5)))
    lim = s["limitations"]
    lim.append("The service predicts every window whose OW is complete; the window strategy and NaN removal of P03 also "
               "look at the future PW, which a deployed service cannot know, so the comparison uses the windows P04 kept.")
    if period not in ("test", "all"):
        lim.append(f"Only part of the test period was replayed (PERIOD={period}); the P05 column of the comparison refers to "
                   f"the whole test partition.")
    if tu_real > 0:
        lim.append(f"The stream is paced at {tu_real:g} s per Tu ({tu / tu_real:,.0f} times faster than real time); "
                   f"the latency includes the {'network (local)' if transport == 'http' else 'direct call, without network'}.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: summary, diagnostics, lineage, metadata
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("prediction", "Prediction", s["prediction_name"]),
        R.item("models", "Models served", ", ".join(m["model_id"] for m in manifest["models"])),
        R.item("source", "Predictions from", f"external log {external_log}" if external_log else
               f"replay of {len(ranges)} period(s) via {transport}, {chunk} row(s) per request, {tu_real:g} s per Tu"),
        R.item("periods", "Replayed periods", "; ".join(f"{a} – {b}" for a, b in ranges) if not external_log else "—"),
        R.item("test_windows", "Test windows compared (replayed / in the P05 test)", ", ".join(
            f"{m['model_id']} {len(r):,} / {int(json.loads((pkg / m['files']['reference']['path']).read_text())['windows']):,}"
            for m, r, res, ref in results)),
    ]
    R.extend_lineage(s, p06, R.lineage_entry(s, "Windows predicted by the service", int(served.t0.nunique())))
    s["carried"] = {**p06.get("carried", {}), "deployed_package": run.rel(pkg)}

    fig_latency(lat, figs / "00_latency.png")
    # a sample of requests and responses (the first ones and around the first alarm)
    sample = []
    if log_path.is_file():
        # read the log as a stream, keeping only the records shown: the first three and those around
        # the first alarm (the log of a long replay is much larger than the memory)
        has_alarm = lambda rec: any(p["alarm"] for w in rec["response"].get("windows", [])  # noqa: E731
                                    for p in w["predictions"])
        recs, prev, first_alarm = {}, None, None
        with gzip.open(log_path, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                if i < 3:
                    recs[i] = rec
                if first_alarm is not None:
                    recs[i] = rec
                    break
                if has_alarm(rec):
                    first_alarm, recs[i] = i, rec
                    if prev is not None:
                        recs[i - 1] = prev
                prev = rec
        picks = [i for i in range(3) if i in recs] + ([] if first_alarm is None else
                                                      [i for i in (first_alarm - 1, first_alarm, first_alarm + 1) if i in recs])
        for i in dict.fromkeys(picks):
            rec = recs[i]
            win = (rec["response"].get("windows") or [None])[0]
            sample.append([rec["request"], rec["rows"][0][:60] + ("…" if len(rec["rows"][0]) > 60 else ""),
                           len(rec["rows"]), rec["latency_ms"],
                           "—" if win is None else win["time"],
                           "—" if win is None else "; ".join(f"{p['prediction_name']}: {p['score']:.3f}"
                                                             f"{' ALARM' if p['alarm'] else ''}" for p in win["predictions"])])

    s["diagnostics"] += [
        {"id": "D1", "type": "table", "title": "P05 (offline) vs P07 (deployed)",
         "caption": "For each model, on the test windows of the replayed period: the results of the offline model (as in "
                    "P05) and of the deployed service, as 'offline / deployed'; they should be equal. When the whole "
                    "dataset is replayed (PERIOD=all) the offline figures are those of P05.",
         "columns": ["Model", "Test windows", "Test incidents", "Anticipated (offline / deployed)",
                     "False alarms per day (offline / deployed)", "PR-AUC (offline / deployed)",
                     "Windows with a different decision"],
         "rows": compare_rows},
        {"id": "D2", "type": "figure_group", "title": "Predictions of the deployed service over time",
         "caption": "For each model: the score of every window served during the replay, the decision threshold, the alarms "
                    "raised, and the windows that were really positive (their PW contained a target event).",
         "items": group},
        {"id": "D3", "type": "table", "title": "Requests and responses (sample)",
         "caption": "Some requests of the replay log: the first ones and those around the first alarm. Each request carries "
                    "raw measurements as the sensors send them; each response, the named predictions of the windows they "
                    "completed. The whole log is in 07_deployrun_replay_log.jsonl.gz.",
         "columns": ["Request", "First row sent", "Rows", "Latency (ms)", "Window completed at", "Predictions"],
         "rows": sample},
        {"id": "D4", "type": "figure", "title": "Latency of the requests", "path": run.rel(figs / "00_latency.png"),
         "caption": "Distribution of the time between sending a request and receiving its answer, with the median and the "
                    "95th percentile."},
    ]

    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "replayed_periods": ranges, "external_log": external_log},
                                      indent=2) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    outputs = [run.rel(predictions_path)] + ([run.rel(log_path)] if log_path.is_file() else [])
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=parent, inputs=[run.rel(pkg)], outputs=outputs,
                   params=params, metadata_path=str(metadata_path),
                   extra={"requests": n_requests, "failed_requests": failures, "latency_p95_ms": p95,
                          "windows_changed": n_changed})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")
    s["artifacts"] += [R.artifact_entry(predictions_path, root, "every prediction (t0, model, score, alarm)")]
    if log_path.is_file():
        s["artifacts"].append(R.artifact_entry(log_path, root, "replay log: every request and response"))
    rows_path = run.variant_root / f"{PHASE}_replay_rows.csv"
    if rows_path.is_file():
        s["artifacts"].append(R.artifact_entry(rows_path, root, "raw rows replayed (input for scripts/stream_with_curl.sh)"))
    s["artifacts"] += [R.artifact_entry(params_path, root, "effective parameters"),
                       R.artifact_entry(metadata_path, root, "traceability record"),
                       R.artifact_entry(figs, root, "figures of this report")]


if __name__ == "__main__":
    run_phase(PHASE, main)
