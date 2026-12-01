#!/usr/bin/env python3
"""
P03 — Prepare windows (CRISP-DM: Data Preparation)

Groups the events of a P02 variant into windows. A window starting at t0 has

    | OW: observation window | LT: lead time | PW: prediction window |
    t0                 t0+OW·Tu        t0+(OW+LT)·Tu      t0+(OW+LT+PW)·Tu

(lengths in units of Tu). In the terms of online failure prediction (OFP): OW is
the data window Δt_d, LT the lead time Δt_l (it must cover the warning time Δt_w
the operator needs to react) and PW the prediction period Δt_p. The model of P05
will look at the events of OW to predict what happens in PW, LT later.
A candidate window starts every STRIDE·Tu
(STRIDE = 1 by default); the strategy decides which ones are opened:
    synchro   OW or PW contains events
    asynOW    OW starts with an event (an event in its first Tu)
    withinPW  PW contains events
    asynPW    PW starts with an event (an event in its first Tu)
With NAN=discard, windows with a NaN event in OW or PW are removed.

Usage (inside the container):
    make variant3 VARIANT=v301 PARENT=v201 OW=600 LT=300 PW=200 WS=synchro NAN=discard [STRIDE=1]
    make script3-run VARIANT=v301

Outputs in executions/03_preparewindowsds/<variant>/:
    03_preparewindowsds_dataset.parquet    t0 (window start, seconds since 1970) + OW_events + PW_events
    03_preparewindowsds_report.html        Stage Report, from 03_preparewindowsds_summary.json
    03_preparewindowsds_params.json        effective parameters (params.yaml + Tu resolved)
    03_preparewindowsds_metadata.json      traceability record
    figures/, logs/run.log

Steps: 1 load → 2 check (requirements, parent readiness) → 3 execute
→ 4 assess (validity, indicators, warnings) → 5 document. The common parts are
done by run_context.run_phase().
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to files, no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# Make the project importable when run as `python scripts/03_preparewindowsds.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import (  # noqa: E402
    RequirementsError, load_thresholds, readiness, require_file, require_usable_parent, validity, warning,
)
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "03_preparewindowsds"
PARENT_PHASE = "02_prepareeventsds"
CHUNK_WINDOWS = 100_000          # windows written per parquet row group (bounded memory)
SCHEMA = pa.schema([("t0", pa.int64()),
                    ("OW_events", pa.list_(pa.int32())),
                    ("PW_events", pa.list_(pa.int32()))])


# ============================================================
# HELPERS (windows)
# ============================================================

def window_bounds(times: np.ndarray, tu: float, ow: int, lt: int, pw: int, stride: int = 1) -> dict:
    """
    Every candidate window: start t0 = first observation + k·stride·Tu while the
    whole window fits in the data, and the observation index ranges [i0, i1) of OW, PW
    and of the first Tu of OW and of PW.
    """
    ow_span, pw_start, pw_span = ow * tu, (ow + lt) * tu, pw * tu
    total = pw_start + pw_span
    step = stride * tu
    n_cand = int(np.floor((times[-1] - total - times[0]) / step)) + 1 if times[-1] - times[0] >= total else 0
    t0 = times[0] + np.arange(n_cand) * step
    ss = lambda x: np.searchsorted(times, x, side="left")  # noqa: E731  (first observation >= x)
    return {"t0": t0, "ow0": ss(t0), "ow1": ss(t0 + ow_span), "ow_first1": ss(t0 + tu),
            "pw0": ss(t0 + pw_start), "pw1": ss(t0 + pw_start + pw_span), "pw_first1": ss(t0 + pw_start + tu),
            "total_span": total}


def select_windows(b: dict, offsets: np.ndarray, nan_prefix, strategy: str):
    """
    Which candidate windows are opened by the strategy, and which of them are
    removed because of NaN events (nan_prefix is None with NAN=preserve).
    Event counts in an observation range [i0, i1) are offsets[i1] - offsets[i0].
    """
    n_ow = offsets[b["ow1"]] - offsets[b["ow0"]]
    n_pw = offsets[b["pw1"]] - offsets[b["pw0"]]
    if strategy == "synchro":
        opened = (n_ow > 0) | (n_pw > 0)
    elif strategy == "asynOW":
        opened = (offsets[b["ow_first1"]] - offsets[b["ow0"]]) > 0
    elif strategy == "withinPW":
        opened = n_pw > 0
    elif strategy == "asynPW":
        opened = (offsets[b["pw_first1"]] - offsets[b["pw0"]]) > 0
    else:
        raise ValueError(f"Unknown window strategy: {strategy}")
    if nan_prefix is None:
        with_nan = np.zeros_like(opened)
    else:
        with_nan = ((nan_prefix[b["ow1"]] - nan_prefix[b["ow0"]]) > 0) | ((nan_prefix[b["pw1"]] - nan_prefix[b["pw0"]]) > 0)
    return opened, opened & with_nan


def gather(flat: np.ndarray, offsets: np.ndarray, i0: np.ndarray, i1: np.ndarray):
    """Events of the observation ranges [i0, i1) of several windows, as (list offsets, values)."""
    a, z = offsets[i0], offsets[i1]
    lens = z - a
    out_off = np.concatenate([[0], np.cumsum(lens)])
    idx = np.repeat(a - out_off[:-1], lens) + np.arange(out_off[-1])
    return out_off.astype(np.int32), flat[idx]


def count_windows_with(off, vals, n_ids):
    """For every event id, the number of windows whose list contains it (at least once)."""
    win = np.repeat(np.arange(len(off) - 1), np.diff(off))
    key = np.unique(win.astype(np.int64) * (n_ids + 1) + vals)
    return np.bincount((key % (n_ids + 1)).astype(np.int64), minlength=n_ids + 1)


# ============================================================
# HELPERS (figures)
# ============================================================

def fig_geometry(ow, lt, pw, tu, stride, path: Path) -> None:
    """The window: OW | LT | PW, and the next candidate windows, STRIDE·Tu later."""
    fig, ax = plt.subplots(figsize=(10, 2.2))
    for j, shift in enumerate([0, 1, 2]):
        y = 2 - j
        x0 = shift * max(stride, (ow + lt + pw) * 0.02)  # small strides exaggerated so that they can be seen
        for start, length, color, label in [(0, ow, "#3b6fb6", "OW"), (ow, lt, "#cccccc", "LT"), (ow + lt, pw, "#d08c2b", "PW")]:
            ax.barh(y, length, left=x0 + start, color=color, alpha=1 if j == 0 else 0.35, edgecolor="white")
            if j == 0 and length:
                ax.text(x0 + start + length / 2, y, f"{label}\n{length:g} Tu = {length * tu / 60:,.1f} min",
                        ha="center", va="center", fontsize=8, color="white" if label != "LT" else "black")
    ax.text(0, -0.9, "t0", fontsize=8)
    ax.set_yticks([2, 1, 0], ["window k", f"window k+1 (t0 + {stride} Tu)", "window k+2"], fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel(f"time →  (candidate windows start every STRIDE = {stride} Tu = {stride * tu / 60:,.2f} min)", fontsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_windows_per_day(t0_cand, opened, nan_drop, written_t0, path: Path) -> None:
    day = lambda t: pd.to_datetime(t // 86400 * 86400, unit="s")  # noqa: E731
    cand = pd.Series(1, index=day(t0_cand)).groupby(level=0).sum()
    rng = pd.date_range(cand.index.min(), cand.index.max(), freq="D")
    series = {
        "candidate windows": cand,
        "opened by the strategy": pd.Series(1, index=day(t0_cand[opened])).groupby(level=0).sum(),
        "written": pd.Series(1, index=day(written_t0)).groupby(level=0).sum(),
        "removed (NaN events)": pd.Series(1, index=day(t0_cand[nan_drop])).groupby(level=0).sum(),
    }
    fig, ax = plt.subplots(figsize=(12, 3.2))
    for (label, s), color in zip(series.items(), ["#999999", "#3b6fb6", "#1e7a3c", "#c0392b"]):
        s = s.reindex(rng, fill_value=0)
        ax.plot(s.index, s.values, lw=1, color=color, label=label)
    ax.set_ylabel("windows per day")
    ax.legend(fontsize=8, loc="lower left", ncol=4)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_events_per_window(n_ow, n_pw, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    for ax, n, title in [(axes[0], n_ow, "events in OW"), (axes[1], n_pw, "events in PW")]:
        if n.size:
            ax.hist(n, bins=min(60, max(int(n.max()) + 1, 2)), color="#3b6fb6")
            ax.set_yscale("log")
        ax.set_xlabel(f"number of {title}")
        ax.set_ylabel("windows")
        ax.set_title(f"{title}: mean {n.mean() if n.size else 0:,.1f}, empty {100 * (n == 0).mean() if n.size else 0:.1f} %",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_pw_presence(table: pd.DataFrame, n_written: int, path: Path, top: int = 25) -> None:
    t = table.sort_values("pw_windows", ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(t) + 1.2))
    ax.barh(t["event"], 100 * t["pw_windows"] / max(n_written, 1), color="#d08c2b")
    ax.set_xlabel("% of the written windows whose PW contains the event")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant3) and parent
    # ----------------------------------------------------------
    run.step("load")
    parent = params["parent_variant"]
    ow, lt, pw = int(params["OW"]), int(params["LT"]), int(params["PW"])
    stride = int(params.get("stride", 1))
    strategy, nan_strategy = params["window_strategy"], params["nan_strategy"]
    log.info(f"Parent: P02 {parent} · OW {ow} · LT {lt} · PW {pw} · STRIDE {stride} (units of Tu) · "
             f"WS {strategy} · NAN {nan_strategy}")
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements and parent readiness
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant3 (never edit params.yaml).")
    parent_summary = require_usable_parent(PHASE, parent, root)
    parent_dir = root / "executions" / PARENT_PHASE / parent
    hint = f"Run the parent again: make script2-run VARIANT={parent}"
    meta_in = require_file(parent_dir / f"{PARENT_PHASE}_metadata.json", root, "P02 metadata", hint)
    dataset_in = require_file(parent_dir / f"{PARENT_PHASE}_dataset.parquet", root, "P02 dataset", hint)
    catalog_in = require_file(parent_dir / f"{PARENT_PHASE}_event_catalog.json", root, "P02 event catalog", hint)
    s["inputs"] += [R.input_entry(dataset_in, root, "P02 events dataset"),
                    R.input_entry(catalog_in, root, "P02 event catalog")]

    # Tu: the value given explicitly to this variant, otherwise the parent's
    parent_tu = float(json.loads(meta_in.read_text())["Tu"])
    if params.get("Tu") is not None:
        tu, tu_source = float(params["Tu"]), "given explicitly (TU)"
    else:
        tu, tu_source = parent_tu, f"inherited from P02 {parent}"
    minutes = lambda n: n * tu / 60  # noqa: E731
    log.info(f"Tu = {tu:g} s ({tu_source}); OW {minutes(ow):,.1f} min, LT {minutes(lt):,.1f} min, PW {minutes(pw):,.1f} min")

    pv = {i["key"]: i["value"] for i in parent_summary["output_summary"] + parent_summary["quality_indicators"]}
    carried_p02 = parent_summary.get("carried", {})
    s["parent_readiness"] += [
        readiness("P03-R01", f"P02 {parent} has {pv['events_per_day']:,.1f} events per day: an observation window of "
                             f"{minutes(ow):,.0f} min holds about {pv['events_per_day'] * ow * tu / 86400:,.1f} events "
                             f"on average.", pv["events_per_day"]),
        readiness("P03-R02", f"{pv['observations_with_nan_event_pct']:.2f} % of the P02 observations carry a NaN event; "
                             + ("with NAN=discard every window containing one in OW or PW is removed."
                                if nan_strategy == "discard" else "with NAN=preserve they stay in the windows."),
                  pv["observations_with_nan_event_pct"], None),
        readiness("P03-R03", (f"Tu = {tu:g} s is inherited from P02 {parent}." if params.get("Tu") is None else
                              f"Tu = {tu:g} s was given explicitly (P02 {parent} used Tu = {parent_tu:g} s)."),
                  tu, parent_tu),
        readiness("P03-R04", f"The events are named with the bands {carried_p02.get('band_thresholds_pct')} "
                             f"(% of [min, max]) of P02 {parent}; {pv['observed_types']} of its "
                             f"{pv['catalog_types']} event types occur.", pv["observed_types"], pv["catalog_types"]),
    ]

    # ----------------------------------------------------------
    # 3. EXECUTE: candidate windows, selection, dataset (written by chunks)
    # ----------------------------------------------------------
    run.step("execute")
    table = pq.read_table(dataset_in, columns=["segs", "events"])
    times = table.column("segs").to_numpy().astype(np.int64)
    events = table.column("events").combine_chunks()
    offsets = events.offsets.to_numpy().astype(np.int64)
    flat = events.values.to_numpy().astype(np.int32)
    del table, events
    catalog = json.loads(catalog_in.read_text())
    n_ids = max(catalog.values())
    nan_codes = np.array([c for n, c in catalog.items() if n.endswith("_NaN_NaN")], dtype=np.int32)

    nan_prefix = None
    if nan_strategy == "discard":
        row_of = np.repeat(np.arange(len(times)), np.diff(offsets))
        has_nan = np.zeros(len(times), dtype=bool)
        has_nan[row_of[np.isin(flat, nan_codes)]] = True
        nan_prefix = np.concatenate([[0], np.cumsum(has_nan)])
        del row_of

    b = window_bounds(times, tu, ow, lt, pw, stride)
    opened, nan_drop = select_windows(b, offsets, nan_prefix, strategy)
    keep = np.flatnonzero(opened & ~nan_drop)
    n_cand, n_written = len(b["t0"]), int(keep.size)
    log.info(f"{n_cand:,} candidate windows, {int(opened.sum()):,} opened by {strategy}, "
             f"{int(nan_drop.sum()):,} removed (NaN events), {n_written:,} written")

    dataset_path = run.variant_root / f"{PHASE}_dataset.parquet"
    pw_presence = np.zeros(n_ids + 1, dtype=np.int64)
    ow_presence = np.zeros(n_ids + 1, dtype=np.int64)
    n_ow_events = np.zeros(n_written, dtype=np.int64)
    n_pw_events = np.zeros(n_written, dtype=np.int64)
    t0_written = np.round(b["t0"][keep]).astype(np.int64)
    with pq.ParquetWriter(dataset_path, SCHEMA, compression="snappy") as writer:
        for c0 in range(0, n_written, CHUNK_WINDOWS):
            k = keep[c0:c0 + CHUNK_WINDOWS]
            ow_off, ow_vals = gather(flat, offsets, b["ow0"][k], b["ow1"][k])
            pw_off, pw_vals = gather(flat, offsets, b["pw0"][k], b["pw1"][k])
            writer.write_table(pa.table({
                "t0": pa.array(t0_written[c0:c0 + CHUNK_WINDOWS]),
                "OW_events": pa.ListArray.from_arrays(pa.array(ow_off), pa.array(ow_vals, pa.int32())),
                "PW_events": pa.ListArray.from_arrays(pa.array(pw_off), pa.array(pw_vals, pa.int32())),
            }, schema=SCHEMA))
            n_ow_events[c0:c0 + len(k)] = np.diff(ow_off)
            n_pw_events[c0:c0 + len(k)] = np.diff(pw_off)
            ow_presence += count_windows_with(ow_off, ow_vals, n_ids)
            pw_presence += count_windows_with(pw_off, pw_vals, n_ids)
    log.info(f"Dataset written: {run.rel(dataset_path)}")

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks, quality indicators, warnings (thresholds.yaml)
    # ----------------------------------------------------------
    run.step("assess")
    total_span = b["total_span"]
    # Interruptions of the series (consecutive observations further apart than Tu)
    gap_starts = times[:-1][np.diff(times) > tu]
    over_gap = (np.searchsorted(gap_starts, t0_written + total_span, side="left")
                - np.searchsorted(gap_starts, t0_written, side="left")) > 0 if gap_starts.size else np.zeros(n_written, bool)
    step = np.diff(t0_written)
    overlap_pct = 100 * float(np.clip(1 - step / (ow * tu), 0, 1).mean()) if step.size else 0.0
    removed_pct = 100 * int(nan_drop.sum()) / max(int(opened.sum()), 1)

    written = pq.ParquetFile(dataset_path)
    written_t0 = pq.read_table(dataset_path, columns=["t0"]).column("t0").to_numpy()
    all_ids = set(catalog.values())
    s["validity_checks"] += [
        validity("P03-V01", "Every event in the windows is in the P02 event catalog",
                 bool(np.isin(np.unique(flat), list(all_ids)).all())),
        validity("P03-V02", "Every window lies inside the time range of the data",
                 n_written == 0 or bool(written_t0[0] >= times[0] and written_t0[-1] + total_span <= times[-1])),
        validity("P03-V03", "Window starts are in increasing order, without repetitions",
                 bool(np.all(np.diff(written_t0) > 0))),
        validity("P03-V04", "With NAN=discard, no written window contains a NaN event",
                 nan_strategy != "discard" or int((pw_presence[nan_codes] + ow_presence[nan_codes]).sum()) == 0),
        validity("P03-V05", "The dataset can be read back with columns t0, OW_events, PW_events",
                 written.schema_arrow.names == ["t0", "OW_events", "PW_events"] and written.metadata.num_rows == n_written),
        validity("P03-V06", "At least one window was written", n_written > 0),
    ]

    s["quality_indicators"] += [
        R.item("removed_nan_pct", "Opened windows removed because of NaN events", removed_pct, "%"),
        R.item("empty_ow_pct", "Written windows with no event in OW", 100 * float((n_ow_events == 0).mean()) if n_written else 0.0, "%"),
        R.item("empty_pw_pct", "Written windows with no event in PW", 100 * float((n_pw_events == 0).mean()) if n_written else 0.0, "%"),
        R.item("mean_ow_events", "Events per OW (mean)", float(n_ow_events.mean()) if n_written else 0.0),
        R.item("mean_pw_events", "Events per PW (mean)", float(n_pw_events.mean()) if n_written else 0.0),
        R.item("overlap_pct", "Overlap of the OW of consecutive written windows (mean)", overlap_pct, "%"),
        R.item("windows_over_interruptions_pct", "Written windows that span an interruption of the series",
               100 * float(over_gap.mean()) if n_written else 0.0, "%"),
        R.item("pw_event_types", "Event types that occur in some PW", int((pw_presence[1:] > 0).sum())),
    ]

    th = load_thresholds(PHASE, root)
    thr = lambda code, default: float(th.get(code, {}).get("threshold", default))  # noqa: E731
    w = s["warnings"]
    if removed_pct > thr("P03-W01", 5.0):
        w.append(warning("P03-W01", f"{removed_pct:.2f} % of the opened windows were removed because they contained "
                                    f"NaN events (initial threshold {thr('P03-W01', 5.0):g} %).", round(removed_pct, 2), thr("P03-W01", 5.0)))
    empty_ow = 100 * float((n_ow_events == 0).mean()) if n_written else 0.0
    if empty_ow > thr("P03-W02", 10.0):
        w.append(warning("P03-W02", f"{empty_ow:.2f} % of the written windows have no event in OW (initial threshold "
                                    f"{thr('P03-W02', 10.0):g} %): the model has nothing to observe in them.",
                         round(empty_ow, 2), thr("P03-W02", 10.0)))
    if overlap_pct > thr("P03-W03", 50.0):
        w.append(warning("P03-W03", f"Consecutive windows share {overlap_pct:.1f} % of their observation window on average "
                                    f"(initial threshold {thr('P03-W03', 50.0):g} %): they are not independent examples, and "
                                    f"a random split in P05 puts almost identical windows in training and test.",
                         round(overlap_pct, 1), thr("P03-W03", 50.0)))
    over_pct = 100 * float(over_gap.mean()) if n_written else 0.0
    if over_pct > thr("P03-W04", 1.0):
        w.append(warning("P03-W04", f"{over_pct:.2f} % of the written windows span an interruption of the series "
                                    f"(initial threshold {thr('P03-W04', 1.0):g} %): part of their OW or PW has no data.",
                         round(over_pct, 2), thr("P03-W04", 1.0)))

    lim = s["limitations"]
    if stride * tu < ow * tu:
        lim.append(f"A candidate window starts every STRIDE·Tu = {stride * tu:g} s, shorter than OW: consecutive windows "
                   f"share part of their events, so the {n_written:,} windows are not {n_written:,} independent examples.")
    lim.append("Windows that span an interruption of the series are kept; the missing part of OW or PW has no events.")
    if nan_strategy == "preserve":
        lim.append("With NAN=preserve the NaN events stay in OW and PW like any other event.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: summary, diagnostics, lineage, carried parameters, metadata
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("geometry", "Window: OW | LT | PW (units of Tu)", f"{ow} | {lt} | {pw}"),
        R.item("geometry_min", "Window: OW | LT | PW (minutes)", f"{minutes(ow):,.1f} | {minutes(lt):,.1f} | {minutes(pw):,.1f}"),
        R.item("ofp_terms", "OFP terms", "OW = data window Δt_d · LT = lead time Δt_l (≥ warning time Δt_w) · PW = prediction period Δt_p"),
        R.item("tu", f"Sampling interval Tu ({tu_source})", tu, "s"),
        R.item("stride", "Step between candidate windows (STRIDE, units of Tu)", stride),
        R.item("window_strategy", "Window strategy", strategy),
        R.item("nan_strategy", "NaN events", nan_strategy),
        R.item("candidate_windows", f"Candidate windows (one every {stride} Tu)", n_cand),
        R.item("opened_windows", f"Opened by {strategy}", int(opened.sum())),
        R.item("removed_windows", "Removed (NaN events)", int(nan_drop.sum())),
        R.item("n_windows", "Written windows", n_written),
    ]
    R.extend_lineage(s, parent_summary, R.lineage_entry(s, "OW–PW windows", n_written))
    s["carried"] = {**carried_p02, "Tu": tu, "OW": ow, "LT": lt, "PW": pw, "stride": stride,
                    "window_strategy": strategy, "nan_strategy": nan_strategy}

    inv = {v: n for n, v in catalog.items()}
    presence = pd.DataFrame({"id": list(inv), "event": [inv[i] for i in inv],
                             "pw_windows": [int(pw_presence[i]) for i in inv],
                             "ow_windows": [int(ow_presence[i]) for i in inv]})
    figs = run.figures_dir
    fig_geometry(ow, lt, pw, tu, stride, figs / "01_window.png")
    fig_windows_per_day(b["t0"], opened, nan_drop, t0_written, figs / "02_windows_per_day.png")
    fig_events_per_window(n_ow_events, n_pw_events, figs / "03_events_per_window.png")
    fig_pw_presence(presence, n_written, figs / "04_pw_presence.png")

    def fig_entry(i, name, title, caption):
        return {"id": f"D{i}", "type": "figure", "title": title, "caption": caption, "path": run.rel(figs / name)}

    s["diagnostics"] += [
        fig_entry(1, "01_window.png", "The window",
                  f"Observation window (OW, the OFP data window Δt_d), lead time (LT, Δt_l) and prediction window "
                  f"(PW, the prediction period Δt_p), in units of Tu and in minutes. "
                  f"The next candidate window starts STRIDE = {stride} Tu later."),
        fig_entry(2, "02_windows_per_day.png", "Windows over time",
                  "Candidate windows per day, those opened by the strategy, those removed because of NaN events, and "
                  "those written. Drops to zero are interruptions of the series."),
        fig_entry(3, "03_events_per_window.png", "Events per window",
                  "Distribution of the number of events in the observation window and in the prediction window of the "
                  "written windows (logarithmic vertical scale)."),
        fig_entry(4, "04_pw_presence.png", "Event types in the prediction windows",
                  "The 25 event types found in the most prediction windows, as % of the written windows. A P04 target "
                  "made of one event type has this share of positive windows."),
        {"id": "D5", "type": "table", "title": "Every event type in the windows", "collapsed": True,
         "caption": "For each event type of the P02 catalog: number of written windows whose PW contains it (the "
                    "positive windows of a P04 target made of this event) and whose OW contains it.",
         "columns": ["Id", "Event", "Windows with it in PW", "% of windows", "Windows with it in OW"],
         "rows": [[int(r.id), r.event, int(r.pw_windows), round(100 * r.pw_windows / max(n_written, 1), 3), int(r.ow_windows)]
                  for r in presence.sort_values(["pw_windows", "id"], ascending=[False, True]).itertuples()]},
    ]

    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "Tu": tu, "Tu_source": tu_source}, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=parent,
                   inputs=[run.rel(dataset_in), run.rel(catalog_in)], outputs=[run.rel(dataset_path)],
                   params=params, metadata_path=str(metadata_path),
                   extra={"Tu": tu, "OW": ow, "LT": lt, "PW": pw, "stride": stride,
                          "windows_total": n_cand, "windows_written": n_written})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")

    s["artifacts"] += [
        R.artifact_entry(dataset_path, root, "windows dataset for P04"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
        R.artifact_entry(figs, root, "figures of this report"),
    ]
    log.info(f"{n_written:,} windows, {len(s['warnings'])} warnings, "
             f"{sum(c['passed'] for c in s['validity_checks'])}/{len(s['validity_checks'])} validity checks passed")


if __name__ == "__main__":
    run_phase(PHASE, main)
