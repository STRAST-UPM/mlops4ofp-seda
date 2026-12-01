#!/usr/bin/env python3
"""
P02 — Prepare events (CRISP-DM: Data Preparation)

Turns the measurements of a P01 variant into discrete events. For every variable,
its range [min, max] is divided into bands at the limits given with BANDS (as % of
that range: they are value ranges, not percentiles). Then:
  transitions  an event when the value moves to another band between two
               consecutive observations (exactly Tu apart)
  levels       an event with the band of every observation
  NaN          with NAN=keep, an event <variable>_NaN_NaN for every missing value
The bands chosen here name the events used by every later phase of the lineage.

Usage (inside the container):
    make variant2 VARIANT=v201 PARENT=v101 BANDS="40 60 80" STRATEGY=transitions NAN=keep
    make script2-run VARIANT=v201

Outputs in executions/02_prepareeventsds/<variant>/:
    02_prepareeventsds_dataset.parquet         column segs + column events (list of event ids per observation)
    02_prepareeventsds_event_catalog.json      event name → event id (used by P03 and P04)
    02_prepareeventsds_bands.json              band limits (absolute values) and labels per variable
    02_prepareeventsds_report.html             Stage Report, from 02_prepareeventsds_summary.json
    02_prepareeventsds_params.json             effective parameters (params.yaml + Tu resolved)
    02_prepareeventsds_metadata.json           traceability record (P03 reads Tu from it)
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

# Make the project importable when run as `python scripts/02_prepareeventsds.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.events import NAN_BAND, OUT_OF_RANGE, band_index, generate_events  # noqa: E402,F401
from mlops4ofp.tools.checks import (  # noqa: E402
    RequirementsError, load_thresholds, readiness, require_file, require_usable_parent, validity, warning,
)
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "02_prepareeventsds"
PARENT_PHASE = "01_explore"
TIME_COLUMN = "segs"


# ============================================================
# HELPERS (bands and events)
# ============================================================

def compute_bands(df: pd.DataFrame, variables: list, pct: list) -> dict:
    """
    Band limits of each variable: min + p/100 · (max − min) for p in 0, BANDS…, 100
    (value ranges over [min, max], not percentiles). A constant variable has a single band 0_100.
    """
    limits = [0.0] + [float(p) for p in pct] + [100.0]
    bands = {}
    for col in variables:
        mn, mx = float(df[col].min()), float(df[col].max())
        r = mx - mn
        if r == 0:
            cuts, labels = np.array([mn, mx]), ["0_100"]
        else:
            cuts = np.array([mn + p / 100 * r for p in limits])
            # The extreme limits are exactly min and max: computed as mn + 1.0·r, the last one
            # can fall below max by rounding, leaving the maximum values without a band.
            cuts[0], cuts[-1] = mn, mx
            labels = [f"{int(limits[i])}_{int(limits[i + 1])}" for i in range(len(limits) - 1)]
        bands[col] = {"min": mn, "max": mx, "cuts": cuts, "labels": labels}
    return bands


def build_event_catalog(bands: dict, strategy: str, nan_handling: str) -> dict:
    """
    Event name → id, numbered 1, 2, … variable by variable: transitions
    (<var>_<band>-to-<band>), then levels (<var>_<band>), then <var>_NaN_NaN.
    (Same names and ids as before the refactoring: P03 and P04 depend on them.)
    """
    catalog, next_id = {}, 1
    for col, info in bands.items():
        labels = info["labels"]
        if strategy in ("transitions", "both"):
            for a in labels:
                for b in labels:
                    if a != b:
                        catalog[f"{col}_{a}-to-{b}"] = next_id
                        next_id += 1
        if strategy in ("levels", "both"):
            for a in labels:
                catalog[f"{col}_{a}"] = next_id
                next_id += 1
        if nan_handling == "keep":
            catalog[f"{col}_NaN_NaN"] = next_id
            next_id += 1
    return catalog


def band_changes_lost(kj: np.ndarray, consecutive: np.ndarray) -> tuple[int, int]:
    """
    Band changes that produce no transition event: (a) between observations further
    apart than Tu (interruptions), (b) hidden by missing values in between.
    """
    both = (kj[1:] >= 0) & (kj[:-1] >= 0) & (kj[1:] != kj[:-1])
    at_gaps = int((both & ~consecutive[1:]).sum())
    valid = np.flatnonzero(kj >= 0)
    jumps = np.diff(valid) > 1                       # missing values between two valid observations
    hidden = int((jumps & (kj[valid[1:]] != kj[valid[:-1]])).sum())
    return at_gaps, hidden


# ============================================================
# HELPERS (figures)
# ============================================================

BAND_COLORS = plt.cm.viridis


def fig_occupancy(occ: pd.DataFrame, path: Path) -> None:
    """Stacked bars: share of the observations of each variable in each band."""
    fig, ax = plt.subplots(figsize=(10, 0.35 * len(occ) + 1.4))
    left = np.zeros(len(occ))
    bands = [c for c in occ.columns if c != "missing"]
    for i, b in enumerate(bands):
        ax.barh(occ.index, occ[b], left=left, color=BAND_COLORS(i / max(len(bands) - 1, 1)), label=f"band {b}")
        left += occ[b].to_numpy()
    ax.barh(occ.index, occ["missing"], left=left, color="#bbbbbb", label="missing")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of observations")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(bands) + 1, 6), fontsize=8, frameon=False)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_events_per_day(segs, ev_rows, ev_var, variables, path: Path) -> None:
    """Heat map: number of events of each variable per day."""
    day0 = segs[0] // 86400
    n_days = int(segs[-1] // 86400 - day0 + 1)
    grid = np.zeros((len(variables), n_days))
    np.add.at(grid, (ev_var, segs[ev_rows] // 86400 - day0), 1)
    fig, ax = plt.subplots(figsize=(12, 0.3 * len(variables) + 1.6))
    days = pd.to_datetime((day0 + np.arange(n_days)) * 86400, unit="s")
    im = ax.imshow(np.log10(grid + 1), aspect="auto", cmap="magma_r", interpolation="nearest",
                   extent=[matplotlib.dates.date2num(days[0]), matplotlib.dates.date2num(days[-1]) + 1, len(variables), 0])
    ax.xaxis_date()
    ax.set_yticks(np.arange(len(variables)) + 0.5, variables, fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("events per day (log10(n+1))")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_event_ranking(counts: pd.DataFrame, variables: list, rare: float, path: Path) -> None:
    """Occurrences of every observed event type, from most to least frequent."""
    c = counts[counts["occurrences"] > 0].sort_values("occurrences", ascending=False)
    colors = [plt.cm.tab20(variables.index(v) % 20) for v in c["variable"]]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(np.arange(len(c)), c["occurrences"], color=colors, width=1.0)
    ax.set_yscale("log")
    ax.axhline(rare, ls="--", lw=0.8, color="grey")
    ax.text(len(c) * 0.99, rare * 1.1, f"rare: fewer than {rare:g}", ha="right", fontsize=8, color="grey")
    ax.set_xlabel("observed event types, from most to least frequent")
    ax.set_ylabel("occurrences")
    ax.set_xlim(-0.5, len(c) - 0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab20(i % 20)) for i in range(len(variables))]
    ax.legend(handles, variables, fontsize=6, ncol=3, loc="upper right", frameon=False)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_variable(col, hourly, band, matrix, gaps_tu, strategy, path: Path) -> None:
    """Three panels for one variable: signal with band limits, band changes, time between events."""
    fig = plt.figure(figsize=(13, 3.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.4, 1, 1])
    ax = fig.add_subplot(gs[0])
    t = pd.to_datetime(hourly.index * 3600, unit="s")
    ax.fill_between(t, hourly["min"], hourly["max"], color="#9db9e0", lw=0, label="hourly min–max")
    ax.plot(t, hourly["mean"], lw=0.5, color="#1f4e8c", label="hourly mean")
    for v, lab in zip(band["cuts"], ["0"] + [lab.split("_")[1] for lab in band["labels"]]):
        ax.axhline(v, lw=0.7, ls="--", color="#c0392b")
        ax.text(t[-1], v, f" {lab} %", fontsize=7, va="center", color="#c0392b")
    ax.set_title("Values and band limits (% of [min, max])", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)

    ax2 = fig.add_subplot(gs[1])
    labels = band["labels"]
    ax2.imshow(np.log10(matrix + 1), cmap="Blues")
    for (i, j), n in np.ndenumerate(matrix):
        if i != j:
            ax2.text(j, i, f"{int(n):,}", ha="center", va="center", fontsize=7,
                     color="white" if n > matrix.max() / 3 else "black")
    ax2.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax2.set_yticks(range(len(labels)), labels, fontsize=7)
    ax2.set_xlabel("to band", fontsize=8)
    ax2.set_ylabel("from band", fontsize=8)
    title = "Transition events" if strategy in ("transitions", "both") else "Band changes (no events with levels)"
    ax2.set_title(title, fontsize=9)

    ax3 = fig.add_subplot(gs[2])
    if gaps_tu.size:
        bins = np.unique(np.logspace(0, np.log10(max(gaps_tu.max(), 2)), 30).round())
        ax3.hist(gaps_tu, bins=bins, color="#3b6fb6")
        ax3.set_xscale("log")
        ax3.set_yscale("log")
    else:
        ax3.text(0.5, 0.5, "fewer than two events", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_title("Time between events (units of Tu)", fontsize=9)
    ax3.tick_params(labelsize=7)
    fig.suptitle(col, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=95, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant2) and parent
    # ----------------------------------------------------------
    run.step("load")
    parent = params["parent_variant"]
    pct = list(params["band_thresholds_pct"])
    strategy, nan_handling = params["event_strategy"], params["nan_handling"]
    log.info(f"Parent: P01 {parent} · BANDS {pct} · STRATEGY {strategy} · NAN {nan_handling}")
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements and parent readiness
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant2 (never edit params.yaml).")
    parent_summary = require_usable_parent(PHASE, parent, root)
    parent_dir = root / "executions" / PARENT_PHASE / parent
    parent_meta_path = require_file(parent_dir / f"{PARENT_PHASE}_metadata.json", root, "P01 metadata",
                                    f"Run the parent again: make script1-run VARIANT={parent}")
    dataset_in = require_file(parent_dir / f"{PARENT_PHASE}_dataset.parquet", root, "P01 dataset",
                              f"Run the parent again: make script1-run VARIANT={parent}")
    s["inputs"].append(R.input_entry(dataset_in, root, "P01 dataset"))

    # Tu: the value given explicitly to this variant, otherwise the parent's
    parent_tu = float(json.loads(parent_meta_path.read_text())["Tu"])
    if params.get("Tu") is not None:
        tu, tu_source = float(params["Tu"]), "given explicitly (TU)"
    else:
        tu, tu_source = parent_tu, f"inherited from P01 {parent}"
    log.info(f"Tu = {tu:g} s ({tu_source})")

    # Parent readiness: facts about P01 that matter for the events
    pv = {i["key"]: i["value"] for i in parent_summary["output_summary"] + parent_summary["quality_indicators"]}
    s["parent_readiness"] += [
        readiness("P02-R01", (f"P01 {parent} still contains {pv['invalid_values']:,} values equal to its nan_values: "
                              f"they take part in the min and max that define the bands.") if pv["invalid_values"] else
                  f"P01 {parent} contains no values equal to its nan_values.", pv["invalid_values"]),
        readiness("P02-R02", f"The P01 data have {pv['gap_count']:,} interruptions longer than Tu "
                             f"(the longest {pv['largest_gap_h']:,.1f} h); no transition is counted across them.",
                  pv["gap_count"]),
        readiness("P02-R03", f"{pv['missing_pct']:.2f} % of the P01 values are missing "
                             f"({'each one gives a NaN event' if nan_handling == 'keep' else 'they give no event'}).",
                  pv["missing_pct"], None),
        readiness("P02-R04", (f"Tu = {tu:g} s is inherited from P01 {parent}." if params.get("Tu") is None else
                              f"Tu = {tu:g} s was given explicitly (P01 {parent} measured Tu = {parent_tu:g} s): "
                              f"transitions are only counted between observations exactly {tu:g} s apart."),
                  tu, parent_tu),
    ]

    # ----------------------------------------------------------
    # 3. EXECUTE: bands, event catalog, events of every observation
    # ----------------------------------------------------------
    run.step("execute")
    df = pd.read_parquet(dataset_in)
    segs = df[TIME_COLUMN].to_numpy(dtype=np.int64)
    variables = [c for c in df.columns if c != TIME_COLUMN]
    bands = compute_bands(df, variables, pct)
    catalog = build_event_catalog(bands, strategy, nan_handling)
    log.info(f"{len(variables)} variables, {len(catalog)} event types in the catalog")

    k = np.vstack([band_index(df[c].to_numpy(dtype=float), bands[c]["cuts"], len(bands[c]["labels"])) for c in variables])
    offsets, ev_ids, ev_rows, ev_var = generate_events(segs, k, variables, bands, catalog, strategy, nan_handling, tu)
    log.info(f"{ev_ids.size:,} events in {int((np.diff(offsets) > 0).sum()):,} of {len(segs):,} observations")

    dataset_path = run.variant_root / f"{PHASE}_dataset.parquet"
    events_col = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(ev_ids, pa.int64()))
    pq.write_table(pa.table({TIME_COLUMN: pa.array(segs, pa.int64()), "events": events_col}), dataset_path)
    catalog_path = run.variant_root / f"{PHASE}_event_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    bands_path = run.variant_root / f"{PHASE}_bands.json"
    bands_path.write_text(json.dumps({c: {"cuts": b["cuts"].tolist(), "labels": b["labels"]} for c, b in bands.items()},
                                     indent=2) + "\n", encoding="utf-8")
    log.info(f"Dataset written: {run.rel(dataset_path)}")

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks, quality indicators, warnings (thresholds.yaml)
    # ----------------------------------------------------------
    run.step("assess")
    n_obs, n_ids = len(segs), len(catalog)
    inv = {v: n for n, v in catalog.items()}
    var_of_id = {}
    for name, eid in catalog.items():
        var_of_id[eid] = next(c for c in sorted(variables, key=len, reverse=True) if name.startswith(c + "_"))
    occurrences = np.bincount(ev_ids, minlength=n_ids + 1)
    counts = pd.DataFrame({"id": list(inv), "event": [inv[i] for i in inv], "variable": [var_of_id[i] for i in inv],
                           "occurrences": [int(occurrences[i]) for i in inv]})
    observed = counts[counts["occurrences"] > 0]
    per_variable = np.bincount(ev_var, minlength=len(variables)) if ev_var.size else np.zeros(len(variables), int)
    no_events = [c for j, c in enumerate(variables) if per_variable[j] == 0]
    nan_ids = {catalog[f"{c}_NaN_NaN"] for c in variables} if nan_handling == "keep" else set()
    rows_with_nan_event = int(np.unique(ev_rows[np.isin(ev_ids, list(nan_ids))]).size) if nan_ids else 0
    consecutive = np.zeros(n_obs, dtype=bool)
    consecutive[1:] = np.diff(segs) == tu
    lost = np.array([band_changes_lost(k[j], consecutive) for j in range(len(variables))])

    occ = pd.DataFrame(index=variables)
    for j, c in enumerate(variables):
        for b, lab in enumerate(bands[c]["labels"]):
            occ.loc[c, lab] = 100 * float((k[j] == b).sum()) / n_obs
        occ.loc[c, "missing"] = 100 * float((k[j] == NAN_BAND).sum()) / n_obs
    occ = occ.fillna(0.0)
    band_cols = [c for c in occ.columns if c != "missing"]

    thresholds = load_thresholds(PHASE, root)
    rare_thr = float(thresholds.get("P02-W01", {}).get("threshold", 10))
    rare = observed[observed["occurrences"] < rare_thr]

    written = pq.ParquetFile(dataset_path)
    written_segs = pq.read_table(dataset_path, columns=[TIME_COLUMN])[TIME_COLUMN].to_numpy()
    s["validity_checks"] += [
        validity("P02-V01", "Every event in the dataset is in the event catalog",
                 bool(np.isin(ev_ids, list(inv)).all())),
        validity("P02-V02", "The dataset has the same observations as the P01 dataset",
                 written.metadata.num_rows == n_obs and bool(np.array_equal(written_segs, segs))),
        validity("P02-V03", "The event catalog has unique ids 1, 2, … without gaps",
                 sorted(catalog.values()) == list(range(1, n_ids + 1))),
        validity("P02-V04", "Every value of every variable falls in one of its bands",
                 bool((k != OUT_OF_RANGE).all())),
        validity("P02-V05", "The dataset can be read back with columns segs and events",
                 written.schema_arrow.names == [TIME_COLUMN, "events"]),
        validity("P02-V06", "The sampling interval Tu is positive", tu > 0),
    ]

    s["quality_indicators"] += [
        R.item("never_observed_types", "Event types of the catalog that never occur", int((counts["occurrences"] == 0).sum())),
        R.item("rare_types", f"Observed event types with fewer than {rare_thr:g} occurrences", len(rare)),
        R.item("variables_without_events", "Variables without any event", len(no_events)),
        R.item("nan_events", "NaN events", int(np.isin(ev_ids, list(nan_ids)).sum()) if nan_ids else 0),
        R.item("observations_with_nan_event_pct", "Observations with a NaN event", 100 * rows_with_nan_event / n_obs, "%"),
        R.item("changes_lost_at_interruptions", "Band changes not counted: across interruptions", int(lost[:, 0].sum())),
        R.item("changes_hidden_by_missing", "Band changes not counted: hidden by missing values", int(lost[:, 1].sum())),
        R.item("events_per_day", "Events per day (mean)", ev_ids.size / max((segs[-1] - segs[0]) / 86400, 1e-9)),
    ]

    # Warnings: facts compared with the initial thresholds of thresholds.yaml
    w = s["warnings"]
    if len(rare):
        w.append(warning("P02-W01", f"{len(rare)} of the {len(observed)} observed event types occur fewer than "
                                    f"{rare_thr:g} times (initial threshold {rare_thr:g}); a target built only from "
                                    f"them would have very few positive examples.", len(rare), rare_thr))
    thr = float(thresholds.get("P02-W02", {}).get("threshold", 0))
    if len(no_events) > thr:
        w.append(warning("P02-W02", f"{len(no_events)} variables produce no event: {', '.join(no_events)} "
                                    f"(initial threshold {thr:g}).", len(no_events), thr))
    thr = float(thresholds.get("P02-W03", {}).get("threshold", 1.0))
    nan_pct = 100 * rows_with_nan_event / n_obs
    if nan_pct > thr:
        w.append(warning("P02-W03", f"{nan_pct:.2f} % of the observations carry a NaN event (initial threshold "
                                    f"{thr:g} %); windows containing them may be discarded in P03.", round(nan_pct, 2), thr))
    thr = float(thresholds.get("P02-W04", {}).get("threshold", 95.0))
    dominated = [c for c in variables if occ.loc[c, band_cols].max() > thr]
    if dominated:
        w.append(warning("P02-W04", f"In {len(dominated)} variables one band holds more than {thr:g} % of the "
                                    f"observations (initial threshold {thr:g} %): {', '.join(dominated)}. Extreme values "
                                    f"may set the range so that most values share one band.", len(dominated), thr))

    lim = s["limitations"]
    lim.append("The band limits come from the minimum and maximum of each variable over the whole P01 period, "
               "including the part that P05 will use for testing.")
    if strategy in ("transitions", "both"):
        lim.append(f"Only band changes between consecutive observations exactly Tu = {tu:g} s apart are events: "
                   f"{int(lost[:, 0].sum()):,} changes across interruptions and {int(lost[:, 1].sum()):,} changes "
                   f"hidden by missing values are not counted.")
    if (counts["occurrences"] == 0).any():
        lim.append(f"{int((counts['occurrences'] == 0).sum())} of the {n_ids} event types of the catalog never occur "
                   f"in these data.")
    if nan_handling == "discard":
        lim.append("Missing values produce no event (NAN=discard): P03 cannot tell them apart from quiet periods.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: summary, diagnostics, lineage, carried parameters, metadata
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("n_observations", "Observations", n_obs),
        R.item("n_variables", "Variables", len(variables)),
        R.item("band_limits", "Band limits (% of [min, max] of each variable)", " ".join(f"{p:g}" for p in pct)),
        R.item("bands_per_variable", "Bands per variable", len(pct) + 1),
        R.item("event_strategy", "Event strategy", strategy),
        R.item("nan_handling", "Missing values", nan_handling),
        R.item("tu", f"Sampling interval Tu ({tu_source})", tu, "s"),
        R.item("catalog_types", "Event types in the catalog", n_ids),
        R.item("observed_types", "Event types that occur", len(observed)),
        R.item("n_events", "Events", int(ev_ids.size)),
        R.item("observations_with_events", "Observations with at least one event", int((np.diff(offsets) > 0).sum())),
    ]
    R.extend_lineage(s, parent_summary, R.lineage_entry(s, "Events", int(ev_ids.size)))
    s["carried"] = {
        "band_thresholds_pct": pct, "Tu": tu, "event_strategy": strategy, "nan_handling": nan_handling,
        "bands": {c: {"cuts": [float(v) for v in b["cuts"]], "labels": b["labels"]} for c, b in bands.items()},
    }

    # Figures
    figs = run.figures_dir
    fig_occupancy(occ, figs / "01_band_occupancy.png")
    fig_events_per_day(segs, ev_rows, ev_var, variables, figs / "02_events_per_day.png")
    fig_event_ranking(counts, variables, rare_thr, figs / "03_event_types.png")
    hourly = df.groupby(df[TIME_COLUMN] // 3600)[variables].agg(["min", "max", "mean"])
    group = []
    for j, c in enumerate(variables):
        labels = bands[c]["labels"]
        both = (k[j][1:] >= 0) & (k[j][:-1] >= 0) & (k[j][1:] != k[j][:-1]) & consecutive[1:]
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        np.add.at(matrix, (k[j][:-1][both], k[j][1:][both]), 1)
        ev_times = segs[np.unique(ev_rows[ev_var == j])]
        name = f"v{j + 1:02d}_{c}.png".replace("/", "_")
        fig_variable(c, hourly[c], bands[c], matrix, np.diff(ev_times) / tu, strategy, figs / name)
        group.append({"label": c, "path": run.rel(figs / name),
                      "note": f"{int(per_variable[j]):,} events; band {occ.loc[c, band_cols].idxmax()} holds "
                              f"{occ.loc[c, band_cols].max():.1f} % of the observations"})

    def fig_entry(i, name, title, caption):
        return {"id": f"D{i}", "type": "figure", "title": title, "caption": caption, "path": run.rel(figs / name)}

    limits_cols = ["0 %"] + [f"{p:g} %" for p in pct] + ["100 %"]
    s["diagnostics"] += [
        {"id": "D1", "type": "table", "title": "Band limits of each variable",
         "caption": "Absolute value of each band limit, from the minimum (0 %) to the maximum (100 %) of the "
                    "variable in the P01 dataset. A band holds the values between two consecutive limits.",
         "columns": ["Variable"] + limits_cols,
         "rows": [[c, *[float(v) for v in bands[c]["cuts"]]] if len(bands[c]["cuts"]) == len(limits_cols)
                  else [c, float(bands[c]["min"])] + [None] * (len(limits_cols) - 2) + [float(bands[c]["max"])]
                  for c in variables]},
        fig_entry(2, "01_band_occupancy.png", "Band occupancy",
                  "Share of the observations of each variable that fall in each band (and that are missing)."),
        fig_entry(3, "02_events_per_day.png", "Events over time",
                  "Number of events of each variable per day (logarithmic colour scale). White: no events; "
                  "interruptions of the series appear as white columns in every variable."),
        fig_entry(4, "03_event_types.png", "Occurrences of each event type",
                  f"Every observed event type, from the most to the least frequent, coloured by variable "
                  f"(logarithmic scale). The dashed line is the initial threshold for rare event types; "
                  f"{int((counts['occurrences'] == 0).sum())} types of the catalog never occur."),
        {"id": "D5", "type": "figure_group", "title": "Each variable",
         "caption": "For each variable: its values over time (hourly minimum–maximum and mean) with the band limits; "
                    "the number of band changes between consecutive observations (from band → to band); and the "
                    "distribution of the time between its events, in units of Tu.",
         "items": group},
        {"id": "D6", "type": "table", "title": "Every event type of the catalog", "collapsed": True,
         "caption": "Id, name and number of occurrences of each event type, from the most to the least frequent. "
                    "The names are the ones to use in the P04 objective.",
         "columns": ["Id", "Event", "Occurrences", "% of events"],
         "rows": [[int(r.id), r.event, int(r.occurrences), round(100 * r.occurrences / max(ev_ids.size, 1), 2)]
                  for r in counts.sort_values(["occurrences", "id"], ascending=[False, True]).itertuples()]},
    ]

    # Effective parameters and the traceability record (P03 reads Tu from it)
    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "Tu": tu, "Tu_source": tu_source, "variables": variables,
                                       "n_event_types": n_ids}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=parent,
                   inputs=[run.rel(dataset_in)],
                   outputs=[run.rel(p) for p in (dataset_path, catalog_path, bands_path)],
                   params=params, metadata_path=str(metadata_path),
                   extra={"Tu": tu, "dataset_events": run.rel(dataset_path), "n_rows_events": n_obs,
                          "n_event_types": n_ids, "n_measures": len(variables)})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")

    s["artifacts"] += [
        R.artifact_entry(dataset_path, root, "events dataset for P03"),
        R.artifact_entry(catalog_path, root, "event catalog (P03, P04)"),
        R.artifact_entry(bands_path, root, "band limits"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
        R.artifact_entry(figs, root, "figures of this report"),
    ]
    log.info(f"{len(observed)}/{n_ids} event types observed, {len(s['warnings'])} warnings, "
             f"{sum(c['passed'] for c in s['validity_checks'])}/{len(s['validity_checks'])} validity checks passed")


if __name__ == "__main__":
    run_phase(PHASE, main)
