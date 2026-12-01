#!/usr/bin/env python3
"""
P04 — Target engineering (CRISP-DM: Data Preparation, target definition)

Defines the prediction target (in OFP terms, the failure to anticipate) and labels the windows of a P03 variant:
a window is positive (label 1) if its prediction window (PW) contains ANY of the
events of the objective (operator OR), negative (0) otherwise. The model of P05
will learn to predict the label from the events of the observation window (OW).

The report measures how learnable the target is with these windows: how many
positives there are, on how many days, how they are
spread in time, and how often the same OW appears with both labels (then a
model that only sees the OW cannot tell them apart: every positive it finds there
comes with false alarms).
Nothing is removed or corrected: the dataset is left as it is for P05.

Usage (inside the container):
    make variant4 VARIANT=v401 PARENT=v301 PREDICTION_NAME=Battery_Active_Power_any-to-80_100 \\
         OBJECTIVE="{operator: OR, events: [Battery_Active_Power_0_40-to-80_100, ...]}"
    make script4-run VARIANT=v401

Outputs in executions/04_targetengineering/<variant>/:
    04_targetengineering_dataset.parquet   t0 (window start) + OW_events + label (0/1) + target_time
                                           (instant of the first target event in PW, -1 if negative), for P05
    04_targetengineering_target_occurrences.parquet
                                           instants of every occurrence of the target events (P05 groups
                                           them into incidents with its EPISODE_GAP)
    04_targetengineering_report.html       Stage Report, from 04_targetengineering_summary.json
    04_targetengineering_params.json       effective parameters (+ event ids of the objective)
    04_targetengineering_metadata.json     traceability record
    figures/, logs/run.log

Steps: 1 load → 2 check (requirements, parent readiness) → 3 execute
→ 4 assess (validity, indicators, warnings) → 5 document. The common parts are
done by run_context.run_phase().
"""
import difflib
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
import yaml  # noqa: E402

# Make the project importable when run as `python scripts/04_targetengineering.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import (  # noqa: E402
    RequirementsError, load_thresholds, readiness, require_file, require_usable_parent, validity, warning,
)
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "04_targetengineering"
PARENT_PHASE = "03_preparewindowsds"
EVENTS_PHASE = "02_prepareeventsds"
CHUNK_WINDOWS = 100_000          # windows processed at a time (bounded memory)
SCHEMA = pa.schema([("t0", pa.int64()), ("OW_events", pa.list_(pa.int32())), ("label", pa.int8()),
                    ("target_time", pa.int64())])


# ============================================================
# HELPERS (labels and evidence)
# ============================================================

def flat(arr: pa.ListArray):
    """A list array as (offsets starting at 0, values) numpy arrays."""
    off = arr.offsets.to_numpy().astype(np.int64)
    vals = arr.values.to_numpy()[off[0]:off[-1]]
    return off - off[0], vals


def label_windows(pw_off: np.ndarray, pw_vals: np.ndarray, target_ids) -> np.ndarray:
    """1 if the PW of the window contains any target event (operator OR), else 0."""
    n = len(pw_off) - 1
    hit = np.isin(pw_vals, list(target_ids))
    label = np.zeros(n, dtype=np.int8)
    label[np.unique(np.searchsorted(pw_off, np.flatnonzero(hit), side="right") - 1)] = 1
    return label


def target_occurrences(events_dataset: Path, target_ids) -> np.ndarray:
    """Sorted instants (seconds since 1970) of every occurrence of a target event, from the P02 dataset."""
    t = pq.read_table(events_dataset, columns=["segs", "events"])
    segs = t.column("segs").to_numpy()
    off, vals = flat(t.column("events").combine_chunks())
    hit = np.flatnonzero(np.isin(vals, list(target_ids)))
    return np.sort(segs[np.searchsorted(off, hit, side="right") - 1])


def window_target_time(t0, occ, pw_start_s, pw_len_s) -> np.ndarray:
    """Instant of the first target occurrence in the PW of every window (-1 if none)."""
    start = t0 + pw_start_s
    k = np.searchsorted(occ, start, side="left")
    inside = (k < occ.size) & (occ[np.minimum(k, max(occ.size - 1, 0))] < start + pw_len_s) if occ.size else np.zeros(t0.size, bool)
    out = np.full(t0.size, -1, np.int64)
    out[inside] = occ[k[inside]]
    return out


class OWFingerprint:
    """
    A 2 × 64-bit fingerprint of the OW of every window: 'sequence' (the events in
    order, as the sequence models of P05 see them) or 'counts' (how many times each
    event occurs, as the bag-of-events model sees them). Equal OW → equal fingerprint.
    The random tables are fixed, so blocks of windows can be fingerprinted separately.
    """
    MAX_POS = 1 << 16

    def __init__(self, n_ids: int):
        self.g = [np.random.default_rng(seed).integers(1, 2 ** 62, size=n_ids + 1, dtype=np.uint64) for seed in (11, 23)]
        self.gpos = [np.random.default_rng(seed + 100).integers(1, 2 ** 62, size=self.MAX_POS, dtype=np.uint64)
                     for seed in (11, 23)]

    def __call__(self, off: np.ndarray, vals: np.ndarray) -> dict:
        n = len(off) - 1
        vals = vals.astype(np.int64)
        win = np.repeat(np.arange(n), np.diff(off))
        pos = (np.arange(vals.size) - off[win]) % self.MAX_POS
        out = {"sequence": np.zeros((2, n), np.uint64), "counts": np.zeros((2, n), np.uint64)}
        for s in range(2):
            g = self.g[s][vals]
            for kind, contrib in (("sequence", (g * self.gpos[s][pos]) ^ (g >> np.uint64(7))), ("counts", g)):
                # sum per window as a difference of cumulative sums (wraps modulo 2^64, as intended)
                cs = np.concatenate([[np.uint64(0)], np.cumsum(contrib, dtype=np.uint64)])
                out[kind][s] = cs[off[1:]] - cs[off[:-1]]
        return out


def duplicates_and_conflicts(h: np.ndarray, label: np.ndarray) -> dict:
    """
    Group the windows by OW fingerprint and measure: distinct OW, redundant copies
    (same OW and same label as another window), windows whose OW occurs with both
    labels, positives whose OW also occurs as negative, and the recall of the best
    rule that only looks at the OW (predict the majority label of each OW).
    """
    df = pd.DataFrame({"a": h[0], "b": h[1], "y": label})
    g = df.groupby(["a", "b"])["y"].agg(["size", "sum"])
    g["neg"] = g["size"] - g["sum"]
    n, n_pos = len(df), int(label.sum())
    mixed = g[(g["sum"] > 0) & (g["neg"] > 0)]
    distinct_pairs = int((g["sum"] > 0).sum() + (g["neg"] > 0).sum())
    return {
        "distinct_pct": 100 * len(g) / n,
        "redundant_pct": 100 * (n - distinct_pairs) / n,
        "mixed_windows_pct": 100 * int(mixed["size"].sum()) / n,
        "conflicting_positives_pct": 100 * int(mixed["sum"].sum()) / max(n_pos, 1),
        "recall_ceiling_pct": 100 * int(g.loc[g["sum"] > g["neg"], "sum"].sum()) / max(n_pos, 1),
    }


def presence_by_class(off, vals, label, n_ids):
    """For every event id: number of positive and of negative windows whose OW contains it."""
    win = np.repeat(np.arange(len(off) - 1), np.diff(off))
    key = np.unique(win * (n_ids + 1) + vals.astype(np.int64))
    w, e = key // (n_ids + 1), key % (n_ids + 1)
    pos = np.bincount(e, weights=label[w] == 1, minlength=n_ids + 1).astype(np.int64)
    neg = np.bincount(e, weights=label[w] == 0, minlength=n_ids + 1).astype(np.int64)
    return pos, neg


# ============================================================
# HELPERS (figures)
# ============================================================

def fig_positives_per_day(t0, label, occ, path: Path) -> None:
    """Positive windows per day and occurrences of the target events per day."""
    day = pd.to_datetime(t0 // 86400 * 86400, unit="s")
    rng = pd.date_range(day.min(), day.max(), freq="D")
    pos = pd.Series(label == 1, index=day).groupby(level=0).sum().reindex(rng, fill_value=0)
    eps = pd.Series(1, index=pd.to_datetime(occ // 86400 * 86400, unit="s")).groupby(level=0).sum().reindex(rng, fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.bar(pos.index, pos.values, width=1.0, color="#d08c2b", label="positive windows")
    ax.set_ylabel("positive windows per day")
    ax2 = ax.twinx()
    ax2.plot(eps.index, eps.values, "o", ms=3, color="#1f4e8c", label="target event occurrences")
    ax2.set_ylabel("occurrences per day")
    ax2.set_ylim(bottom=0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_ow_length(ow_len, label, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    bins = np.linspace(0, max(int(ow_len.max(initial=0)), 1), 60)
    for cls, color, name in [(0, "#3b6fb6", "negative"), (1, "#d08c2b", "positive")]:
        sel = ow_len[label == cls]
        if sel.size:
            ax.hist(sel, bins=bins, density=True, histtype="step", lw=1.5, color=color,
                    label=f"{name} ({sel.size:,} windows, mean {sel.mean():,.1f})")
    ax.set_xlabel("events in OW")
    ax.set_ylabel("share of the windows (density)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant4) and lineage
    # ----------------------------------------------------------
    run.step("load")
    parent = params["parent_variant"]
    name = params["prediction_name"]
    objective = params["prediction_objective"] or {}
    s["prediction_name"] = name
    log.info(f"Prediction: {name} · parent P03 {parent}")
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements (objective, parent) and parent readiness
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant4 (never edit params.yaml).")
    p03 = require_usable_parent(PHASE, parent, root)
    p03_dir = root / "executions" / PARENT_PHASE / parent
    hint = f"Run the parent again: make script3-run VARIANT={parent}"
    dataset_in = require_file(p03_dir / f"{PARENT_PHASE}_dataset.parquet", root, "P03 dataset", hint)
    p02_variant = yaml.safe_load((p03_dir / "params.yaml").read_text())["parent_variant"]
    catalog_in = require_file(root / "executions" / EVENTS_PHASE / p02_variant / f"{EVENTS_PHASE}_event_catalog.json",
                              root, "P02 event catalog", f"Run P02 again: make script2-run VARIANT={p02_variant}")
    s["inputs"] += [R.input_entry(dataset_in, root, "P03 windows dataset"),
                    R.input_entry(catalog_in, root, "P02 event catalog")]
    catalog = json.loads(catalog_in.read_text())

    # The objective: operator OR and event names of the P02 catalog
    operator, events = objective.get("operator"), objective.get("events")
    if operator != "OR":
        raise RequirementsError(f"Unsupported operator in OBJECTIVE: {operator!r}. Only OR is available.",
                                'Use OBJECTIVE="{operator: OR, events: [...]}" in make variant4.')
    if not isinstance(events, list) or not events or not all(isinstance(e, str) for e in events):
        raise RequirementsError("OBJECTIVE must list at least one event name.",
                                'Use OBJECTIVE="{operator: OR, events: [name1, name2]}" in make variant4.')
    unknown = [e for e in events if e not in catalog]
    if unknown:
        suggestions = "; ".join(f"{e} → did you mean {', '.join(difflib.get_close_matches(e, catalog, n=3)) or 'none close'}?"
                                for e in unknown)
        raise RequirementsError(
            f"Event(s) not in the event catalog of P02 {p02_variant}: {suggestions}",
            f"Copy the exact names from executions/{EVENTS_PHASE}/{p02_variant}/{EVENTS_PHASE}_event_catalog.json "
            f"(or table D6 of the P02 report) and create a new variant with make variant4.")
    target_ids = sorted({int(catalog[e]) for e in events})

    # Parent readiness: what P02 and P03 say about these events
    p02 = R.load_summary(EVENTS_PHASE, p02_variant, root)
    p02_occ = {r[1]: r[2] for d in p02["diagnostics"] if d["id"] == "D6" for r in d["rows"]}
    p03_pw = {r[1]: r[2] for d in p03["diagnostics"] if d["id"] == "D5" for r in d["rows"]}
    p03v = {i["key"]: i["value"] for i in p03["output_summary"] + p03["quality_indicators"]}
    occurrences = sum(p02_occ.get(e, 0) for e in events)
    carried = p03.get("carried", {})
    tu, stride = float(carried.get("Tu", 10.0)), int(carried.get("stride", 1))
    pw_start_s, pw_len_s = (int(carried["OW"]) + int(carried["LT"])) * tu, int(carried["PW"]) * tu
    events_in = require_file(root / "executions" / EVENTS_PHASE / p02_variant / f"{EVENTS_PHASE}_dataset.parquet",
                             root, "P02 events dataset", f"Run P02 again: make script2-run VARIANT={p02_variant}")
    occ = target_occurrences(events_in, target_ids)
    s["parent_readiness"] += [
        readiness("P04-R01", f"The {len(events)} target events occur {occurrences:,} times in P02 {p02_variant} "
                             f"({', '.join(f'{e}: {p02_occ.get(e, 0):,}' for e in events)}); consecutive occurrences "
                             f"of one failure are grouped into incidents later, in P05.", occurrences),
        readiness("P04-R02", f"In P03 {parent} they appear in the PW of "
                             f"{', '.join(f'{p03_pw.get(e, 0):,}' for e in events)} windows respectively "
                             f"(of {p03v['n_windows']:,} windows).", sum(p03_pw.get(e, 0) for e in events), p03v["n_windows"]),
        readiness("P04-R03", f"P03 {parent} opens a candidate window every STRIDE = {stride} Tu; consecutive windows "
                             f"share {p03v['overlap_pct']:.1f} % of their OW, so one event makes many positive windows.",
                  p03v["overlap_pct"], None),
    ]

    # ----------------------------------------------------------
    # 3. EXECUTE: label every window
    # ----------------------------------------------------------
    run.step("execute")
    # The P03 dataset is read and the P04 dataset written block by block (bounded memory);
    # in the same pass, the fingerprints and event counts of the OW are kept for the assess step.
    n_ids = max(catalog.values())
    fingerprint = OWFingerprint(n_ids)
    t0_parts, label_parts, len_parts, tt_parts = [], [], [], []
    hashes = {"sequence": [], "counts": []}
    pos_p = np.zeros(n_ids + 1, np.int64)
    neg_p = np.zeros(n_ids + 1, np.int64)
    dataset_path = run.variant_root / f"{PHASE}_dataset.parquet"
    source = pq.ParquetFile(dataset_in)
    with pq.ParquetWriter(dataset_path, SCHEMA, compression="snappy") as writer:
        for batch in source.iter_batches(batch_size=CHUNK_WINDOWS, columns=["t0", "OW_events", "PW_events"]):
            ow = batch.column("OW_events")
            lab = label_windows(*flat(batch.column("PW_events")), target_ids)
            bt0 = batch.column("t0").to_numpy()
            tt = window_target_time(bt0, occ, pw_start_s, pw_len_s)
            writer.write_table(pa.table({"t0": batch.column("t0"), "OW_events": ow, "label": pa.array(lab),
                                         "target_time": pa.array(tt)}, schema=SCHEMA))
            tt_parts.append(tt)
            off, vals = flat(ow)
            for kind, h in fingerprint(off, vals).items():
                hashes[kind].append(h)
            p, q = presence_by_class(off, vals, lab, n_ids)
            pos_p += p
            neg_p += q
            t0_parts.append(batch.column("t0").to_numpy())
            label_parts.append(lab)
            len_parts.append(np.diff(off))
    t0, label, ow_len = np.concatenate(t0_parts), np.concatenate(label_parts), np.concatenate(len_parts)
    target_time = np.concatenate(tt_parts)
    occ_path = run.variant_root / f"{PHASE}_target_occurrences.parquet"
    pq.write_table(pa.table({"t": pa.array(occ, pa.int64())}), occ_path)
    hashes = {k: np.concatenate(v, axis=1) for k, v in hashes.items()}
    n, n_pos = len(label), int(label.sum())
    log.info(f"{n:,} windows: {n_pos:,} positive ({100 * n_pos / max(n, 1):.3f} %), {n - n_pos:,} negative")
    log.info(f"Dataset written: {run.rel(dataset_path)}")

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks, quality indicators, warnings (thresholds.yaml)
    # ----------------------------------------------------------
    run.step("assess")
    day = t0 // 86400
    pos_days = pd.Series(1, index=day[label == 1]).groupby(level=0).sum().sort_values(ascending=False)
    top5_pct = 100 * float(pos_days.head(5).sum()) / max(n_pos, 1)
    dup = {kind: duplicates_and_conflicts(h, label) for kind, h in hashes.items()}
    log.info(f"{occurrences:,} target event occurrences on {len(pos_days):,} days; OW seen with both labels: {dup['sequence']['conflicting_positives_pct']:.1f} % "
             f"of the positives (sequence)")

    written = pq.ParquetFile(dataset_path)
    written_label = pq.read_table(dataset_path, columns=["label"]).column("label").to_numpy()
    written_t0 = pq.read_table(dataset_path, columns=["t0"]).column("t0").to_numpy()
    s["validity_checks"] += [
        validity("P04-V01", "Every event of the objective is in the P02 event catalog", not unknown),
        validity("P04-V02", "Labels are only 0 and 1", bool(np.isin(written_label, [0, 1]).all())),
        validity("P04-V03", "The dataset has the same windows as P03", bool(np.array_equal(written_t0, t0))),
        validity("P04-V04", "There are positive and negative windows", 0 < n_pos < n,
                 None if 0 < n_pos < n else "a single class cannot be learned"),
        validity("P04-V05", "The dataset can be read back with columns t0, OW_events, label, target_time",
                 written.schema_arrow.names == ["t0", "OW_events", "label", "target_time"] and written.metadata.num_rows == n),
        validity("P04-V06", "Every positive window has the instant of its target event, and no negative window has one",
                 bool(((label == 1) == (target_time >= 0)).all())),
    ]

    seq, cnt = dup["sequence"], dup["counts"]
    rate = 100 * n_pos / max(n, 1)
    s["quality_indicators"] += [
        R.item("positive_rate_pct", "Positive windows (share of all the windows)", rate, "%"),
        R.item("target_occurrences", "Occurrences of the target events (P02)", int(occurrences)),
        R.item("days_with_positives", "Days with positive windows", int(len(pos_days))),
        R.item("top5_days_pct", "Positives in the 5 days with the most positives", top5_pct, "%"),
        R.item("distinct_ow_seq_pct", "Distinct OW (sequence)", seq["distinct_pct"], "%"),
        R.item("conflicting_positives_seq_pct", "Positives whose OW also occurs in negative windows (W04)", seq["conflicting_positives_pct"], "%"),
        R.item("recall_ceiling_seq_pct", "Recall of the best rule that only looks at the OW", seq["recall_ceiling_pct"], "%"),
        R.item("conflicting_positives_counts_pct", "Positives whose OW also occurs as negative (event counts)", cnt["conflicting_positives_pct"], "%"),
        R.item("recall_ceiling_counts_pct", "Recall of the best rule that only looks at the OW (event counts)", cnt["recall_ceiling_pct"], "%"),
    ]

    th = load_thresholds(PHASE, root)
    thr = lambda code, default: float(th.get(code, {}).get("threshold", default))  # noqa: E731
    w = s["warnings"]
    if rate < thr("P04-W01", 1.0):
        w.append(warning("P04-W01", f"The positive class is {rate:.3f} % of the windows (initial threshold "
                                    f"{thr('P04-W01', 1.0):g} %): a model that always says 'negative' is right "
                                    f"{100 - rate:.2f} % of the time, so accuracy says little.", round(rate, 3), thr("P04-W01", 1.0)))
    if len(pos_days) < thr("P04-W02", 30):
        w.append(warning("P04-W02", f"The {n_pos:,} positive windows fall on only {len(pos_days):,} days (initial threshold "
                                    f"{thr('P04-W02', 30):g}): few different situations, and a test set will contain "
                                    f"few of them.", int(len(pos_days)), thr("P04-W02", 30)))
    if top5_pct > thr("P04-W03", 50.0):
        w.append(warning("P04-W03", f"{top5_pct:.1f} % of the positives fall in the 5 days with the most positives "
                                    f"(initial threshold {thr('P04-W03', 50.0):g} %): which days end up in training or "
                                    f"in test changes the results a lot.", round(top5_pct, 1), thr("P04-W03", 50.0)))
    if seq["conflicting_positives_pct"] > thr("P04-W04", 10.0):
        w.append(warning("P04-W04", f"{seq['conflicting_positives_pct']:.1f} % of the positives have an OW that also occurs "
                                    f"in negative windows (initial threshold {thr('P04-W04', 10.0):g} %): from the OW alone "
                                    f"a model cannot tell them apart: on those windows every positive found comes with "
                                    f"false alarms (the rule that gives each OW its most frequent label finds "
                                    f"{seq['recall_ceiling_pct']:.1f} % of the positives).",
                         round(seq["conflicting_positives_pct"], 1), thr("P04-W04", 10.0)))

    lim = s["limitations"]
    lim.append(f"A window is positive if any target event falls in its PW: the {n_pos:,} positive windows come from "
               f"{occurrences:,} occurrences of the target events; P05 groups the occurrences of one failure into "
               f"incidents (EPISODE_GAP) to evaluate the model.")
    lim.append("Equal OW with different labels and repeated windows are kept as they are (they are the real frequency "
               "of each situation); P05 must split training and test in time so that near-identical windows do not "
               "fall on both sides.")
    lim.append("The duplicate and conflict figures describe the whole dataset; they are a reference, not a guarantee "
               "for a particular training/test split.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: summary, diagnostics, lineage, carried parameters, metadata
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("prediction", "Prediction", name),
        R.item("objective", "Positive if the PW contains any of", ", ".join(events)),
        R.item("n_examples", "Examples", n),
        R.item("n_positive", "Positive examples", n_pos),
        R.item("n_negative", "Negative examples", n - n_pos),
        R.item("positive_class_pct", "Positive class", rate, "%"),
    ]
    R.extend_lineage(s, p03, R.lineage_entry(s, "Labelled examples", n, note=f"positives {n_pos:,} ({rate:.2f} %)"))
    s["carried"] = {**carried, "prediction_name": name, "prediction_objective": objective, "target_event_ids": target_ids}

    figs = run.figures_dir
    fig_positives_per_day(t0, label, occ, figs / "01_positives_per_day.png")
    fig_ow_length(ow_len, label, figs / "02_ow_length.png")
    inv = {v: k for k, v in catalog.items()}
    lift = pd.DataFrame({"event": [inv[i] for i in sorted(inv)],
                         "pos_pct": [100 * pos_p[i] / max(n_pos, 1) for i in sorted(inv)],
                         "neg_pct": [100 * neg_p[i] / max(n - n_pos, 1) for i in sorted(inv)],
                         "pos_n": [int(pos_p[i]) for i in sorted(inv)]})
    lift["ratio"] = lift["pos_pct"] / lift["neg_pct"].where(lift["neg_pct"] > 0)
    lift = lift[lift["pos_n"] >= 10].sort_values("ratio", ascending=False, na_position="first").head(20)

    def fig_entry(i, fname, title, caption):
        return {"id": f"D{i}", "type": "figure", "title": title, "caption": caption, "path": run.rel(figs / fname)}

    s["diagnostics"] += [
        fig_entry(1, "01_positives_per_day.png", "Positives over time",
                  "Positive windows per day (bars) and occurrences of the target events per day (points)."),
        {"id": "D2", "type": "table", "title": "Target events",
         "caption": "Each event of the objective: its occurrences in P02, the windows whose PW contains it in P03, and "
                    "the share of the positive windows it explains (a window may contain several).",
         "columns": ["Event", "Occurrences (P02)", "Windows with it in PW (P03)", "% of positives"],
         "rows": [[e, int(p02_occ.get(e, 0)), int(p03_pw.get(e, 0)), round(100 * p03_pw.get(e, 0) / max(n_pos, 1), 2)]
                  for e in events]},
        {"id": "D3", "type": "table", "title": "Repeated and conflicting observation windows",
         "caption": "Windows grouped by their OW, as P05 sees it: 'sequence' (events in order: sequence_embedding, "
                    "cnn1d) and 'event counts' (order ignored: dense_bow). Redundant copies repeat another window with "
                    "the same OW and label. When the same OW occurs with both labels, a model cannot separate those "
                    "windows without false alarms; the last column is the recall of the best rule that predicts, for each OW, its most "
                    "frequent label.",
         "columns": ["OW as", "Distinct OW %", "Redundant copies %", "Windows with OW in both classes %",
                     "Positives with OW also negative %", "Best recall from OW %"],
         "rows": [[k, round(v["distinct_pct"], 2), round(v["redundant_pct"], 2), round(v["mixed_windows_pct"], 2),
                   round(v["conflicting_positives_pct"], 2), round(v["recall_ceiling_pct"], 2)]
                  for k, v in (("sequence", seq), ("event counts", cnt))]},
        fig_entry(4, "02_ow_length.png", "Events in the observation window",
                  "Distribution of the number of events in the OW of positive and negative windows."),
        {"id": "D5", "type": "table", "title": "Events more frequent before positives",
         "caption": "Event types whose presence in the OW is most frequent in positive windows compared with negative "
                    "windows (at least 10 positive windows). A ratio well above 1 suggests information for the model; "
                    "— means the event never occurs in the OW of a negative window.",
         "columns": ["Event in OW", "% of positive windows", "% of negative windows", "Ratio"],
         "rows": [[r.event, round(r.pos_pct, 2), round(r.neg_pct, 3), None if pd.isna(r.ratio) else round(float(r.ratio), 1)]
                  for r in lift.itertuples()]},
    ]

    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "target_event_ids": target_ids, "events_variant": p02_variant},
                                      indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=parent,
                   inputs=[run.rel(dataset_in), run.rel(catalog_in)], outputs=[run.rel(dataset_path), run.rel(occ_path)],
                   params=params, metadata_path=str(metadata_path),
                   extra={"prediction_name": name, "total_windows": n, "positive_windows": n_pos,
                          "negative_windows": n - n_pos, "positive_ratio": n_pos / max(n, 1)})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")

    s["artifacts"] += [
        R.artifact_entry(dataset_path, root, "labelled dataset for P05"),
        R.artifact_entry(occ_path, root, "instants of the target events (P05 groups them into incidents)"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
        R.artifact_entry(figs, root, "figures of this report"),
    ]
    log.info(f"{len(s['warnings'])} warnings, "
             f"{sum(c['passed'] for c in s['validity_checks'])}/{len(s['validity_checks'])} validity checks passed")


if __name__ == "__main__":
    run_phase(PHASE, main)
