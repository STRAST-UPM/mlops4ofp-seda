#!/usr/bin/env python3
"""
P05 — Modeling (CRISP-DM: Modeling + Evaluation)

Trains a classifier that predicts the label of a P04 variant (is a target event
coming in the prediction window?) from the events of the observation window,
and evaluates it on data it has never seen. Its report is the Stage Report of the model.

How the data is used:
  split      the windows are cut in time blocks (block_days); whole blocks go to
             training, validation or test (blocks with positives are distributed
             separately, so that every partition gets positives when possible);
             windows within OW+LT+PW of a block border are not used, so that
             near-identical neighbouring windows never fall on both sides.
  imbalance  applied to the training partition only (validation and test keep
             the real share of positives).
  trials     max_trials hyperparameter combinations; the one with the best
             PR-AUC on validation is kept; the decision threshold is the one with
             the best F1 on validation. Test is used once, at the end.
  incidents  the occurrences of the target events (from P04) closer than EPISODE_GAP
             (default 2160 Tu = 6 h) form one incident (one failure); validation and
             test are also evaluated by incident (anticipated incidents, false alarms).

Usage (inside the container):
    make variant5 VARIANT=v501 PARENT=v401 MODEL_FAMILY=dense_bow \\
         IMBALANCE_STRATEGY=rare_events IMBALANCE_MAX_MAJ=20000 [EPOCHS=3] [TRIALS=3] [EPISODE_GAP=2160]
    make script5-run VARIANT=v501

Outputs in executions/05_modeling/<variant>/:
    models/<model id>/model.keras            the selected model
    models/<model id>/preprocessing.json     everything needed to use it (vocabulary, length,
                                             threshold, target events, temporal regime, bands)
    05_modeling_splits.parquet               partition and incident of every window (t0, label, partition, episode)
    05_modeling_report.html                  Stage Report, from 05_modeling_summary.json
    05_modeling_params.json, 05_modeling_metadata.json, figures/, logs/run.log

Steps: 1 load → 2 check (requirements, parent readiness) → 3 execute
→ 4 assess (validity, indicators, warnings) → 5 document. The common parts are
done by run_context.run_phase().
"""
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter

# TensorFlow: one thread (reproducible results) and no informational messages
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # figures are written to files, no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

# Make the project importable when run as `python scripts/05_modeling.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.evaluation import (  # noqa: E402,F401  (shared with P07)
    best_f1_threshold, cover_seconds, incident_evaluation, incidents, pr_auc, roc_auc, scores_at, window_incidents,
)
from mlops4ofp.tools.features import Preprocessing  # noqa: E402  (shared with P07)
from mlops4ofp.tools.checks import (  # noqa: E402
    ExecutionError, RequirementsError, load_thresholds, readiness, require_file, require_usable_parent,
    validity, warning,
)
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "05_modeling"
PARENT_PHASE = "04_targetengineering"
TRAIN, VAL, TEST, UNUSED = 0, 1, 2, -1
PART_NAMES = {TRAIN: "train", VAL: "val", TEST: "test"}


# ============================================================
# HELPERS (data)
# ============================================================

def blocked_split(t0, label, span_s, block_days, shares, seed):
    """
    Partition of every window: TRAIN, VAL, TEST or UNUSED (too close to a block border).
    Blocks of block_days; blocks with positives and blocks without are shuffled and
    divided separately by `shares`, so that every partition gets positive blocks when
    there are at least three of them.
    """
    block_s = block_days * 86400
    block = ((t0 - t0.min()) // block_s).astype(np.int64)
    n_blocks = int(block.max()) + 1
    has_pos = np.zeros(n_blocks, bool)
    has_pos[np.unique(block[label == 1])] = True
    rng = np.random.default_rng(seed)
    assign = np.full(n_blocks, TRAIN)
    for group in (np.flatnonzero(has_pos), np.flatnonzero(~has_pos)):
        g = rng.permutation(group)
        n = len(g)
        n_val = int(round(shares["val"] * n))
        n_test = int(round(shares["test"] * n))
        if n >= 3:  # at least one block in each partition
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        n_train = max(n - n_val - n_test, 0)
        assign[g[n_train:n_train + n_val]] = VAL
        assign[g[n_train + n_val:]] = TEST
    start = t0.min() + block * block_s
    inside = (t0 >= start + span_s) & (t0 + span_s <= start + block_s)  # window and its neighbours stay in the block
    part = np.where(inside, assign[block], UNUSED)
    return part, block, assign


def balance_training(idx, label, strategy, max_majority, max_samples, seed):
    """Training windows after the imbalance strategy (validation and test are never changed)."""
    rng = np.random.default_rng(seed)
    info = {"strategy": strategy, "before": int(idx.size), "positives": int(label[idx].sum())}
    if strategy == "rare_events" and max_majority is not None:
        pos, neg = idx[label[idx] == 1], idx[label[idx] == 0]
        if neg.size > max_majority:
            neg = rng.choice(neg, size=int(max_majority), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
    if max_samples is not None and idx.size > max_samples:
        idx = np.sort(rng.choice(idx, size=int(max_samples), replace=False))
    info["after"] = int(idx.size)
    return idx, info


def class_weights(y):
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return {0: 1.0, 1: neg / pos} if pos else None


def make_batches(keras, prep, off, vals, label, rows, batch_size, shuffle, seed):
    """A Keras dataset that builds the inputs batch by batch (memory does not grow with the data)."""

    class Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.rows = np.array(rows)
            self.rng = np.random.default_rng(seed)
            if shuffle:
                self.rng.shuffle(self.rows)

        def __len__(self):
            return int(np.ceil(len(self.rows) / batch_size))

        def __getitem__(self, i):
            r = self.rows[i * batch_size:(i + 1) * batch_size]
            return prep.transform(off, vals, r), label[r].astype(np.float32)

        def on_epoch_end(self):
            if shuffle:
                self.rng.shuffle(self.rows)

    return Batches()


def build_model(keras, family, prep, hp):
    """The network of each family (the same architectures as before the refactoring)."""
    layers = keras.layers
    model = keras.Sequential()
    if family == "dense_bow":
        model.add(layers.Input(shape=(len(prep.vocab),)))
    else:
        model.add(layers.Input(shape=(prep.max_len,)))
        model.add(layers.Embedding(input_dim=len(prep.vocab) + 2, output_dim=hp["embed_dim"],
                                   mask_zero=(family == "sequence_embedding")))
        if family == "sequence_embedding":
            model.add(layers.GlobalAveragePooling1D())
        else:
            model.add(layers.Conv1D(filters=hp["filters"], kernel_size=hp["kernel_size"], activation="relu", padding="same"))
            model.add(layers.GlobalMaxPooling1D())
    for _ in range(hp["n_layers"]):
        model.add(layers.Dense(hp["units"], activation="relu"))
        if hp["dropout"] > 0:
            model.add(layers.Dropout(hp["dropout"]))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def predict(model, keras, prep, off, vals, label, rows):
    if len(rows) == 0:
        return np.zeros(0)
    return model.predict(make_batches(keras, prep, off, vals, label, rows, 4096, False, 0), verbose=0).ravel()


# ============================================================
# HELPERS (metrics)
# ============================================================

def baselines(y_test, prevalence_train):
    """Expected test metrics of two trivial classifiers."""
    prev = float(y_test.mean()) if y_test.size else 0.0
    n_pos, n = int(y_test.sum()), int(y_test.size)
    rnd_p, rnd_r = prev, prevalence_train
    rnd_f1 = 2 * rnd_p * rnd_r / (rnd_p + rnd_r) if rnd_p + rnd_r else 0.0
    return {
        "always negative": {"tp": 0, "fp": 0, "fn": n_pos, "tn": n - n_pos, "precision": 0.0, "recall": 0.0,
                            "f1": 0.0, "pr_auc": prev, "roc_auc": 0.5},
        "random (training share of positives)": {
            "tp": round(n_pos * rnd_r), "fp": round((n - n_pos) * rnd_r), "fn": round(n_pos * (1 - rnd_r)),
            "tn": round((n - n_pos) * (1 - rnd_r)), "precision": rnd_p, "recall": rnd_r, "f1": rnd_f1,
            "pr_auc": prev, "roc_auc": 0.5},
    }


# ============================================================
# HELPERS (figures)
# ============================================================

def fig_split(t0, label, part, block, assign, path: Path) -> None:
    colors = {TRAIN: "#3b6fb6", VAL: "#1e7a3c", TEST: "#d08c2b"}
    fig, ax = plt.subplots(figsize=(12, 2.6))
    day = pd.to_datetime(t0 // 86400 * 86400, unit="s")
    for b in np.unique(block):
        sel = block == b
        ax.axvspan(day[sel].min(), day[sel].max() + pd.Timedelta(days=1), color=colors[assign[b]], alpha=0.25, lw=0)
    pos_day = pd.Series(label == 1, index=day).groupby(level=0).sum()
    ax.bar(pos_day.index, pos_day.values, width=1.0, color="black", label="positive windows")
    ax.set_yscale("symlog")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.4) for c in colors.values()]
    ax.legend(handles + [plt.Rectangle((0, 0), 1, 1, color="black")],
              ["training blocks", "validation blocks", "test blocks", "positive windows per day"], fontsize=8,
              loc="upper right", ncol=4)
    ax.set_ylabel("positive windows")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_pr_curves(curves, threshold_point, prevalence, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y, s), color in zip(curves, curves.values(), ["#1e7a3c", "#d08c2b"]):
        if y.sum() > 0:
            p, r, _ = precision_recall_curve(y, s)
            ax.plot(r, p, color=color, label=f"{name} (PR-AUC {average_precision_score(y, s):.3f})")
    ax.axhline(prevalence, ls="--", color="grey", lw=1, label=f"chance: share of positives ({prevalence:.4f})")
    if threshold_point:
        ax.plot(threshold_point[1], threshold_point[0], "o", color="black", label="threshold chosen on validation, on test")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_scores(y, score, threshold, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.linspace(0, 1, 51)
    for cls, color, name in [(0, "#3b6fb6", "negative"), (1, "#d08c2b", "positive")]:
        if (y == cls).any():
            ax.hist(score[y == cls], bins=bins, density=True, histtype="step", lw=1.5, color=color,
                    label=f"{name} test windows ({int((y == cls).sum()):,})")
    ax.axvline(threshold, color="black", ls="--", lw=1, label=f"threshold {threshold:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("model score")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant5) and lineage
    # ----------------------------------------------------------
    run.step("load")
    parent, family = params["parent_variant"], params["model_family"]
    seed = int(params["seed"])
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements and parent readiness
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant5 (never edit params.yaml).")
    if params["imbalance_strategy"] == "rare_events" and params.get("imbalance_max_majority") is None:
        raise RequirementsError("IMBALANCE_STRATEGY=rare_events needs IMBALANCE_MAX_MAJ (maximum negative windows).",
                                "Create a new variant with make variant5 … IMBALANCE_MAX_MAJ=20000.")
    p04 = require_usable_parent(PHASE, parent, root)
    dataset_in = require_file(root / "executions" / PARENT_PHASE / parent / f"{PARENT_PHASE}_dataset.parquet", root,
                              "P04 dataset", f"Run the parent again: make script4-run VARIANT={parent}")
    s["inputs"].append(R.input_entry(dataset_in, root, "P04 labelled windows"))
    carried = p04.get("carried", {})
    s["prediction_name"] = carried.get("prediction_name")
    tu = float(carried.get("Tu", 10.0))
    span_s = (int(carried.get("OW", 0)) + int(carried.get("LT", 0)) + int(carried.get("PW", 0))) * tu
    log.info(f"Prediction: {s['prediction_name']} · parent P04 {parent} · family {family}")
    # Incidents: the occurrences of the target events (P04) closer than EPISODE_GAP are one failure
    episode_gap = int(params["episode_gap"])
    occ_in = require_file(root / "executions" / PARENT_PHASE / parent / f"{PARENT_PHASE}_target_occurrences.parquet", root,
                          "P04 target occurrences", f"Run the parent again: make script4-run VARIANT={parent}")
    occ = pq.read_table(occ_in).column("t").to_numpy()
    occ_incident = incidents(occ, episode_gap * tu)
    n_incidents = int(occ_incident.max()) + 1 if occ.size else 0
    pv = {i["key"]: i["value"] for i in p04["output_summary"] + p04["quality_indicators"]}
    s["parent_readiness"] += [
        readiness("P05-R01", f"P04 {parent} has {pv['n_positive']:,} positive windows ({pv['positive_class_pct']:.3f} %) from "
                             f"{occ.size:,} occurrences of the target events; with EPISODE_GAP = {episode_gap:,} Tu "
                             f"({episode_gap * tu / 3600:,.1f} h) they form {n_incidents:,} incidents: the independent cases. "
                             f"The test partition will get only part of them.", n_incidents),
        readiness("P05-R02", f"In P04, {pv['conflicting_positives_seq_pct']:.1f} % of the positives (sequence) or "
                             f"{pv['conflicting_positives_counts_pct']:.1f} % (event counts) share their OW with negative "
                             f"windows: the rule that gives each OW its most frequent label finds "
                             f"{pv['recall_ceiling_seq_pct']:.1f} % / {pv['recall_ceiling_counts_pct']:.1f} % of the positives; "
                             f"a model can find more only with false alarms on those OW.",
                  pv["recall_ceiling_seq_pct"], pv["recall_ceiling_counts_pct"]),
    ]

    # ----------------------------------------------------------
    # 3. EXECUTE: split, imbalance, preprocessing, trials, selection, test
    # ----------------------------------------------------------
    run.step("execute")
    import tensorflow as tf
    from tensorflow import keras
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()

    # The P04 dataset is read batch by batch into flat arrays (bounded memory):
    # off[i]:off[i+1] are the positions in `vals` of the OW events of window i
    source = pq.ParquetFile(dataset_in)
    n_win = source.metadata.num_rows
    if "target_time" not in source.schema_arrow.names:
        raise RequirementsError(f"The P04 dataset of {parent} has no target_time column: it was made by an older P04.",
                                f"Run the parent again: make script4-run VARIANT={parent}")
    t0, label = np.empty(n_win, np.int64), np.empty(n_win, np.int8)
    target_time = np.empty(n_win, np.int64)
    off_parts, val_parts, done, n_vals = [np.zeros(1, np.int64)], [], 0, 0
    for batch in source.iter_batches(batch_size=200_000, columns=["t0", "OW_events", "label", "target_time"]):
        k = batch.num_rows
        t0[done:done + k] = batch.column("t0").to_numpy()
        label[done:done + k] = batch.column("label").to_numpy()
        target_time[done:done + k] = batch.column("target_time").to_numpy()
        ow = batch.column("OW_events")
        o = ow.offsets.to_numpy().astype(np.int64)
        val_parts.append(ow.values.to_numpy()[o[0]:o[-1]].copy())
        off_parts.append(o[1:] - o[0] + n_vals)
        n_vals += int(o[-1] - o[0])
        done += k
    off = np.concatenate(off_parts)
    vals = np.concatenate(val_parts)
    del val_parts, off_parts

    episode = window_incidents(target_time, occ, occ_incident)
    part, block, assign = blocked_split(t0, label, span_s, float(params["block_days"]), params["split"], seed)
    rows = {p: np.flatnonzero(part == p) for p in (TRAIN, VAL, TEST)}
    if label[rows[TRAIN]].sum() == 0:
        raise ExecutionError("The training partition has no positive windows: nothing can be learned.",
                             "There are too few incidents with positive windows (see P04): change the target or the windows.")
    train_idx, imb = balance_training(rows[TRAIN], label, params["imbalance_strategy"],
                                      params.get("imbalance_max_majority"), params.get("max_train_samples"), seed)
    weights = class_weights(label[train_idx]) if params["imbalance_strategy"] == "auto" else None
    prep = Preprocessing.fit(family, off, vals, train_idx)
    log.info(f"Split: {', '.join(f'{PART_NAMES[p]} {rows[p].size:,} ({int(label[rows[p]].sum()):,} positive)' for p in rows)}; "
             f"training after '{imb['strategy']}': {train_idx.size:,}; vocabulary {len(prep.vocab)}, max_len {prep.max_len}")

    y_val, y_test = label[rows[VAL]].astype(int), label[rows[TEST]].astype(int)
    space = {**params["search_space"].get("common", {}), **params["search_space"].get(family, {})}
    chooser = random.Random(seed)
    trials, best = [], None
    for k in range(int(params["max_trials"])):
        hp = {name: chooser.choice(values) for name, values in sorted(space.items())}
        tf.random.set_seed(seed + k)
        model = build_model(keras, family, prep, hp)
        model.compile(optimizer=keras.optimizers.Adam(hp["learning_rate"]), loss="binary_crossentropy")
        t_start = perf_counter()
        model.fit(make_batches(keras, prep, off, vals, label, train_idx, hp["batch_size"], True, seed + k),
                  epochs=int(params["epochs"]), class_weight=weights, verbose=0)
        val_score = predict(model, keras, prep, off, vals, label, rows[VAL])
        val_pr = pr_auc(y_val, val_score)
        trials.append({"trial": k + 1, **hp, "val_pr_auc": val_pr, "seconds": round(perf_counter() - t_start, 1)})
        log.info(f"Trial {k + 1}/{params['max_trials']}: {hp} → validation PR-AUC "
                 f"{'—' if val_pr is None else f'{val_pr:.4f}'} ({trials[-1]['seconds']} s)")
        if best is None or (val_pr or 0) > (best["val_pr_auc"] or 0):
            best = {"trial": k + 1, "hp": hp, "model": model, "val_score": val_score, "val_pr_auc": val_pr}

    model = best["model"]
    threshold = best_f1_threshold(y_val, best["val_score"])
    test_score = predict(model, keras, prep, off, vals, label, rows[TEST])
    test = {**scores_at(y_test, test_score, threshold), "pr_auc": pr_auc(y_test, test_score), "roc_auc": roc_auc(y_test, test_score)}
    val = {**scores_at(y_val, best["val_score"], threshold), "pr_auc": best["val_pr_auc"], "roc_auc": roc_auc(y_val, best["val_score"])}
    base = baselines(y_test, float(label[train_idx].mean()))
    step_s, hold_s = tu * int(carried.get("stride", 1)), tu * int(carried.get("PW", 0))
    cover_s = cover_seconds(carried.get("window_strategy"), step_s, tu * int(carried.get("OW", 0)))
    inc_test = incident_evaluation(t0, label, episode, rows[TEST], (test_score >= threshold).astype(int), step_s, hold_s, cover_s)
    inc_val = incident_evaluation(t0, label, episode, rows[VAL], (best["val_score"] >= threshold).astype(int), step_s, hold_s, cover_s)
    log.info(f"Selected trial {best['trial']}; threshold {threshold:.4f}; test precision {test['precision']:.3f}, "
             f"recall {test['recall']:.3f}, F1 {test['f1']:.3f}, PR-AUC {test['pr_auc'] if test['pr_auc'] is None else round(test['pr_auc'], 4)}")

    # The model and everything needed to use it (read by P06 and P07)
    model_id = f"{family}_{run.variant}"
    model_dir = run.variant_root / "models" / model_id
    model_dir.mkdir(parents=True)
    model.save(model_dir / "model.keras")
    preprocessing = {
        **prep.to_json(), "threshold": threshold, "model_id": model_id, "model_file": "model.keras",
        "prediction_name": s["prediction_name"], "target_event_ids": carried.get("target_event_ids"),
        "prediction_objective": carried.get("prediction_objective"),
        "temporal": {**{k: carried.get(k) for k in ("Tu", "OW", "LT", "PW", "stride")}, "episode_gap": episode_gap},
        "bands": carried.get("bands"), "band_thresholds_pct": carried.get("band_thresholds_pct"),
        "lineage": {e["stage"]: e["variant"] for e in p04["lineage"]} | {"P05": run.variant},
    }
    (model_dir / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n", encoding="utf-8")
    splits_path = run.variant_root / f"{PHASE}_splits.parquet"
    pd.DataFrame({"t0": t0, "label": label, "partition": part.astype(np.int8),
                  "episode": episode}).to_parquet(splits_path, index=False)

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks, quality indicators, warnings (thresholds.yaml)
    # ----------------------------------------------------------
    run.step("assess")
    reloaded = keras.models.load_model(model_dir / "model.keras")
    probe = rows[TEST][:256]
    same = bool(np.allclose(predict(reloaded, keras, prep, off, vals, label, probe), test_score[:probe.size], atol=1e-5))
    blocks_ok = all(len(set(part[block == b]) - {UNUSED}) <= 1 for b in np.unique(block))
    n_pos = {p: int(label[rows[p]].sum()) for p in rows}
    s["validity_checks"] += [
        validity("P05-V01", "The training partition has positive and negative windows", 0 < n_pos[TRAIN] < rows[TRAIN].size),
        validity("P05-V02", "The validation partition has positive windows", n_pos[VAL] > 0,
                 None if n_pos[VAL] else "the trials cannot be compared and the threshold cannot be chosen"),
        validity("P05-V03", "The test partition has positive windows", n_pos[TEST] > 0,
                 None if n_pos[TEST] else "recall and precision on test cannot be measured"),
        validity("P05-V04", "No time block is shared by two partitions", blocks_ok),
        validity("P05-V05", "The saved model loads and gives the same scores", same),
        validity("P05-V06", "preprocessing.json describes the inputs, the threshold and the target",
                 all(preprocessing.get(k) is not None for k in ("family", "vocabulary", "max_len", "threshold", "target_event_ids"))),
        validity("P05-V07", "Every positive window belongs to an incident", bool((episode[label == 1] >= 0).all())),
    ]

    def ep_count(p):
        """Incidents with positive windows in the partition."""
        r = rows[p]
        return int(np.unique(episode[r][label[r] == 1]).size)

    prev_test = float(y_test.mean()) if y_test.size else 0.0
    s["quality_indicators"] += [
        R.item("test_pr_auc", "Test PR-AUC", test["pr_auc"]),
        R.item("chance", "Chance: PR-AUC of a model that guesses (share of positive windows in test)", prev_test),
        R.item("pr_auc_ratio", "Test PR-AUC ÷ chance", test["pr_auc"] / prev_test if test["pr_auc"] is not None and prev_test else None),
        R.item("threshold", "Decision threshold (best F1 on validation)", threshold),
        R.item("test_precision", "Test precision", test["precision"]),
        R.item("test_recall", "Test recall", test["recall"]),
        R.item("test_f1", "Test F1", test["f1"]),
        R.item("test_incidents", "Incidents in test", inc_test["incidents"]),
        R.item("test_anticipated", "Incidents in test anticipated (at least one warning in time)", inc_test["anticipated"]),
        R.item("test_incident_recall", "Share of the test incidents anticipated", inc_test["incident_recall"]),
        R.item("test_false_alarms_per_day", "False alarms per day in test", inc_test["false_alarms_per_day"]),
    ]

    th = load_thresholds(PHASE, root)
    thr = lambda code, default: float(th.get(code, {}).get("threshold", default))  # noqa: E731
    w = s["warnings"]
    if ep_count(TEST) < thr("P05-W01", 5):
        w.append(warning("P05-W01", f"The test partition contains {ep_count(TEST)} incident{'' if ep_count(TEST) == 1 else 's'} ({n_pos[TEST]:,} positive "
                                    f"windows) (initial threshold {thr('P05-W01', 5):g} incidents): the windows of one incident "
                                    f"are almost the same case, so the test metrics rest on very few independent cases and "
                                    f"could change a lot with another split.", ep_count(TEST), thr("P05-W01", 5)))
    if val["pr_auc"] is not None and test["pr_auc"] is not None and abs(val["pr_auc"] - test["pr_auc"]) > thr("P05-W02", 0.2):
        w.append(warning("P05-W02", f"PR-AUC is {val['pr_auc']:.3f} on validation and {test['pr_auc']:.3f} on test "
                                    f"(initial threshold for the difference {thr('P05-W02', 0.2):g}): the result depends on "
                                    f"which periods fall in each partition.", round(abs(val["pr_auc"] - test["pr_auc"]), 3),
                         thr("P05-W02", 0.2)))
    if test["pr_auc"] is not None and test["pr_auc"] < thr("P05-W03", 2.0) * prev_test:
        w.append(warning("P05-W03", f"Test PR-AUC {test['pr_auc']:.4f} is less than {thr('P05-W03', 2.0):g} times the share of "
                                    f"positives in test ({prev_test:.4f}, the PR-AUC of a random classifier): the model is "
                                    f"barely better than chance.", round(test["pr_auc"], 4), thr("P05-W03", 2.0)))

    lim = s["limitations"]
    lim.append(f"Test contains {ep_count(TEST)} incidents: precision, recall and the incident recall rest on very few independent cases.")
    lim.append(f"Split in blocks of {params['block_days']:g} days assigned at random (seed {seed}); another seed gives other "
               f"blocks and other figures. {int((part == UNUSED).sum()):,} windows near block borders are not used.")
    lim.append("The vocabulary and the sequence length come from the training partition; events never seen in training "
               "are ignored.")
    if params["imbalance_strategy"] != "none":
        lim.append(f"The imbalance strategy '{params['imbalance_strategy']}' changes the training data only; the scores are "
                   f"not calibrated probabilities.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: Stage Report
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("prediction", "Prediction", s["prediction_name"] or "—"),
        R.item("model_family", "Model family", family),
        R.item("model_id", "Model", model_id),
        R.item("selected_trial", "Selected trial (hyperparameters)", f"{best['trial']}: " + ", ".join(f"{k}={v}" for k, v in best["hp"].items())),
        R.item("imbalance", "Imbalance strategy (training only)", params["imbalance_strategy"]
               + (f", max {params['imbalance_max_majority']:,} negatives" if params["imbalance_strategy"] == "rare_events" else "")),
        R.item("n_train", "Training windows (after imbalance)", int(train_idx.size)),
        R.item("n_val", "Validation windows", int(rows[VAL].size)),
        R.item("n_test", "Test windows", int(rows[TEST].size)),
        R.item("n_unused", "Windows not used (near block borders)", int((part == UNUSED).sum())),
        R.item("episode_gap", "Incident separation EPISODE_GAP", f"{episode_gap:,} Tu ({episode_gap * tu / 3600:,.1f} h)"),
        R.item("n_incidents", "Incidents of the target (all partitions)", n_incidents),
    ]
    R.extend_lineage(s, p04, R.lineage_entry(s, "Test windows", int(rows[TEST].size),
                                             note=f"{n_pos[TEST]:,} positive; model {model_id}"))
    s["carried"] = {**carried, "model_family": family, "model_id": model_id, "threshold": threshold,
                    "episode_gap": episode_gap}

    figs = run.figures_dir
    fig_split(t0, label, part, block, assign, figs / "01_split.png")
    fig_pr_curves({"validation": (y_val, best["val_score"]), "test": (y_test, test_score)},
                  (test["precision"], test["recall"]), prev_test, figs / "02_precision_recall.png")
    fig_scores(y_test, test_score, threshold, figs / "03_scores.png")

    def fig_entry(i, name, title, caption):
        return {"id": f"D{i}", "type": "figure", "title": title, "caption": caption, "path": run.rel(figs / name)}

    def period(p):
        return (f"{pd.to_datetime(t0[rows[p]].min(), unit='s'):%Y-%m-%d} – {pd.to_datetime(t0[rows[p]].max(), unit='s'):%Y-%m-%d}"
                if rows[p].size else "—")

    metric_cols = ["precision", "recall", "f1", "pr_auc", "roc_auc", "tp", "fp", "fn", "tn"]
    s["diagnostics"] += [
        fig_entry(1, "01_split.png", "Split in time blocks",
                  f"Blocks of {params['block_days']:g} days coloured by partition, and the positive windows per day."),
        {"id": "D2", "type": "table", "title": "Partitions",
         "caption": "Windows, positive windows and incidents of each partition. Training is shown after "
                    "the imbalance strategy; validation and test keep the real share of positives.",
         "columns": ["Partition", "Windows", "Positive windows", "% positive", "Incidents", "Blocks", "First – last day"],
         "rows": [[PART_NAMES[p] + (" (after imbalance)" if p == TRAIN else ""), int(train_idx.size if p == TRAIN else rows[p].size),
                   int(label[train_idx].sum() if p == TRAIN else n_pos[p]),
                   round(100 * float(label[train_idx].mean() if p == TRAIN else label[rows[p]].mean()) if rows[p].size else 0, 3),
                   ep_count(p), int((assign == p).sum()), period(p)] for p in (TRAIN, VAL, TEST)]},
        {"id": "D3", "type": "table", "title": "Trials",
         "caption": "Every hyperparameter combination tried, with its PR-AUC on validation. The one with the highest PR-AUC "
                    "is selected.",
         "columns": ["Trial"] + sorted(space) + ["Validation PR-AUC", "Seconds", "Selected"],
         "rows": [[t["trial"]] + [t[k] for k in sorted(space)] + [None if t["val_pr_auc"] is None else round(t["val_pr_auc"], 4),
                                                                 t["seconds"], "yes" if t["trial"] == best["trial"] else ""]
                  for t in trials]},
        {"id": "D4", "type": "table", "title": "Test results and baselines",
         "caption": f"Metrics on the test partition at the decision threshold {threshold:.4f} (chosen on validation), "
                    f"next to the validation results and two trivial classifiers: a model must clearly beat them. "
                    f"TP/FP/FN/TN: true positives, false positives, false negatives, true negatives.",
         "columns": ["Classifier"] + ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "TP", "FP", "FN", "TN"],
         "rows": [["model (test)"] + [test[c] for c in metric_cols], ["model (validation)"] + [val[c] for c in metric_cols]]
                 + [[name] + [b[c] for c in metric_cols] for name, b in base.items()]},
        {"id": "D5", "type": "table", "title": "Evaluation by incident (OFP)",
         "caption": "How the model would work as a warning service. An incident is anticipated if at least one "
                    "of its windows is predicted positive, that is, a warning is raised LT before the target event and it "
                    "falls in PW. An alarm is a run of consecutive windows predicted positive (less than PW apart); it is "
                    "false if none of its windows is positive. False alarms per day: divided by the days the evaluated "
                    "windows cover (synchro: one step per window; asynOW: up to OW per window). Incidents group the target events closer than EPISODE_GAP (this variant).",
         "columns": ["Classifier", "Incidents", "Anticipated", "Incident recall", "Alarms", "False alarms", "False alarms per day"],
         "rows": [["model (test)"] + [inc_test[k] for k in ("incidents", "anticipated", "incident_recall", "alarms", "false_alarms", "false_alarms_per_day")],
                  ["model (validation)"] + [inc_val[k] for k in ("incidents", "anticipated", "incident_recall", "alarms", "false_alarms", "false_alarms_per_day")],
                  ["always negative (test)", inc_test["incidents"], 0, 0.0, 0, 0, 0.0]]},
        fig_entry(6, "02_precision_recall.png", "Precision–recall curves",
                  "Precision and recall of the selected model for every threshold, on validation and test. The dashed line "
                  "is chance (a model that guesses); the black dot is the threshold chosen on validation, applied to test."),
        fig_entry(7, "03_scores.png", "Scores on test",
                  "Distribution of the model score for positive and negative test windows, and the decision threshold."),
    ]

    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "selected_trial": best["trial"], "hyperparameters": best["hp"],
                                       "threshold": threshold, "model_id": model_id}, indent=2) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=parent, inputs=[run.rel(dataset_in)],
                   outputs=[run.rel(model_dir), run.rel(splits_path)], params=params, metadata_path=str(metadata_path),
                   extra={"prediction_name": s["prediction_name"], "model_family": family, "model_id": model_id,
                          "model_path": run.rel(model_dir / "model.keras"), "threshold": threshold,
                          "best_val_pr_auc": val["pr_auc"], "test_metrics": test, "test_incidents": inc_test})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")

    s["artifacts"] += [
        R.artifact_entry(model_dir, root, "model and preprocessing (for P06)"),
        R.artifact_entry(splits_path, root, "partition of every window"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
        R.artifact_entry(figs, root, "figures of this report"),
    ]


if __name__ == "__main__":
    run_phase(PHASE, main)
