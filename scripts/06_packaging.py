#!/usr/bin/env python3
"""
P06 — Packaging (CRISP-DM: Deployment, preparation)

Seals the models of one or more P05 variants into a deployable package. P06
does not train or evaluate: it collects, checks and fingerprints.

Package (executions/06_packaging/<variant>/package/):
    models/<P05 variant>__<model id>/      model.keras + preprocessing.json (from P05)
    replay/<P05 variant>__test.parquet     the windows of the model's test partition
                                           (t0, OW_events, label, episode): the data used to
                                           validate the model again once it is deployed (P07)
    reference/<P05 variant>__offline.json  the offline results of P05 on those windows
    pipeline.json                          how to turn raw measurements into windows, as P01-P03
                                           did: cleaning, variables, bands, events, catalog, regime
                                           (used by the streaming service of P07)
    manifest.json                          models, targets, bands, temporal regime, lineage
                                           and the sha256 fingerprint of every file

All the models of a package come from the same P03 variant (so the same P01
cleaning, P02 bands and events and P03 temporal regime), so that one service can
turn one stream of measurements into the windows of all of them; they may
predict different targets.

Usage (inside the container):
    make variant6 VARIANT=v601 PARENTS_F05="v501 v502 v503"
    make script6-run VARIANT=v601

Steps: 1 load → 2 check (requirements, parent readiness) → 3 execute
→ 4 assess (validity, indicators, warnings) → 5 document. The common parts are
done by run_context.run_phase().
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402

# Make the project importable when run as `python scripts/06_packaging.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import (  # noqa: E402
    RequirementsError, load_thresholds, readiness, require_file, require_usable_parent, validity, warning,
)
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "06_packaging"
PARENT_PHASE = "05_modeling"
LABELS_PHASE = "04_targetengineering"
TEST = 2                                        # partition code of P05 (05_modeling_splits.parquet)
REGIME_KEYS = ("Tu", "OW", "LT", "PW")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pipeline(root: Path, lineage: dict) -> dict:
    """Everything the streaming service needs to rebuild the windows from raw measurements (P01-P03)."""
    ex = root / "executions"
    p01 = yaml.safe_load((ex / "01_explore" / lineage["P01"] / "params.yaml").read_text())
    p01_eff = json.loads((ex / "01_explore" / lineage["P01"] / "01_explore_params.json").read_text())
    p02 = json.loads((ex / "02_prepareeventsds" / lineage["P02"] / "02_prepareeventsds_params.json").read_text())
    bands = json.loads((ex / "02_prepareeventsds" / lineage["P02"] / "02_prepareeventsds_bands.json").read_text())
    catalog = json.loads((ex / "02_prepareeventsds" / lineage["P02"] / "02_prepareeventsds_event_catalog.json").read_text())
    p03 = json.loads((ex / "03_preparewindowsds" / lineage["P03"] / "03_preparewindowsds_params.json").read_text())
    events_ds = pq.ParquetFile(ex / "02_prepareeventsds" / lineage["P02"] / "02_prepareeventsds_dataset.parquet")
    origin = int(events_ds.read_row_group(0, columns=["segs"]).column("segs")[0].as_py())
    return {
        "pipeline_version": 1,
        "lineage": {k: lineage[k] for k in ("P01", "P02", "P03")},
        "raw": {"dataset": p01["raw_dataset_path"], "time_column": p01_eff.get("time_column", "Timestamp"),
                "variables": p01_eff["variables"]},
        "cleaning": {k: p01[k] for k in ("cleaning_strategy", "nan_values", "error_values_by_column")},
        "events": {"Tu": p02["Tu"], "band_thresholds_pct": p02["band_thresholds_pct"], "event_strategy": p02["event_strategy"],
                   "nan_handling": p02["nan_handling"], "bands": bands, "catalog": catalog},
        "windows": {"Tu": p03["Tu"], "OW": p03["OW"], "LT": p03["LT"], "PW": p03["PW"],
                    "stride": p03.get("stride", 1), "window_strategy": p03["window_strategy"],
                    "nan_strategy": p03["nan_strategy"],
                    "t0_origin": origin},
    }


def quality(summary: dict) -> dict:
    return {i["key"]: i["value"] for i in summary["output_summary"] + summary["quality_indicators"]}


def main(run):
    params, root, s, log = run.params, run.project_root, run.summary, run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters (params.yaml, created by make variant6)
    # ----------------------------------------------------------
    run.step("load")
    parents = list(params["parent_variants_f05"])
    log.info(f"Packaging the models of P05 {', '.join(parents)}")
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: every parent usable; same bands and temporal regime; readiness
    # ----------------------------------------------------------
    run.step("check")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant6 (never edit params.yaml).")
    p05 = dict(zip(parents, require_usable_parent(PHASE, parents, root)))

    models = []
    for v in parents:
        vroot = root / "executions" / PARENT_PHASE / v
        dirs = [d for d in (vroot / "models").iterdir() if d.is_dir()] if (vroot / "models").is_dir() else []
        if len(dirs) != 1:
            raise RequirementsError(f"P05 {v} must contain exactly one model in models/ (found {len(dirs)}).",
                                    f"Run it again: make script5-run VARIANT={v}")
        prep_path = require_file(dirs[0] / "preprocessing.json", root, f"preprocessing of P05 {v}",
                                 f"Run it again: make script5-run VARIANT={v}")
        prep = json.loads(prep_path.read_text())
        model_file = require_file(dirs[0] / prep["model_file"], root, f"model of P05 {v}",
                                  f"Run it again: make script5-run VARIANT={v}")
        splits = require_file(vroot / f"{PARENT_PHASE}_splits.parquet", root, f"splits of P05 {v}",
                              f"Run it again: make script5-run VARIANT={v}")
        v04 = yaml.safe_load((vroot / "params.yaml").read_text())["parent_variant"]
        labels = require_file(root / "executions" / LABELS_PHASE / v04 / f"{LABELS_PHASE}_dataset.parquet", root,
                              f"P04 dataset of {v}", f"Run P04 again: make script4-run VARIANT={v04}")
        models.append({"p05": v, "dir": dirs[0], "prep": prep, "model_file": model_file, "splits": splits,
                       "labels": labels, "p04": v04, "q": quality(p05[v])})
        s["inputs"].append(R.input_entry(model_file, root, f"model of P05 {v}"))

    # One package = one stream of measurements: a single P03 variant (and so a single P02 and P01)
    p03_variants = {m["p05"]: (m["prep"].get("lineage") or {}).get("P03") for m in models}
    if len(set(p03_variants.values())) > 1 or None in p03_variants.values():
        raise RequirementsError(
            "The models do not come from the same P03 variant: "
            + ", ".join(f"{v} ← P03 {x}" for v, x in p03_variants.items()) + ".",
            "Package only P05 variants of one lineage up to P03 (they may branch at P04).")
    regimes = {m["p05"]: tuple(m["prep"]["temporal"].get(k) for k in REGIME_KEYS) for m in models}
    bands = {m["p05"]: json.dumps(m["prep"].get("bands"), sort_keys=True) for m in models}
    if len(set(regimes.values())) > 1:
        detail = "; ".join(f"{v}: " + ", ".join(f"{k}={x}" for k, x in zip(REGIME_KEYS, r)) for v, r in regimes.items())
        raise RequirementsError(f"The models do not share the temporal regime of P03: {detail}.",
                                "Package only P05 variants whose lineages share the same P03 regime.")
    if len(set(bands.values())) > 1:
        raise RequirementsError("The models do not share the bands of P02 (their events have different meanings).",
                                "Package only P05 variants whose lineages share the same P02 bands.")
    regime = dict(zip(REGIME_KEYS, next(iter(regimes.values()))))
    names = sorted({str(m["prep"].get("prediction_name")) for m in models})
    s["prediction_name"] = " · ".join(names)

    for m in models:
        q = m["q"]
        s["parent_readiness"].append(readiness(
            "P06-R01", f"P05 {m['p05']} ({m['prep']['family']}, {m['prep'].get('prediction_name')}): test PR-AUC "
                       f"{(q.get('test_pr_auc') or 0):.4f} vs {q['chance']:.4f} by chance; "
                       f"{q['test_incidents']} incident(s) in test, {q['test_incident_recall'] or 0:.0%} anticipated; "
                       f"{len(p05[m['p05']]['warnings'])} P05 warning(s).", q.get("test_pr_auc"), q["chance"]))

    # ----------------------------------------------------------
    # 3. EXECUTE: copy models, extract the replay windows, write the manifest
    # ----------------------------------------------------------
    run.step("execute")
    pkg = run.variant_root / "package"
    for sub in ("models", "replay", "reference"):
        (pkg / sub).mkdir(parents=True)
    entries = []
    for m in models:
        name = f"{m['p05']}__{m['prep']['model_id']}"
        shutil.copytree(m["dir"], pkg / "models" / name)
        # Replay: the windows of the test partition of P05 (same windows, same order)
        part = pq.read_table(m["splits"], columns=["t0", "partition", "episode"])
        is_test = part.column("partition").to_numpy() == TEST
        episode = part.column("episode").to_numpy()
        # The P04 dataset is read batch by batch, keeping only the test windows (bounded memory)
        kept, t0_all, done = [], [], 0
        for batch in pq.ParquetFile(m["labels"]).iter_batches(batch_size=200_000,
                                                              columns=["t0", "OW_events", "label"]):
            k = batch.num_rows
            t0_all.append(batch.column("t0").to_numpy())
            b = batch.append_column("episode", pa.array(episode[done:done + k]))
            kept.append(b.filter(pa.array(is_test[done:done + k])))
            done += k
        if done != len(is_test) or not np.array_equal(np.concatenate(t0_all), part.column("t0").to_numpy()):
            raise RequirementsError(f"The P04 dataset of {m['p04']} no longer matches the split of P05 {m['p05']}.",
                                    f"Run P05 again: make script5-run VARIANT={m['p05']}")
        replay = pa.Table.from_batches(kept)
        replay_path = pkg / "replay" / f"{m['p05']}__test.parquet"
        pq.write_table(replay, replay_path)
        q = m["q"]
        reference = {"p05_variant": m["p05"], "model_id": m["prep"]["model_id"], "threshold": m["prep"]["threshold"],
                     "windows": int(replay.num_rows), "positive_windows": int(np.sum(replay.column("label").to_numpy())),
                     "metrics": {k: q.get(k) for k in ("test_precision", "test_recall", "test_f1", "test_pr_auc",
                                                       "chance", "test_incidents", "test_anticipated",
                                                       "test_incident_recall", "test_false_alarms_per_day")}}
        ref_path = pkg / "reference" / f"{m['p05']}__offline.json"
        ref_path.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
        files = {"model": pkg / "models" / name / m["prep"]["model_file"],
                 "preprocessing": pkg / "models" / name / "preprocessing.json",
                 "replay": replay_path, "reference": ref_path}
        entries.append({
            "p05_variant": m["p05"], "model_id": m["prep"]["model_id"], "family": m["prep"]["family"],
            "prediction_name": m["prep"].get("prediction_name"), "prediction_objective": m["prep"].get("prediction_objective"),
            "episode_gap": m["prep"]["temporal"].get("episode_gap"),
            "target_event_ids": m["prep"].get("target_event_ids"), "threshold": m["prep"]["threshold"],
            "stride": m["prep"]["temporal"].get("stride"), "lineage": m["prep"].get("lineage"),
            "files": {k: {"path": p.relative_to(pkg).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                      for k, p in files.items()},
        })
        log.info(f"Packaged {name}: replay {replay.num_rows:,} test windows")
    pipeline = build_pipeline(root, models[0]["prep"]["lineage"])
    pipeline_path = pkg / "pipeline.json"
    pipeline_path.write_text(json.dumps(pipeline, indent=2) + "\n", encoding="utf-8")
    manifest = {"package_version": 1, "phase": "P06", "variant": run.variant, "created_at": s["execution"]["started_at"],
                "pipeline": {"path": "pipeline.json", "bytes": pipeline_path.stat().st_size, "sha256": sha256(pipeline_path)},
                "temporal_regime": regime, "band_thresholds_pct": models[0]["prep"].get("band_thresholds_pct"),
                "bands": models[0]["prep"].get("bands"), "models": entries}
    manifest_path = pkg / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks, indicators, warnings (thresholds.yaml)
    # ----------------------------------------------------------
    run.step("assess")
    from tensorflow import keras
    loads = True
    for e in entries:
        try:
            keras.models.load_model(pkg / e["files"]["model"]["path"])
        except Exception as ex:  # reported as a failed check
            loads = False
            log.info(f"[WARN] model {e['model_id']} does not load: {ex}")
    copies_ok = all(sha256(m["model_file"]) == e["files"]["model"]["sha256"] for m, e in zip(models, entries))
    replay_ok = all(e["files"]["replay"]["bytes"] > 0 and json.loads((pkg / e["files"]["reference"]["path"]).read_text())["windows"]
                    == m["q"]["n_test"] for m, e in zip(models, entries))
    s["validity_checks"] += [
        validity("P06-V01", "Every packaged model loads", loads),
        validity("P06-V02", "The packaged models are identical to the P05 models (sha256)", copies_ok),
        validity("P06-V03", "Every replay set has exactly the test windows of its P05 variant", replay_ok),
        validity("P06-V04", "All the models come from the same P03 (same bands and temporal regime)", True,
                 ", ".join(f"{k}={v}" for k, v in regime.items())),
        validity("P06-V05", "The manifest lists every file with its fingerprint",
                 all(len(e["files"]) == 4 and all(f["sha256"] for f in e["files"].values()) for e in entries)),
        validity("P06-V06", "pipeline.json describes the cleaning, the events and the windows of the lineage",
                 all(pipeline[k] for k in ("raw", "cleaning", "events", "windows"))
                 and len(pipeline["raw"]["variables"]) == len(pipeline["events"]["bands"])),
    ]

    objectives = {json.dumps(e["prediction_objective"], sort_keys=True) for e in entries}
    pkg_bytes = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())
    s["quality_indicators"] += [
        R.item("n_models", "Models in the package", len(entries)),
        R.item("n_targets", "Different prediction targets", len(objectives)),
        R.item("replay_windows", "Replay windows (all models)", int(sum(m["q"]["n_test"] for m in models))),
        R.item("package_mb", "Package size", pkg_bytes / 2 ** 20, "MB"),
    ]

    th = load_thresholds(PHASE, root)
    thr = lambda code, default: float(th.get(code, {}).get("threshold", default))  # noqa: E731
    w = s["warnings"]
    if len(objectives) > thr("P06-W01", 1):
        w.append(warning("P06-W01", f"The package serves {len(objectives)} different prediction targets "
                                    f"({', '.join(names)}) (initial threshold {thr('P06-W01', 1):g}): each model answers "
                                    f"its own question.", len(objectives), thr("P06-W01", 1)))
    for m in models:
        q = m["q"]
        prev = q["chance"]
        if q.get("test_pr_auc") is not None and q["test_pr_auc"] < thr("P06-W02", 2.0) * prev:
            w.append(warning("P06-W02", f"P05 {m['p05']} is packaged although its test PR-AUC {q['test_pr_auc']:.4f} is less "
                                        f"than {thr('P06-W02', 2.0):g} times chance ({prev:.4f}): it is barely better than a "
                                        f"random classifier.", round(q["test_pr_auc"], 4), thr("P06-W02", 2.0)))
        if q["test_incidents"] < thr("P06-W03", 5):
            w.append(warning("P06-W03", f"P05 {m['p05']} was tested on {q['test_incidents']} incident(s) (initial threshold "
                                        f"{thr('P06-W03', 5):g}): its offline results, and the replay that will check them "
                                        f"after deployment, rest on very few cases.", q["test_incidents"], thr("P06-W03", 5)))
    s["limitations"].append("The replay sets are the test windows of each model as P05 built them (OW events already "
                            "computed); the deployed service is checked on them, not on new raw measurements.")

    # ----------------------------------------------------------
    # 5. DOCUMENT: summary, diagnostics, lineage, metadata
    # ----------------------------------------------------------
    run.step("document")
    s["output_summary"] += [
        R.item("models", "Packaged models", ", ".join(e["model_id"] for e in entries)),
        R.item("predictions", "Prediction targets", s["prediction_name"]),
        R.item("regime", "Temporal regime (P03)", ", ".join(f"{k} = {v:g}" + (" s" if k == "Tu" else "") for k, v in regime.items())),
        R.item("bands", "Band limits (P02, % of [min, max])", " ".join(f"{b:g}" for b in (models[0]["prep"].get("band_thresholds_pct") or []))),
        R.item("package", "Package folder", run.rel(pkg)),
    ]
    R.extend_lineage(s, p05[parents[0]], R.lineage_entry(s, "Packaged models", len(entries),
                                                         note=f"lineage of {parents[0]} shown; all in manifest.json"))
    s["carried"] = {**p05[parents[0]].get("carried", {}), "package": run.rel(pkg), "packaged_models": parents}

    s["diagnostics"] += [
        {"id": "D1", "type": "table", "title": "Packaged models and their offline results (P05 test)",
         "caption": "The results of each model on its test partition in P05: PR-AUC and chance (a model that guesses), "
                    "the alarm threshold, and the evaluation by incident. P07 replays the same windows through the "
                    "deployed service and compares with these figures.",
         "columns": ["P05", "Prediction", "Threshold", "PR-AUC", "Chance", "Test incidents", "Anticipated",
                     "False alarms per day"],
         "rows": [[m["p05"], m["prep"].get("prediction_name"), m["prep"]["threshold"], m["q"].get("test_pr_auc"),
                   m["q"]["chance"], m["q"]["test_incidents"],
                   round((m["q"]["test_incident_recall"] or 0) * m["q"]["test_incidents"]), m["q"]["test_false_alarms_per_day"]]
                  for m in models]},
        {"id": "D2", "type": "table", "title": "Replay sets",
         "caption": "Windows of the test partition of each model, packaged to validate the model again once deployed.",
         "columns": ["P05", "Windows", "Positive windows", "Incidents", "First – last window"],
         "rows": [[e["p05_variant"], *(lambda t: [t.num_rows, int(np.sum(t.column("label").to_numpy())),
                   int(np.unique(t.column("episode").to_numpy()[t.column("label").to_numpy() == 1]).size),
                   f"{np.datetime64(int(t.column('t0').to_numpy().min()), 's')} – {np.datetime64(int(t.column('t0').to_numpy().max()), 's')}"
                   if t.num_rows else "—"])(pq.read_table(pkg / e["files"]["replay"]["path"], columns=["t0", "label", "episode"]))]
                  for e in entries]},
        {"id": "D3", "type": "table", "title": "Sealed files", "collapsed": True,
         "caption": "Every file of the package with its size and sha256 fingerprint (also in manifest.json).",
         "columns": ["P05", "File", "Path in the package", "Size (bytes)", "sha256"],
         "rows": [[e["p05_variant"], k, f["path"], f["bytes"], f["sha256"]] for e in entries for k, f in e["files"].items()]},
    ]

    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "temporal_regime": regime}, indent=2) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=None, parent_variants=parents,
                   inputs=[run.rel(m["model_file"]) for m in models], outputs=[run.rel(pkg)], params=params,
                   metadata_path=str(metadata_path),
                   extra={"package": run.rel(pkg), "manifest": run.rel(manifest_path), "temporal_regime": regime,
                          "models": [e["model_id"] for e in entries]})
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")
    s["artifacts"] += [
        R.artifact_entry(pkg, root, "package for P07"),
        R.artifact_entry(manifest_path, root, "manifest with fingerprints"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
    ]


if __name__ == "__main__":
    run_phase(PHASE, main)
