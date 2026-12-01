"""
Record every run of every phase in MLflow (register step of the phase contract).
Specification: the phase contract of the platform (lecturer documentation, §8).

MLflow is enabled by `make setup` (MLFLOW_TRACKING_URI in .mlops4ofp/env.sh,
local store file:./mlruns by default). Recording is never essential: if MLflow
is disabled or fails, the phase results are not affected (only a message).

One MLflow run per phase run:
  experiment  MLOps4OFP-<P0x>-<name>       (e.g. MLOps4OFP-P01-Explore)
  run name    <P0x>-<vNNN>                 (e.g. P01-v101)
  tags        stage, variant, parent, status, prediction_name
  params      the Configuration section
  metrics     the numeric output summary and quality indicators (by key)
  artifacts   <phase>_summary.json, <phase>_report.html, figures/, models/ (P05)
"""
import json
import logging
import os
import warnings
from pathlib import Path

MAX_PARAM_LENGTH = 500


def _param_value(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= MAX_PARAM_LENGTH else text[: MAX_PARAM_LENGTH - 1] + "…"


def _metrics(summary: dict) -> dict:
    metrics = {}
    for entry in summary["output_summary"] + summary["quality_indicators"]:
        value = entry["value"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics[entry["key"]] = float(value)
    return metrics


def prepare() -> None:
    """
    Import MLflow (if enabled) before the phase opens its log: importing it
    reconfigures Python logging and closes the handlers that already exist,
    which would cut logs/run.log short.
    """
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import mlflow  # noqa: F401
    except Exception:
        pass  # reported later by log_run()


def log_run(summary: dict, variant_root: Path, log: logging.Logger) -> None:
    """Record the run described by `summary` in MLflow, if enabled."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        log.info("[INFO] MLflow is not enabled by the setup: this run is not recorded in MLflow.")
        return

    stage = summary["stage"]
    experiment = f"MLOps4OFP-{stage['id']}-{stage['name'].replace(' ', '-')}"
    run_name = f"{stage['id']}-{summary['variant']}"
    parent = summary["parent"]
    variant_root = Path(variant_root)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # MLflow's own deprecation notices are not for students
            import mlflow  # already imported by prepare()

            logging.getLogger("mlflow").setLevel(logging.ERROR)  # its messages are not for students

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tags({
                    "stage": stage["id"],
                    "variant": summary["variant"],
                    "parent": "none" if parent is None else f"{parent['stage']}-{parent['variant']}",
                    "status": summary["execution"]["status"],
                    "prediction_name": summary["prediction_name"] or "",
                    "git_commit": summary["execution"]["git_commit"] or "",
                })
                mlflow.log_params({c["name"]: _param_value(c["value"]) for c in summary["configuration"]})
                metrics = _metrics(summary)
                if metrics:
                    mlflow.log_metrics(metrics)
                for name in (f"{stage['folder']}_summary.json", f"{stage['folder']}_report.html"):
                    if (variant_root / name).is_file():
                        mlflow.log_artifact(str(variant_root / name))
                if (variant_root / "figures").is_dir() and any((variant_root / "figures").iterdir()):
                    mlflow.log_artifacts(str(variant_root / "figures"), artifact_path="figures")
                if (variant_root / "models").is_dir():   # trained models (P05)
                    mlflow.log_artifacts(str(variant_root / "models"), artifact_path="models")
        log.info(f"[INFO] Run recorded in MLflow: experiment {experiment}, run {run_name}.")
    except Exception as e:
        log.warning(f"[WARN] The run could not be recorded in MLflow ({type(e).__name__}: {e}). "
                    f"The results of the phase are not affected.")
