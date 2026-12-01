"""
Stage Report: build, validate and render <phase>_summary.json → <phase>_report.html.

Every phase records its evidence in one dictionary, the *summary*
(schema: mlops4ofp/schemas/stage_summary_schema.yaml), and this module turns
it into the self-contained HTML Stage Report, with the same structure for
P01…P07. Specification: the phase contract of the platform (lecturer documentation, §5).

Typical use in a phase script (document step):

    summary = new_summary(PHASE, variant, parent_variant)
    summary["output_summary"].append(item("n_rows", "Observations", 3887242))
    ...
    finish_summary(summary, status="completed")
    write_summary(summary, variant_root)      # validates, then writes the JSON
    render_report(summary, variant_root)      # writes the HTML report
"""

import base64
import hashlib
import json
import mimetypes
import os
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import yaml

# This file is also run as a script (make scriptN-check-results): make the project importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mlops4ofp.tools.run_context import rel  # noqa: E402
from mlops4ofp.tools.traceability import current_git_hash, stage_info  # noqa: E402

REPORT_VERSION = 1

_PACKAGE_DIR = Path(__file__).resolve().parents[1]
SUMMARY_SCHEMA_PATH = _PACKAGE_DIR / "schemas" / "stage_summary_schema.yaml"
TEMPLATE_DIR = _PACKAGE_DIR / "templates"
TEMPLATE_NAME = "stage_report.html.j2"

# Library versions recorded in every summary (read from the installed packages)
DEFAULT_LIBRARIES = ("numpy", "pandas", "pyarrow", "matplotlib", "scikit-learn", "tensorflow", "mlflow")


# ============================================================
# PATHS OF A VARIANT
# ============================================================

def project_root_of(variant_root: Path) -> Path:
    """The project root of executions/<phase>/<variant>/."""
    return Path(variant_root).resolve().parents[2]


def summary_path(variant_root: Path) -> Path:
    variant_root = Path(variant_root)
    return variant_root / f"{variant_root.parent.name}_summary.json"


def report_path(variant_root: Path) -> Path:
    variant_root = Path(variant_root)
    return variant_root / f"{variant_root.parent.name}_report.html"


# ============================================================
# BUILDING THE SUMMARY
# ============================================================

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_summary(phase: str, variant: str, parent_variant=None) -> dict:
    """
    Start the summary of a run: stage information from the stage catalogue
    (traceability_schema.yaml) and empty sections, in report order.
    `parent_variant` is None only for P01; P06 may give a list of P05 variants.
    """
    stage = stage_info(phase)
    parent = None
    if stage["parent"] is not None:
        parent = {"stage": stage_info(stage["parent"])["id"], "variant": parent_variant}

    return {
        "report_version": REPORT_VERSION,
        "stage": {k: stage[k] for k in ("id", "name", "crisp_dm", "folder")},
        "variant": variant,
        "parent": parent,
        "prediction_name": None,
        "execution": {
            "started_at": _now(),
            "finished_at": None,
            "duration_s": None,
            "status": None,
            "failure": None,
            "git_commit": None,
            "image": None,
            "python": None,
            "libraries": {},
        },
        "purpose": stage["purpose"],
        "inputs": [],
        "lineage": [],
        "parent_readiness": [],
        "configuration": [],
        "carried": {},
        "output_summary": [],
        "validity_checks": [],
        "quality_indicators": [],
        "diagnostics": [],
        "warnings": [],
        "limitations": [],
        "artifacts": [],
    }


def finish_summary(summary: dict, status: str = "completed", failure: dict | None = None,
                   libraries=DEFAULT_LIBRARIES) -> dict:
    """
    Close the execution record: end time, duration, status and environment
    (git commit, Docker image, Python and library versions).
    `failure` is {step, message, hint} when status == "failed".
    """
    ex = summary["execution"]
    finished = datetime.now(timezone.utc)
    started = datetime.fromisoformat(ex["started_at"])
    ex["finished_at"] = finished.isoformat(timespec="seconds")
    ex["duration_s"] = round(max((finished - started).total_seconds(), 0.0), 1)
    ex["status"] = status
    ex["failure"] = failure
    ex["git_commit"] = current_git_hash()[:10]
    # MLOPS4OFP_IMAGE is set in compose.yaml; outside Docker the run is not reproducible
    ex["image"] = os.environ.get("MLOPS4OFP_IMAGE", "not in container")
    ex["python"] = platform.python_version()
    ex["libraries"] = {}
    for lib in libraries:
        try:
            ex["libraries"][lib] = importlib_metadata.version(lib)
        except importlib_metadata.PackageNotFoundError:
            pass
    return summary


def item(key: str, label: str, value, unit: str = "") -> dict:
    """An entry of output_summary or quality_indicators."""
    return {"key": key, "label": label, "value": value, "unit": unit}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_entry(path, project_root: Path, role: str, fingerprint: bool = True) -> dict:
    """An entry of `inputs`: relative path, size and (optionally) sha256 fingerprint."""
    p = Path(project_root) / rel(path, project_root)
    return {
        "role": role,
        "path": rel(p, project_root),
        "bytes": p.stat().st_size,
        "sha256": _sha256(p) if fingerprint else None,
    }


def artifact_entry(path, project_root: Path, role: str) -> dict:
    """An entry of `artifacts`: relative path, size and format (file extension)."""
    p = Path(project_root) / rel(path, project_root)
    if p.is_dir():
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        fmt = "folder"
    else:
        size = p.stat().st_size
        fmt = p.suffix.lstrip(".") or "file"
    return {"role": role, "path": rel(p, project_root), "bytes": size, "format": fmt}


def configuration(phase: str, params: dict, project_root: Path) -> list:
    """
    The Configuration section: every parameter of params.yaml with its default
    (base_params.yaml) and its description, unit and usage, taken from
    param_rules in traceability_schema.yaml (keys description / unit / usage).
    """
    root = Path(project_root)
    with open(root / "executions" / phase / "base_params.yaml", "r", encoding="utf-8") as f:
        defaults = yaml.safe_load(f) or {}
    with open(root / "mlops4ofp" / "schemas" / "traceability_schema.yaml", "r", encoding="utf-8") as f:
        rules = (yaml.safe_load(f).get("param_rules") or {}).get(phase) or {}

    entries = []
    for name, value in params.items():
        rule = rules.get(name) or {}
        entries.append({
            "name": name,
            "value": value,
            "default": defaults.get(name),
            "unit": rule.get("unit", ""),
            "usage": rule.get("usage", "used_here"),
            "description": rule.get("description", "") + (" (fixed for the course)" if rule.get("fixed") else ""),
        })
    return entries


# ============================================================
# LINEAGE
# ============================================================

def lineage_entry(summary: dict, label: str, value, note: str | None = None) -> dict:
    """The lineage row of this run (e.g. 'Events', 412903)."""
    entry = {"stage": summary["stage"]["id"], "variant": summary["variant"],
             "label": label, "value": value}
    if note:
        entry["note"] = note
    return entry


def extend_lineage(summary: dict, parent_summary: dict | None, own_entry: dict) -> None:
    """
    Lineage chain = the parent's chain + this run's row. P01 starts the chain
    (parent_summary is None), so the chain always reaches the RAW data.
    """
    chain = list(parent_summary["lineage"]) if parent_summary else []
    summary["lineage"] = chain + [own_entry]


# ============================================================
# VALIDATION, SAVING AND LOADING
# ============================================================

def load_summary_schema() -> dict:
    with open(SUMMARY_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_summary(summary: dict) -> list[str]:
    """Return the list of schema errors of a summary (empty if valid)."""
    import jsonschema

    validator = jsonschema.Draft202012Validator(load_summary_schema())
    errors = []
    for err in sorted(validator.iter_errors(summary), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in err.absolute_path) or "(root)"
        errors.append(f"{where}: {err.message}")
    return errors


def write_summary(summary: dict, variant_root: Path) -> Path:
    """
    Validate the summary and write <phase>_summary.json.
    The schema rejects absolute paths, so a summary with one is never written.
    """
    errors = validate_summary(summary)
    if errors:
        raise ValueError(
            "The stage summary does not follow stage_summary_schema.yaml "
            "(this is a bug in the phase code):\n  " + "\n  ".join(errors)
        )
    path = summary_path(variant_root)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def load_summary(phase: str, variant: str, project_root: Path) -> dict:
    """Load the summary of an existing variant (e.g. the parent's)."""
    path = Path(project_root) / "executions" / phase / variant / f"{phase}_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Stage summary not found: {rel(path, project_root)}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# RENDERING (Jinja2 template → self-contained HTML)
# ============================================================

def fmt_value(value, unit: str = "") -> str:
    """
    Format a value for the report: thousands separators, percentages with
    2 decimals, unit always shown.
    """
    if value is None:
        text = "—"
    elif isinstance(value, bool):
        text = "yes" if value else "no"
    elif isinstance(value, int):
        text = f"{value:,}"
    elif isinstance(value, float):
        if unit == "%":
            text = f"{value:,.2f}"
        elif value.is_integer() and abs(value) < 1e15:
            text = f"{int(value):,}"
        elif abs(value) >= 100:
            text = f"{value:,.1f}"
        elif abs(value) >= 1:
            text = f"{value:,.2f}"
        else:
            text = f"{value:.4g}"
    elif isinstance(value, (list, dict)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    if unit and value is not None:
        text = f"{text} {unit}"
    return text


def fmt_bytes(n) -> str:
    if n is None:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024


def fmt_time(iso: str | None) -> str:
    if not iso:
        return "—"
    return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M:%S UTC")


def _embed_image(path: str, project_root: Path) -> str | None:
    """Return the figure as a data: URI (the report must be self-contained)."""
    p = Path(project_root) / path
    if not p.is_file():
        return None
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


# Output-summary items and quality indicators that repeat a parameter or an input, or that are needed
# by other phases but not by the students: shown under "Details" (A1), not in sections 1 and 2 of the
# report (summary.json keeps them all).
SECONDARY_OUTPUTS = {
    "01_explore": {"dataset", "dataset_fingerprint"},
    "02_prepareeventsds": {"band_limits", "bands_per_variable", "event_strategy", "nan_handling"},
    "03_preparewindowsds": {"geometry", "ofp_terms", "stride", "window_strategy", "nan_strategy"},
    "04_targetengineering": {"prediction", "objective", "positive_class_pct", "distinct_ow_seq_pct",
                             "conflicting_positives_counts_pct", "recall_ceiling_counts_pct"},
    "05_modeling": {"prediction", "model_family", "imbalance", "episode_gap"},
    "06_packaging": {"bands", "package"},
    "07_deployrun": {"prediction", "source"},
}


# Parameters always shown in the header, even with their default value (the others only when changed)
HEADER_KEYS = {
    "02_prepareeventsds": {"event_strategy"},
    "05_modeling": {"episode_gap"},
}


def render_report_html(summary: dict, project_root: Path) -> str:
    """Render the Stage Report of a summary as one HTML string."""
    import jinja2

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=jinja2.select_autoescape(["html", "j2"]),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["value"] = fmt_value
    env.filters["bytes"] = fmt_bytes
    env.filters["time"] = fmt_time

    images = {}
    for d in summary["diagnostics"]:
        if d["type"] == "figure":
            images[d["id"]] = _embed_image(d["path"], project_root)
        elif d["type"] == "figure_group":
            for i, it in enumerate(d["items"]):
                images[f"{d['id']}.{i}"] = _embed_image(it["path"], project_root)
    checks = summary["validity_checks"]
    return env.get_template(TEMPLATE_NAME).render(
        s=summary,
        images=images,
        n_checks=len(checks),
        n_passed=sum(1 for c in checks if c["passed"]),
        secondary_keys=sorted(SECONDARY_OUTPUTS.get(summary["stage"].get("folder", ""), set())),
        header_keys=sorted(HEADER_KEYS.get(summary["stage"].get("folder", ""), set())),
    )


def render_report(summary: dict, variant_root: Path) -> Path:
    """Write <phase>_report.html in the variant folder."""
    path = report_path(variant_root)
    path.write_text(render_report_html(summary, project_root_of(variant_root)), encoding="utf-8")
    return path



# ============================================================
# CLI: python mlops4ofp/tools/report.py check --phase P --variant V
# ============================================================

def check_variant(phase: str, variant: str, project_root: Path) -> int:
    """
    Print the status and the validity checks of a variant's last run
    (used by make scriptN-check-results). Returns 0 if the run completed
    and every validity check passed, 1 otherwise.
    """
    try:
        s = load_summary(phase, variant, project_root)
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        return 1
    stage, ex = s["stage"], s["execution"]
    print(f"{stage['id']} {variant}: last run {ex['status']} on {fmt_time(ex['finished_at'])}")
    if ex["failure"]:
        print(f"[FAIL] Failed in step '{ex['failure']['step']}': {ex['failure']['message']}")
    for c in s["validity_checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['code']} {c['description']}")
    usable = ex["status"] == "completed" and all(c["passed"] for c in s["validity_checks"])
    print(f"[OK] {variant} can be used as a parent" if usable else
          f"[FAIL] {variant} cannot be used as a parent: see its report")
    return 0 if usable else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage Report tools")
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="status and validity checks of a variant")
    p_check.add_argument("--phase", required=True)
    p_check.add_argument("--variant", required=True)
    p_render = sub.add_parser("render", help="write the report again from the summary (after a template change)")
    p_render.add_argument("--phase", required=True)
    p_render.add_argument("--variant", required=True)
    args = parser.parse_args()
    if args.command == "render":
        s = load_summary(args.phase, args.variant, _PROJECT_ROOT)
        print(render_report(s, _PROJECT_ROOT / "executions" / args.phase / args.variant))
        sys.exit(0)
    sys.exit(check_variant(args.phase, args.variant, _PROJECT_ROOT))
