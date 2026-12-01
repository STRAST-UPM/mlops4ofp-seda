"""
Shared helpers for the "check" and "assess" steps of every phase:
requirements, validity checks, warnings with thresholds and parent readiness.
Specification: the phase contract of the platform (lecturer documentation, §3 and §6).

- A failed REQUIREMENT stops the run (RequirementsError, exit code 1).
- A failed VALIDITY CHECK does not hide the results, but the variant cannot
  be used as a parent (require_usable_parent refuses it).
- WARNINGS and READINESS are information for the students' judgement:
  they never stop a run.
"""

from pathlib import Path

import yaml

from mlops4ofp.tools.run_context import rel
from mlops4ofp.tools.traceability import stage_info


# ============================================================
# ERRORS SHOWN TO STUDENTS
# ============================================================

class PhaseError(Exception):
    """
    An error with a message for students: what happened and what to do.
    run_context.run_phase() shows it without a traceback and exits with
    `exit_code`.
    """
    exit_code = 2

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint


class RequirementsError(PhaseError):
    """Inputs or parameters are not usable: nothing was executed (exit code 1)."""
    exit_code = 1


class ExecutionError(PhaseError):
    """The phase could not produce its outputs (exit code 2)."""
    exit_code = 2


# ============================================================
# REQUIREMENTS (check step)
# ============================================================

def require_file(path, project_root: Path, what: str, hint: str = "") -> Path:
    """Stop the run if a required input file does not exist."""
    p = Path(project_root) / rel(path, project_root)
    if not p.is_file():
        raise RequirementsError(
            f"{what} not found: {rel(p, project_root)}",
            hint or "Check that the previous step was run for this variant.",
        )
    return p


def _load_parent_summary(parent_phase: str, variant: str, project_root: Path) -> dict:
    # Imported here: report.py depends on run_context, like this module
    from mlops4ofp.tools.report import load_summary

    parent = stage_info(parent_phase)
    run_cmd = f"make script{parent['id'][-1]}-run VARIANT={variant}"
    try:
        summary = load_summary(parent_phase, variant, project_root)
    except FileNotFoundError:
        raise RequirementsError(
            f"The parent variant {parent['id']} {variant} has no results yet.",
            f"Run it first: {run_cmd}",
        ) from None

    if summary["execution"]["status"] != "completed":
        raise RequirementsError(
            f"The parent variant {parent['id']} {variant} did not complete its last run.",
            f"Look at its report, solve the problem and run it again: {run_cmd}",
        )

    failed = [c["code"] for c in summary["validity_checks"] if not c["passed"]]
    if failed:
        raise RequirementsError(
            f"The parent variant {parent['id']} {variant} failed validity checks "
            f"{', '.join(failed)}, so it cannot be used as a parent.",
            "Look at the validity checks of its report (A3), and choose or create another parent variant.",
        )
    return summary


def require_usable_parent(phase: str, parent_variant, project_root: Path):
    """
    Check that the parent variant(s) of this run can be used: they ran,
    completed, and passed all their validity checks. Return the parent's
    summary (a list of summaries when several parents are given, as in P06),
    or None for P01, which has no parent.
    """
    parent_phase = stage_info(phase)["parent"]
    if parent_phase is None:
        return None
    if isinstance(parent_variant, list):
        return [_load_parent_summary(parent_phase, v, project_root) for v in parent_variant]
    return _load_parent_summary(parent_phase, parent_variant, project_root)


# ============================================================
# VALIDITY CHECKS, WARNINGS AND READINESS (assess step)
# ============================================================

def validity(code: str, description: str, passed: bool, detail: str | None = None) -> dict:
    """A validity check (PASS/FAIL) of the phase's own outputs, e.g. code 'P01-V01'."""
    entry = {"code": code, "description": description, "passed": bool(passed)}
    if detail:
        entry["detail"] = detail
    return entry


def load_thresholds(phase: str, project_root: Path) -> dict:
    """
    Initial thresholds of the phase's warnings, from
    executions/<phase>/thresholds.yaml (P02 onwards; P01 has none):

        P03-W01:
          threshold: 5.0
          description: Discarded windows (%)

    Returns {code: entry}; an empty dict if the file does not exist.
    """
    path = Path(project_root) / "executions" / phase / "thresholds.yaml"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for code, entry in data.items():
        if not isinstance(entry, dict) or "threshold" not in entry:
            raise RequirementsError(
                f"Invalid entry {code} in {rel(path, project_root)}: it needs a 'threshold'.",
                "Ask the lecturer: this file defines the initial warning thresholds.",
            )
    return data


def warning(code: str, message: str, value, threshold) -> dict:
    """
    A factual warning, e.g. code 'P03-W01'. The message states the fact and
    its possible consequence, never a judgement, and includes the threshold:
    "12.4 % of windows were discarded (initial threshold 5 %)."
    """
    return {"code": code, "message": message, "value": value, "threshold": threshold}


def readiness(code: str, message: str, value, reference=None) -> dict:
    """Information about how the parent's results meet this phase's needs (e.g. 'P04-R01')."""
    return {"code": code, "message": message, "value": value, "reference": reference}


def all_passed(checks: list) -> bool:
    return all(c["passed"] for c in checks)
