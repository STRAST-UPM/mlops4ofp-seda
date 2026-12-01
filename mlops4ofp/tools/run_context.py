import argparse
import logging
import os
import shutil
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import yaml

def detect_execution_dir() -> Path:
    """
    Folder of the running artifact.
    - Notebook / IPython: cwd
    - Script: folder of the file
    """
    if "ipykernel" in sys.modules:
        return Path.cwd().resolve()
    else:
        return Path(__file__).resolve().parent

def detect_project_root(execution_dir: Path) -> Path:
    """
    Go up from execution_dir to the project root:
    the first folder that contains a 'mlops4ofp' folder.
    """
    current = execution_dir.resolve()

    for _ in range(10):
        if (current / "mlops4ofp").exists():
            return current
        if current.parent == current:
            break
        current = current.parent

    raise RuntimeError("Project root not found (no mlops4ofp/ folder above this file)")

def rel(path, project_root: Path) -> str:
    """
    Return `path` relative to the project root, as a POSIX string.

    Every path written to a generated file goes through this function: absolute
    paths are not allowed, because they break when the project is moved to
    another folder or computer. Relative inputs are taken as relative to the
    project root. Paths outside the project raise ValueError.
    """
    root = Path(project_root)
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = root / p
    # First as written (a symbolic link inside the project stays inside),
    # then with links resolved (e.g. /tmp and /private/tmp on macOS)
    for candidate, base in ((os.path.abspath(p), os.path.abspath(root)),
                            (os.path.realpath(p), os.path.realpath(root))):
        try:
            return Path(candidate).relative_to(base).as_posix()
        except ValueError:
            continue
    else:
        raise ValueError(
            f"The path '{path}' is outside the project folder.\n"
            f"Copy the file into the project (for example into data/) "
            f"and give its path relative to the project folder."
        ) from None


def relativize(obj, project_root: Path):
    """
    Return a copy of `obj` (dict / list / value) in which every path is relative
    to the project root: Path objects, and strings that are absolute paths.
    Used by the writers of generated JSON files as a safety net.
    """
    if isinstance(obj, dict):
        return {k: relativize(v, project_root) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [relativize(v, project_root) for v in obj]
    if isinstance(obj, Path) or (isinstance(obj, str) and obj.startswith("/")):
        return rel(obj, project_root)
    return obj


def build_run_context(execution_dir: Path, project_root: Path) -> dict:
    """
    Minimal execution context shared by notebooks and scripts.
    """
    return {
        "execution_dir": execution_dir,
        "project_root": project_root,
    }

def build_variant_paths(variant_root: Path) -> dict:
    """
    Standard paths inside a VARIANT.
    The outputs are files in the root folder of the variant.
    """
    return {
        "variant_root": variant_root,
        "figures_dir": variant_root / "figures",
    }

def ensure_variant_dirs(paths: dict) -> None:
    """
    Create the folders of the variant that do not exist yet.
    """
    figures_dir = paths.get("figures_dir")
    if figures_dir:
        figures_dir.mkdir(parents=True, exist_ok=True)

def assemble_run_context(
    execution_dir: Path,
    project_root: Path,
    phase: str,
    variant: str,
    variant_root: Path,
) -> dict:
    """
    Assemble the final execution context.
    The path of the variant is decided by ParamsManager.
    """
    figures_dir = variant_root / "figures"
    figures_dir.mkdir(exist_ok=True)

    return {
        "execution_dir": execution_dir,
        "project_root": project_root,
        "phase": phase,
        "variant": variant,
        "variant_root": variant_root,
        "figures_dir": figures_dir,
    }


def print_run_context(ctx: dict) -> None:
    """
    Print the execution context.
    """
    for k, v in ctx.items():
        print(f"[CTX] {k}: {v}")

def build_phase_outputs(variant_root: Path, phase: str) -> dict:
    """
    Standard output files of a phase in a variant.
    """
    return {
        "dataset": variant_root / f"{phase}_dataset.parquet",
        "report": variant_root / f"{phase}_report.html",
        "params": variant_root / f"{phase}_params.json",
        "metadata": variant_root / f"{phase}_metadata.json",
    }



# ============================================================
# RUNNING A PHASE (`make scriptN-run`)
# ============================================================
# Every scripts/0N_<name>.py ends with:
#
#     if __name__ == "__main__":
#         run_phase(PHASE, main)
#
# where main(run) does the five steps of the phase contract, announcing each
# one with run.step(...): load → check → execute → assess → document, and
# records its evidence in run.summary. run_phase() takes care of what is
# common to every phase: the variant folder, the log file, re-runs, error
# messages, exit codes, writing <phase>_summary.json and <phase>_report.html
# at the end (also when the run fails) and recording the run in MLflow.

STEPS = ("load", "check", "execute", "assess", "document")
STEP_TITLES = {
    "load": "load parameters",
    "check": "check requirements",
    "execute": "execute",
    "assess": "assess validity, indicators and warnings",
    "document": "document evidence",
}
LOG_NAME = "mlops4ofp"


@dataclass
class PhaseRun:
    """Everything a phase needs about the current run."""
    phase: str
    variant: str
    project_root: Path
    variant_root: Path
    params: dict
    summary: dict
    log: logging.Logger
    current_step: str = "load"
    figures_dir: Path = field(init=False)

    def __post_init__(self):
        self.figures_dir = self.variant_root / "figures"

    def step(self, name: str) -> None:
        """Announce the next step of the phase contract (shown on screen and logged)."""
        if name not in STEPS:
            raise ValueError(f"Unknown step '{name}'; steps are {STEPS}")
        self.current_step = name
        self.log.info(f"\n--- Step {STEPS.index(name) + 1}/5: {STEP_TITLES[name]} ---")
        try:  # peak memory so far, in the log file only (Linux: kilobytes)
            import resource
            self.log.debug(f"Peak memory before '{name}': {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB")
        except Exception:
            pass

    def rel(self, path) -> str:
        """Path relative to the project root (for messages and generated files)."""
        return rel(path, self.project_root)


def reset_variant_outputs(variant_root: Path) -> list:
    """
    Idempotence: delete the results of a previous run of this variant, so a
    re-run never leaves a mix of runs. params.yaml (the input created by
    `make variantN`) and the *.dvc files of a publication are kept.
    Returns the names of the removed entries.
    """
    removed = []
    for entry in sorted(variant_root.iterdir()):
        if entry.name == "params.yaml" or entry.suffix == ".dvc":
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed.append(entry.name)
    return removed


def _setup_log(variant_root: Path) -> logging.Logger:
    """Messages go to the screen and, with timestamps, to logs/run.log."""
    (variant_root / "logs").mkdir(exist_ok=True)
    log = logging.getLogger(LOG_NAME)
    log.setLevel(logging.DEBUG)
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.propagate = False

    screen = logging.StreamHandler(sys.stdout)
    screen.setLevel(logging.INFO)
    screen.setFormatter(logging.Formatter("%(message)s"))
    logfile = logging.FileHandler(variant_root / "logs" / "run.log", mode="w", encoding="utf-8")
    logfile.setLevel(logging.DEBUG)
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.addHandler(screen)
    log.addHandler(logfile)
    return log


def _print_error(stage_id, variant, step, message, hint, log_path) -> None:
    print(f"\n[ERROR] {stage_id} {variant} stopped in step '{step}' ({STEP_TITLES[step]}).", file=sys.stderr)
    print(f"  What happened: {message}", file=sys.stderr)
    if hint:
        print(f"  What to do:    {hint}", file=sys.stderr)
    if log_path:
        print(f"  Full log:      {log_path}   (DEBUG=1 shows the Python traceback)", file=sys.stderr)


def _unexpected(step: str, e: Exception, log_path: str) -> dict:
    return {"step": step, "message": f"Unexpected error: {type(e).__name__}: {e}",
            "hint": f"This is probably a problem in the code or the environment: "
                    f"send {log_path} to the lecturer."}


def run_phase(phase: str, main, argv=None) -> None:
    """
    Run `main(run)` for the variant given with --variant, and exit with
    0 (completed), 1 (requirements failure) or 2 (execution failure).
    Never returns.
    """
    # Imported here to avoid import cycles (report and checks use this module)
    from mlops4ofp.tools.checks import PhaseError, RequirementsError
    from mlops4ofp.tools.report import finish_summary, new_summary, render_report, write_summary
    from mlops4ofp.tools.tracking import log_run, prepare as prepare_tracking
    from mlops4ofp.tools.traceability import stage_info

    parser = argparse.ArgumentParser(description=f"Run phase {phase} for one variant")
    parser.add_argument("--variant", required=True, help="variant name (vNNN)")
    args = parser.parse_args(argv)

    project_root = detect_project_root(Path(__file__).resolve().parent)
    stage = stage_info(phase)
    variant = args.variant
    variant_root = project_root / "executions" / phase / variant
    debug = os.environ.get("DEBUG") == "1"

    # The variant must have been created with `make variantN`
    params_path = variant_root / "params.yaml"
    if not params_path.is_file():
        _print_error(stage["id"], variant, "load",
                     f"Variant {variant} of {stage['id']} does not exist ({rel(params_path, project_root)} not found).",
                     f"Create it first with make variant{stage['id'][-1]} VARIANT={variant} …", None)
        sys.exit(RequirementsError.exit_code)

    removed = reset_variant_outputs(variant_root)
    prepare_tracking()
    log = _setup_log(variant_root)
    log_path = rel(variant_root / "logs" / "run.log", project_root)
    log.info(f"===== {stage['id']} {stage['name']} · variant {variant} =====")
    if removed:
        log.info(f"[INFO] Re-run: the previous results of {variant} were removed ({len(removed)} files/folders).")
        if any(variant_root.glob("*.dvc")):
            log.info(f"[INFO] {variant} had been published: publish it again afterwards (make publish{stage['id'][-1]}).")

    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}
    parent_variant = params.get("parent_variants_f05") if phase == "06_packaging" else params.get("parent_variant")
    summary = new_summary(phase, variant, parent_variant)

    run = PhaseRun(phase=phase, variant=variant, project_root=project_root,
                   variant_root=variant_root, params=params, summary=summary, log=log)
    run.figures_dir.mkdir(exist_ok=True)

    exit_code, failure, tb = 0, None, ""
    try:
        main(run)
    except PhaseError as e:
        exit_code, tb = e.exit_code, traceback.format_exc()
        failure = {"step": run.current_step, "message": e.message, "hint": e.hint}
    except KeyboardInterrupt:
        exit_code, tb = 130, traceback.format_exc()
        failure = {"step": run.current_step, "message": "Interrupted by the user (Ctrl-C).",
                   "hint": "Run the phase again when ready."}
    except Exception as e:  # unexpected: a bug or an environment problem
        exit_code, tb = 2, traceback.format_exc()
        failure = _unexpected(run.current_step, e, log_path)

    # The summary and the report are always written, also for a failed run,
    # so that every run is documented (the phase only fills the summary).
    if not failure:
        try:
            finish_summary(summary, status="completed")
            write_summary(summary, variant_root)
            render_report(summary, variant_root)
        except Exception as e:
            exit_code, tb = 2, traceback.format_exc()
            failure = _unexpected("document", e, log_path)
    if failure:
        log.debug("Traceback:\n" + tb)
        try:
            finish_summary(summary, status="failed", failure=failure)
            write_summary(summary, variant_root)
            render_report(summary, variant_root)
        except Exception:
            log.debug("Could not write the report of the failed run:\n" + traceback.format_exc())

    # Register: every run (completed or failed) is recorded in MLflow, if enabled
    log_run(summary, variant_root, log)

    if failure:
        _print_error(stage["id"], variant, failure["step"], failure["message"], failure["hint"], log_path)
        if debug:
            print(tb, file=sys.stderr)
    else:
        log.info(f"\n===== {stage['id']} {variant} completed in {summary['execution']['duration_s']} s =====")
        log.info(f"Report: {rel(variant_root / f'{phase}_report.html', project_root)}")

    try:  # peak memory, for the reference timings (Linux: kilobytes)
        import resource
        log.debug(f"Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB")
    except Exception:
        pass
    logging.shutdown()
    sys.exit(exit_code)
