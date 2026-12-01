import json
import subprocess
import argparse
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any
import yaml

# This file is also run as a script (Makefile): make the project importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mlops4ofp.tools.run_context import relativize  # noqa: E402


# ============================================================
# Git helpers
# ============================================================

def current_git_hash() -> str:
    """
    Return the current git commit hash, or "unknown".
    """
    commit = _run_git(["git", "rev-parse", "HEAD"])
    return commit or "unknown"

def _run_git(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def _git_info() -> Dict[str, Any]:
    status = _run_git(["git", "status", "--porcelain"])
    return {
        "commit": _run_git(["git", "rev-parse", "HEAD"]),
        "branch": _run_git(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_clean": (status == ""),
    }


# ============================================================
# STAGE CATALOGUE (traceability_schema.yaml → stages)
# ============================================================

# The schema lives next to this package, so it is found from any working directory.
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "traceability_schema.yaml"


def load_stages() -> Dict[str, Dict[str, Any]]:
    """Return the stage catalogue, keyed by phase folder (e.g. '01_explore')."""
    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        stages = (yaml.safe_load(f) or {}).get("stages") or {}
    # Add the folder to each entry so callers get a self-contained record
    return {folder: {**info, "folder": folder} for folder, info in stages.items()}


def stage_info(phase: str) -> Dict[str, Any]:
    """
    Return the catalogue entry of a phase folder:
    {id, name, crisp_dm, parent, purpose, folder}.
    """
    stages = load_stages()
    if phase not in stages:
        raise ValueError(
            f"Unknown phase '{phase}'. Known phases: {', '.join(sorted(stages))}"
        )
    return stages[phase]


# ============================================================
# VARIANT REGISTRIES
# ============================================================

def load_variants_for_phase(phase: str) -> Dict[str, Any]:
    """Load executions/<phase>/variants.yaml."""
    reg = Path(f"executions/{phase}/variants.yaml")
    if not reg.exists():
        return {"variants": {}}
    with reg.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"variants": {}}


def load_all_variants() -> Dict[str, Dict[str, Any]]:
    """
    Return:
      {
        "01_explore": { "v001": {...}, "v002": {...} },
        "02_eventsDS": { ... },
        ...
      }
    """
    phases = []
    pdir = Path("executions")
    if not pdir.exists():
        return {}

    for ph in pdir.iterdir():
        if ph.is_dir() and (ph / "variants.yaml").exists():
            phases.append(ph.name)

    result = {}
    for ph in phases:
        result[ph] = load_variants_for_phase(ph)["variants"]

    return result


# ============================================================
# A VARIANT EXISTS (publishN)
# ============================================================

def validate_variant_exists(phase: str, variant: str):
    reg = load_variants_for_phase(phase)
    if variant not in reg["variants"]:
        raise ValueError(
            f"Variant {variant} does not exist in phase {phase} "
            f"(executions/{phase}/variants.yaml)."
        )
    return True


# ============================================================
# CHILDREN OF A VARIANT (removeN)
# ============================================================

def find_children(phase: str, variant: str) -> List[str]:
    """
    Return the variants ("02_prepareeventsds:v201", ...) that depend on
    de (phase, variant).
    """
    allv = load_all_variants()
    children = []

    for ph, variants in allv.items():
        for vname, meta in variants.items():
            if (
                meta.get("parent_phase") == phase
                and meta.get("parent_variant") == variant
            ):
                children.append(f"{ph}:{vname}")
            parent_list = meta.get("parent_variants_f05")
            if ph == "06_packaging" and isinstance(parent_list, list):
                if isinstance(parent_list, list) and phase == "05_modeling":
                    if variant in parent_list:
                        children.append(f"{ph}:{vname}")
                    
    return children


def can_delete_variant(phase: str, variant: str):
    """
    Check that the variant has no children (it can be removed).
    """
    validate_variant_exists(phase, variant)
    children = find_children(phase, variant)

    if children:
        msg = (
            f"[FAIL] Variant {phase}:{variant} has children and cannot be removed.\n"
            f"Remove its children first:\n" + "\n".join(f"  - {c}" for c in children)
        )
        raise RuntimeError(msg)

    print(f"[OK] Variant {phase}:{variant} has no children: it can be removed.")


# ============================================================
# LINEAGE
# ============================================================

def show_lineage(phase: str, variant: str):
    """
    Show the chain parent_phase → parent_variant of a variant.
    """
    allv = load_all_variants()

    if phase not in allv:
        raise ValueError(f"Phase {phase} has no variants")

    if variant not in allv[phase]:
        raise ValueError(f"Variant {variant} does not exist in phase {phase}")

    chain = []
    ph = phase
    va = variant

    while True:
        chain.append((ph, va))
        meta = allv[ph][va]

        parent_ph = meta.get("parent_phase")
        parent_va = meta.get("parent_variant")

        if parent_ph is None or parent_va is None:
            break

        if parent_ph not in allv or parent_va not in allv[parent_ph]:
            break

        ph, va = parent_ph, parent_va

    print("=== LINEAGE ===")
    for ph, va in chain:
        print(f"{ph}:{va}")
    print("================")

    return chain


# ============================================================
# LINEAGE AS A DAG (P06: several parents)
# ============================================================

def show_lineage_dag(phase: str, variant: str):
    """
    Show the full lineage of a variant as a DAG
    (several parents, as in P06).
    """

    allv = load_all_variants()

    if phase not in allv:
        raise ValueError(f"Phase {phase} has no variants")
    if variant not in allv[phase]:
        raise ValueError(f"Variant {variant} does not exist in phase {phase}")

    visited = set()

    def _print_node(ph: str, va: str, prefix: str, is_last: bool):
        node_id = f"{ph}:{va}"
        connector = "└─ " if is_last else "├─ "
        print(prefix + connector + node_id)

        if node_id in visited:
            print(prefix + ("   " if is_last else "│  ") + "[...]")
            return
        visited.add(node_id)

        meta = allv[ph][va]
        parents = []

        # One parent (P02–P05, P07)
        pph = meta.get("parent_phase")
        pva = meta.get("parent_variant")
        if pph and pva:
            parents.append((pph, pva))

        # Several parents (P06)
        parent_list = meta.get("parent_variants_f05")
        if isinstance(parent_list, list):
            for pv in parent_list:
                parents.append(("05_modeling", pv))

        # Remove duplicates
        parents = list(dict.fromkeys(parents))

        if not parents:
            return

        new_prefix = prefix + ("   " if is_last else "│  ")
        for i, (pph, pva) in enumerate(parents):
            last = (i == len(parents) - 1)
            _print_node(pph, pva, new_prefix, last)

    print("=== LINEAGE DAG ===")
    print(f"{phase}:{variant}")
    _print_node(phase, variant, "", True)
    print("===================")



# ============================================================
# METADATA (<phase>_metadata.json)
# ============================================================

def write_metadata(
    stage: str,
    variant: str,
    parent_variant: str | None,
    inputs: List[str],
    outputs: List[str],
    params: Dict[str, Any],
    metadata_path: str,
    parent_variants: List[str] | None = None,
    extra: Dict[str, Any] | None = None,
) -> None:
    """
    Write <phase>_metadata.json, the traceability record of a run (fields of
    traceability_schema.yaml). `extra` adds phase-specific top-level fields
    that later phases read (e.g. Tu in P01). Paths are stored relative.
    """
    metadata_path = Path(metadata_path).resolve()
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    # Paths are stored relative to the project root (executions/<phase>/<variant>/…)
    project_root = metadata_path.parents[3]
    inputs = relativize(inputs, project_root)
    outputs = relativize(outputs, project_root)
    params = relativize(params, project_root)

    data = {
        "stage": stage,
        "variant" : variant,
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "inputs": inputs,
        "outputs": outputs,
        "params": params,
        "git": {"commit": current_git_hash()}
    }
    if parent_variant is not None:
        data["parent_variant"] = parent_variant

    if parent_variants is not None:
        data["parent_variants"] = parent_variants

    if extra:
        data.update(relativize(extra, project_root))

    metadata_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_schema(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_metadata(metadata: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    errors = []

    fields = schema.get("fields", {})

    for field_name, rules in fields.items():
        if rules.get("required", False) and field_name not in metadata:
            errors.append(f"Missing required field '{field_name}'.")

    for field_name, rules in fields.items():
        if field_name not in metadata:
            continue
        expected = rules.get("type")
        val = metadata[field_name]

        if expected == "string" and not isinstance(val, str):
            errors.append(f"'{field_name}' must be a string.")
        if expected == "list" and not isinstance(val, list):
            errors.append(f"'{field_name}' must be a list.")
        if expected == "dict" and not isinstance(val, dict):
            errors.append(f"'{field_name}' must be a dictionary.")

    stage = metadata.get("stage")
    phase_rules = schema.get("phase_rules", {})
    if stage in phase_rules:
        rules = phase_rules[stage]
        req_inputs = rules.get("required_inputs", [])
        req_outputs = rules.get("required_outputs", [])

        for req in req_inputs:
            if not any(req in p for p in metadata.get("inputs", [])):
                errors.append(f"Missing required input in stage {stage}: '{req}'.")

        for req in req_outputs:
            if not any(req in p for p in metadata.get("outputs", [])):
                errors.append(f"Missing required output in stage {stage}: '{req}'.")

    return errors


def validate_metadata_file(metadata_path: str, schema_path: str = str(SCHEMA_PATH)) -> List[str]:
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    schema = load_schema(schema_path)
    return validate_metadata(metadata, schema)


# ============================================================
# CLI (ARGPARSE)
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="MLOps4OFP traceability tools"
    )
    subparsers = parser.add_subparsers(dest="command", help="command")

    # Subcomando: can-delete
    can_delete_parser = subparsers.add_parser(
        "can-delete",
        help="check that a variant can be removed (no children)"
    )
    can_delete_parser.add_argument("--phase", required=True, help="phase folder (e.g. 01_explore)")
    can_delete_parser.add_argument("--variant", required=True, help="variant (e.g. v101)")

    # Subcomando: validate-variant
    validate_parser = subparsers.add_parser(
        "validate-variant",
        help="check that a variant exists"
    )
    validate_parser.add_argument("--phase", required=True, help="phase folder (e.g. 01_explore)")
    validate_parser.add_argument("--variant", required=True, help="variant (e.g. v101)")

    # Subcomando: show-lineage
    lineage_parser = subparsers.add_parser(
        "show-lineage",
        help="show the ancestors of a variant"
    )
    lineage_parser.add_argument("--phase", required=True, help="phase folder (e.g. 02_prepareeventsds)")
    lineage_parser.add_argument("--variant", required=True, help="variant (e.g. v201)")

    # Subcomando: show-lineage-dag
    lineage_dag_parser = subparsers.add_parser(
        "show-lineage-dag",
        help="show the full lineage as a DAG (several parents, P06)"
    )
    lineage_dag_parser.add_argument("--phase", required=True, help="phase folder")
    lineage_dag_parser.add_argument("--variant", required=True, help="variant")



    args = parser.parse_args()

    try:
        if args.command == "can-delete":
            can_delete_variant(args.phase, args.variant)
            sys.exit(0)
        elif args.command == "validate-variant":
            validate_variant_exists(args.phase, args.variant)
            print(f"[OK] Variant {args.phase}:{args.variant} exists.")
            sys.exit(0)
        elif args.command == "show-lineage":
            show_lineage(args.phase, args.variant)
            sys.exit(0)
        elif args.command == "show-lineage-dag":
            show_lineage_dag(args.phase, args.variant)
            sys.exit(0)
        else:
            parser.print_help()
            sys.exit(1)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

