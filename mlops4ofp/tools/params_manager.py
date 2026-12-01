import json
import os
import re
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

# This file is also run as a script (`make variantN`): make the project importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mlops4ofp.tools.run_context import rel  # noqa: E402
from mlops4ofp.tools.traceability import stage_info  # noqa: E402


# ==============================================================
# PARAMETER VALIDATION (traceability_schema.yaml → param_rules)
# ==============================================================

def validate_params(phase: str, params: dict, project_root: Path):
    """
    Check that the parameters of a variant follow the rules of
    mlops4ofp/schemas/traceability_schema.yaml → param_rules[phase]:
    no unknown keys, required keys present, type, enum and regex, and
    the optional constraints integer, min and exclusive_min (numbers), min_items,
    element_range [low, high] (exclusive), element_regex and strictly_increasing (lists).

    Meta keys of a phase start with '_', e.g. `_free_keys: ["search_space"]`
    lists keys that are allowed without rules.
    Numbers given as strings are converted in place.
    """
    schema_path = project_root / "mlops4ofp" / "schemas" / "traceability_schema.yaml"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = yaml.safe_load(f)

    # 1) Rules of the phase
    phase_rules = schema.get("param_rules", {}).get(phase)
    if not isinstance(phase_rules, dict):
        raise RuntimeError(f"No parameter rules for phase {phase} in the schema")

    free_keys = set(phase_rules.get("_free_keys", []))
    rule_keys = {k for k in phase_rules if not k.startswith("_")}

    # 2) Unknown parameters
    unknown_keys = set(params) - (rule_keys | free_keys)
    if unknown_keys:
        raise ValueError(
            f"Parameters not allowed in phase {phase}: {sorted(unknown_keys)}\n"
            f"Allowed parameters: {sorted(rule_keys | free_keys)}"
        )

    # 3) Key by key
    for key in sorted(rule_keys):
        rules = phase_rules[key]
        if not isinstance(rules, dict):
            raise RuntimeError(f"Invalid rules for '{key}' in phase {phase}: expected a dict")

        if rules.get("required", False) and params.get(key) is None:
            raise ValueError(f"Missing required parameter: {key}")

        value = params.get(key)
        if value is None:  # optional and not given
            continue

        expected_type = rules.get("type")

        if expected_type == "string":
            if not isinstance(value, str):
                raise ValueError(f"Parameter {key} must be a string, got: {value!r}")

        elif expected_type == "number":
            if isinstance(value, str):
                try:
                    value = float(value) if "." in value else int(value)
                    params[key] = value
                except ValueError:
                    raise ValueError(f"Parameter {key} must be a number, got: {value!r}") from None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Parameter {key} must be a number, got: {value!r}")
            if rules.get("integer") and value != int(value):
                raise ValueError(f"Parameter {key} must be a whole number, got: {value!r}")
            if "min" in rules and not value >= rules["min"]:
                raise ValueError(f"Parameter {key} must be at least {rules['min']}, got: {value!r}")
            if "exclusive_min" in rules and not value > rules["exclusive_min"]:
                raise ValueError(f"Parameter {key} must be greater than {rules['exclusive_min']}, got: {value!r}")

        elif expected_type == "list":
            if not isinstance(value, list):
                raise ValueError(f"Parameter {key} must be a list, got: {value!r}")
            if rules.get("element_type") == "number":
                for i, elem in enumerate(value):
                    if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                        raise ValueError(f"{key}[{i}] must be a number, got: {elem!r}")
            if "element_regex" in rules:
                bad = [e for e in value if not re.fullmatch(rules["element_regex"], str(e))]
                if bad:
                    raise ValueError(f"Invalid value(s) in {key}: {bad} (expected format {rules['element_regex']})")
                if len(set(value)) != len(value):
                    raise ValueError(f"Repeated value(s) in {key}: {value}")
            if len(value) < rules.get("min_items", 0):
                raise ValueError(f"Parameter {key} needs at least {rules['min_items']} value(s), got: {value!r}")
            if "element_range" in rules:
                low, high = rules["element_range"]
                bad = [e for e in value if not low < e < high]
                if bad:
                    raise ValueError(f"Values of {key} must be between {low} and {high} (exclusive), got: {bad}")
            if rules.get("strictly_increasing") and any(b <= a for a, b in zip(value, value[1:])):
                raise ValueError(f"Values of {key} must be in increasing order without repetitions, got: {value}")

        elif expected_type == "dict":
            if not isinstance(value, dict):
                raise ValueError(f"Parameter {key} must be a dictionary, got: {value!r}")

        else:
            raise RuntimeError(f"Unknown type in schema for {key}: {expected_type}")

        if "enum" in rules and value not in rules["enum"]:
            raise ValueError(
                f"Invalid value for {key}: {value!r}. Allowed values: {rules['enum']}"
            )

        if "regex" in rules and not re.fullmatch(rules["regex"], str(value)):
            raise ValueError(
                f"Invalid value for {key}: {value!r} (expected format {rules['regex']}, e.g. v101)"
            )

    # 4) P01: the RAW file must exist
    if phase == "01_explore" and "raw_dataset_path" in params:
        raw_path = (project_root / params["raw_dataset_path"]).expanduser()
        if not raw_path.exists():
            raise ValueError(
                f"RAW file not found: {params['raw_dataset_path']}\n"
                f"Put the dataset in data/ (run `make data` to unpack data/raw.csv.gz)."
            )

    return True


class ParamsManager:
    """
    Variant manager of one phase of the MLOps4OFP workflow:
      - variants are folders executions/<phase>/vNNN/ with their params.yaml
      - executions/<phase>/variants.yaml is the registry (with the lineage)
      - parameters are given with --set key=value (values parsed as YAML)
      - variants are created and removed safely
    """

    def __init__(self, phase_name: str, project_root: Path):
        self.phase = phase_name
        self.project_root = Path(project_root).resolve()
        self.phase_dir = self.project_root / "executions" / phase_name
        self.base_params_file = self.phase_dir / "base_params.yaml"
        self.variants_registry_file = self.phase_dir / "variants.yaml"

        self._current_variant = None
        self._current_variant_dir = None

        # Phase folder and empty registry, if missing
        self.phase_dir.mkdir(parents=True, exist_ok=True)

        if not self.variants_registry_file.exists():
            with open(self.variants_registry_file, "w", encoding="utf-8") as f:
                yaml.safe_dump({"variants": {}}, f)


    def check_metadata_exists(self):
        vdir = self._current_variant_dir
        meta = vdir / f"{self.phase}_metadata.json"
        if not meta.exists():
            raise RuntimeError(
                f"Falta metadata obligatoria: {meta.name}"
            )

    # ============================================================
    # UTILITIES
    # ============================================================

    def load_base_params(self):
        """Load base_params.yaml as a dict."""
        if not self.base_params_file.exists():
            raise FileNotFoundError(f"base_params.yaml not found: {self.base_params_file}")
        with open(self.base_params_file, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_registry(self):
        """Load variants.yaml."""
        with open(self.variants_registry_file, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {"variants": {}}

    def _save_registry(self, reg):
        """Save variants.yaml."""
        with open(self.variants_registry_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(reg, f)



    # ============================================================
    # EXTRA PARAMETERS (--set key=value)
    # ============================================================

    def _parse_extra_params(self, extra_params_list):
        """
        Convert:
           ["cleaning_strategy=basic",
            "nan_values=[-999, -1]",
            "error_values_by_column={'col':[1,2]}"]
        into:
           {"cleaning_strategy": "basic",
            "nan_values": [...],
            "error_values_by_column": {...}}
        """
        result = {}

        if not extra_params_list:
            return result

        for item in extra_params_list:
            if "=" not in item:
                raise ValueError(f"Invalid --set value (expected key=value): {item}")

            key, raw_value = item.split("=", 1)

            raw_value = raw_value.strip()

            # The value is parsed as YAML:
            # "10" -> 10, "3.14" -> 3.14, "[1,2]" -> list, "{a: 1}" -> dict,
            # "true" -> True, "synchro" -> "synchro"
            try:
                value = yaml.safe_load(raw_value)
            except Exception:
                value = raw_value
            # Dates (e.g. FROM=2022-11-15 in P07) stay as the text that was given:
            # YAML would turn them into date objects.
            if isinstance(value, date):
                value = raw_value

            result[key] = value

        return result

    # ============================================================
    # VARIANT CREATION (`make variantN`)
    # ============================================================

    def _parent_variants(self, params: dict) -> list:
        """Parent variants named in params (P06 may name several P05 variants)."""
        if self.phase == "06_packaging":
            parents = params.get("parent_variants_f05") or []
            return list(parents) if isinstance(parents, list) else [parents]
        parent = params.get("parent_variant")
        return [parent] if parent else []

    def _check_parent(self, params: dict) -> str | None:
        """
        Apply the traceability rule of the stage catalogue:
        P01 has no parent; every other stage needs existing parent variant(s).
        Returns the parent phase folder (None for P01).
        """
        stage = stage_info(self.phase)
        parent_phase = stage["parent"]
        parents = self._parent_variants(params)

        if parent_phase is None:
            if parents:
                raise ValueError(
                    f"{stage['id']} ({stage['name']}) is the first stage and has no parent: "
                    f"do not give PARENT."
                )
            return None

        parent_stage = stage_info(parent_phase)
        if not parents:
            raise ValueError(
                f"{stage['id']} needs a parent variant of {parent_stage['id']} "
                f"({parent_stage['name']}): give PARENT=vNNN."
            )

        registry_file = self.project_root / "executions" / parent_phase / "variants.yaml"
        known = {}
        if registry_file.exists():
            with open(registry_file, "r", encoding="utf-8") as f:
                known = (yaml.safe_load(f) or {}).get("variants") or {}
        missing = [p for p in parents if p not in known]
        if missing:
            raise ValueError(
                f"Parent variant(s) {', '.join(map(str, missing))} do not exist in "
                f"{parent_stage['id']} ({parent_phase}).\n"
                f"Existing {parent_stage['id']} variants: {', '.join(sorted(known)) or 'none'}.\n"
                f"Create the parent first with make variant{parent_stage['id'][-1]}."
            )
        return parent_phase

    def create_named_variant(
        self,
        variant_name: str,
        raw_path_from_make: str = None,
        extra_params=None
    ):
        """
        Create variant `variant_name` (vNNN) of this phase, in one safe operation:
        check the name, build and validate params.yaml, check the parent,
        create the folder and register the variant in variants.yaml.
        Nothing is written to disk until every check has passed.
        """
        # 1. Name: vNNN and not used yet
        if not re.match(r"^v[0-9]{3}$", variant_name):
            raise ValueError(
                f"Invalid variant name '{variant_name}': use v followed by three digits (e.g. v101)."
            )

        registry = self._load_registry()
        if variant_name in registry["variants"]:
            raise ValueError(
                f"Variant {variant_name} already exists in {self.phase}. "
                f"Choose another name, or remove it first (make removeN)."
            )

        # 2. Parameters: base_params.yaml + values given to make (--raw, --set)
        params = self.load_base_params()

        if raw_path_from_make and self.phase != "06_packaging":
            params["raw_dataset_path"] = raw_path_from_make

        if extra_params:
            extra = self._parse_extra_params(extra_params)
            # Parameters marked `fixed: true` in param_rules keep the value of base_params.yaml
            with open(self.project_root / "mlops4ofp" / "schemas" / "traceability_schema.yaml", "r", encoding="utf-8") as f:
                rules = (yaml.safe_load(f).get("param_rules") or {}).get(self.phase) or {}
            fixed = [k for k in extra if isinstance(rules.get(k), dict) and rules[k].get("fixed")]
            if fixed:
                raise ValueError(f"Parameter(s) {', '.join(fixed)} are fixed for the course and cannot be changed.")
            params.update(extra)

        # Paths are stored relative to the project root (never absolute)
        if params.get("raw_dataset_path"):
            params["raw_dataset_path"] = rel(params["raw_dataset_path"], self.project_root)

        # 3. Validation: param_rules of the schema + parent of the stage catalogue
        validate_params(self.phase, params, self.project_root)
        parent_phase = self._check_parent(params)

        # 4. Variant folder and params.yaml
        variant_dir = self.phase_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        params_path = variant_dir / "params.yaml"
        with open(params_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(params, f, sort_keys=False)

        # 5. Registration in variants.yaml (with its lineage)
        entry = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "params_path": rel(params_path, self.project_root),
        }
        if parent_phase is not None:
            entry["parent_phase"] = parent_phase
            if self.phase == "06_packaging":
                entry["parent_variants_f05"] = self._parent_variants(params)
            else:
                entry["parent_variant"] = params["parent_variant"]

        registry["variants"][variant_name] = entry
        self._save_registry(registry)

        print(f"[OK] Variant created: {rel(variant_dir, self.project_root)}")

    # ============================================================
    # VARIANT REMOVAL
    # ============================================================

    def delete_variant(self, variant_name: str):
        """Remove a variant folder and its registry entry."""
        registry = self._load_registry()

        if variant_name not in registry["variants"]:
            raise ValueError(f"Variant {variant_name} does not exist in {self.phase}.")

        vdir = self.phase_dir / variant_name
        if vdir.exists():
            shutil.rmtree(vdir)

        del registry["variants"][variant_name]
        self._save_registry(registry)

        print(f"[OK] Variant removed: {variant_name}")

    # ============================================================
    # CURRENT VARIANT
    # ============================================================

    def set_current(self, variant_name: str):
        vdir = self.phase_dir / variant_name
        if not vdir.exists():
            raise RuntimeError(f"Variant {variant_name} does not exist in {self.phase}: create it with make variantN.")
        self._current_variant = variant_name
        self._current_variant_dir = vdir

    def current_variant_dir(self):
        return self._current_variant_dir

    # ============================================================
    # FILES WRITTEN IN THE VARIANT
    # ============================================================

    def save_generated_params(self, params_dict: dict):
        """Write <phase>_params.json in the current variant."""
        vdir = self._current_variant_dir
        path = vdir / f"{self.phase}_params.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(params_dict, f, indent=2)
        return path

    def save_metadata(self, metadata: dict):
        vdir = self._current_variant_dir
        path = vdir / f"{self.phase}_metadata.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        return path


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    # create
    p_create = sub.add_parser("create-variant")
    p_create.add_argument("--phase", required=True)
    p_create.add_argument("--variant", required=True)
    p_create.add_argument("--raw", required=False)
    p_create.add_argument("--set", action="append", required=False)

    # delete
    p_delete = sub.add_parser("delete-variant")
    p_delete.add_argument("--phase", required=True)
    p_delete.add_argument("--variant", required=True)

    args = parser.parse_args()

    # Errors are shown as a short message; the traceback only with DEBUG=1
    try:
        if args.command == "create-variant":
            pm = ParamsManager(args.phase, _PROJECT_ROOT)
            pm.create_named_variant(
                args.variant,
                raw_path_from_make=args.raw,
                extra_params=args.set
            )

        elif args.command == "delete-variant":
            pm = ParamsManager(args.phase, _PROJECT_ROOT)
            pm.delete_variant(args.variant)

        else:
            parser.print_help()
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        if os.environ.get("DEBUG") == "1":
            raise
        print(f"[ERROR] {e}", file=sys.stderr)
        print("[ERROR] The variant was not created or changed.", file=sys.stderr)
        sys.exit(1)
