#!/usr/bin/env python3
"""
Check the execution environment (first part of `make check-setup`):
Python version, the Python libraries and the command-line tools that the
whole project needs. In Docker everything comes with the image; if something
is missing, the image is out of date and must be rebuilt.
"""
import importlib
import os
import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 11)

# Python libraries used by the project (import name: what it is used for)
REQUIRED_MODULES = {
    "numpy": "numerical arrays",
    "pandas": "datasets",
    "pyarrow": "parquet files",
    "sklearn": "metrics and splits (scikit-learn)",
    "matplotlib": "figures",
    "yaml": "parameter files (PyYAML)",
    "jinja2": "Stage Report template",
    "jsonschema": "Stage Report validation",
    "mlflow": "experiment tracking",
    "dvc": "data versioning",
    "pytest": "tests (make test)",
    "flask": "prediction service (P07)",
}

# Command-line tools used by the Makefile
REQUIRED_TOOLS = ["git", "make", "dvc", "mlflow"]

IN_CONTAINER = os.environ.get("MLOPS4OFP_CONTAINER") == "1"
FIX = ("rebuild the image: leave the container and run `docker compose build`"
       if IN_CONTAINER else "run `make setup-native` again")


def run(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return True, out.decode().strip().splitlines()[0]
    except Exception as e:
        return False, str(e)


def check_python():
    v = sys.version_info
    if not (MIN_PYTHON <= (v.major, v.minor) <= MAX_PYTHON):
        print(f"❌ Python {v.major}.{v.minor}.{v.micro} is not supported "
              f"(required {MIN_PYTHON[0]}.{MIN_PYTHON[1]}–{MAX_PYTHON[0]}.{MAX_PYTHON[1]})")
        return False
    print(f"✔ Python {v.major}.{v.minor}.{v.micro}")
    return True


def check_module(name, purpose):
    try:
        importlib.import_module(name)
        print(f"✔ Python library {name}")
        return True
    except ImportError:
        print(f"❌ Python library {name} is missing ({purpose})")
        return False


def check_tool(name):
    if shutil.which(name) is None:
        print(f"❌ Tool {name} not found")
        return False
    ok, out = run([name, "--version"])
    print(f"✔ Tool {name}: {out}" if ok else f"⚠ Tool {name} found but `{name} --version` failed")
    return True


def main():
    print("===================================")
    print(" CHECK ENVIRONMENT — MLOps4OFP")
    print("===================================")

    ok = check_python()
    for name, purpose in REQUIRED_MODULES.items():
        ok &= check_module(name, purpose)
    for tool in REQUIRED_TOOLS:
        ok &= check_tool(tool)

    if not ok:
        print(f"\n❌ The environment is incomplete. To fix it, {FIX}.")
        sys.exit(1)

    print("\n✔ Environment OK")


if __name__ == "__main__":
    main()
