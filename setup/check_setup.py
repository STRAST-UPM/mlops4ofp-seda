#!/usr/bin/env python3
"""
Check the project configuration made by `make setup` (second part of
`make check-setup`): local git repository and identity, DVC remote, MLflow.
"""
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_FILE = ROOT / ".mlops4ofp" / "setup.yaml"
ENV_FILE = ROOT / ".mlops4ofp" / "env.sh"
IN_CONTAINER = os.environ.get("MLOPS4OFP_CONTAINER") == "1"


# --------------------------------------------------
# Utilities
# --------------------------------------------------

def fail(msg):
    print(f"[ERROR] {msg}")
    sys.exit(1)


def ok(msg):
    print(f"[OK] {msg}")


def check_venv():
    if IN_CONTAINER:
        ok("Running in the Docker container (environment included in the image)")
        return
    if not (ROOT / ".venv").exists():
        fail(".venv does not exist (setup incomplete)")
    ok("Virtual environment .venv present")


def run(cmd, check=True):
    try:
        return subprocess.check_output(cmd, cwd=ROOT, stderr=subprocess.STDOUT).decode().strip()
    except subprocess.CalledProcessError as e:
        if check:
            fail(f"Command failed: {' '.join(cmd)}\n{e.output.decode()}")
        return None


# --------------------------------------------------
# Checks
# --------------------------------------------------

def check_git(cfg):
    # Students always work with a local git repository (make publishN commits to it)
    if not (ROOT / ".git").exists():
        fail("This project folder is not a git repository. Run: make setup")
    ok("Git: local repository present")

    scope = ["--local"] if IN_CONTAINER else []
    for key in ("user.name", "user.email"):
        if not run(["git", "config", *scope, key], check=False):
            fail(f"Git: {key} is not configured for this project. Run: make setup")
    ok("Git: identity configured for the commits")

    git_cfg = cfg.get("git", {})
    if git_cfg.get("mode", "none") == "none":
        ok("Git: local only (no remote)")
        return

    # Remote configurations: lecturer demo only
    expected = git_cfg.get("remote_url")
    if not expected:
        fail("git.remote_url is not defined in setup.yaml")

    origin = run(["git", "remote", "get-url", "origin"], check=False)
    if origin == expected:
        ok("Git: remote 'origin' correct")
        return

    publish = run(["git", "remote", "get-url", "publish"], check=False)
    if publish == expected:
        ok("Git: remote 'publish' correct (publications go there)")
        return

    fail(
        "The git remote does not match the setup\n"
        f"  expected: {expected}\n"
        f"  actual:   {origin or '<none>'}"
    )


def check_dvc(cfg):
    dvc_cfg = cfg.get("dvc", {})
    backend = dvc_cfg.get("backend")

    remotes = run(["dvc", "remote", "list"])
    if "storage" not in remotes:
        fail("DVC remote 'storage' does not exist. Run: make setup")
    ok("DVC: remote 'storage' defined")

    if backend == "local":
        path = dvc_cfg.get("path")
        if not path:
            fail("dvc.path is not defined in setup.yaml")
        storage = ROOT / path
        if not storage.exists():
            fail(f"DVC local storage folder does not exist: {path}")
        if not os.access(storage, os.W_OK):
            fail(f"DVC local storage folder is not writable: {path}")
        ok("DVC: local storage folder accessible and writable")

    elif backend == "dagshub":
        cfg_local = run(["dvc", "config", "--local", "--list"], check=False)
        if not cfg_local:
            fail("Could not read the local DVC configuration")
        if "remote.storage.user" not in cfg_local or "remote.storage.password" not in cfg_local:
            fail(
                "DVC DAGsHub is configured but the local credentials are missing.\n"
                "Run 'make setup' with DAGSHUB_USER and DAGSHUB_TOKEN defined."
            )
        ok("DVC DAGsHub: local credentials configured")
    else:
        fail(f"Unsupported DVC backend: {backend}")


def check_mlflow(cfg):
    ml = cfg.get("mlflow", {})
    if not ml.get("enabled", False):
        ok("MLflow: disabled (by the setup)")
        return

    uri = ml.get("tracking_uri")
    if not uri:
        fail("MLflow is enabled but tracking_uri is not defined")
    if not ENV_FILE.exists():
        fail("MLflow is enabled but .mlops4ofp/env.sh is missing. Run: make setup")
    if f"MLFLOW_TRACKING_URI={uri}" not in ENV_FILE.read_text():
        fail("MLFLOW_TRACKING_URI is not exported correctly in .mlops4ofp/env.sh")
    ok("MLflow: configuration valid")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("====================================")
    print(" CHECK-SETUP — MLOps4OFP")
    print("====================================")

    check_venv()

    if not CFG_FILE.exists():
        fail(".mlops4ofp/setup.yaml does not exist (setup not done). Run: make setup")

    cfg = yaml.safe_load(CFG_FILE.read_text())
    if not isinstance(cfg, dict):
        fail(".mlops4ofp/setup.yaml is not valid")

    check_git(cfg)
    check_dvc(cfg)
    check_mlflow(cfg)

    print("\n✔ Setup verified")


if __name__ == "__main__":
    main()
