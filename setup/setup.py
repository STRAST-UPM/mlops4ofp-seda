#!/usr/bin/env python3
"""
MLOps4OFP — project setup (`make setup`, once per copy of the project).

Everything it configures is stored inside the project folder, so it is kept
between sessions (the Docker container is recreated each time, the project
folder is not):
  - .git/config        local git repository and identity (students work with local git)
  - .dvc/config        DVC remote 'storage' (local folder .dvc_storage/ by default)
  - .mlops4ofp/        setup configuration and env.sh (MLflow)

Running it again is safe: if the setup was already done, it only completes
the git configuration and stops.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------
# Python version
# --------------------------------------------------

MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 11)  # inclusive


def check_python_version():
    v = sys.version_info
    if not (MIN_PYTHON <= (v.major, v.minor) <= MAX_PYTHON):
        abort(
            f"Unsupported Python version: {v.major}.{v.minor}.{v.micro}\n"
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}–{MAX_PYTHON[0]}.{MAX_PYTHON[1]} is required.\n"
            "Run the project inside the Docker container: docker compose run --rm mlops"
        )


ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / "bin" / "python"
CONFIG_DIR = ROOT / ".mlops4ofp"
CONFIG_FILE = CONFIG_DIR / "setup.yaml"

IN_CONTAINER = os.environ.get("MLOPS4OFP_CONTAINER") == "1"

# Identity used for the local commits of `make publishN` when none is configured
DEFAULT_GIT_NAME = "MLOps4OFP student"
DEFAULT_GIT_EMAIL = "student@mlops4ofp.local"


# --------------------------------------------------
# Utilities
# --------------------------------------------------

def run(cmd, cwd=ROOT, check=True):
    print("[CMD]", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=check)


def abort(msg):
    print(f"\n[ERROR] {msg}")
    sys.exit(1)


# --------------------------------------------------
# Python environment
# --------------------------------------------------

def ensure_venv():
    # In the Docker container the dependencies come with the image.
    if IN_CONTAINER:
        print("[INFO] Running in the Docker container (environment included in the image)")
        return
    # Native mode (lecturer only): .venv is created by `make setup-native` with uv.
    if VENV_PYTHON.exists():
        print("[INFO] .venv present")
        return
    abort(
        ".venv does not exist.\n"
        "The project runs in the Docker container:\n"
        "  docker compose run --rm mlops   and inside it:  make setup\n"
        "(native mode, lecturer only: make setup-native)"
    )


def ensure_running_in_venv(argv):
    if IN_CONTAINER:
        return
    if Path(sys.prefix).resolve() == VENV.resolve():
        return
    print("[INFO] Running the setup again inside .venv")
    run([str(VENV_PYTHON), __file__] + argv)
    sys.exit(0)


# --------------------------------------------------
# Git (local repository; no remote needed)
# --------------------------------------------------

def _git_config(key, scope):
    res = subprocess.run(["git", "config", *scope, key], cwd=ROOT, capture_output=True, text=True)
    return res.stdout.strip()


def ensure_git_repo():
    """
    Students version their work with a local git repository (`make publishN`
    commits to it). Make sure it exists and has an identity for the commits.
    In the container only the repository's own configuration (.git/config)
    is kept between sessions, so the identity is stored there.
    """
    if shutil.which("git") is None:
        abort("git is not installed (it is included in the Docker image: run the project in the container).")

    if not (ROOT / ".git").exists():
        print("[INFO] Creating a local git repository for this project")
        run(["git", "init", "-q"])

    scope = ["--local"] if IN_CONTAINER else []
    for key, default in (("user.name", DEFAULT_GIT_NAME), ("user.email", DEFAULT_GIT_EMAIL)):
        if not _git_config(key, scope):
            run(["git", "config", "--local", key, default])
            print(f"[INFO] git {key} for this project: {default}  "
                  f"(to change it: git config {key} \"...\")")


def ensure_dvc_repo():
    if not (ROOT / ".dvc").exists():
        print("[INFO] Initialising DVC")
        run(["dvc", "init"])


# --------------------------------------------------
# Validation of the setup configuration
# --------------------------------------------------

def validate_cfg(cfg):
    # ---------- DVC ----------
    dvc = cfg.get("dvc", {})
    backend = dvc.get("backend")

    if backend not in ("local", "dagshub"):
        abort(f"Unsupported DVC backend: {backend}")

    if backend == "local" and not dvc.get("path"):
        abort("dvc.path is required when backend=local")

    if backend == "dagshub" and not dvc.get("repo"):
        abort("dvc.repo is required when backend=dagshub (format org/repo)")

    # ---------- MLflow ----------
    ml = cfg.get("mlflow", {})
    if ml.get("enabled", False):
        uri = ml.get("tracking_uri")
        if not uri:
            abort("MLflow is enabled but mlflow.tracking_uri is missing")
        if ml.get("backend", "local") == "dagshub" and "dagshub.com" not in uri:
            abort("MLflow backend dagshub requires a dagshub.com tracking_uri")

    # ---------- Git ----------
    git = cfg.get("git", {})
    if git.get("mode") == "custom" and not git.get("remote_url"):
        abort("git.remote_url is required when git.mode=custom")

    # ---------- Placeholders of setup/remote.yaml not filled in ----------
    for name, value in (("git.remote_url", git.get("remote_url")), ("dvc.repo", dvc.get("repo")),
                        ("mlflow.tracking_uri", ml.get("tracking_uri"))):
        if isinstance(value, str) and "<" in value:
            abort(f"{name} still has a placeholder ({value}): write the repositories of your group in the setup file")


# --------------------------------------------------
# env.sh (MLflow)
# --------------------------------------------------

def create_env_sh(cfg):
    ml = cfg.get("mlflow", {})
    if not ml.get("enabled", False):
        return

    env_file = CONFIG_DIR / "env.sh"
    content = [
        "#!/usr/bin/env sh",
        "# Generated by setup/setup.py — do not edit",
        "",
        f"export MLFLOW_TRACKING_URI={ml['tracking_uri']}",
        "",
    ]
    env_file.write_text("\n".join(content))
    env_file.chmod(0o755)
    print("[INFO] Created .mlops4ofp/env.sh")


# --------------------------------------------------
# DVC remote
# --------------------------------------------------

def setup_dvc_remote_dagshub(cfg):
    repo = cfg.get("dvc", {}).get("repo")
    if not repo:
        abort("dvc.repo is not defined for the dagshub backend")

    user = os.environ.get("DAGSHUB_USER")
    token = os.environ.get("DAGSHUB_TOKEN")
    if not user or not token:
        abort(
            "DAGsHub backend selected but the credentials are missing.\n"
            "Define the environment variables:\n"
            "  export DAGSHUB_USER=...\n"
            "  export DAGSHUB_TOKEN=..."
        )

    remote_url = f"https://dagshub.com/{repo}.dvc"
    print(f"[INFO] Configuring DVC remote on DAGsHub: {remote_url}")

    run(["dvc", "remote", "add", "-d", "-f", "storage", remote_url])
    run(["dvc", "remote", "modify", "storage", "auth", "basic"])
    run(["dvc", "remote", "modify", "storage", "user", user])
    run(["dvc", "remote", "modify", "storage", "password", token])

    print("[OK] DVC DAGsHub remote configured with authentication")


def setup_dvc_remote(cfg):
    dvc = cfg["dvc"]
    backend = dvc["backend"]

    if backend == "local":
        path = Path(dvc["path"])
        path.mkdir(parents=True, exist_ok=True)
        # -f: overwrite the remote if it already exists (avoids a confusing error)
        run(["dvc", "remote", "add", "-d", "-f", "storage", str(path)])
        print(f"[INFO] Local DVC remote configured: {path}")
    elif backend == "dagshub":
        setup_dvc_remote_dagshub(cfg)


# --------------------------------------------------
# Git remote 'publish' (lecturer demo only)
# --------------------------------------------------

def setup_git_remote(cfg):
    url = cfg.get("git", {}).get("remote_url")
    if not url:
        return

    res = subprocess.run(["git", "remote", "get-url", "publish"], cwd=ROOT,
                         capture_output=True, text=True)
    if res.returncode == 0:
        run(["git", "remote", "set-url", "publish", url])
        print("[INFO] Updated git remote 'publish'")
    else:
        run(["git", "remote", "add", "publish", url])
        print("[INFO] Added git remote 'publish'")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MLOps4OFP — project setup (once)")
    parser.add_argument("-c", "--config", required=True,
                        help="setup configuration file (setup/local.yaml, setup/remote.yaml, ...)")
    args = parser.parse_args()

    print("====================================")
    print(" MLOps4OFP — project setup")
    print("====================================")

    check_python_version()
    print(f"[INFO] Python {sys.version_info.major}.{sys.version_info.minor} OK")

    ensure_venv()
    ensure_running_in_venv(sys.argv[1:])

    import yaml

    # Always: local git repository and identity (also for setups done before)
    ensure_git_repo()

    if CONFIG_FILE.exists():
        print("[INFO] The setup was already done; nothing else to do.")
        print("Next step: make check-setup")
        return

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        abort(f"File not found: {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text())
    if not isinstance(cfg, dict):
        abort("Invalid setup configuration file")

    validate_cfg(cfg)

    CONFIG_DIR.mkdir(exist_ok=True)
    CONFIG_FILE.write_text(yaml.dump(cfg))

    create_env_sh(cfg)
    ensure_dvc_repo()
    setup_dvc_remote(cfg)
    setup_git_remote(cfg)

    print("\n✔ Setup completed")
    print("Next step: make check-setup")


if __name__ == "__main__":
    main()
