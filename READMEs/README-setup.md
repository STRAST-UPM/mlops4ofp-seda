# MLOps4OFP — Environment and setup

The workflow runs **inside a Docker container**. It is the only supported way and it is the
same on macOS, Windows and Linux: the container already includes Python 3.11, every library
(in the exact versions of `requirements.lock`) and the workflow tools (make, git, dvc,
mlflow). You do not need to install Python or any library.

The repository (code, data and results) is in **your folder** and the container uses it
directly: everything the workflow generates appears in your folder, and you can open it
with your usual programs (browser, editor…).

---

## 1. Requirements (once per computer)

| Tool | macOS | Windows | Linux |
|---|---|---|---|
| **Docker** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Docker Engine + compose plugin |
| **git** | `xcode-select --install` | [Git for Windows](https://git-scm.com/download/win) | `sudo apt install git` |

- Docker Desktop is free for educational use. You need administrator rights to install it.
- **Windows**: the first time, Docker Desktop may ask to enable virtualisation or install
  extra components; accept and restart if asked. Use **PowerShell** as the terminal.
- Check the installation (with Docker Desktop running):

```bash
docker --version
docker compose version
git --version
```

### Docker Desktop resources

In Docker Desktop → Settings → Resources, assign at least **4 GB of memory**
(8 GB recommended if your computer has 16 GB) and keep **10 GB of free disk**
(about 3 GB for the image, the rest for data and results).

---

## 2. Prepare the project (once per copy)

```bash
git clone <repository-URL>
cd mlops4ofp-seda

docker compose run --rm mlops      # the first time it builds the image (5-15 min)
```

A terminal opens **inside the container** (prompt `(mlops4ofp) /work $`). There:

```bash
make setup        # configure the project (local mode)
make check-setup  # check the environment and the configuration
make data         # unpack data/raw.csv.gz -> data/raw.csv
```

To leave the container: `exit`.

### Next sessions: no setup again

To continue another day, open the container again from the project folder:

```bash
docker compose run --rm mlops
```

and keep working. The setup is **not** repeated, because nothing is lost:

| What | Where it lives | Kept between sessions? |
|---|---|---|
| Python, libraries and tools | the Docker image | Yes (until it is rebuilt) |
| The container itself | created by `docker compose run --rm` | No, but it stores nothing of its own |
| Setup (`.mlops4ofp/`, `.dvc/config`, `.git/config`), data, results (`executions/`, `mlruns/`, `.dvc_storage/`) | your project folder | Yes |

Running `make setup` again is harmless: if the setup was already done, it changes nothing.
Only what is outside the project folder is lost when the container closes (for example
`git config --global` typed inside the container): `make setup` therefore stores the git
identity in the project itself.

You can also run a single command without entering the container:

```bash
docker compose run --rm mlops make script1-run VARIANT=v101
```

### Web pages from the container: MLflow and the P07 service

Two commands open a service that you use from the browser or `curl` of your computer:
`make ui` (MLflow, http://localhost:5050) and `make serve7` (P07 prediction service,
http://localhost:8000). Their ports are published only if the container is opened with:

```bash
docker compose run --rm --service-ports mlops
```

Use it only for those commands (two containers opened this way at the same time would compete for
the same ports).

---

## 3. What the setup does and checks

`make setup` (default configuration: `setup/local.yaml`):

- **git**: makes sure the project is a local git repository (`make publishN` commits to it)
  and that it has an identity for the commits. If none is configured, it uses
  `MLOps4OFP student`; change it with `git config user.name "Your Name"` and
  `git config user.email "you@example.com"` (inside the container). No remote is needed.
- **DVC**: initialises DVC and the local storage `./.dvc_storage` (remote `storage`).
- **MLflow**: local tracking in `file:./mlruns` (`.mlops4ofp/env.sh`, included by the Makefile).

`make check-setup` checks:

- the **environment**: Python version, every library the project needs (numpy, pandas,
  pyarrow, scikit-learn, matplotlib, PyYAML, Jinja2, jsonschema, MLflow, DVC, pytest) and
  the tools (git, make, dvc, mlflow). If something is missing, the image is out of date:
  leave the container, run `docker compose build` and enter again;
- the **setup**: local git repository and identity, DVC remote, MLflow configuration.

`make test` runs the automated tests of the platform (useful after an update).

`make clean-setup` removes **only** the setup configuration (`.mlops4ofp/`), after asking for
confirmation. It never removes your results (`executions/`), the DVC data (`.dvc_storage/`),
`.dvc/` or the git history.

### Other setup configurations (lecturer demo)

`make setup SETUP_CFG=setup/remote.yaml` uses DAGsHub (DVC and MLflow) and a git remote
`publish`. Define the credentials on your computer **before** entering the container:

```bash
export DAGSHUB_USER=your_user         # PowerShell: $env:DAGSHUB_USER="your_user"
export DAGSHUB_TOKEN=your_token       # PowerShell: $env:DAGSHUB_TOKEN="your_token"
docker compose run --rm mlops
make setup SETUP_CFG=setup/remote.yaml
make check-setup
```

---

## 4. RAW data

The RAW dataset is **not** in the repository: download `raw.csv.gz` (about 29 MB, compressed) from
the course Moodle and copy it to `data/raw.csv.gz` in your project folder. Never commit it: `.gitignore`
excludes everything in `data/`.

`make data` unpacks it once into `data/raw.csv`, the path used by the P01 examples
(`RAW=data/raw.csv`). If `data/raw.csv` exists it is not overwritten. `data/raw.csv` is not
versioned in git.

All paths given to the workflow must be **inside the project folder** and are stored
relative to it, so the project can be moved to another folder or computer.

---

## 5. Common problems

| Symptom | Cause | Solution |
|---|---|---|
| `Cannot connect to the Docker daemon` / `docker: command not found` | Docker Desktop is not running or not installed | Start Docker Desktop and wait until it says *running* |
| `make setup` says "This project runs inside the Docker container" | You ran it on your computer, outside the container | Enter first: `docker compose run --rm mlops` |
| `no configuration file provided: not found` | You are not in the project folder | `cd mlops4ofp-seda` and repeat |
| `make setup` says "The setup was already done" | `.mlops4ofp/` exists from a previous setup | Normal: nothing to do. Continue with `make check-setup` |
| `make check-setup` says a library is missing | The image is older than the repository | Leave the container, `docker compose build`, enter again |
| `make check-setup` says the git identity is missing | Setup done with an older version | `make setup` (it completes the git configuration) |
| `make data` says `data/raw.csv.gz not found` | The dataset is not in the project | Download `raw.csv.gz` from Moodle, copy it into `data/` and repeat |
| A path "is outside the project folder" | `RAW=` points outside the project | Copy the file into `data/` and use `RAW=data/<file>` |
| A phase ends with `Killed` or the container closes | Not enough memory for Docker | Increase the memory in Docker Desktop → Settings → Resources |
| Errors `$'\r': command not found` (Windows) | The repository was cloned with Windows line endings | Clone again with the current version of the repository (it includes `.gitattributes`) |

---

## 6. For the lecturer

- **Update dependencies**: edit `requirements.txt`, regenerate the lock with `make lock`
  (outside the container, with uv installed), rebuild the image (`docker compose build`)
  and commit both files. Every library must also be listed in `setup/check_env.py`.
- **Native mode without Docker** (development): `make setup-native` creates `.venv` with uv
  (or with `python3.11` if there is no uv) from `requirements.lock`. Not documented for students.
