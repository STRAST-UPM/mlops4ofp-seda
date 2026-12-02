# MLOps4OFP — SEDA (MUIT, UPM)

MLOps practical platform of the course **SEDA — Data Services**
(Master in Telecommunication Engineering, UPM).

It goes through the whole CRISP-DM cycle on an **online failure prediction (OFP)** problem in a
microgrid: from the raw sensor data to a deployed prediction service, with variant traceability,
data versioning (DVC), experiment tracking (MLflow) and a **Stage Report** for every phase.

---

## Quick start

The whole workflow runs inside a **Docker container**, the same on macOS, Windows and Linux. No
Python or library has to be installed.

### 1. Requirements (once per computer)

- **Docker Desktop** (macOS / Windows) or Docker Engine (Linux): https://www.docker.com/products/docker-desktop/
- **git**: macOS `xcode-select --install` · Windows [Git for Windows](https://git-scm.com/download/win) · Linux `sudo apt install git`

### 2. Prepare the project (once per copy)

With Docker Desktop running, in a terminal (on Windows, PowerShell):

```bash
git clone https://github.com/STRAST-UPM/mlops4ofp-seda.git
cd mlops4ofp-seda
# copy the dataset raw.csv.gz (course Moodle) into the data/ folder
docker compose run --rm mlops     # the first time it builds the image (5-15 min)
```

Inside the container (prompt `(mlops4ofp) /work $`):

```bash
make setup        # configure the project
make check-setup  # check that everything is ready
make data         # unpack data/raw.csv.gz -> data/raw.csv
```

### 3. The practical sessions

Do not run the phases ahead: each session has a **command sheet** (course Moodle) with the exact
commands and variants, starting with P01 in Session 62 (`v100`, with the cleaning of the invalid
values of the dataset). A variant can be created only once. The practical guide (Moodle) explains
the workflow; `make help1` … `make help7` list the parameters of each phase.

The results appear in your folder, in `executions/<phase>/<variant>/`; open
`<phase>_report.html` in your browser.

Environment guide and common problems: [READMEs/README-setup.md](READMEs/README-setup.md)

---

## Phases

| Phase | CRISP-DM | What it does | Documentation |
|---|---|---|---|
| P01 Explore | Data Understanding | Stage Report of the raw data: coverage, sampling interval, missing and invalid values | [README-01](READMEs/README-01_explore.md) |
| P02 Prepare events | Data Preparation | Bands of every variable and events (transitions, levels, missing values) | [README-02](READMEs/README-02_prepareeventsds.md) |
| P03 Prepare windows | Data Preparation | Observation (OW), lead time (LT) and prediction (PW) windows | [README-03](READMEs/README-03_preparewindowsds.md) |
| P04 Target engineering | Data Preparation | Prediction target (the failure to anticipate) and labels; incidents | [README-04](READMEs/README-04_targetengineering.md) |
| P05 Modeling | Modeling + Evaluation | Training, selection and test evaluation also by incident | [README-05](READMEs/README-05_modeling.md) |
| P06 Packaging | Deployment (preparation) | Sealed package of models, pipeline and replay data | [README-06](READMEs/README-06_packaging.md) |
| P07 Deploy-run | Deployment (serving and validation) | Flask prediction service fed with raw measurements; comparison with P05 | [README-07](READMEs/README-07_deployrun.md) |

Index of the documentation: [README_DOCS.md](README_DOCS.md)

---

## Key ideas

- **Variants `vNNN`**: every phase accepts several configurations (`v101`, `v102`…), created with
  `make variantN`; each points to a *parent* variant of the previous phase (`PARENT=`).
- **Every phase**: `make variantN` → `make scriptN-run` → `make scriptN-check-results` →
  `make publishN` (optional). Help per phase: `make help1` … `make help7`.
- **Results**: `executions/<phase>/vNNN/` (parameters, datasets, report, figures, log). The report
  of every phase has the same structure (Stage Report): purpose, inputs and lineage,
  configuration, outputs, validity checks, quality indicators, diagnostics, warnings.
- **Everything runs with `make` inside the container** (`docker compose run --rm mlops`).

---

## Structure

```
compose.yaml        # how the container is started (docker compose run --rm mlops)
Dockerfile          # image of the environment (Python 3.11 + dependencies + tools)
Makefile            # every command (setup, data, phases)
requirements.txt    # dependencies (source)
requirements.lock   # exact versions installed in the image
data/               # the dataset raw.csv.gz (from Moodle, not in the repository) and raw.csv (make data)
setup/              # environment configuration (local.yaml, remote.yaml)
mlops4ofp/          # project library (variants, traceability, reports, prediction service)
scripts/            # one script per phase
tests/              # automated tests (make test; development copy only)
executions/         # results per phase and variant
READMEs/            # documentation of every phase
```

## License

The code is released under the MIT License (see `LICENSE`). The dataset is not part of this
repository and is not covered by this license: it is distributed to the students of the course
through Moodle.
