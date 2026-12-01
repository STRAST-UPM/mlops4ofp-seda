# Documentation index — MLOps4OFP

## Getting started
- **Overview and quick start**: [README.md](README.md)
- **Environment and setup** (Docker, `make setup`, `make data`, common problems): [READMEs/README-setup.md](READMEs/README-setup.md)

Start-up order: `docker compose run --rm mlops` and, inside the container, `make setup` → `make check-setup` → `make data`.

## Phases

- **P01 — Explore**: [READMEs/README-01_explore.md](READMEs/README-01_explore.md)
  - Stage Report of the raw dataset (`data/raw.csv`) and the cleaned dataset for P02.
- **P02 — Prepare events**: [READMEs/README-02_prepareeventsds.md](READMEs/README-02_prepareeventsds.md)
  - Bands of every variable (% of its range) and events: transitions, levels, missing values.
- **P03 — Prepare windows**: [READMEs/README-03_preparewindowsds.md](READMEs/README-03_preparewindowsds.md)
  - Observation (OW), lead time (LT) and prediction (PW) windows, in OFP terms.
  - The exported windows dataset: [READMEs/README_dataset.md](READMEs/README_dataset.md)
- **P04 — Target engineering**: [READMEs/README-04_targetengineering.md](READMEs/README-04_targetengineering.md)
  - The prediction target (what a positive is), labels and incidents.
- **P05 — Modeling**: [READMEs/README-05_modeling.md](READMEs/README-05_modeling.md)
  - Training, selection and test evaluation (`dense_bow`, `sequence_embedding`, `cnn1d`).
- **P06 — Packaging**: [READMEs/README-06_packaging.md](READMEs/README-06_packaging.md)
  - Sealed package of P05 models, with the pipeline and the replay data.
- **P07 — Deploy-run**: [READMEs/README-07_deployrun.md](READMEs/README-07_deployrun.md)
  - Flask prediction service fed with raw measurements; comparison with the offline evaluation.

## Notes
- The workflow follows a **variant** model: every phase may have several variants `vNNN`, to
  experiment in a controlled way.
- Every variant depends on a **parent** variant of the previous phase (P02 → P01, P03 → P02,
  P04 → P03, P05 → P04, P06 → one or more P05 of the same P03, P07 → P06).
- The results of every variant are in `executions/<phase>/vNNN/`: see [executions/README.md](executions/README.md).
