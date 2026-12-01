# executions/

This folder keeps the results of the workflow, organised by **phase / variant**.

Everything phases P01–P07 produce is stored in:

- `executions/<phase>/<variant>/`

Examples:
- `executions/01_explore/v101/`
- `executions/02_prepareeventsds/v201/`
- `executions/03_preparewindowsds/v301/`

At the root of every phase there are also:
- `base_params.yaml`: default parameters of the phase (copied by `make variantN`).
- `thresholds.yaml` (P02–P07): initial thresholds of the warnings of the report.
- `variants.yaml`: registry of the variants created, with their parents (source of truth).

Every variant folder contains, depending on the phase:
- `params.yaml`: input parameters of the variant (created by `make variantN`; never edited by hand).
- `<phase>_params.json`: effective parameters used by the run (with the derived values).
- `<phase>_dataset.parquet` (P01–P04), `models/` (P05), `package/` (P06), predictions and replay
  log (P07): the outputs of the phase.
- `<phase>_metadata.json`: traceability record (inputs, outputs, parent).
- `<phase>_summary.json`: machine-readable source of the report.
- `<phase>_report.html`: the Stage Report of the run.
- `figures/` and `logs/run.log`: figures of the report and full log of the last run.

Running a variant again replaces all its previous results.

Datasets and reports are not versioned in git (see `.gitignore`); they are versioned with DVC
when a variant is published (`make publishN`).
