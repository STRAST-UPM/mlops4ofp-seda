# P06 — Packaging

**CRISP-DM: Deployment (preparation).** P06 seals the models of one or more P05 variants into a
**package** ready to be deployed. It does not train or evaluate anything: it collects the models,
checks that they can work together, fingerprints every file, and adds the data needed to validate
each model again once it is deployed (P07).

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant6 VARIANT=v601 PARENTS_F05="v501 v502 v503"
make script6-run VARIANT=v601
make script6-check-results VARIANT=v601
make publish6 VARIANT=v601          # optional: version the package (local DVC + git)
make export6 VARIANT=v601           # optional: exports/06_packaging/06_packaging_v601.tar.gz
```

Then open `executions/06_packaging/v601/06_packaging_report.html`.
`make help6` shows every P06 command.

## Parameters (`make variant6`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v601`). Required. |
| `PARENTS_F05` | `parent_variants_f05` | One or more P05 variants, separated by spaces. Each must have run, completed and passed its validity checks. Required. |

Nothing else is chosen here: all the packaged models must come from the **same P03 variant** (and so
the same P01 cleaning, P02 bands and events and P03 temporal regime), so that one service can turn one
stream of measurements into the windows of all of them. The models may come from
different families and predict **different targets** (different P04 variants).

## The package (`executions/06_packaging/<VARIANT>/package/`)

| Path | Content |
|---|---|
| `models/<P05 variant>__<model id>/` | `model.keras` and `preprocessing.json` of the P05 model (inputs, threshold, target, temporal regime, bands, lineage) |
| `replay/<P05 variant>__test.parquet` | The windows of the model's **test partition** in P05 (`t0`, `OW_events`, `label`, `episode`): the data used to validate the model again once deployed |
| `reference/<P05 variant>__offline.json` | The offline results of P05 on those windows (threshold, metrics, evaluation by incident) |
| `pipeline.json` | How to turn raw measurements into windows as P01–P03 did (cleaning, variables, bands, events and catalog, temporal regime): used by the streaming service of P07 |
| `manifest.json` | Models, targets, temporal regime, bands, lineage and the **sha256 fingerprint** of every file |

## The report

| Section | P06 content |
|---|---|
| Header | **Prediction**: the prediction names of the packaged models |
| Inputs & lineage | The P05 models; readiness: offline results and P05 warnings of each model |
| Output summary | Packaged models, targets, temporal regime (bands and package folder: Details A1) |
| Validity checks | V01 every model loads · V02 packaged models identical to P05 (sha256) · V03 replay sets = test windows of P05 · V04 same P03 (bands and regime) · V05 manifest with every fingerprint · V06 pipeline complete |
| Quality indicators | Models, different targets, replay windows, package size |
| Diagnostics | D1 models and their offline results (threshold, PR-AUC, chance, test incidents, anticipated, false alarms per day) · D2 replay sets · D3 sealed files with fingerprints |
| Warnings / limitations | W01 several targets in one package · W02 a model barely better than chance · W03 a model tested on fewer than 5 incidents |

## Files of a variant (`executions/06_packaging/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant6` |
| `package/` | The package (see above) |
| `06_packaging_report.html` | The report (self-contained) |
| `06_packaging_summary.json` | Machine-readable source of the report |
| `06_packaging_params.json` | Effective parameters (+ inherited temporal regime) |
| `06_packaging_metadata.json` | Traceability record |
| `logs/run.log` | Full log of the last run |
