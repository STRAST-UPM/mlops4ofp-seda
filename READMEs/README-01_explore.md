# P01 — Explore

**CRISP-DM: Data Understanding.** P01 reads the RAW microgrid measurements, applies the
cleaning you configure and describes the data. Its report is the **Stage Report** of the RAW
data: what the data are, their time coverage and sampling interval, their missing and invalid
values, and their limitations.

P01 gives **no warnings and no verdicts**: data understanding is open. The report gives you
the evidence; deciding whether the data are suitable, and what to do about their limitations,
is your work.

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant1 VARIANT=v101 RAW=data/raw.csv CLEANING_STRATEGY=full NAN_VALUES='[-999999]' \
    ERROR_VALUES='{Outlet_Temperature: [-52.5]}'      # example: the session sheets give the full list
make script1-run VARIANT=v101
make script1-check-results VARIANT=v101
make publish1 VARIANT=v101          # optional: version the variant (local DVC + git)
```

Then open `executions/01_explore/v101/01_explore_report.html` in your browser.
`make help1` shows every P01 command.

## Parameters (`make variant1`)

P01 is the first stage: it has **no parent** (do not give `PARENT`).

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant: `v` + three digits (e.g. `v101`). Required. |
| `RAW` | `raw_dataset_path` | RAW dataset (CSV, CSV.gz or parquet) inside the project, e.g. `data/raw.csv`. Required. |
| `CLEANING_STRATEGY` | `cleaning_strategy` | `none` (default): keep every value. `basic`: the values in `NAN_VALUES` become missing. `full`: `basic` + `ERROR_VALUES`, then rows with every variable missing are dropped. |
| `NAN_VALUES` | `nan_values` | Values that mean "no valid measurement" in any variable. Default `[-999999]`. |
| `ERROR_VALUES` | `error_values_by_column` | Invalid values of specific variables (only `full`), e.g. `'{"Outlet_Temperature": [-52.5]}'` (a fault code of the sensor). |

`make variant1` checks the values, stores them in `executions/01_explore/<VARIANT>/params.yaml`
and registers the variant. Never edit `params.yaml` by hand: create another variant instead.
With `CLEANING_STRATEGY=none` the report still counts the values equal to `NAN_VALUES`, so you
can see their effect before deciding how to clean them.

## What the run does

`make script1-run` runs `scripts/01_explore.py`, in five steps (shown on screen):

1. **load** the parameters of the variant;
2. **check** the requirements: valid parameters, the RAW file exists and has a time column;
3. **execute**: time axis `segs` (seconds since 1970-01-01, sorted), numeric variables,
   cleaning, sampling interval `Tu` (median interval between observations), dataset for P02;
4. **assess**: validity checks and quality indicators;
5. **document**: figures, report, metadata (the run is also recorded in MLflow).

Running a variant again replaces its previous results completely.
If something fails, the message says what happened and what to do; the full log is in
`logs/run.log` (`DEBUG=1 make script1-run …` also shows the Python traceback).

## The report

Same structure as every phase (Stage Report):

| Section | P01 content |
|---|---|
| Inputs & lineage | RAW file with size and fingerprint (sha256); the lineage starts here (`RAW observations`) |
| Configuration | The parameters, highlighting those that differ from the default |
| Output summary | Dataset and fingerprint, first/last observation, time range, Tu, observations, variables, rows and values removed or set missing by the cleaning |
| Validity checks | P01-V01 timestamps readable · V02 output sorted by time · V03 variables numeric · V04 output readable with the same shape · V05 Tu determined |
| Quality indicators | Missing values, observations with missing values, values still equal to `NAN_VALUES`, interruptions (count, longest, total time), duplicated timestamps, intervals shorter than Tu, constant variables |
| Diagnostics | D1 missing/invalid values per variable · D2 profile of each variable · D3 distributions · D4 temporal coverage · D5 longest interruptions · D6 correlations |
| Warnings / limitations | No thresholds in P01; factual limitations (e.g. constant variables, interruptions) |

A variant whose validity checks fail cannot be used as a parent of P02.

## Files of a variant (`executions/01_explore/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant1` |
| `01_explore_dataset.parquet` | Dataset for P02: column `segs` + one column per variable |
| `01_explore_report.html` | The report (self-contained: open it, attach it or print it to PDF) |
| `01_explore_summary.json` | Machine-readable source of the report |
| `01_explore_params.json` | Effective parameters: `params.yaml` + derived values (`Tu`, variables) |
| `01_explore_metadata.json` | Traceability record (P02 reads `Tu` from it) |
| `figures/` | Figures of the report |
| `logs/run.log` | Full log of the last run |

All paths in these files are relative to the project folder.
