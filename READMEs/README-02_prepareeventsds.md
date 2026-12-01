# P02 — Prepare events

**CRISP-DM: Data Preparation.** P02 turns the measurements of a P01 variant into discrete
**events**, the vocabulary of the whole prediction problem. Its report shows how the bands you
choose divide each variable, which events appear and how often, and the problems this may
cause later (rare events, bands dominated by extreme values, missing values).

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant2 VARIANT=v201 PARENT=v101 BANDS="40 60 80" STRATEGY=transitions NAN=keep
make script2-run VARIANT=v201
make script2-check-results VARIANT=v201
make publish2 VARIANT=v201          # optional: version the variant (local DVC + git)
```

Then open `executions/02_prepareeventsds/v201/02_prepareeventsds_report.html`.
`make help2` shows every P02 command.

## Bands and events

For every variable, its range **[min, max]** in the P01 dataset is divided at the limits given
with `BANDS`, as **% of that range**. They are value ranges, not percentiles: with min = 0 and
max = 200, `BANDS="40 60 80"` gives the bands `0_40` = [0, 80), `40_60` = [80, 120),
`60_80` = [120, 160) and `80_100` = [160, 200]. The report lists the absolute limits of each
variable (D1).

Events of each variable:

| Event | When | Example name |
|---|---|---|
| transition (`STRATEGY=transitions` or `both`) | the value moves to another band between two consecutive observations, exactly `Tu` apart | `Battery_Active_Power_60_80-to-80_100` |
| level (`STRATEGY=levels` or `both`) | every observation, with its band | `Battery_Active_Power_80_100` |
| NaN (`NAN=keep`) | every missing value | `Battery_Active_Power_NaN_NaN` |

The bands you choose here **name the events of the whole lineage**: P03 groups them in windows,
P04 builds the prediction target from their names (copy them from
`02_prepareeventsds_event_catalog.json` or from table D6 of the report), and every model of the
lineage uses the same bands.

## Parameters (`make variant2`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v201`). Required. |
| `PARENT` | `parent_variant` | The P01 variant (e.g. `v101`). It must have run, completed and passed its validity checks. Required. |
| `BANDS` | `band_thresholds_pct` | Band limits, % of [min, max]: increasing values between 0 and 100 (exclusive). Required. |
| `STRATEGY` | `event_strategy` | `transitions` (default), `levels` or `both`. Optional. `levels` and `both` give one event per observation and variable: with the full dataset they need much more memory than a laptop has. |
| `NAN` | `nan_handling` | `keep` or `discard`. Required. |
| `TU` | `Tu` | Sampling interval in seconds. If not given, inherited from P01 (10 s). If given, it is used as is: transitions are only counted between observations exactly `TU` apart. |

## What the run does

`make script2-run` runs `scripts/02_prepareeventsds.py`, in five steps:

1. **load** the parameters and the parent;
2. **check** the requirements (valid parameters; the parent ran, completed and passed its validity
   checks) and the **readiness** of the parent: invalid values left in P01 (they move min and
   max), interruptions, missing values, `Tu`;
3. **execute**: bands, event catalog, events of every observation;
4. **assess**: validity checks, quality indicators and **warnings** with the initial thresholds of
   `executions/02_prepareeventsds/thresholds.yaml`;
5. **document**: figures, report, metadata (the run is also recorded in MLflow).

## The report

| Section | P02 content |
|---|---|
| Inputs & lineage | P01 dataset; lineage RAW observations → events; parent readiness (R01–R04) |
| Configuration | The parameters; `BANDS` and `TU` are carried to the later phases |
| Output summary | Observations, variables, bands, strategy, `Tu` and its origin, event types (catalog / observed), events |
| Validity checks | V01 events in the catalog · V02 same observations as P01 · V03 catalog ids · V04 every value in a band · V05 dataset readable · V06 `Tu` > 0 |
| Quality indicators | Event types never observed and rare, variables without events, NaN events, band changes not counted (interruptions, missing values), events per day |
| Diagnostics | D1 band limits · D2 band occupancy · D3 events over time · D4 occurrences of each event type · D5 **each variable** (open the section of a variable: values with the band limits, band changes, time between events) · D6 every event type with its occurrences |
| Warnings / limitations | W01 rare event types · W02 variables without events · W03 NaN events · W04 one band holding most observations; factual limitations |

## Files of a variant (`executions/02_prepareeventsds/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant2` |
| `02_prepareeventsds_dataset.parquet` | Events dataset for P03: `segs` + `events` (list of event ids per observation) |
| `02_prepareeventsds_event_catalog.json` | Event name → id (P03, P04) |
| `02_prepareeventsds_bands.json` | Absolute band limits and labels of each variable |
| `02_prepareeventsds_report.html` | The report (self-contained) |
| `02_prepareeventsds_summary.json` | Machine-readable source of the report |
| `02_prepareeventsds_params.json` | Effective parameters (`Tu` resolved and its origin) |
| `02_prepareeventsds_metadata.json` | Traceability record (P03 reads `Tu` from it) |
| `figures/`, `logs/run.log` | Figures of the report; full log of the last run |
