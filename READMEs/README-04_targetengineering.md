# P04 — Target engineering

**CRISP-DM: Data Preparation (target definition).** P04 defines **what to predict** (in OFP
terms, the failure to anticipate) and labels
the windows of a P03 variant: a window is **positive** (1) if its prediction window (PW)
contains any of the events of the objective, **negative** (0) otherwise. The model of P05 will
learn to predict the label from the events of the observation window (OW).

The report tells you how learnable this target is with these windows: how many positives there
are, on how many days, how they are spread in time, and how often the same OW appears with
both labels (then a model that only sees the OW cannot tell those windows apart without false alarms). Nothing is
removed or corrected: the dataset goes to P05 as it is.

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant4 VARIANT=v401 PARENT=v301 \
  PREDICTION_NAME=Battery_Active_Power_any-to-80_100 \
  OBJECTIVE="{operator: OR, events: [Battery_Active_Power_0_40-to-80_100, Battery_Active_Power_40_60-to-80_100, Battery_Active_Power_60_80-to-80_100]}"
make script4-run VARIANT=v401
make script4-check-results VARIANT=v401
make publish4 VARIANT=v401          # optional: version the variant (local DVC + git)
```

Then open `executions/04_targetengineering/v401/04_targetengineering_report.html`.
`make help4` shows every P04 command.

## Parameters (`make variant4`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v401`). Required. |
| `PARENT` | `parent_variant` | The P03 variant (e.g. `v301`). It must have run, completed and passed its validity checks. Required. |
| `PREDICTION_NAME` | `prediction_name` | Name of the prediction target (letters, digits, `_ . + -`). It is shown, instead of the variant id, in the reports from P04 to P07. Required. |
| `OBJECTIVE` | `prediction_objective` | `{operator: OR, events: [...]}`: a window is positive if its PW contains **any** of the events. Required. |

The event names must be written exactly as in the event catalog of the P02 variant of the
lineage (`executions/02_prepareeventsds/<P02 variant>/02_prepareeventsds_event_catalog.json`, or
table D6 of the P02 report). If a name does not exist, `make script4-run` stops and suggests the
closest names. Table D5 of the P03 report shows, for every event, how many windows would be
positive.

## What the run does

`make script4-run` runs `scripts/04_targetengineering.py`, in five steps:

1. **load** the parameters;
2. **check** the requirements (valid parameters, usable parent, objective events in the catalog)
   and the **readiness** of the parents: how many times the target events occur in P02, in how
   many windows of P03, and how much consecutive windows overlap;
3. **execute**: label every window;
4. **assess**: validity checks, quality indicators and **warnings** with the initial thresholds of
   `executions/04_targetengineering/thresholds.yaml`;
5. **document**: figures, report, metadata (the run is also recorded in MLflow).

## The report

| Section | P04 content |
|---|---|
| Header | **Prediction**: the `PREDICTION_NAME` |
| Inputs & lineage | P03 windows and P02 catalog; lineage RAW observations → events → windows → labelled examples; parent readiness (R01–R03) |
| Output summary | Examples, positive and negative examples (prediction and objective: Details A1) |
| Validity checks | V01 objective events in the catalog · V02 labels 0/1 · V03 same windows as P03 · V04 both classes present · V05 dataset readable · V06 every positive window has the instant of its target event |
| Quality indicators | Positive windows (%), occurrences of the target events, days with positives, concentration in 5 days, positives whose OW also occurs in negative windows, recall of the best rule that only looks at the OW (the event-count variants: Details A1) |
| Diagnostics | D1 positives over time · D2 target events · D3 **repeated and conflicting OW** · D4 events in OW, positives vs negatives · D5 events more frequent before positives |
| Warnings / limitations | W01 positive class below 1 % · W02 positives on fewer than 30 days · W03 positives concentrated in few days · W04 positives whose OW also occurs as negative |

### Repeated and conflicting observation windows (D3)

Windows are compared by their OW in the two ways P05 sees it: as a **sequence** (events in
order: `sequence_embedding`, `cnn1d`) and as **event counts** (order ignored: `dense_bow`).

- **Repeated windows** (same OW, same label) are kept: they are the real frequency of each
  situation, the one the deployed service will meet. Their risk is in the evaluation: P05 must
  split training and test **in time**, so that near-identical neighbouring windows do not fall on
  both sides.
- **Conflicting windows** (same OW, different labels) are not an error: with this definition of
  OW, those situations cannot be told apart. The table gives the recall of the rule that gives
  each OW its most frequent label; a model of P05 can find more positives only by raising false
  alarms on those OW (its precision drops). To improve it,
  change the definition of the problem (bands in P02, OW / LT / PW / STRIDE in P03), not the model.

## Files of a variant (`executions/04_targetengineering/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant4` |
| `04_targetengineering_dataset.parquet` | Labelled windows for P05: `t0`, `OW_events`, `label`, `target_time` (instant of the first target event in PW; −1 for negative windows) |
| `04_targetengineering_target_occurrences.parquet` | Instants of every occurrence of the target events: P05 groups them into incidents with `EPISODE_GAP` |
| `04_targetengineering_report.html` | The report (self-contained) |
| `04_targetengineering_summary.json` | Machine-readable source of the report |
| `04_targetengineering_params.json` | Effective parameters (+ event ids of the objective) |
| `04_targetengineering_metadata.json` | Traceability record |
| `figures/`, `logs/run.log` | Figures of the report; full log of the last run |
