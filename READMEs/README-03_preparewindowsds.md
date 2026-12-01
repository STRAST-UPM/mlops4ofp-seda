# P03 — Prepare windows

**CRISP-DM: Data Preparation.** P03 groups the events of a P02 variant into **windows**: the
examples that the model of P05 will learn from. Each window has an observation window (the
past the model sees), a lead time and a prediction window (the future it must anticipate). The
report shows how many windows you get, how many are lost and why, how many events they hold,
and — for every event type — how many windows would be positive if it were the P04 target.

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant3 VARIANT=v301 PARENT=v201 OW=600 LT=300 PW=200 WS=synchro NAN=discard
make script3-run VARIANT=v301
make script3-check-results VARIANT=v301
make publish3 VARIANT=v301          # optional: version the variant (local DVC + git)
```

Then open `executions/03_preparewindowsds/v301/03_preparewindowsds_report.html`.
`make help3` shows every P03 command.

## The window

```
| OW: observation window | LT: lead time | PW: prediction window |
t0               t0 + OW·Tu      t0 + (OW+LT)·Tu       t0 + (OW+LT+PW)·Tu
```

In the terms of **online failure prediction (OFP)**: OW is the **data window** Δt_d (the past
the prediction looks at), LT the **lead time** Δt_l (it must cover the warning time Δt_w the
operator needs to react) and PW the **prediction period** Δt_p (where the predicted event must
fall: shorter is more precise but harder to learn).

**OW, LT, PW and STRIDE are in units of Tu** (the sampling interval, 10 s in these data):
`OW=600 LT=300 PW=200` means 100 min of observation, 50 min of lead time and 33.3 min of
prediction. A candidate window starts every `STRIDE` Tu (by default 1: every 10 s), so
consecutive windows share almost all their events unless `STRIDE` is large.

The strategy (`WS`) decides which candidate windows are opened:

| `WS` | A window is opened when |
|---|---|
| `synchro` | its OW or its PW contains events |
| `asynOW` | its OW starts with an event (an event in its first Tu) |
| `withinPW` | its PW contains events |
| `asynPW` | its PW starts with an event (an event in its first Tu) |

With `NAN=discard`, windows with a NaN event in OW or PW are removed; with `NAN=preserve` they
are kept and the NaN events stay in them.

## Parameters (`make variant3`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v301`). Required. |
| `PARENT` | `parent_variant` | The P02 variant (e.g. `v201`). It must have run, completed and passed its validity checks. Required. |
| `OW`, `LT`, `PW` | `OW`, `LT`, `PW` | Window lengths, whole numbers in units of Tu (`LT` may be 0). Required. |
| `WS` | `window_strategy` | `synchro`, `asynOW`, `withinPW` or `asynPW`. Required. |
| `NAN` | `nan_strategy` | `preserve` or `discard`. Required. |
| `STRIDE` | `stride` | Step between candidate windows, whole number of Tu (default 1). |
| `TU` | `Tu` | Sampling interval in seconds. If not given, inherited from P02. |

## What the run does

`make script3-run` runs `scripts/03_preparewindowsds.py`, in five steps:

1. **load** the parameters and the parent;
2. **check** the requirements and the **readiness** of the parent (events per day, NaN events,
   `Tu`, bands that name the events);
3. **execute**: candidate windows, strategy, NaN removal, dataset;
4. **assess**: validity checks, quality indicators and **warnings** with the initial thresholds of
   `executions/03_preparewindowsds/thresholds.yaml`;
5. **document**: figures, report, metadata (the run is also recorded in MLflow).

## The report

| Section | P03 content |
|---|---|
| Inputs & lineage | P02 dataset and catalog; lineage RAW observations → events → windows; parent readiness (R01–R04) |
| Configuration | The parameters; OW, LT, PW, STRIDE and Tu are carried to the later phases |
| Output summary | Window geometry (Tu and minutes) and its OFP names, STRIDE, strategy, candidate / opened / removed / written windows |
| Validity checks | V01 events in the catalog · V02 windows inside the data · V03 window starts increasing · V04 no NaN events with `NAN=discard` · V05 dataset readable · V06 windows written |
| Quality indicators | Windows removed by NaN, empty OW / PW, events per OW / PW, overlap of consecutive windows, windows over interruptions, event types in PW |
| Diagnostics | D1 the window · D2 windows over time · D3 events per window · D4 event types in the prediction windows · D5 every event type: windows with it in PW and in OW (the positives of a P04 target) |
| Warnings / limitations | W01 windows removed by NaN · W02 empty OW · W03 overlap · W04 windows over interruptions |

## Files of a variant (`executions/03_preparewindowsds/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant3` |
| `03_preparewindowsds_dataset.parquet` | Windows for P04: `t0` (start, seconds since 1970), `OW_events`, `PW_events` |
| `03_preparewindowsds_report.html` | The report (self-contained) |
| `03_preparewindowsds_summary.json` | Machine-readable source of the report |
| `03_preparewindowsds_params.json` | Effective parameters (`Tu` resolved and its origin) |
| `03_preparewindowsds_metadata.json` | Traceability record |
| `figures/`, `logs/run.log` | Figures of the report; full log of the last run |

`make export3 VARIANT=v301 PARENT=v201` copies the dataset, its metadata, the P02 event catalog
and `READMEs/README_dataset.md` to `exports/03_preparewindowsds/v301/`.
