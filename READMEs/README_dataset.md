# P03 windows dataset (export)

This dataset is the output of P03 (Prepare windows), exported with
`make export3 VARIANT=v3NN PARENT=v2NN` into `exports/03_preparewindowsds/<variant>/`
together with its metadata and the P02 event catalog. It can be used without
knowing the code of the project.

---

## What each row is

Each row is one window:

    | OW: observation window | LT: lead time | PW: prediction window |
    t0

- `t0`: start of the window, in seconds since 1970-01-01.
- `OW_events`: events observed in the observation window (the past).
- `PW_events`: events observed in the prediction window (the future to predict).

The lengths of OW, LT and PW, the sampling interval Tu and the step between
windows (STRIDE) are in `03_preparewindowsds_metadata.json`.

---

## Schema

| Column    | Type       | Meaning |
|-----------|------------|---------|
| t0        | int64      | Window start (seconds since 1970-01-01) |
| OW_events | list[int32] | Event ids in the observation window |
| PW_events | list[int32] | Event ids in the prediction window |

---

## Event ids

Each integer is a discrete event type. The name of every id (variable, bands,
transition or level) is in the P02 event catalog, exported as
`02_prepareeventsds_event_catalog.json`
(source: `executions/02_prepareeventsds/<variant>/02_prepareeventsds_event_catalog.json`).

---

## Recommended use

- Build representations from `OW_events`.
- Predict the occurrence of events in `PW_events`.
- Justify the modelling decisions.
- Consecutive windows overlap when STRIDE is smaller than OW: use `t0` to split
  the data in time (training before test), never at random.

The dataset must not be modified.

---

## Validation

A correct dataset:

- has exactly the columns `t0`, `OW_events`, `PW_events`;
- `t0` is increasing, without repetitions;
- both event columns contain lists of integers that exist in the event catalog.
