# P07 — Deploy-run

**CRISP-DM: Deployment (serving and validation).** P07 deploys the P06 package as a **prediction
service** and checks it with the raw measurements, as the sensors of the microgrid would send
them. The question of the phase: *does the packaged prediction service reproduce the behaviour
observed during model evaluation?*

```
replay client ── rows "time,value1,…" (one per Tu, at TU_REAL seconds per Tu) ──►
Flask service:  cleaning (P01) → events (P02) → observation windows (P03) → the N models
◄── named predictions (prediction name, score, alarm) ── saved with every request in a log
```

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant7 VARIANT=v701 PARENT=v601
make script7-run VARIANT=v701          # starts the service, replays, stops it, writes the report
make script7-check-results VARIANT=v701
```

Then open `executions/07_deployrun/v701/07_deployrun_report.html`.
`make help7` shows every P07 command.

## Parameters (`make variant7`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v701`). Required. |
| `PARENT` | `parent_variant` | The P06 variant whose package is deployed. Required. |
| `PERIOD` | `period` | Measurements replayed: `test_incidents` (default: the test blocks of P05 that contain incidents), `test` (all the test blocks), `all` (the whole dataset: use it with `TRANSPORT=memory TU_REAL=0 CHUNK=1440`) or `range` (with `FROM` and `TO`, e.g. `FROM=2022-08-01 TO=2022-08-08`). |
| `CHUNK` | `chunk` | Rows sent in each request; 1 (default) is a real sensor stream. |
| `TU_REAL` | `tu_real` | Real seconds per Tu (time scale). Default 0.01: one week of data in about 10 minutes; 0: as fast as possible. |
| `TRANSPORT` | `transport` | `http` (default: requests over the network, as a real client) or `memory` (the same service called directly: same predictions, much faster). |

## The service

`mlops4ofp/serving/`: `stream.py` does the work (independent of the network), `app.py` is the
Flask layer:

| Endpoint | |
|---|---|
| `GET /health` | The service is up and the models are loaded |
| `GET /models` | Models, prediction names, expected variables, temporal regime |
| `POST /predict` | Raw rows as CSV text (`time,value1,…,value17`, one or more lines). Answer: the windows completed by these rows and, for each, the prediction of every model: `prediction_name`, `score`, `alarm`. `?detail=1` adds the event ids of each observation window |
| `POST /reset` | Forget the stream (before a new replay) |

The service checks the sha256 fingerprints of the package before starting. A window starting at
`t0` is complete, and predicted, when a row at or after `t0 + OW·Tu` arrives.

## Demo with curl (from the computer)

1. Open the container **with published ports** and start the service:

   ```bash
   docker compose run --rm --service-ports mlops
   make serve7 VARIANT=v701             # http://localhost:8000
   ```

2. On the computer (another terminal, in the project folder):

   ```bash
   curl http://localhost:8000/models
   scripts/stream_with_curl.sh executions/07_deployrun/v701/07_deployrun_replay_rows.csv \
     http://localhost:8000 0.01 replay_log.jsonl
   ```

   The rows file is written by `make script7-run` (the replayed period); any slice of
   `data/raw.csv` works too. Every request and its response are saved in `replay_log.jsonl`.

3. Evaluate the curl replay (inside the container): `make evaluate7 VARIANT=v701 LOG=replay_log.jsonl`.

## Time

Measured on a Mac (Docker): one row per request costs about 1.5 ms in memory and about 0.6 ms more
over HTTP. With `TU_REAL=0.01` the pace of the stream dominates: one week (about 60,000 rows) takes
about 10 minutes. To replay much more data, use `CHUNK` (e.g. 60 rows per request) and/or
`TU_REAL=0`.

## The report

| Section | P07 content |
|---|---|
| Header | **Prediction**: the prediction names served |
| Inputs & lineage | Package manifest, raw measurements; readiness: offline results of each model |
| Output summary | Models served, replayed periods, test windows compared per model (source of the predictions: Details A1; fingerprints: A4) |
| Validity checks | V01 package intact · V02 every model loaded · V03 every request answered · V04 the service rebuilt **the same windows** as P03/P04 · V05 **the same scores** as the offline model · V06 every test window of the period predicted |
| Quality indicators | Requests, failures, rows, windows, latency, rows per second, duration, test windows with a different decision |
| Diagnostics | D1 **P05 (offline) vs P07 (deployed)**, one row per model: test windows and incidents, anticipated, false alarms per day and PR-AUC as offline / deployed, windows with a different decision · D2 predictions over time per model · D3 sample of requests and responses · D4 latency |
| Warnings / limitations | W01 latency p95 above 200 ms · W02 a test window gets a different decision from the service than from the offline model · W03 fewer than 5 incidents in the replayed period |

## Files of a variant (`executions/07_deployrun/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant7` |
| `07_deployrun_replay_rows.csv` | The raw rows replayed (input for the curl demo) |
| `07_deployrun_replay_log.jsonl.gz` | Every request (rows sent, latency, status) and its response |
| `07_deployrun_predictions.parquet` | Every prediction: `t0`, model, score, alarm |
| `07_deployrun_report.html` | The report (self-contained) |
| `07_deployrun_summary.json`, `_params.json`, `_metadata.json` | Source of the report, effective parameters, traceability record |
| `figures/`, `logs/run.log` | Figures of the report; full log of the last run |
