# P05 — Modeling

**CRISP-DM: Modeling + Evaluation.** P05 trains a classifier that predicts the label of a P04
variant (will a target event occur in the prediction window?) from the events of the observation
window, and evaluates it on data it has never seen. The report is the **Stage Report** of the model:
how the data was split, what was tried, what was selected, and how it performs on test compared
with trivial classifiers.

All commands run inside the container (`docker compose run --rm mlops`, see
`READMEs/README-setup.md`).

## Workflow

```bash
make variant5 VARIANT=v501 PARENT=v401 MODEL_FAMILY=dense_bow \
  IMBALANCE_STRATEGY=rare_events IMBALANCE_MAX_MAJ=20000
make script5-run VARIANT=v501
make script5-check-results VARIANT=v501
make publish5 VARIANT=v501          # optional: version the variant and its model (local DVC + git)
```

Then open `executions/05_modeling/v501/05_modeling_report.html`.
`make help5` shows every P05 command. Each run is also recorded in MLflow (parameters, metrics,
report and model).

## How the data is used

1. **Split in time.** The windows are cut in blocks of 7 days. Whole blocks go to training (70 %),
   validation (15 %) or test (15 %), chosen at random with a fixed seed; blocks with positive
   windows and blocks without them are distributed separately, so that every partition gets
   positives when there are at least three positive blocks. Windows closer than OW+LT+PW to a block
   border are not used, so near-identical neighbouring windows never fall on both sides.
2. **Imbalance** (training partition only; validation and test keep the real share of positives):
   `none`, `auto` (positive windows weighted by negatives/positives) or `rare_events` (all
   positives and at most `IMBALANCE_MAX_MAJ` negatives).
3. **Inputs.** `dense_bow`: how many times each event occurs in the OW (order ignored).
   `sequence_embedding`, `cnn1d`: the last events of the OW in order. The vocabulary and the length
   are learned from the training partition only.
4. **Trials.** `TRIALS` hyperparameter combinations drawn from the search space; each is trained
   for `EPOCHS` epochs. The one with the highest **PR-AUC on validation** is selected (PR-AUC does
   not reward a model that says "positive" to everything).
5. **Threshold.** The decision threshold is the one with the best **F1 on validation**.
6. **Test** is used once, at the end, with that model and that threshold.
7. **Evaluation by incident (OFP).** Besides the metrics per window, the model is evaluated as a
   warning service: an **incident** (the occurrences of the target events closer than `EPISODE_GAP`: one failure) is
   **anticipated** if at least one of its windows is predicted positive (a warning LT before the
   event, falling in PW); an **alarm** is a run of consecutive windows predicted positive (less than PW
   apart), and it is **false** if none of its windows is positive. The report gives the incident
   recall and the false alarms per day, divided by the days that the evaluated windows cover:
   one step per synchro window (no window, no prediction) and up to OW per asynOW window (no
   window, no new event), so that both strategies can be compared.

## Parameters (`make variant5`)

| Variable | Parameter | Meaning |
|---|---|---|
| `VARIANT` | — | Name of the variant (e.g. `v501`). Required. |
| `PARENT` | `parent_variant` | The P04 variant. It must have run, completed and passed its validity checks. Required. |
| `MODEL_FAMILY` | `model_family` | `dense_bow`, `sequence_embedding` or `cnn1d`. Required. |
| `IMBALANCE_STRATEGY` | `imbalance_strategy` | `none` (default), `auto` or `rare_events`. |
| `IMBALANCE_MAX_MAJ` | `imbalance_max_majority` | With `rare_events`: maximum negative training windows (required then). |
| `EPOCHS` | `epochs` | Training epochs of every trial (default 3). |
| `TRIALS` | `max_trials` | Hyperparameter combinations tried (default 3). |
| `EPISODE_GAP` | `episode_gap` | Incident separation, whole number of Tu (default 2160 = 6 h with Tu = 10 s): occurrences of the target events closer than this are the same incident (one failure). Used only to evaluate by incident; a property of the managed system, estimated by its domain experts. |

**Fixed for the course** (shown as such in the report; `make variant5` refuses to change them): the
seed, the split 70/15/15 in 7-day blocks, the selection by validation PR-AUC, the threshold with the
best validation F1, the search space.

Time: with `rare_events` (about 30,000 training windows) a run takes well under a minute; with
`none` or `auto` every epoch of every trial uses about 2 million windows (about one minute each).

## The report

| Section | P05 content |
|---|---|
| Header | **Prediction**: the `PREDICTION_NAME` of P04 |
| Inputs & lineage | P04 dataset; lineage down to the RAW data; readiness (R01 occurrences and incidents of the target, R02 conflicting OW of P04) |
| Output summary | Model family and id, selected trial, imbalance, windows of each partition, EPISODE_GAP and incidents of the target |
| Validity checks | V01 training with both classes · V02 validation with positives · V03 test with positives · V04 no block shared · V05 saved model reproduces the scores · V06 preprocessing complete · V07 positives belong to incidents |
| Quality indicators | Test PR-AUC, chance and their ratio; threshold; test precision, recall, F1; incidents in test, anticipated (number and share) and false alarms per day (ROC-AUC and validation: D4) |
| Diagnostics | D1 split in time blocks · D2 partitions · D3 trials · D4 **test results and baselines** (always negative, random) · D5 **evaluation by incident** · D6 precision–recall curves · D7 scores on test |
| Warnings / limitations | W01 fewer than 5 incidents in test · W02 validation/test gap · W03 barely better than chance |

A model is only useful if it clearly beats the baselines of D4. If it does not, look back at the
evidence of P04 (days with positives, conflicting OW): the problem may need another definition
(bands in P02, windows in P03, target in P04) rather than another model.

## Files of a variant (`executions/05_modeling/<VARIANT>/`)

| File | Content |
|---|---|
| `params.yaml` | Parameters, created by `make variant5` |
| `models/<model id>/model.keras` | The selected model |
| `models/<model id>/preprocessing.json` | Everything needed to use it: family, vocabulary, length, threshold, target events, temporal regime, bands, lineage (read by P06 and P07) |
| `05_modeling_splits.parquet` | Partition of every window (`t0`, `label`, `partition`: 0 train, 1 validation, 2 test, −1 not used) |
| `05_modeling_report.html` | The report (self-contained) |
| `05_modeling_summary.json` | Machine-readable source of the report |
| `05_modeling_params.json` | Effective parameters (+ selected trial, hyperparameters, threshold) |
| `05_modeling_metadata.json` | Traceability record |
| `figures/`, `logs/run.log` | Figures of the report; full log of the last run |
