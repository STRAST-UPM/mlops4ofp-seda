"""
Reference implementation of the P02 event generation, as it was before the
refactoring (scripts/02_prepareeventsds.py, commit d6a7299), kept unchanged
except for debug prints. tests/test_p02_prepareevents.py checks that the
vectorised implementation produces exactly the same events.
"""
import numpy as np
import pandas as pd


def compute_cuts_and_labels(minmax_stats, pct_thresholds):
    pct_list = [0.0] + pct_thresholds + [100.0]
    out = {}

    for col, mm in minmax_stats.items():
        mn, mx = mm["min"], mm["max"]
        r = mx - mn

        if r == 0:
            cuts = np.array([mn, mx])
            labels = ["0_100"]
        else:
            cuts = np.array([mn + p / 100 * r for p in pct_list])
            labels = [
                f"{int(pct_list[i])}_{int(pct_list[i + 1])}"
                for i in range(len(pct_list) - 1)
            ]

        out[col] = {"cuts": cuts, "labels": labels}

    return out


def build_event_catalog(bands, event_strategy, nan_handling):
    """
    Returns:
      { event_name → event_id }
    """
    event_to_id = {}
    next_id = 1

    strat = event_strategy.lower()
    nan_keep = (nan_handling.lower() == "keep")

    for col, info in bands.items():
        labels = info["labels"]

        # Transition events (band → band only)
        if strat in ("transitions", "both"):
            for a in labels:
                for b in labels:
                    if a != b:
                        event_to_id[f"{col}_{a}-to-{b}"] = next_id
                        next_id += 1

        # Level events (band)
        if strat in ("levels", "both"):
            for a in labels:
                event_to_id[f"{col}_{a}"] = next_id
                next_id += 1

        # NaN level event (whatever the strategy)
        if nan_keep:
            event_to_id[f"{col}_NaN_NaN"] = next_id
            next_id += 1

    return event_to_id


def assign_bands_to_column(values, cuts, labels):
    is_nan = np.isnan(values)
    kind = np.where(is_nan, "NaN", "band")

    idx = np.searchsorted(cuts, values, side="right") - 1
    idx = np.clip(idx, 0, len(labels) - 1)

    labels_arr = np.array(labels, dtype=object)
    assigned_labels = labels_arr[idx]

    assigned_labels[is_nan] = None
    kind[(values < cuts[0]) | (values > cuts[-1])] = "none"
    assigned_labels[(values < cuts[0]) | (values > cuts[-1])] = None

    return kind, assigned_labels


def fast_generate_events(
    df,
    epoch_col,
    measure_cols,
    bands,
    event_to_id,
    event_strategy,
    nan_handling,
    Tu,
):
    N = len(df)
    epochs = df[epoch_col].values.astype(np.int64)

    is_consecutive = np.zeros(N, dtype=bool)
    is_consecutive[1:] = (np.diff(epochs) == Tu)

    strat = event_strategy.lower()
    nan_keep = nan_handling.lower() == "keep"

    events_column = [[] for _ in range(N)]

    prev_kind = {col: None for col in measure_cols}
    prev_label = {col: None for col in measure_cols}

    col_kind = {}
    col_label = {}


    for col in measure_cols:
        vals = df[col].values
        cuts = bands[col]["cuts"]
        labels = bands[col]["labels"]

        k_arr, lbl_arr = assign_bands_to_column(vals, cuts, labels)
        col_kind[col] = k_arr
        col_label[col] = lbl_arr

    for i in range(N):
        row_events = []

        for col in measure_cols:
            curr_k = col_kind[col][i]
            curr_lbl = col_label[col][i]

            # Transiciones
            if i > 0 and is_consecutive[i] and strat in ("transitions", "both"):
                pk = prev_kind[col]
                pl = prev_label[col]

                if pk == "band" and curr_k == "band" and pl != curr_lbl:
                    ev = event_to_id.get(f"{col}_{pl}-to-{curr_lbl}")
                    if ev:
                        row_events.append(ev)

            # NIVELES
            if curr_k == "band" and strat in ("levels", "both"):
                ev = event_to_id.get(f"{col}_{curr_lbl}")
                if ev:
                    row_events.append(ev)

            elif curr_k == "NaN" and nan_keep:
                ev = event_to_id.get(f"{col}_NaN_NaN")
                if ev:
                    row_events.append(ev)

            prev_kind[col] = curr_k
            prev_label[col] = curr_lbl

        events_column[i] = row_events

    df_events = pd.DataFrame(
        {
            epoch_col: df[epoch_col].values,
            "events": events_column,
        }
    )

    return df_events
