"""
Events of the observations: the band of every value and the transition, level
and NaN events of P02.

Shared by P02 (the events dataset) and P07 (the streaming service, which turns
the measurements it receives into the same events), so that both produce
exactly the same events.
"""
import numpy as np

NAN_BAND, OUT_OF_RANGE = -1, -2   # band index of a missing value / of a value outside [min, max]


def band_index(values: np.ndarray, cuts: np.ndarray, n_bands: int) -> np.ndarray:
    """Band of every value (0 … n_bands-1); NAN_BAND if missing, OUT_OF_RANGE outside [min, max]."""
    idx = np.clip(np.searchsorted(cuts, values, side="right") - 1, 0, n_bands - 1).astype(np.int16)
    idx[(values < cuts[0]) | (values > cuts[-1])] = OUT_OF_RANGE
    idx[np.isnan(values)] = NAN_BAND
    return idx


def generate_events(segs, k, variables, bands, catalog, strategy, nan_handling, tu):
    """
    Events of every observation, computed column by column with numpy.
    k[j] is the band index of variable j at every observation.
    Within an observation the events keep the order variable by variable, and for
    each variable: transition, level, NaN.
    Returns the list column as (offsets, ids) and the rows/variable of each event.
    """
    n = len(segs)
    consecutive = np.zeros(n, dtype=bool)
    consecutive[1:] = np.diff(segs) == tu
    rows, keys, ids = [], [], []
    for j, col in enumerate(variables):
        kj, labels = k[j], bands[col]["labels"]
        if strategy in ("transitions", "both"):
            trans_id = np.array([[catalog.get(f"{col}_{a}-to-{b}", 0) for b in labels] for a in labels], dtype=np.int64)
            r = np.flatnonzero((kj[1:] >= 0) & (kj[:-1] >= 0) & (kj[1:] != kj[:-1]) & consecutive[1:]) + 1
            rows.append(r); keys.append(np.full(r.size, 3 * j)); ids.append(trans_id[kj[r - 1], kj[r]])
        if strategy in ("levels", "both"):
            level_id = np.array([catalog.get(f"{col}_{a}", 0) for a in labels], dtype=np.int64)
            r = np.flatnonzero(kj >= 0)
            rows.append(r); keys.append(np.full(r.size, 3 * j + 1)); ids.append(level_id[kj[r]])
        if nan_handling == "keep":
            r = np.flatnonzero(kj == NAN_BAND)
            rows.append(r); keys.append(np.full(r.size, 3 * j + 2)); ids.append(np.full(r.size, catalog[f"{col}_NaN_NaN"], dtype=np.int64))
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    keys = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    order = np.lexsort((keys, rows))
    rows, keys, ids = rows[order], keys[order], ids[order]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int32)
    return offsets, ids, rows, keys // 3
