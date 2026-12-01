"""
Reference implementation of the P03 window generation, as it was before the
refactoring (scripts/03_preparewindowsds.py, commit d6d7d03): the flattening,
the geometry and the four strategy loops are copied unchanged; only the
parquet writer is replaced by a list of rows (window start t0 added to each row).
tests/test_p03_preparewindows.py checks that the vectorised implementation
produces the same windows (synchro, asynOW, withinPW; asynPW was fixed).
"""
from bisect import bisect_left

import numpy as np


def has_nan_in_range(nan_prefix, i0, i1):
    if i0 >= i1:
        return False
    return nan_prefix[i1 - 1] - (nan_prefix[i0 - 1] if i0 else 0) > 0



def old_windows(df, catalog, Tu, OW, LT, PW, window_strategy, nan_strategy):
    """Return (rows, windows_total); rows = [(t0, OW_events, PW_events), ...]."""
    nan_codes = {c for n, c in catalog.items() if n.endswith("_NaN_NaN")}
    times = df["segs"].to_numpy(dtype=np.int64, copy=False)
    events = df["events"].to_numpy()

    lengths = np.fromiter((len(e) for e in events), dtype=np.int64, count=len(events))
    offsets = np.empty(len(events) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])

    total_events = int(offsets[-1])
    events_flat = np.empty(total_events, dtype=np.int32)

    if nan_strategy == "discard":
        has_nan = np.zeros(len(events), dtype=bool)
    else:
        has_nan = None

    pos = 0
    for i, evs in enumerate(events):
        l = len(evs)
        if l:
            events_flat[pos:pos + l] = evs
            if nan_strategy == "discard":
                for ev in evs:
                    if ev in nan_codes:
                        has_nan[i] = True
                        break
            pos += l

    nan_prefix = np.cumsum(has_nan, dtype=np.int64) if nan_strategy == "discard" else None

    # -----------------------------------------------------------------
    # Geometry
    # -----------------------------------------------------------------
    OW_span = OW * Tu
    PW_start = (OW + LT) * Tu
    PW_span = PW * Tu
    total_span = PW_start + PW_span

    OW_span = OW * Tu
    PW_start = (OW + LT) * Tu
    PW_span = PW * Tu
    total_span = PW_start + PW_span

    rows = []
    windows_total = 0
    windows_written = 0

    # =================================================================
    # FAST PATH: SYNCHRO
    # =================================================================
    if window_strategy == "synchro":
        n = len(times)
        t0 = times[0]

        i_ow_0 = bisect_left(times, t0)
        i_ow_1 = bisect_left(times, t0 + OW_span)
        i_pw_0 = bisect_left(times, t0 + PW_start)
        i_pw_1 = bisect_left(times, t0 + PW_start + PW_span)

        while t0 + total_span <= times[-1]:
            windows_total += 1

            if i_ow_0 != i_ow_1 or i_pw_0 != i_pw_1:
                if nan_strategy == "discard":
                    if (
                        has_nan_in_range(nan_prefix, i_ow_0, i_ow_1)
                        or has_nan_in_range(nan_prefix, i_pw_0, i_pw_1)
                    ):
                        pass
                    else:
                        ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                        pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                        if len(ow) or len(pw):
                            rows.append((t0, ow.tolist(), pw.tolist()))
                            windows_written += 1
                else:
                    ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                    pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                    if len(ow) or len(pw):
                        rows.append((t0, ow.tolist(), pw.tolist()))
                        windows_written += 1


            t0 += Tu
            ow_start = t0
            ow_end = t0 + OW_span
            pw_start = t0 + PW_start
            pw_end = pw_start + PW_span

            while i_ow_0 < n and times[i_ow_0] < ow_start:
                i_ow_0 += 1
            while i_ow_1 < n and times[i_ow_1] < ow_end:
                i_ow_1 += 1
            while i_pw_0 < n and times[i_pw_0] < pw_start:
                i_pw_0 += 1
            while i_pw_1 < n and times[i_pw_1] < pw_end:
                i_pw_1 += 1

    # =================================================================
    # ASYNOW
    # =================================================================
    elif window_strategy == "asynOW":
        active_bins = np.unique(((times[lengths > 0] - times[0]) // Tu).astype(np.int64))

        for b in active_bins:
            t0 = times[0] + b * Tu
            if t0 + total_span > times[-1]:
                continue

            windows_total += 1

            i_ow_0 = bisect_left(times, t0)
            i_ow_1 = bisect_left(times, t0 + OW_span)
            if i_ow_0 == i_ow_1:
                continue

            i_pw_0 = bisect_left(times, t0 + PW_start)
            i_pw_1 = bisect_left(times, t0 + PW_start + PW_span)

            if nan_strategy == "discard":
                if (
                    has_nan_in_range(nan_prefix, i_ow_0, i_ow_1)
                    or has_nan_in_range(nan_prefix, i_pw_0, i_pw_1)
                ):
                    continue

            ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
            pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
            if len(ow) or len(pw):
                rows.append((t0, ow.tolist(), pw.tolist()))
                windows_written += 1


    # =================================================================
    # WITHINPW
    # =================================================================
    elif window_strategy == "withinPW":
        n = len(times)
        t0 = times[0]

        i_ow_0 = bisect_left(times, t0)
        i_ow_1 = bisect_left(times, t0 + OW_span)
        i_pw_0 = bisect_left(times, t0 + PW_start)
        i_pw_1 = bisect_left(times, t0 + PW_start + PW_span)

        while t0 + total_span <= times[-1]:
            windows_total += 1

            # withinPW rule: PW must have at least one REAL event
            if i_pw_0 != i_pw_1:
                if nan_strategy == "discard":
                    if (
                        has_nan_in_range(nan_prefix, i_ow_0, i_ow_1)
                        or has_nan_in_range(nan_prefix, i_pw_0, i_pw_1)
                    ):
                        pass
                    else:
                        ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                        pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                        if len(pw):
                            rows.append((t0, ow.tolist(), pw.tolist()))
                            windows_written += 1
                else:
                    ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                    pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                    if len(pw):
                        rows.append((t0, ow.tolist(), pw.tolist()))
                        windows_written += 1


            t0 += Tu
            ow_start = t0
            ow_end = t0 + OW_span
            pw_start = t0 + PW_start
            pw_end = pw_start + PW_span

            while i_ow_0 < n and times[i_ow_0] < ow_start:
                i_ow_0 += 1
            while i_ow_1 < n and times[i_ow_1] < ow_end:
                i_ow_1 += 1
            while i_pw_0 < n and times[i_pw_0] < pw_start:
                i_pw_0 += 1
            while i_pw_1 < n and times[i_pw_1] < pw_end:
                i_pw_1 += 1

    # =================================================================
    # ASYNPW
    # =================================================================
    elif window_strategy == "asynPW":
        n = len(times)
        t0 = times[0]

        i_ow_0 = bisect_left(times, t0)
        i_ow_1 = bisect_left(times, t0 + OW_span)
        i_pw_0 = bisect_left(times, t0 + PW_start)
        i_pw_1 = bisect_left(times, t0 + PW_start + PW_span)
        i_pw_start1 = bisect_left(times, t0 + PW_start + Tu)

        while t0 + total_span <= times[-1]:
            windows_total += 1

            # asynPW rule: an event at the start of PW (first Tu)
            if i_pw_0 != i_pw_start1:
                if nan_strategy == "discard":
                    if (
                        has_nan_in_range(nan_prefix, i_ow_0, i_ow_1)
                        or has_nan_in_range(nan_prefix, i_pw_0, i_pw_1)
                    ):
                        pass
                    else:
                        ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                        pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                        if len(ow) or len(pw):
                            rows.append((t0, ow.tolist(), pw.tolist()))
                            windows_written += 1
                else:
                    ow = events_flat[offsets[i_ow_0]:offsets[i_ow_1]]
                    pw = events_flat[offsets[i_pw_0]:offsets[i_pw_1]]
                    if len(ow) or len(pw):
                        rows.append((t0, ow.tolist(), pw.tolist()))
                        windows_written += 1


            t0 += Tu
            ow_start = t0
            ow_end = t0 + OW_span
            pw_start = t0 + PW_start
            pw_end = pw_start + PW_span

            while i_ow_0 < n and times[i_ow_0] < ow_start:
                i_ow_0 += 1
            while i_ow_1 < n and times[i_ow_1] < ow_end:
                i_ow_1 += 1
            while i_pw_0 < n and times[i_pw_0] < pw_start:
                i_pw_0 += 1
            while i_pw_1 < n and times[i_pw_1] < pw_end:
                i_pw_1 += 1
            while i_pw_start1 < n and times[i_pw_start1] < pw_start + Tu:
                i_pw_start1 += 1


    else:
        raise ValueError(f"Estrategia desconocida: {window_strategy}")

    return rows, windows_total
