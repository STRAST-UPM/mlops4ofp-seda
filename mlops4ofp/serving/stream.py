"""
The streaming prediction service of P07, independent of any network layer.

StreamService receives the raw measurements of the managed system, one row per
Tu (or several rows at a time), as the sensors would send them, and does online
what P01-P03 did offline:

    raw row ─► cleaning (P01) ─► band of every value and events (P02)
            ─► observation window OW of the last OW·Tu (P03)
            ─► the N models of the P06 package ─► named predictions

Every time an observation window is complete (the window starting at t0 is
complete when a row at or after t0 + OW·Tu arrives), the models are run on it
and the service answers, for each model: prediction name, score and alarm
(score >= the threshold chosen in P05). Windows start every STRIDE·Tu on the
same grid as P03, so the deployed service and the offline phases can be
compared window by window.

The Flask application (app.py) is a thin layer over this class; P07 can also
call it directly in memory (TRANSPORT=memory), with exactly the same results.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from mlops4ofp.tools.events import NAN_BAND, band_index, generate_events
from mlops4ofp.tools.features import Preprocessing

PREDICT_BATCH = 4096


class PackageError(Exception):
    """The package is incomplete or has been modified (fingerprints do not match)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_package(pkg: Path) -> list:
    """Files of the package whose sha256 fingerprint does not match the manifest (empty if intact)."""
    manifest = json.loads((pkg / "manifest.json").read_text())
    if "pipeline" not in manifest:
        return ["pipeline.json (the package was made by an older P06: run P06 again)"]
    files = [manifest["pipeline"]] + [f for m in manifest["models"] for f in m["files"].values()]
    return [f["path"] for f in files if not (pkg / f["path"]).is_file() or _sha256(pkg / f["path"]) != f["sha256"]]


class StreamService:
    """Online cleaning, events, windows and predictions for one stream of measurements."""

    def __init__(self, package_dir, verify: bool = True):
        import keras  # loaded here: importing it is slow and only the service needs it

        self.pkg = Path(package_dir)
        if verify:
            bad = verify_package(self.pkg)
            if bad:
                raise PackageError(f"Package files missing or modified: {', '.join(bad)}")
        self.manifest = json.loads((self.pkg / "manifest.json").read_text())
        p = json.loads((self.pkg / "pipeline.json").read_text())
        self.pipeline = p
        self.variables = p["raw"]["variables"]
        self.time_column = p["raw"]["time_column"]
        self.cleaning = p["cleaning"]
        ev, w = p["events"], p["windows"]
        self.bands = {c: {"cuts": np.array(b["cuts"]), "labels": b["labels"]} for c, b in ev["bands"].items()}
        self.catalog = ev["catalog"]
        self.event_names = {v: k for k, v in self.catalog.items()}
        self.strategy, self.nan_handling, self.events_tu = ev["event_strategy"], ev["nan_handling"], float(ev["Tu"])
        self.tu, self.ow, self.stride = float(w["Tu"]), int(w["OW"]), int(w["stride"])
        self.ow_span, self.step, self.origin = self.ow * self.tu, int(w["stride"]) * self.tu, int(w["t0_origin"])
        # the models of the package
        self.models = []
        for m in self.manifest["models"]:
            prep_json = json.loads((self.pkg / m["files"]["preprocessing"]["path"]).read_text())
            self.models.append({
                "model_id": m["model_id"], "p05_variant": m["p05_variant"], "prediction_name": m["prediction_name"],
                "threshold": float(m["threshold"]),
                "prep": Preprocessing(prep_json["family"], prep_json["vocabulary"], prep_json["max_len"]),
                "model": keras.models.load_model(self.pkg / m["files"]["model"]["path"]),
            })
        self.reset()

    # ------------------------------------------------------------
    # state
    # ------------------------------------------------------------
    def reset(self) -> None:
        """Forget the stream (a new replay starts)."""
        self.last_time = None          # time of the last accepted row
        self.last_k = None             # band of every variable in the last accepted row
        self.next_t0 = None            # start of the next window to emit
        self.buf_t = np.zeros(0, np.int64)                  # rows still needed by a future window
        self.buf_off = np.zeros(1, np.int64)                # their events: buf_vals[buf_off[i]:buf_off[i+1]]
        self.buf_vals = np.zeros(0, np.int64)
        self.buf_nan = np.zeros(0, bool)
        self.counts = {"rows": 0, "rejected": 0, "windows": 0}

    def describe(self) -> dict:
        return {"models": [{k: m[k] for k in ("model_id", "p05_variant", "prediction_name", "threshold")}
                           for m in self.models],
                "variables": self.variables, "time_column": self.time_column,
                "regime": {k: self.pipeline["windows"][k] for k in ("Tu", "OW", "LT", "PW", "stride")},
                "lineage": self.pipeline["lineage"], "counts": self.counts}

    # ------------------------------------------------------------
    # input
    # ------------------------------------------------------------
    def parse_csv(self, text: str):
        """Rows 'time,value1,...,valueN' (variables in the order of describe()); a header line is skipped."""
        times, values = [], []
        for line in text.strip().splitlines():
            parts = line.strip().split(",")
            if not parts[0] or parts[0] == self.time_column:
                continue
            if len(parts) != len(self.variables) + 1:
                raise ValueError(f"A row must have the time and {len(self.variables)} values; got {len(parts)} fields: {line[:80]}")
            times.append(parts[0])
            values.append([float(x) if x.strip() not in ("", "nan", "NaN") else np.nan for x in parts[1:]])
        return times, np.array(values, dtype=float).reshape(-1, len(self.variables))

    def to_seconds(self, times) -> np.ndarray:
        """Times as seconds since 1970 (numbers are taken as such; text as a date and time without zone)."""
        try:
            return np.array([int(float(t)) for t in times], dtype=np.int64)
        except ValueError:
            return (np.array(times, dtype="datetime64[s]") - np.datetime64(0, "s")).astype(np.int64)

    # ------------------------------------------------------------
    # processing
    # ------------------------------------------------------------
    def process(self, times, values: np.ndarray, detail: bool = False) -> dict:
        """
        Accept new rows (in time order) and return the predictions of every window
        completed by them. `detail` adds the event ids of each OW (for verification).
        """
        segs = self.to_seconds(times)
        values = np.asarray(values, dtype=float)
        # rows must arrive in time order, without repetitions
        keep = np.ones(segs.size, bool)
        last = self.last_time
        for i, t in enumerate(segs):
            if last is not None and t <= last:
                keep[i] = False
            else:
                last = t
        self.counts["rejected"] += int((~keep).sum())
        segs, values = segs[keep], values[keep]

        # P01 cleaning
        if self.cleaning["cleaning_strategy"] in ("basic", "full") and self.cleaning["nan_values"]:
            values[np.isin(values, self.cleaning["nan_values"])] = np.nan
        if self.cleaning["cleaning_strategy"] == "full":
            for col, bad in (self.cleaning["error_values_by_column"] or {}).items():
                if col in self.variables:
                    j = self.variables.index(col)
                    values[np.isin(values[:, j], bad if isinstance(bad, list) else [bad]), j] = np.nan
            all_missing = np.isnan(values).all(axis=1)
            segs, values = segs[~all_missing], values[~all_missing]
        if segs.size == 0:
            return {"accepted_rows": 0, "rejected_rows": int((~keep).sum()), "windows": []}

        # P02 events, continuing from the last row of the previous call
        k = np.vstack([band_index(values[:, j], self.bands[c]["cuts"], len(self.bands[c]["labels"]))
                       for j, c in enumerate(self.variables)])
        first_call = self.last_time is None
        if not first_call:  # prepend the previous row, so transitions across calls are found
            segs_x = np.concatenate([[self.last_time], segs])
            k_x = np.hstack([self.last_k[:, None], k])
        else:
            segs_x, k_x = segs, k
        offsets, ids, _, _ = generate_events(segs_x, k_x, self.variables, self.bands, self.catalog,
                                             self.strategy, self.nan_handling, self.events_tu)
        if not first_call:  # drop the events of the prepended row
            ids = ids[offsets[1]:]
            offsets = offsets[1:] - offsets[1]
        # rows with a NaN event (only with nan_handling = keep, as in P03)
        row_nan = (k == NAN_BAND).any(axis=0) if self.nan_handling == "keep" else np.zeros(segs.size, bool)
        self.last_time, self.last_k = int(segs[-1]), k[:, -1].copy()
        self.counts["rows"] += int(segs.size)

        # append to the buffer of rows
        self.buf_t = np.concatenate([self.buf_t, segs])
        self.buf_vals = np.concatenate([self.buf_vals, ids.astype(np.int64)])
        self.buf_off = np.concatenate([self.buf_off, self.buf_off[-1] + offsets[1:]])
        self.buf_nan = np.concatenate([self.buf_nan, row_nan])
        if self.next_t0 is None:  # first window: the first grid point after the first row (all its rows are known)
            n = int(np.floor((self.buf_t[0] - self.origin) / self.step)) + 1
            self.next_t0 = self.origin + n * self.step

        # P03 windows completed by these rows (window t0 is complete when a row at or after t0 + OW·Tu arrived)
        t_last = self.buf_t[-1]
        n_new = int(np.floor((t_last - self.ow_span - self.next_t0) / self.step)) + 1 if t_last >= self.next_t0 + self.ow_span else 0
        starts = self.next_t0 + np.arange(n_new) * self.step
        i0 = np.searchsorted(self.buf_t, starts, side="left")
        i1 = np.searchsorted(self.buf_t, starts + self.ow_span, side="left")
        a, z = self.buf_off[i0], self.buf_off[i1]
        lens = z - a
        w_off = np.concatenate([[0], np.cumsum(lens)])
        w_vals = self.buf_vals[np.repeat(a - w_off[:-1], lens) + np.arange(w_off[-1])] if n_new else np.zeros(0, np.int64)
        nan_prefix = np.concatenate([[0], np.cumsum(self.buf_nan)])
        ow_nan = (nan_prefix[i1] - nan_prefix[i0]) > 0
        if n_new:
            self.next_t0 = self.next_t0 + n_new * self.step
        # forget the rows no future window needs
        drop = int(np.searchsorted(self.buf_t, self.next_t0, side="left"))
        if drop:
            self.buf_t, self.buf_nan = self.buf_t[drop:], self.buf_nan[drop:]
            self.buf_vals = self.buf_vals[self.buf_off[drop]:]
            self.buf_off = self.buf_off[drop:] - self.buf_off[drop]

        # the N models on the completed windows
        scores = []
        for m in self.models:
            sc = np.zeros(n_new)
            for b0 in range(0, n_new, PREDICT_BATCH):
                rows = np.arange(b0, min(b0 + PREDICT_BATCH, n_new))
                x = m["prep"].transform(w_off, w_vals, rows)
                sc[rows] = np.asarray(m["model"](x, training=False)).ravel()
            scores.append(sc)
        self.counts["windows"] += n_new

        windows = []
        for i in range(n_new):
            t0 = int(starts[i])
            w = {"t0": t0, "time": str(np.datetime64(int(t0 + self.ow_span), "s")),
                 "ow_events": int(lens[i]), "ow_has_nan": bool(ow_nan[i]),
                 "predictions": [{"model": m["model_id"], "prediction_name": m["prediction_name"],
                                  "score": round(float(scores[j][i]), 6), "alarm": bool(scores[j][i] >= m["threshold"])}
                                 for j, m in enumerate(self.models)]}
            if detail:
                w["ow_event_ids"] = w_vals[w_off[i]:w_off[i + 1]].tolist()
            windows.append(w)
        return {"accepted_rows": int(segs.size), "rejected_rows": int((~keep).sum()), "windows": windows}

    def process_csv(self, text: str, detail: bool = False) -> dict:
        times, values = self.parse_csv(text)
        return self.process(times, values, detail)
