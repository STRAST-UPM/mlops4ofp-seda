#!/usr/bin/env python3
"""
P01 — Explore (CRISP-DM: Data Understanding)

Reads the RAW microgrid measurements, applies the configured cleaning and
describes the data. Its report is the *Stage Report* of the RAW data: what the
data are, their time coverage and sampling interval, their missing and
invalid values, and their limitations. P01 gives no warnings or verdicts:
data understanding is open, the conclusions are yours.

Usage (inside the container):
    make variant1 VARIANT=v101 RAW=data/raw.csv CLEANING_STRATEGY=full \
         ERROR_VALUES='{"Outlet_Temperature": [-52.5]}'      # see make help1
    make script1-run VARIANT=v101

Outputs in executions/01_explore/<variant>/:
    01_explore_dataset.parquet   numeric dataset for P02: column `segs` (seconds since
                                 1970-01-01, sorted) + one column per variable
    01_explore_report.html       Stage Report, from 01_explore_summary.json
    01_explore_params.json       effective parameters (params.yaml + derived, e.g. Tu)
    01_explore_metadata.json     traceability record (P02 reads Tu from it)
    figures/                     figures of the report
    logs/run.log                 full log of the run

The code follows the five steps of every phase:
    1 load → 2 check (requirements) → 3 execute → 4 assess (validity, indicators)
    → 5 document (evidence). The common parts (variant folder, log, errors,
    summary and report writing, MLflow) are done by run_context.run_phase().
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to files, no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# Make the project importable when run as `python scripts/01_explore.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlops4ofp.tools import report as R  # noqa: E402
from mlops4ofp.tools.checks import RequirementsError, require_file, validity  # noqa: E402
from mlops4ofp.tools.params_manager import validate_params  # noqa: E402
from mlops4ofp.tools.run_context import run_phase  # noqa: E402
from mlops4ofp.tools.traceability import validate_metadata_file, write_metadata  # noqa: E402

PHASE = "01_explore"
TIME_COLUMN = "segs"  # seconds since 1970-01-01, the time axis of every later phase
TIME_NAME_HINTS = ("timestamp", "time", "date", "fecha")
MAX_GAPS_SHOWN = 10


# ============================================================
# HELPERS (data)
# ============================================================

def read_raw(path: Path) -> pd.DataFrame:
    """Read the RAW file: CSV (also compressed, e.g. .csv.gz) or parquet."""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def find_time_column(df: pd.DataFrame) -> str | None:
    """The time column: 'Timestamp', 'segs', or the first column whose name suggests time."""
    for name in ("Timestamp", TIME_COLUMN):
        if name in df.columns:
            return name
    for col in df.columns:
        if any(h in str(col).lower() for h in TIME_NAME_HINTS):
            return col
    return None


def build_time_axis(df: pd.DataFrame, time_col: str) -> tuple[pd.DataFrame, int]:
    """
    Replace the time column by `segs` (integer seconds since 1970-01-01) and
    sort by it. Rows whose timestamp cannot be interpreted are removed.
    Returns the data and the number of removed rows.
    (The table is changed in place: the full dataset is large, copies are avoided.)
    """
    raw_time = df.pop(time_col)
    if time_col == TIME_COLUMN and pd.api.types.is_numeric_dtype(raw_time):
        segs = pd.to_numeric(raw_time, errors="coerce")
    else:
        ts = pd.to_datetime(raw_time, errors="coerce")
        segs = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    del raw_time
    readable = segs.notna().to_numpy()
    unparsable = int((~readable).sum())
    if unparsable:
        df = df.loc[readable].reset_index(drop=True)
        segs = segs[readable].reset_index(drop=True)
    df.insert(0, TIME_COLUMN, segs.astype("int64").to_numpy())
    if not df[TIME_COLUMN].is_monotonic_increasing:
        df.sort_values(TIME_COLUMN, kind="stable", inplace=True, ignore_index=True)
    return df, unparsable


def apply_cleaning(df: pd.DataFrame, variables: list, params: dict) -> dict:
    """
    Apply cleaning_strategy to the variables, in place:
      none   nothing changes
      basic  values in nan_values become missing (NaN)
      full   basic + error_values_by_column, then rows with every variable missing are dropped
    Returns what was changed: {"values_set_missing", "rows_removed", "data"}.
    """
    strategy = params["cleaning_strategy"]
    set_missing = 0

    def set_nan(col, bad_values):
        nonlocal set_missing
        mask = df[col].isin(bad_values)
        n = int(mask.sum())
        if n:
            df.loc[mask, col] = np.nan
            set_missing += n

    if strategy in ("basic", "full") and params["nan_values"]:
        for col in variables:
            set_nan(col, params["nan_values"])
    if strategy == "full":
        for col, bad in (params["error_values_by_column"] or {}).items():
            if col in variables:
                set_nan(col, bad if isinstance(bad, list) else [bad])
    rows_removed = 0
    if strategy == "full":
        all_missing = df[variables].isna().all(axis=1).to_numpy()
        rows_removed = int(all_missing.sum())
        if rows_removed:
            df = df.loc[~all_missing].reset_index(drop=True)
    return {"values_set_missing": set_missing, "rows_removed": rows_removed, "data": df}


def time_gaps(segs: np.ndarray, tu: float) -> pd.DataFrame:
    """Interruptions of the series: consecutive observations further apart than Tu."""
    diffs = np.diff(segs)
    idx = np.where(diffs > tu)[0]
    return pd.DataFrame({
        "start": pd.to_datetime(segs[idx], unit="s"),
        "end": pd.to_datetime(segs[idx + 1], unit="s"),
        "seconds": diffs[idx].astype(float),
    })


# ============================================================
# HELPERS (figures)
# ============================================================

def fig_missing_invalid(profile: pd.DataFrame, path: Path) -> None:
    y = np.arange(len(profile))
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(profile) + 1.2))
    ax.barh(y - 0.2, profile["missing_pct"], height=0.4, label="missing (NaN)", color="#3b6fb6")
    ax.barh(y + 0.2, profile["invalid_pct"], height=0.4, label="equal to a nan_values value", color="#d08c2b")
    ax.set_yticks(y, profile.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("% of observations")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_distributions(df: pd.DataFrame, variables: list, path: Path) -> None:
    ncols = 4
    nrows = int(np.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.1 * nrows), squeeze=False)
    for ax, col in zip(axes.flat, variables):
        values = df[col].dropna().to_numpy()
        if values.size:
            ax.hist(values, bins=50, color="#3b6fb6")
            ax.set_yscale("log")
        ax.set_title(col, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def fig_coverage(df: pd.DataFrame, variables: list, tu: float, path: Path) -> None:
    day = pd.to_datetime(df[TIME_COLUMN] // 86400 * 86400, unit="s")
    per_day = df.groupby(day).size()
    with_missing = df.isna().any(axis=1).groupby(day).sum()   # segs is never missing
    full_range = pd.date_range(per_day.index.min(), per_day.index.max(), freq="D")
    per_day = per_day.reindex(full_range, fill_value=0)
    with_missing = with_missing.reindex(full_range, fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(per_day.index, per_day.values, lw=1, color="#3b6fb6", label="observations per day")
    ax.plot(with_missing.index, with_missing.values, lw=1, color="#d08c2b",
            label="observations with a missing value")
    ax.axhline(86400 / tu, ls="--", lw=0.8, color="grey", label=f"expected with Tu = {tu:g} s")
    ax.set_ylabel("observations")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_correlations(corr: pd.DataFrame, path: Path) -> None:
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.45 * n + 3, 0.45 * n + 2))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), corr.index, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PHASE
# ============================================================

def main(run):
    params, root, s = run.params, run.project_root, run.summary
    log = run.log

    # ----------------------------------------------------------
    # 1. LOAD: parameters of the variant (params.yaml, created by make variant1)
    # ----------------------------------------------------------
    run.step("load")
    raw_rel = params["raw_dataset_path"]
    log.info(f"RAW dataset: {raw_rel} · cleaning_strategy: {params['cleaning_strategy']}")
    s["configuration"] = R.configuration(PHASE, params, root)

    # ----------------------------------------------------------
    # 2. CHECK: requirements (P01 has no parent)
    # ----------------------------------------------------------
    run.step("check")
    raw_path = require_file(raw_rel, root, "RAW dataset",
                            "Put the dataset in data/ (make data unpacks data/raw.csv.gz).")
    try:
        validate_params(PHASE, dict(params), root)
    except ValueError as e:
        raise RequirementsError(f"params.yaml is not valid: {e}",
                                "Create a new variant with make variant1 (never edit params.yaml).")
    s["inputs"].append(R.input_entry(raw_path, root, "raw_dataset"))
    try:
        raw = read_raw(raw_path)
    except Exception as e:
        raise RequirementsError(f"The RAW file cannot be read as CSV or parquet: {e}",
                                "Check that RAW points to the dataset file.")
    time_col = find_time_column(raw)
    if time_col is None:
        raise RequirementsError(
            f"The RAW file has no time column (columns: {', '.join(map(str, raw.columns[:10]))}…).",
            "P01 needs a 'Timestamp' column (or 'segs', seconds since 1970).")
    if len(raw) < 2:
        raise RequirementsError("The RAW file has fewer than two observations.",
                                "Check that RAW points to the complete dataset.")
    raw_rows, raw_columns = len(raw), list(raw.columns)
    log.info(f"Read {raw_rows:,} rows × {len(raw_columns)} columns; time column: {time_col}")

    # ----------------------------------------------------------
    # 3. EXECUTE: time axis, numeric variables, cleaning, dataset for P02
    # ----------------------------------------------------------
    run.step("execute")
    df, unparsable = build_time_axis(raw, time_col)
    del raw
    variables = [c for c in df.columns if c != TIME_COLUMN and pd.api.types.is_numeric_dtype(df[c])]
    dropped = [c for c in df.columns if c != TIME_COLUMN and c not in variables]
    if dropped:
        df.drop(columns=dropped, inplace=True)

    cleaning = apply_cleaning(df, variables, params)
    df = cleaning.pop("data")
    log.info(f"Cleaning '{params['cleaning_strategy']}': {cleaning['values_set_missing']:,} values set missing, "
             f"{cleaning['rows_removed']:,} rows removed")

    segs = df[TIME_COLUMN].to_numpy()
    intervals = np.diff(segs)
    tu = float(np.median(intervals)) if intervals.size else 0.0
    log.info(f"Sampling interval Tu (median interval): {tu:g} s")

    dataset_path = run.variant_root / f"{PHASE}_dataset.parquet"
    df.to_parquet(dataset_path, index=False)
    log.info(f"Dataset written: {run.rel(dataset_path)}")

    # ----------------------------------------------------------
    # 4. ASSESS: validity checks and quality indicators (P01 has no thresholds)
    # ----------------------------------------------------------
    run.step("assess")
    n_obs, n_vars = len(df), len(variables)
    # Profile of each variable, column by column (no copy of the whole table)
    profile = pd.DataFrame({c: {
        "min": df[c].min(), "max": df[c].max(), "mean": df[c].mean(), "std": df[c].std(),
        "missing": int(df[c].isna().sum()),
        "invalid": int(df[c].isin(params["nan_values"]).sum()) if params["nan_values"] else 0,
        "distinct": int(df[c].nunique(dropna=True)),
    } for c in variables}).T
    profile["missing_pct"] = 100 * profile["missing"] / n_obs
    profile["invalid_pct"] = 100 * profile["invalid"] / n_obs
    n_missing, n_invalid = int(profile["missing"].sum()), int(profile["invalid"].sum())
    gaps = time_gaps(segs, tu)
    duplicated = int((intervals == 0).sum())
    shorter = int(((intervals > 0) & (intervals < tu)).sum())
    distinct = profile["distinct"]
    constant = [c for c in variables if distinct[c] <= 1]

    # The written dataset is checked from its metadata and its time column
    written_meta = pq.ParquetFile(dataset_path).metadata
    written_cols = list(pq.read_schema(dataset_path).names)
    written_segs = pd.read_parquet(dataset_path, columns=[TIME_COLUMN])[TIME_COLUMN].to_numpy()
    s["validity_checks"] += [
        validity("P01-V01", "Every timestamp of the RAW file can be interpreted", unparsable == 0,
                 f"{unparsable:,} rows with an unreadable timestamp were removed" if unparsable else None),
        validity("P01-V02", "The output is sorted by time", bool(np.all(np.diff(written_segs) >= 0))),
        validity("P01-V03", "Every variable of the output is numeric",
                 n_vars > 0 and all(pd.api.types.is_numeric_dtype(df[c]) for c in variables)),
        validity("P01-V04", "The output dataset can be read back with the same observations and variables",
                 written_meta.num_rows == n_obs and written_cols == [TIME_COLUMN] + variables),
        validity("P01-V05", "The sampling interval Tu could be determined (Tu > 0)", tu > 0),
    ]

    total_values = n_obs * n_vars
    s["quality_indicators"] += [
        R.item("missing_pct", "Missing values (all variables)", 100 * n_missing / total_values if total_values else 0.0, "%"),
        R.item("rows_with_missing", "Observations with at least one missing value", int(df.isna().any(axis=1).sum())),
        R.item("invalid_values", "Values equal to a nan_values value still in the data", n_invalid),
        R.item("gap_count", "Interruptions (intervals longer than Tu)", len(gaps)),
        R.item("largest_gap_h", "Longest interruption", float(gaps["seconds"].max() / 3600) if len(gaps) else 0.0, "h"),
        R.item("gap_time_h", "Time without observations (sum of interruptions)", float((gaps["seconds"] - tu).sum() / 3600) if len(gaps) else 0.0, "h"),
        R.item("duplicated_timestamps", "Duplicated timestamps", duplicated),
        R.item("intervals_shorter_than_tu", "Intervals shorter than Tu", shorter),
        R.item("constant_variables", "Constant variables", len(constant)),
    ]

    # Known limitations: facts, never judgements
    lim = s["limitations"]
    if params["cleaning_strategy"] == "none" and n_invalid:
        lim.append(f"cleaning_strategy is none: {n_invalid:,} values equal to nan_values "
                   f"{params['nan_values']} are kept as measurements, so they enter ranges, means and correlations.")
    for c in constant:
        lim.append(f"Variable {c} takes a single value{' (or none)' if distinct[c] == 0 else ''}: it carries no information.")
    if len(gaps):
        g = gaps.loc[gaps["seconds"].idxmax()]
        lim.append(f"The series has {len(gaps)} interruptions longer than Tu; the longest lasts "
                   f"{g['seconds'] / 3600:,.1f} h (from {g['start']} to {g['end']}).")
    if dropped:
        lim.append(f"Non-numeric columns not included in the dataset: {', '.join(map(str, dropped))}.")
    if duplicated:
        lim.append(f"{duplicated:,} observations repeat the timestamp of the previous one.")
    lim.append(f"Timestamps have no time zone; they are used as given (converted to seconds since 1970-01-01, column {TIME_COLUMN}).")

    # ----------------------------------------------------------
    # 5. DOCUMENT: output summary, diagnostics, lineage, artifacts, metadata
    # ----------------------------------------------------------
    run.step("document")
    start, end = pd.to_datetime(segs[0], unit="s"), pd.to_datetime(segs[-1], unit="s")
    s["output_summary"] += [
        R.item("dataset", "RAW dataset", raw_rel),
        R.item("dataset_fingerprint", "Dataset fingerprint (sha256, first 12)", s["inputs"][0]["sha256"][:12]),
        R.item("time_start", "First observation", str(start)),
        R.item("time_end", "Last observation", str(end)),
        R.item("duration_days", "Time range", (segs[-1] - segs[0]) / 86400, "days"),
        R.item("tu", "Sampling interval Tu", tu, "s"),
        R.item("n_observations", "Observations", n_obs),
        R.item("n_variables", "Variables", n_vars),
        R.item("raw_rows", "Rows in the RAW file", raw_rows),
        R.item("rows_removed", "Rows removed (cleaning and unreadable timestamps)", raw_rows - n_obs),
        R.item("values_set_missing", "Values set missing by the cleaning", cleaning["values_set_missing"]),
    ]
    R.extend_lineage(s, None, R.lineage_entry(s, "RAW observations", n_obs))

    # Figures (the per-variable profile was computed in the assess step)
    figs = run.figures_dir
    fig_missing_invalid(profile, figs / "01_missing_invalid.png")
    fig_distributions(df, variables, figs / "02_distributions.png")
    fig_coverage(df, variables, tu, figs / "03_temporal_coverage.png")
    corr = df.corr().drop(index=TIME_COLUMN, columns=TIME_COLUMN)  # segs excluded after, to avoid a copy
    fig_correlations(corr, figs / "04_correlations.png")

    def fig_entry(i, name, title, caption):
        return {"id": f"D{i}", "type": "figure", "title": title, "caption": caption,
                "path": run.rel(figs / name)}

    s["diagnostics"] += [
        fig_entry(1, "01_missing_invalid.png", "Missing and invalid values per variable",
                  "Share of observations of each variable that are missing after the cleaning (blue) and that "
                  "are still equal to one of the nan_values (orange)."),
        {"id": "D2", "type": "table", "title": "Profile of each variable",
         "caption": "Range, mean and standard deviation of the values in the dataset, share of missing and "
                    "nan_values values, and number of distinct values.",
         "columns": ["Variable", "Min", "Max", "Mean", "Std", "Missing %", "nan_values %", "Distinct"],
         "rows": [[c, *(None if pd.isna(v) else float(v) for v in profile.loc[c, ["min", "max", "mean", "std"]]),
                   *(round(float(v), 2) for v in profile.loc[c, ["missing_pct", "invalid_pct"]]),
                   int(profile.loc[c, "distinct"])] for c in variables]},
        fig_entry(3, "02_distributions.png", "Distribution of each variable",
                  "Histogram of the values of each variable (50 bins, missing values excluded). "
                  "The vertical axis is logarithmic, so rare values remain visible."),
        fig_entry(4, "03_temporal_coverage.png", "Temporal coverage",
                  "Observations per day (blue), observations with at least one missing value (orange), and the "
                  "number expected per day with the sampling interval Tu (dashed). Drops show interruptions."),
        {"id": "D5", "type": "table", "title": f"Longest interruptions (up to {MAX_GAPS_SHOWN})",
         "caption": "Consecutive observations further apart than Tu.",
         "columns": ["From", "To", "Duration (h)"],
         "rows": [[str(g.start), str(g.end), float(g.seconds / 3600)]
                  for g in gaps.nlargest(MAX_GAPS_SHOWN, "seconds").sort_values("start").itertuples()]},
        fig_entry(6, "04_correlations.png", "Correlation between variables",
                  "Pearson correlation between each pair of variables, computed on the values in the dataset "
                  "(missing values excluded)."),
    ]

    # Effective parameters and the traceability record (P02 reads Tu from it)
    params_path = run.variant_root / f"{PHASE}_params.json"
    params_path.write_text(json.dumps({**params, "Tu": tu, "time_column": time_col, "variables": variables},
                                      indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata_path = run.variant_root / f"{PHASE}_metadata.json"
    write_metadata(stage=PHASE, variant=run.variant, parent_variant=None,
                   inputs=[raw_rel], outputs=[run.rel(dataset_path)], params=params,
                   metadata_path=str(metadata_path),
                   extra={"Tu": tu, "n_rows": n_obs, "n_cols": n_vars + 1,
                          "dataset_explored": run.rel(dataset_path)})  # read by P02
    errors = validate_metadata_file(str(metadata_path))
    if errors:
        raise RuntimeError(f"{metadata_path.name} does not follow traceability_schema.yaml: {errors}")

    s["artifacts"] += [
        R.artifact_entry(dataset_path, root, "dataset for P02"),
        R.artifact_entry(params_path, root, "effective parameters"),
        R.artifact_entry(metadata_path, root, "traceability record"),
        R.artifact_entry(figs, root, "figures of this report"),
    ]
    log.info(f"{n_obs:,} observations × {n_vars} variables, Tu = {tu:g} s, "
             f"{sum(c['passed'] for c in s['validity_checks'])}/{len(s['validity_checks'])} validity checks passed")


if __name__ == "__main__":
    run_phase(PHASE, main)
