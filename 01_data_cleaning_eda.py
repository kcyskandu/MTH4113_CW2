"""MTH413 Assignment 2 | Part 1: data cleaning and exploratory analysis."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels
import openpyxl
from importlib.metadata import version

ROOT = Path(__file__).resolve().parent
SOURCE = "https://archive.ics.uci.edu/static/public/477/real+estate+valuation+data+set.zip"
COLUMNS = {
    "No": "record_id",
    "X1 transaction date": "transaction_date",
    "X2 house age": "house_age_years",
    "X3 distance to the nearest MRT station": "mrt_distance_m",
    "X4 number of convenience stores": "convenience_stores",
    "X5 latitude": "latitude",
    "X6 longitude": "longitude",
    "Y house price of unit area": "unit_price",
}
LABELS = {
    "unit_price": "Unit price",
    "mrt_distance_m": "MRT distance",
    "house_age_years": "House age",
    "convenience_stores": "Stores",
    "T": "Transaction month",
    "latitude": "Latitude",
    "longitude": "Longitude",
}
UNITS = {
    "unit_price": "10,000 TWD/ping",
    "mrt_distance_m": "m",
    "house_age_years": "years",
    "convenience_stores": "count",
    "T": "months from Dec 2012",
    "latitude": "degrees",
    "longitude": "degrees",
}


def save_figure(fig, directory, name):
    """Export vector and high-resolution raster files for LaTeX."""
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_data(local_file, output):
    """Fetch the original dataset via UCI, or explicitly use the archived workbook."""
    if local_file is not None:
        raw = pd.read_excel(local_file)
        source = {"input_mode": "local_workbook",
                  "input_sha256": hashlib.sha256(local_file.read_bytes()).hexdigest()}
        print(f"Using original offline workbook: {local_file}")
        return raw, source

    # Official UCI Python interface (dataset ID 477).
    from ucimlrepo import fetch_ucirepo
    real_estate_valuation = fetch_ucirepo(id=477)
    X = real_estate_valuation.data.features
    y = real_estate_valuation.data.targets
    print(real_estate_valuation.metadata)
    print(real_estate_valuation.variables)

    # Preserve the original UCI transaction ID, which is not a model feature.
    ids = real_estate_valuation.data.ids
    if ids is None:
        original = real_estate_valuation.data.original
        ids = original[["No"]]
    if not (X.index.equals(y.index) and X.index.equals(ids.index)):
        raise ValueError("UCI features, target and IDs have inconsistent indices.")
    raw = pd.concat([ids, X, y], axis=1)
    (output / "uci_metadata.json").write_text(
        json.dumps(real_estate_valuation.metadata, indent=2, default=str), encoding="utf-8"
    )
    real_estate_valuation.variables.to_csv(output / "uci_variables.csv", index=False)
    raw.to_csv(output / "uci_raw_snapshot.csv", index=False)
    source = {"input_mode": "fetch_ucirepo",
              "input_sha256": hashlib.sha256((output / "uci_raw_snapshot.csv").read_bytes()).hexdigest()}
    return raw, source


def clean_data(raw, output):
    if set(raw.columns) != set(COLUMNS):
        raise ValueError("Unexpected workbook structure. Check the source file.")
    data = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    numeric = data.apply(pd.to_numeric, errors="coerce")
    missing = data.isna().sum()
    conversion_failures = (numeric.isna() & data.notna()).sum()
    nonfinite = pd.Series(
        (~np.isfinite(numeric.to_numpy()) & numeric.notna().to_numpy()).sum(axis=0),
        index=data.columns,
    )
    pd.DataFrame({
        "missing_raw": missing,
        "nonnumeric": conversion_failures,
        "infinite": nonfinite,
    }).to_csv(output / "missing_values.csv", index_label="variable")
    non_id = list(data.columns[1:])
    date_index = (numeric["transaction_date"] - 2013) * 12
    # UCI defines 2013.250 as March 2013, hence December 2012 is zero.
    # The API may round the year fraction to three decimal places:
    # its error is at most 0.0005 year = 0.006 month.
    # Allow that rounding error; genuinely off-grid dates still fail.
    invalid_date = ~np.isclose(date_index, np.round(date_index), atol=0.0061, rtol=0)
    checks = pd.DataFrame({
        "missing_or_nonfinite": ~np.isfinite(numeric).all(axis=1),
        "invalid_record_id": (numeric.record_id <= 0) | (numeric.record_id % 1 != 0),
        "invalid_price": numeric.unit_price <= 0,
        "invalid_age": numeric.house_age_years < 0,
        "invalid_distance": numeric.mrt_distance_m < 0,
        "invalid_store_count": (numeric.convenience_stores < 0) | (numeric.convenience_stores % 1 != 0),
        "invalid_date_code": invalid_date,
        "outside_study_months": ~date_index.round().between(-4, 7),
        "invalid_coordinates": ~numeric.latitude.between(-90, 90) | ~numeric.longitude.between(-180, 180),
    })
    invalid = checks.any(axis=1)
    excluded = data.loc[invalid].join(checks.loc[invalid])
    excluded.to_csv(output / "excluded_records.csv", index=False)
    df = numeric.loc[~invalid].copy()
    # A repeated ID with conflicting values needs source reconciliation.
    exact_full = int(df.duplicated().sum())
    df = df.drop_duplicates()
    if df.record_id.duplicated().any():
        raise ValueError("Conflicting record IDs require manual reconciliation.")
    duplicate_non_id = df.duplicated(subset=non_id, keep=False)
    df.loc[duplicate_non_id].to_csv(output / "potential_duplicate_transactions.csv", index=False)
    # Identical attributes without identical IDs are not sufficient proof of duplication.
    df["record_id"] = df.record_id.astype(int)
    df["convenience_stores"] = df.convenience_stores.astype(int)
    df["T"] = np.rint(12 * (df.transaction_date - 2013)).astype(int)
    df["transaction_month"] = [str(pd.Period("2012-12", freq="M") + t) for t in df["T"]]
    # The known public dataset has 414 valid transactions spanning 12 months.
    # Stop rather than silently exporting a truncated analysis sample.
    if len(raw) != 414 or len(df) != 414 or set(df["T"]) != set(range(-4, 8)):
        raise ValueError(
            f"Unexpected sample: {len(raw)} input, {len(df)} retained, "
            f"{df['T'].nunique()} months. Review excluded_records.csv and source data."
        )
    df["D"] = df.mrt_distance_m / 100
    df["A"] = (df.house_age_years - 18) / 10
    df["S"] = df.convenience_stores
    df["N"] = 100 * (df.latitude - 24.97)
    df["E"] = 100 * (df.longitude - 121.53)
    # Group by full stored coordinate pairs, without rounding or dropping transactions.
    df["coordinate_group"] = df.groupby(["latitude", "longitude"], sort=True).ngroup() + 1
    df["within_800m"] = df.mrt_distance_m <= 800
    df = df.sort_values("record_id").reset_index(drop=True)
    sizes = df.groupby("coordinate_group").size()
    df["coordinate_group_size"] = df.coordinate_group.map(sizes)
    df.to_csv(output / "cleaned_transactions.csv", index=False)
    variable_dictionary = pd.DataFrame([
        ("record_id", "Original transaction identifier", "integer", "identifier; not a predictor"),
        ("transaction_date", "Original transaction date code", "year fraction", "source variable"),
        ("T", "Months from December 2012", "months", "time control"),
        ("house_age_years", "Age of the house", "years", "control variable"),
        ("mrt_distance_m", "Distance to nearest MRT station", "metres", "main explanatory variable"),
        ("convenience_stores", "Number of nearby convenience stores", "count", "control variable"),
        ("latitude", "Latitude", "degrees", "spatial control"),
        ("longitude", "Longitude", "degrees", "spatial control"),
        ("unit_price", "House price per unit area", "10,000 TWD per ping", "response variable"),
        ("D", "MRT distance divided by 100", "100-metre units", "scaled model variable"),
        ("A", "(House age - 18) / 10", "10-year units", "scaled model variable"),
        ("S", "Convenience store count", "count", "model variable"),
        ("N", "100 x (latitude - 24.97)", "scaled degrees", "spatial model variable"),
        ("E", "100 x (longitude - 121.53)", "scaled degrees", "spatial model variable"),
        ("coordinate_group", "Group identifier for exact coordinate pairs", "integer", "cluster identifier; not a predictor"),
    ], columns=["variable", "definition", "unit", "role"])
    variable_dictionary.to_csv(output / "variable_dictionary.csv", index=False)
    sizes.rename("transactions").to_csv(output / "coordinate_groups.csv")
    counts = {
        "input_rows": len(raw), "input_columns": len(raw.columns),
        "raw_missing_cells": int(missing.sum()),
        "nonnumeric_cells": int(conversion_failures.sum()),
        "nonfinite_cells": int(nonfinite.sum()), "invalid_rows_excluded": int(invalid.sum()),
        "exact_full_duplicate_rows_removed": exact_full,
        "potential_duplicate_transactions_retained": int(duplicate_non_id.sum()),
        "final_rows": len(df), "unique_coordinate_groups": len(sizes),
        "coordinate_groups_with_multiple_transactions": int((sizes > 1).sum()),
        "transactions_within_800m": int(df.within_800m.sum()),
        "transactions_beyond_800m": int((~df.within_800m).sum()),
        "first_month": df.transaction_month.min(), "last_month": df.transaction_month.max(),
    }
    return df, counts


def describe_data(df, output):
    variables = list(LABELS)
    summary = df[variables].describe().T.rename(
        columns={"count": "n", "std": "sd", "50%": "median", "25%": "q1", "75%": "q3"}
    )
    summary["n"] = summary.n.astype(int)
    summary.insert(0, "unit", [UNITS[v] for v in summary.index])
    summary = summary[["unit", "n", "mean", "sd", "min", "q1", "median", "q3", "max"]]
    summary.to_csv(output / "descriptive_statistics.csv", index_label="variable", float_format="%.6f")
    corr = df[variables].corr(method="pearson")
    corr.to_csv(output / "pearson_correlation.csv", float_format="%.6f")
    # Tukey's IQR fences are screening flags, not evidence of incorrect data.
    flagged = []
    for variable in ["unit_price", "mrt_distance_m", "house_age_years", "convenience_stores"]:
        q1, q3 = df[variable].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[variable] < lower) | (df[variable] > upper)
        for row in df.loc[mask, ["record_id", variable]].itertuples(index=False, name=None):
            flagged.append((row[0], variable, row[1], lower, upper))
    pd.DataFrame(flagged, columns=["record_id", "variable", "value", "lower_fence", "upper_fence"]).to_csv(
        output / "iqr_flags_retained.csv", index=False
    )
    # Distance-bin counts are descriptive, not fitted price gradients.
    bins = [0, 200, 500, 800, 1000, 2000, 4000, np.inf]
    ranges = pd.cut(df.mrt_distance_m, bins=bins, include_lowest=True)
    df.groupby(ranges, observed=False).unit_price.agg(
        n="size", mean="mean", median="median", sd="std"
    ).to_csv(output / "distance_band_summary.csv", float_format="%.6f")
    df.groupby("transaction_month", sort=True).unit_price.agg(
        n="size", mean="mean", median="median", sd="std"
    ).to_csv(output / "monthly_price_summary.csv", float_format="%.6f")
    counts = pd.DataFrame(flagged, columns=["record_id", "variable", "value", "lower_fence", "upper_fence"])
    return summary, corr, counts.groupby("variable").size().to_dict()


def draw_figures(df, corr, figures):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#A3AEB4", "text.color": "#16344A", "axes.labelcolor": "#16344A",
        "xtick.color": "#435968", "ytick.color": "#435968",
        "axes.axisbelow": True,
    })
    teal, blue, orange = "#00736B", "#305E81", "#B8502A"
    cols = ["unit_price", "mrt_distance_m", "house_age_years", "convenience_stores"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6), layout="constrained")
    for ax, col in zip(axes.flat, cols):
        values = df[col]
        bins = np.arange(values.min() - 0.5, values.max() + 1.5) if col == "convenience_stores" else 22
        ax.hist(values, bins=bins, color=blue, edgecolor="white", linewidth=0.5, alpha=0.85)
        ax.axvline(values.median(), color=orange, ls="--", label="Median")
        ax.set_title(LABELS[col])
        ax.set_xlabel(UNITS[col])
        ax.set_ylabel("Transactions")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, fontsize=8)
    save_figure(fig, figures, "01_distributions")

    # LOWESS is exploratory and unadjusted. No slope inference is made here.
    smooth = lowess(df.unit_price, df.mrt_distance_m, frac=0.25, it=3, return_sorted=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, layout="constrained")
    for ax, xmax, title in zip(axes, [df.mrt_distance_m.max() * 1.03, 1200],
                               ["All transactions", "Within 1,200 m"]):
        for near, color, label in [(True, teal, "Within 800 m"), (False, blue, "Beyond 800 m")]:
            mask = df.within_800m == near
            ax.scatter(df.loc[mask, "mrt_distance_m"], df.loc[mask, "unit_price"],
                       color=color, alpha=0.57, s=20, linewidths=0, label=label)
        ax.plot(smooth[:, 0], smooth[:, 1], color=orange, lw=1.8, label="LOWESS")
        ax.axvline(800, color="#596879", linestyle="--", lw=1.2)
        ax.set_xlim(0, xmax)
        ax.set_title(title)
        ax.set_xlabel("Distance to nearest MRT station (m)")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Unit price (10,000 TWD/ping)")
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, figures, "02_price_distance")

    fig, ax = plt.subplots(figsize=(7.2, 6), layout="constrained")
    heat = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    labs = [LABELS[x] for x in corr.index]
    ax.set_xticks(range(len(labs)), labs, rotation=40, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    for i in range(len(labs)):
        for j in range(len(labs)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) >= 0.65 else "#18364A", fontsize=9)
    fig.colorbar(heat, ax=ax, shrink=0.85, label="Pearson r")
    save_figure(fig, figures, "03_correlation_heatmap")

    # Separate axes preserve meaningful measurement units in the IQR displays.
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 4.9), layout="constrained")
    for ax, col in zip(axes.flat, cols):
        ax.boxplot(df[col], orientation="horizontal", patch_artist=True,
                   boxprops={"facecolor": "#D5E9E7", "edgecolor": teal},
                   medianprops={"color": orange, "linewidth": 1.6},
                   flierprops={"marker": "o", "markersize": 3, "markerfacecolor": blue,
                               "markeredgecolor": blue, "alpha": 0.65})
        ax.set_yticks([])
        ax.set_title(LABELS[col])
        ax.set_xlabel(UNITS[col])
        ax.grid(axis="x", alpha=0.18)
    save_figure(fig, figures, "04_boxplots")

    # Grouped spatial display avoids concealing multiple sales at one coordinate.
    geo = df.groupby(["latitude","longitude"], as_index=False).agg(
        mean_price=("unit_price", "mean"), n=("record_id", "size"))
    fig, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
    scatter = ax.scatter(geo.longitude, geo.latitude, c=geo.mean_price, s=16 + 9 * geo.n,
                         cmap="viridis", alpha=0.86, edgecolor="white", linewidth=0.35)
    fig.colorbar(scatter, ax=ax, label="Mean unit price (10,000 TWD/ping)")
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.ticklabel_format(useOffset=False)
    ax.set_title("Observed coordinate groups")
    for n in [1, 5, 10]:
        ax.scatter([], [], s=16 + 9 * n, color="#8698A3", label=f"{n} transactions")
    ax.legend(frameon=True, fontsize=8, loc="best")
    ax.set_aspect(1 / np.cos(np.deg2rad(geo.latitude.mean())), adjustable="box")
    ax.grid(alpha=0.18)
    save_figure(fig, figures, "05_spatial_distribution")



def draw_monthly_figure(df, figures):
    monthly = df.groupby("transaction_month", sort=True).unit_price.agg(["mean", "median", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
    x = np.arange(len(monthly))
    ax.plot(x, monthly["mean"], marker="o", linewidth=1.8, label="Mean unit price")
    ax.plot(x, monthly["median"], marker="s", linewidth=1.5, label="Median unit price")
    ax.set_xticks(x, monthly["transaction_month"], rotation=35, ha="right")
    ax.set_ylabel("Unit price (10,000 TWD/ping)")
    ax.set_xlabel("Transaction month")
    ax.set_title("Monthly residential unit prices")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    save_figure(fig, figures, "06_monthly_price_trend")


def write_eda_summary(df, audit, output, corr, flags):
    lines = [
        "MTH413 Assignment 2 | Part 1 EDA Summary",
        "==========================================",
        f"Final observations: {len(df)}",
        f"Unique coordinate groups: {df.coordinate_group.nunique()}",
        f"Coordinate groups with multiple transactions: {(df.groupby('coordinate_group').size() > 1).sum()}",
        f"Missing cells in raw data: {audit['raw_missing_cells']}",
        f"Invalid rows excluded: {audit['invalid_rows_excluded']}",
        f"Potential duplicate transactions retained for review: {audit['potential_duplicate_transactions_retained']}",
        f"Pearson correlation (MRT distance, unit price): {corr.loc['unit_price', 'mrt_distance_m']:.6f}",
        "",
        "IQR screening flags (retained, not automatically deleted):",
    ]
    lines.extend([f"  {k}: {v}" for k, v in sorted(flags.items())] or ["  None"])
    lines += ["", "Interpretation note:",
              "These are descriptive, unadjusted results. Correlation and EDA plots do not establish causality.",
              "IQR flags are screening indicators; observations are retained unless source verification shows an error.",
              "See audit.json, tables/, and figures/ for full reproducibility outputs."]
    (output / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None, help="Optional offline workbook; default is fetch_ucirepo(id=477).")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "01_data_cleaning_eda")
    args = parser.parse_args()
    output = args.output.resolve()
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    raw, source = load_data(args.input, output)
    df, audit = clean_data(raw, tables)
    audit.update(source)
    audit["date_grid_tolerance_months"] = 0.0061
    summary, corr, flags = describe_data(df, tables)
    audit["iqr_flags_by_variable_retained"] = flags
    audit["pearson_price_distance"] = float(corr.loc["unit_price", "mrt_distance_m"])
    audit["source_download_url"] = SOURCE
    audit["software"] = {
        "Python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "statsmodels": statsmodels.__version__,
        "openpyxl": openpyxl.__version__, "ucimlrepo": (version("ucimlrepo") if args.input is None else "not used (offline workbook mode)"),
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    draw_figures(df, corr, figures)
    draw_monthly_figure(df, figures)
    write_eda_summary(df, audit, output, corr, flags)
    print(json.dumps(audit, indent=2))
    print("\nDescriptive statistics (original measurement units):")
    print(summary.round(2).to_string())
    print(f"\nOutputs written to {output}")


if __name__ == "__main__":
    main()
