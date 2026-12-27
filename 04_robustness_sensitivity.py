"""MTH413 Assignment 2 | Part 04: robustness and sensitivity analysis.

Run after Parts 01–03. The primary 800 m model retains all transactions.
Each alternative changes one element of that model at a time.
"""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results/01_data_cleaning_eda/tables/cleaned_transactions.csv"
PART2 = ROOT / "results/02_baseline_regression"
PART3 = ROOT / "results/03_regression_diagnostics"
OUTPUT = ROOT / "results/04_robustness_sensitivity"
CONTROLS = ["A", "S", "T", "N", "E"]
MAIN_KNOT = 800


def load_data(path, part2, part3):
    """Verify that the inputs to all three preceding stages agree."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    for p in [part2 / "model_specifications.txt", part3 / "diagnostic_notes.txt"]:
        if sha not in p.read_text(encoding="utf-8"):
            raise ValueError(f"Input hash mismatch: {p}. Rerun Parts 02 and 03.")
    df = pd.read_csv(path).sort_values("record_id").reset_index(drop=True)
    required = ["record_id", "unit_price", "coordinate_group", "latitude",
                "longitude", "mrt_distance_m", "house_age_years",
                "convenience_stores", "transaction_date", "D", *CONTROLS]
    if not set(required).issubset(df.columns):
        raise ValueError("Use the cleaned_transactions.csv produced by Part 01.")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values in model input.")
    if len(df) != 414 or set(df.record_id) != set(range(1, 415)):
        raise ValueError("The expected analysis sample contains all 414 records.")
    expected = {"D": df.mrt_distance_m / 100,
                "A": (df.house_age_years - 18) / 10,
                "S": df.convenience_stores,
                "T": np.rint(12 * (df.transaction_date - 2013)),
                "N": 100 * (df.latitude - 24.97),
                "E": 100 * (df.longitude - 121.53)}
    for key, value in expected.items():
        if not np.allclose(df[key], value, atol=1e-8, rtol=0):
            raise ValueError(f"Inconsistent Part 01 variable: {key}")
    groups = df.groupby("coordinate_group")[["latitude", "longitude"]].nunique()
    pairs = df.groupby(["latitude", "longitude"]).coordinate_group.nunique()
    if len(groups) != 259 or groups.max().max() != 1 or pairs.max() != 1:
        raise ValueError("The expected data contain 259 exact-coordinate groups.")
    if set(df["T"]) != set(range(-4, 8)):
        raise ValueError("The expected sample covers 12 transaction months.")
    return df, sha


def design(df, knot, quadratic=False):
    """Continuous piecewise linear specification, distance in 100 m units."""
    k = knot / 100
    x = df[CONTROLS].copy()
    x.insert(0, "V", (df.D - k).clip(lower=0))
    x.insert(0, "U", df.D.clip(upper=k))
    if quadratic:
        x["A2"] = df.A ** 2
    x = sm.add_constant(x, has_constant="add")
    if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError("Rank-deficient design matrix.")
    return x


def fit(df, knot=MAIN_KNOT, quadratic=False, clustered=True):
    x = design(df, knot, quadratic)
    model = sm.OLS(df.unit_price, x, missing="raise")
    if not clustered:
        return model.fit()
    return model.fit(cov_type="cluster",
                     cov_kwds={"groups": df.coordinate_group,
                               "use_correction": True, "df_correction": True},
                     use_t=True)


def contrast(model, weights, g):
    c = np.array([weights.get(key, 0.0) for key in model.params.index])
    estimate = float(c @ model.params.to_numpy())
    variance = float(c @ model.cov_params().to_numpy() @ c)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid contrast variance.")
    se = np.sqrt(variance)
    statistic = estimate / se
    critical = t.ppf(.975, g - 1)
    return {"estimate": estimate, "cluster_se": se, "t": statistic,
            "df": g - 1, "p_value": 2 * t.sf(abs(statistic), g - 1),
            "ci_lower": estimate - critical * se,
            "ci_upper": estimate + critical * se}


CONTRASTS = {
    "near": {"U": 1},
    "far": {"V": 1},
    "delta": {"U": -1, "V": 1},
}


def verify_previous(df, model, part2, part3):
    """Reproduce Part 02 contrasts and Part 03 influence calculations."""
    effects = pd.read_csv(part2 / "distance_effects.csv")
    effects = effects.loc[effects.model == "M2"].set_index("contrast")
    labels = {"near": "Near slope (0-800 m)",
              "far": "Far slope (beyond 800 m)",
              "delta": "Far minus near slope"}
    for key, label in labels.items():
        calculated = contrast(model, CONTRASTS[key], df.coordinate_group.nunique())
        for field in ["estimate", "cluster_se", "ci_lower", "ci_upper"]:
            if not np.isclose(calculated[field], effects.loc[label, field],
                              atol=1e-7, rtol=1e-6):
                raise ValueError(f"Part 02 mismatch: {label}, {field}.")
    influence = pd.read_csv(part3 / "influence_observations.csv")
    influence = influence.loc[influence.model == "M2"].sort_values("record_id")
    if not np.array_equal(influence.record_id.to_numpy(), df.record_id.to_numpy()):
        raise ValueError("Part 03 M2 record IDs differ from Part 01.")
    classical = fit(df, clustered=False)
    cooks_d = classical.get_influence().cooks_distance[0]
    if not np.allclose(cooks_d, influence.cooks_distance, atol=1e-8, rtol=1e-6):
        raise ValueError("Part 03 Cook's distances cannot be reproduced.")
    idx = int(np.argmax(cooks_d))
    record_id = int(df.record_id.iloc[idx])
    summary = pd.read_csv(part3 / "diagnostic_summary.csv").set_index("model")
    row = summary.loc["M2"]
    if (record_id != int(row.max_cook_record_id)
            or not np.isclose(cooks_d[idx], row.max_cooks_distance,
                              atol=1e-8, rtol=1e-6)):
        raise ValueError("Part 03 maximum-influence summary mismatch.")
    return record_id, float(cooks_d[idx])


def sensitivity(df, baseline, record_id):
    scenarios = [
        ("Main: 800 m", 800, False, None),
        ("Alternative: 500 m", 500, False, None),
        ("Alternative: 1,000 m", 1000, False, None),
        ("800 m + age squared", 800, True, None),
        (f"800 m excluding ID {record_id}", 800, False, record_id),
    ]
    rows = []
    for name, knot, quadratic, omitted in scenarios:
        sample = df if omitted is None else df.loc[df.record_id != omitted].copy()
        model = baseline if name == "Main: 800 m" else fit(sample, knot, quadratic)
        g = sample.coordinate_group.nunique()
        near_count = int((sample.mrt_distance_m <= knot).sum())
        row = {"scenario": name, "knot_m": knot, "n": len(sample),
               "clusters": g, "n_at_or_below_knot": near_count,
               "n_above_knot": len(sample) - near_count,
               "age_squared_included": quadratic,
               "excluded_record_id": "" if omitted is None else omitted,
               "r_squared": model.rsquared, "adjusted_r_squared": model.rsquared_adj,
               "rmse_in_sample": np.sqrt(np.mean(model.resid ** 2))}
        for key, weights in CONTRASTS.items():
            row.update({f"{key}_{field}": value
                        for field, value in contrast(model, weights, g).items()})
        if quadratic:
            row.update({f"age_squared_{field}": value
                        for field, value in contrast(model, {"A2": 1}, g).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def leave_one_group_out(df, baseline):
    """Refit 800 m OLS after omitting each entire exact-coordinate group."""
    base_delta = float(baseline.params.V - baseline.params.U)
    rows = []
    for group, omitted in df.groupby("coordinate_group", sort=True):
        sample = df.loc[df.coordinate_group != group]
        model = fit(sample, clustered=False)
        near, far = float(model.params.U), float(model.params.V)
        delta = far - near
        rows.append({"omitted_group": group, "omitted_records": len(omitted),
                     "latitude": omitted.latitude.iloc[0],
                     "longitude": omitted.longitude.iloc[0],
                     "n_remaining": len(sample),
                     "clusters_remaining": sample.coordinate_group.nunique(),
                     "near_estimate": near, "far_estimate": far,
                     "delta_estimate": delta,
                     "delta_minus_baseline": delta - base_delta})
    results = pd.DataFrame(rows)
    summaries = []
    for label, base in [("near", baseline.params.U),
                        ("far", baseline.params.V), ("delta", base_delta)]:
        values = results[f"{label}_estimate"]
        summaries.append({"contrast": label, "baseline_estimate": base,
                          "n_refits": len(values), "min_estimate": values.min(),
                          "min_group": results.loc[values.idxmin(), "omitted_group"],
                          "median_estimate": values.median(),
                          "max_estimate": values.max(),
                          "max_group": results.loc[values.idxmax(), "omitted_group"],
                          "max_absolute_change": (values - base).abs().max(),
                          "n_positive": int((values > 0).sum()),
                          "n_negative": int((values < 0).sum())})
    return results, pd.DataFrame(summaries)


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(table, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True,
                             layout="constrained",
                             gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(table))
    for key, label, color, offset in [("near", "Near slope", "#00736B", -.13),
                                       ("far", "Far slope", "#305E81", .13)]:
        est = table[f"{key}_estimate"]
        axes[0].errorbar(est, y + offset,
            xerr=[est - table[f"{key}_ci_lower"], table[f"{key}_ci_upper"] - est],
            fmt="o", capsize=3, color=color, label=label)
    est = table.delta_estimate
    axes[1].errorbar(est, y,
        xerr=[est - table.delta_ci_lower, table.delta_ci_upper - est],
        fmt="o", capsize=3, color="#A94F2C")
    axes[0].set_yticks(y, table.scenario)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", frameon=False)
    for ax, title in zip(axes, ["Near and far distance slopes", "Far minus near slope"]):
        ax.axvline(0, ls="--", color="#69737A", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Slope (10,000 TWD/ping per 100 m)")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(len(y) - .5, -.5)
    save_figure(fig, output, "01_sensitivity_forest")


def plot_loco(results, baseline, output):
    delta = results.delta_estimate
    base = float(baseline.params.V - baseline.params.U)
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    ax.hist(delta, bins=25, color="#305E81", edgecolor="white")
    ax.axvline(base, color="#A94F2C", ls="--", lw=2, label="Full-sample estimate")
    ax.set_title("Leave-one-coordinate-group-out estimates")
    ax.set_xlabel("Far minus near slope (10,000 TWD/ping per 100 m)")
    ax.set_ylabel("Number of omitted groups")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, output, "02_leave_one_group_out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--part2", type=Path, default=PART2)
    parser.add_argument("--part3", type=Path, default=PART3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    df, sha = load_data(args.input, args.part2, args.part3)
    baseline = fit(df)
    record_id, cook = verify_previous(df, baseline, args.part2, args.part3)
    table = sensitivity(df, baseline, record_id)
    loco, summary = leave_one_group_out(df, baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    for data, name in [(table, "sensitivity_results.csv"),
                       (loco, "leave_one_group_out.csv"),
                       (summary, "leave_one_group_out_summary.csv")]:
        data.to_csv(args.output / name, index=False, float_format="%.9g")
    plot_sensitivity(table, args.output)
    plot_loco(loco, baseline, args.output)
    notes = [
        f"Verified Part 01 SHA-256: {sha}",
        "Part 02 M2 slope contrasts and Part 03 M2 Cook's distances reproduced.",
        f"Main sample: {len(df)} transactions, {df.coordinate_group.nunique()} coordinate groups.",
        "All full-sample specifications retain all transactions.",
        "U=min(D,k), V=max(D-k,0), k=knot_m/100; D is distance in 100 m units.",
        "Controls: A (centered/scaled house age), S (stores), T (month), N and E (centered/scaled coordinates).",
        "Each alternative changes one aspect only: knot=500/1000 m, adds A^2, or excludes maximum-Cook record.",
        f"Maximum Cook's D in M2: record {record_id}, D={cook:.9g}; deletion is sensitivity only.",
        "Near slope=beta_U; far slope=beta_V; delta=beta_V-beta_U.",
        "OLS with CR1 covariance clustered by exact coordinate; two-sided 95% t intervals, G-1 df.",
        "Slope unit: 10,000 TWD/ping per 100 m. Forest intervals are marginal, not simultaneous.",
        "Leave-one-group-out refits are unweighted transaction-level OLS and report point estimates only.",
        "LOCO range is a sensitivity range, NOT a confidence interval or a bootstrap distribution.",
        "RMSE is in-sample; fit metrics for different samples are not directly comparable.",
        "Cutoffs are preselected alternatives, not optimized or interpreted as an exact impact radius.",
        "Results describe associations. They do not establish causality, remove misspecification,",
        "or establish independence between nearby coordinate clusters."
    ]
    (args.output / "robustness_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(table[["scenario", "n", "clusters", "near_estimate", "far_estimate",
                 "delta_estimate", "delta_ci_lower", "delta_ci_upper"]].to_string(index=False))
    print("\nLeave-one-coordinate-group-out summary:")
    print(summary.to_string(index=False))
    print("\nSaved results to", args.output)


if __name__ == "__main__":
    main()
