"""MTH413 Assignment 2 | Part 2: linear and continuous piecewise regression.

Requires the validated output of Part 1. All models use the same sample.
OLS estimates, CR1 cluster-robust standard errors (coordinate groups),
and t-based confidence intervals with G-1 degrees of freedom.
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
INPUT = ROOT / "results" / "01_data_cleaning_eda" / "tables" / "cleaned_transactions.csv"
OUTPUT = ROOT / "results" / "02_baseline_regression"
CONTROLS = ["A", "S", "T", "N", "E"]
KNOT = 8.0  # 800 metres, because D is measured in 100-metre units


def load_validated_data(path):
    df = pd.read_csv(path)
    required = ["record_id", "unit_price", "mrt_distance_m", "house_age_years",
                "convenience_stores", "latitude", "longitude", "transaction_date",
                "coordinate_group", "D", *CONTROLS]
    if not set(required).issubset(df.columns):
        raise ValueError("Input must be cleaned_transactions.csv from Part 1.")
    if len(df) != 414 or set(df.record_id) != set(range(1, 415)) or set(df["T"]) != set(range(-4, 8)):
        raise ValueError(f"Invalid analysis sample: {len(df)} observations, "
                         f"{df['T'].nunique()} months. Run corrected 01 first; expected 414 rows and 12 months.")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite model data.")
    expected = {"D": df.mrt_distance_m / 100, "A": (df.house_age_years - 18) / 10,
                "S": df.convenience_stores,
                "T": np.rint(12 * (df.transaction_date - 2013)),
                "N": 100 * (df.latitude - 24.97), "E": 100 * (df.longitude - 121.53)}
    for name, value in expected.items():
        if not np.allclose(df[name], value, atol=1e-8, rtol=0):
            raise ValueError(f"Inconsistent transformed variable: {name}.")
    # Validate that one group corresponds to one exact coordinate pair and vice versa.
    groups = df.groupby("coordinate_group")[["latitude", "longitude"]].nunique()
    pairs = df.groupby(["latitude", "longitude"]).coordinate_group.nunique()
    if groups.max().max() != 1 or pairs.max() != 1 or len(groups) != 259:
        raise ValueError("Unexpected coordinate groups. Check Part 1.")
    df["U"] = df.D.clip(upper=KNOT)
    df["V"] = (df.D - KNOT).clip(lower=0)
    return df.sort_values("record_id").reset_index(drop=True)


def fit(df, predictors):
    x = sm.add_constant(df[predictors], has_constant="add")
    if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError("Design matrix is rank deficient.")
    return sm.OLS(df.unit_price, x, missing="raise").fit(
        cov_type="cluster", cov_kwds={"groups": df.coordinate_group,
                                    "use_correction": True, "df_correction": True},
        use_t=True)


def contrast(model, weights, label, model_name, g):
    # Estimate c'beta and its variance c'V c (including all covariances).
    c = np.array([weights.get(name, 0.0) for name in model.params.index])
    estimate = float(c @ model.params.to_numpy())
    se = float(np.sqrt(c @ model.cov_params().to_numpy() @ c))
    statistic = estimate / se
    crit = t.ppf(0.975, g - 1)
    return {"model": model_name, "contrast": label, "estimate": estimate,
            "cluster_se": se, "t": statistic, "df": g - 1,
            "p_value": 2 * t.sf(abs(statistic), g - 1),
            "ci_lower": estimate - crit * se, "ci_upper": estimate + crit * se}


def plot_adjusted(df, models, output, g):
    # Plot mean fitted price at sample-average controls; an adjusted association,
    # not a causal intervention or an individual prediction interval.
    d = np.unique(np.r_[np.linspace(df.D.min(), df.D.max(), 400), KNOT])
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.2), layout="constrained")
    for name, color in [("M1", "#305E81"), ("M2", "#00736B")]:
        m = models[name]
        grid = pd.DataFrame({"const": np.ones(len(d)), "D": d,
                             "U": np.minimum(d, KNOT), "V": np.maximum(d - KNOT, 0)})
        for col in CONTROLS:
            grid[col] = df[col].mean()
        x = grid[m.params.index].to_numpy()
        yhat = x @ m.params.to_numpy()
        se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", x, m.cov_params().to_numpy(), x)))
        ci = t.ppf(.975, g-1)*se
        for ax in axes:
            ax.plot(100*d, yhat, color=color, lw=2, label=name)
            ax.fill_between(100*d, yhat-ci, yhat+ci, color=color, alpha=.13)
    for ax, title, xmax in zip(axes, ["Full distance range", "Within 1,200 m"], [df.mrt_distance_m.max()*1.03, 1200]):
        ax.axvline(800, ls="--", lw=1.1, color="#6B7280")
        ax.set_xlim(df.mrt_distance_m.min(), xmax)
        ax.set_title(title)
        ax.set_xlabel("Distance to nearest MRT station (m)")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Adjusted mean unit price (10,000 TWD/ping)")
    axes[0].legend(frameon=False)
    fig.savefig(output / "adjusted_price_distance.pdf", bbox_inches="tight")
    fig.savefig(output / "adjusted_price_distance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    df = load_validated_data(args.input)
    g = df.coordinate_group.nunique()
    # M0 and M0a are descriptive adjustment comparisons; M1/M2 are the main models.
    specs = {"M0": ["D"], "M0a": ["D", "A", "S", "T"],
             "M1": ["D", *CONTROLS], "M2": ["U", "V", *CONTROLS]}
    models = {name: fit(df, columns) for name, columns in specs.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    coefficients, fit_stats = [], []
    for name, m in models.items():
        for param in m.params.index:
            coefficients.append(contrast(m, {param: 1}, param, name, g))
        fit_stats.append({"model": name, "n": int(m.nobs), "clusters": g,
                          "parameters": len(m.params), "R2": m.rsquared,
                          "adjusted_R2": m.rsquared_adj, "RMSE_in_sample": np.sqrt(np.mean(m.resid**2)),
                          "AIC": m.aic, "BIC": m.bic})
    key = [contrast(models[name], {"D": 1}, "Distance slope", name, g)
           for name in ["M0", "M0a", "M1"]]
    key.extend([contrast(models["M2"], {"U": 1}, "Near slope (0-800 m)", "M2", g),
                contrast(models["M2"], {"V": 1}, "Far slope (beyond 800 m)", "M2", g),
                contrast(models["M2"], {"U": -1, "V": 1}, "Far minus near slope", "M2", g)])
    pd.DataFrame(coefficients).rename(columns={"contrast": "term"}).to_csv(
        args.output / "regression_coefficients.csv", index=False, float_format="%.8g")
    pd.DataFrame(fit_stats).to_csv(args.output / "model_comparison.csv", index=False, float_format="%.8g")
    pd.DataFrame(key).to_csv(args.output / "distance_effects.csv", index=False, float_format="%.8g")
    # Fitted values and residuals for downstream diagnostic code.
    evidence = df[["record_id", "coordinate_group"]].copy()
    for name in ["M1", "M2"]:
        evidence[f"{name}_fitted"] = models[name].fittedvalues
        evidence[f"{name}_residual"] = models[name].resid
    evidence.to_csv(args.output / "fitted_residuals.csv", index=False)
    plot_adjusted(df, models, args.output, g)
    # Minimal provenance: tie later diagnostics to exactly this input.
    (args.output / "model_specifications.txt").write_text(
        f"Input SHA-256: {hashlib.sha256(args.input.read_bytes()).hexdigest()}\n"
        f"N={len(df)}, coordinate clusters G={g}, t df={g-1}\n"
        "OLS; CR1 cluster covariance; two-sided 95% t intervals.\n"
        "M0: Y ~ D\nM0a: Y ~ D + A + S + T\n"
        "M1: Y ~ D + A + S + T + N + E\n"
        "M2: Y ~ U + V + A + S + T + N + E\n"
        "Every model includes an intercept. U=min(D,8), V=max(D-8,0).\n"
        "Y: 10,000 TWD/ping; D: units of 100 m; 800 m threshold pre-specified.\n"
        "Intervals on plot are pointwise for adjusted mean at sample-average controls.\n"
        "RMSE is in-sample; these are association models, not predictive validation or causal estimates.\n",
        encoding="utf-8")
    print(pd.DataFrame(fit_stats).round(4).to_string(index=False))
    print("\nDistance slopes and contrast:\n", pd.DataFrame(key).round(5).to_string(index=False))
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
