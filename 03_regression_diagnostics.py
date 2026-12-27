"""MTH413 Assignment 2 | Part 3: diagnostics for M1 and M2.

Run after steps 01 and 02. No data are excluded and no final model is
selected in this step. The original OLS fits are reproduced and verified
against the saved residuals before diagnostic output is generated.
"""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results" / "01_data_cleaning_eda" / "tables" / "cleaned_transactions.csv"
PART2 = ROOT / "results" / "02_baseline_regression"
OUTPUT = ROOT / "results" / "03_regression_diagnostics"
CONTROLS = ["A", "S", "T", "N", "E"]
SPECS = {"M1": ["D", *CONTROLS], "M2": ["U", "V", *CONTROLS]}
COLORS = {"M1": "#305E81", "M2": "#00736B"}
ORANGE = "#B8502A"


def load_data(input_path, part2):
    # Verify that this is exactly the file used to fit step 02.
    sha = hashlib.sha256(input_path.read_bytes()).hexdigest()
    spec = (part2 / "model_specifications.txt").read_text(encoding="utf-8")
    first = next((line for line in spec.splitlines() if line.startswith("Input SHA-256:")), "")
    if first.partition(":")[2].strip() != sha:
        raise ValueError("Part 01 CSV does not match the input hash recorded by Part 02. Re-run 02.")
    df = pd.read_csv(input_path).sort_values("record_id").reset_index(drop=True)
    needed = ["record_id", "coordinate_group", "unit_price", "D", *CONTROLS,
              "latitude", "longitude", "mrt_distance_m", "house_age_years"]
    if not set(needed).issubset(df.columns) or not np.isfinite(df[needed].to_numpy(float)).all():
        raise ValueError("Required columns missing or non-finite.")
    if (len(df) != 414 or set(df.record_id) != set(range(1, 415))
        or df.coordinate_group.nunique() != 259 or set(df["T"]) != set(range(-4, 8))):
        raise ValueError("Expected validated 414-record, 259-cluster, 12-month sample.")
    df["U"] = np.minimum(df.D, 8.0)
    df["V"] = np.maximum(df.D - 8.0, 0.0)
    df["transaction_month"] = [str(pd.Period("2012-12", freq="M") + int(t)) for t in df["T"]]
    saved = pd.read_csv(part2 / "fitted_residuals.csv")
    df = df.merge(saved, on=["record_id", "coordinate_group"], how="left", validate="one_to_one")
    if len(saved) != len(df) or df[["M1_fitted", "M1_residual", "M2_fitted", "M2_residual"]].isna().any().any():
        raise ValueError("Part 02 residual records do not match Part 01.")
    return df, sha


def fit_models(df):
    models = {}
    for name, predictors in SPECS.items():
        X = sm.add_constant(df[predictors], has_constant="add")
        if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
            raise ValueError(f"{name}: rank-deficient design.")
        # OLS point estimates identical to Part 02; classical influence geometry.
        m = sm.OLS(df.unit_price, X, missing="raise").fit()
        if not (np.allclose(m.fittedvalues, df[f"{name}_fitted"], atol=1e-7, rtol=0)
                and np.allclose(m.resid, df[f"{name}_residual"], atol=1e-7, rtol=0)):
            raise ValueError(f"{name}: reconstructed fit differs from Part 02.")
        models[name] = m
    return models


def reset_test(model, df):
    """RESET-style joint test of squared and cubed standardized fitted values.

    CR1 covariance and an F reference with cluster-based denominator df.
    This is a specification screen, not a proof of correct functional form.
    """
    X = model.model.data.orig_exog.copy()
    z = (model.fittedvalues - model.fittedvalues.mean()) / model.fittedvalues.std(ddof=0)
    X["fit_squared"] = z**2
    X["fit_cubed"] = z**3
    if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
        raise ValueError("RESET auxiliary design is rank deficient.")
    aux = sm.OLS(df.unit_price, X).fit(cov_type="cluster",
        cov_kwds={"groups": df.coordinate_group, "use_correction": True, "df_correction": True},
        use_t=True)
    R = np.zeros((2, X.shape[1]))
    R[0, -2], R[1, -1] = 1, 1
    result = aux.f_test(R)
    return float(np.asarray(result.fvalue).item()), float(result.pvalue), int(result.df_num), int(result.df_denom)


def diagnose(df, models):
    tests, vif_rows, metrics, records = [], [], [], []
    for name, m in models.items():
        n, p = m.model.exog.shape
        g = df.coordinate_group.nunique()
        # Koenker version of the Breusch-Pagan LM test (robust to non-normality,
        # not to within-coordinate dependence). Nominal p-value only.
        lm, lm_p, _, _ = het_breuschpagan(m.resid, m.model.exog, robust=True)
        jb, jb_p, skew, kurtosis = jarque_bera(m.resid)
        reset, reset_p, dfn, dfd = reset_test(m, df)
        tests.extend([
            [name, "Koenker-Breusch-Pagan LM", "Constant error variance", lm, lm_p, p-1, np.nan,
             "Nominal chi-square; independence assumed"],
            [name, "Jarque-Bera", "Normal residual distribution", jb, jb_p, 2, np.nan,
             "Nominal chi-square; independence assumed"],
            [name, "RESET (CR1 cluster F)", "No joint fitted-power terms", reset, reset_p, dfn, dfd,
             "Cluster-robust F; independent coordinate groups assumed"],
        ])
        for j, term in enumerate(m.model.exog_names):
            if term != "const":
                vif = variance_inflation_factor(m.model.exog, j)
                vif_rows.append({"model": name, "term": term, "VIF": vif, "flag_VIF_gt_5": vif > 5})
        # Classical single-observation screens; no deletion and no formal p-values.
        inf = m.get_influence()
        r = np.asarray(inf.resid_studentized_internal)
        ext = np.asarray(inf.resid_studentized_external)
        h = np.asarray(inf.hat_matrix_diag)
        cook = np.asarray(inf.cooks_distance[0])
        tab = df[["record_id", "coordinate_group", "transaction_month", "unit_price",
                  "mrt_distance_m", "house_age_years"]].copy()
        tab.insert(0, "model", name)
        tab["fitted"] = m.fittedvalues
        tab["residual"] = m.resid
        tab["studentized_internal"] = r
        tab["studentized_external"] = ext
        tab["leverage"] = h
        tab["cooks_distance"] = cook
        tab["flag_cook"] = cook > 4/n
        tab["flag_leverage"] = h > 2*p/n
        tab["flag_studentized"] = np.abs(ext) > 3
        tab["any_flag"] = tab[["flag_cook", "flag_leverage", "flag_studentized"]].any(axis=1)
        records.append(tab)
        max_i = int(np.argmax(cook))
        metrics.append({"model": name, "n": n, "parameters_including_intercept": p, "clusters": g,
                        "residual_mean": float(m.resid.mean()), "residual_skewness": skew,
                        "residual_kurtosis": kurtosis, "max_predictor_VIF": max(v["VIF"] for v in vif_rows if v["model"] == name),
                        "cook_threshold_4_over_n": 4/n, "leverage_threshold_2p_over_n": 2*p/n,
                        "n_cook_flags": int(tab.flag_cook.sum()), "n_leverage_flags": int(tab.flag_leverage.sum()),
                        "n_abs_external_studentized_gt_3": int(tab.flag_studentized.sum()),
                        "n_any_flag": int(tab.any_flag.sum()),
                        "max_cook_record_id": int(tab.iloc[max_i].record_id), "max_cooks_distance": cook[max_i]})
    return (pd.DataFrame(tests, columns=["model", "test", "null_hypothesis", "statistic", "p_value", "df1", "df2", "reference_note"]),
            pd.DataFrame(vif_rows), pd.DataFrame(metrics), pd.concat(records, ignore_index=True))


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def smooth(ax, x, y, color=ORANGE):
    values = lowess(np.asarray(y), np.asarray(x), frac=.35, it=3, return_sorted=True)
    ax.plot(values[:, 0], values[:, 1], color=color, lw=1.7, label="LOWESS")


def scatter(ax, x, y, name):
    ax.scatter(x, y, s=15, alpha=.58, color=COLORS[name], linewidths=0)


def residual_figures(models, records, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.5), layout="constrained")
    for row, (name, m) in enumerate(models.items()):
        tab = records.loc[records.model == name]
        ax, qq, scale = axes[row]
        scatter(ax, m.fittedvalues, m.resid, name)
        smooth(ax, m.fittedvalues, m.resid)
        ax.axhline(0, color="#777777", ls="--", lw=1)
        ax.set(title=f"{name} | Residuals vs fitted", xlabel="Fitted unit price", ylabel="Residual")
        ax.legend(frameon=False, fontsize=8)
        theoretical, ordered = stats.probplot(tab.studentized_internal, dist="norm", fit=False)
        scatter(qq, theoretical, ordered, name)
        lo, hi = np.min(theoretical), np.max(theoretical)
        qq.plot([lo, hi], [lo, hi], ls="--", color=ORANGE, lw=1)
        qq.set(title=f"{name} | Normal Q-Q", xlabel="Theoretical normal quantile", ylabel="Ordered internal studentized residual")
        y = np.sqrt(np.abs(tab.studentized_internal))
        scatter(scale, m.fittedvalues, y, name)
        smooth(scale, m.fittedvalues, y)
        scale.set(title=f"{name} | Scale-location", xlabel="Fitted unit price", ylabel=r"$\sqrt{|r_i|}$ (internal studentized)")
    save(fig, output, "01_residual_diagnostics")


def partial_residual_figures(df, models, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    order_d = np.argsort(df.mrt_distance_m.to_numpy())
    order_a = np.argsort(df.house_age_years.to_numpy())
    for row, (name, m) in enumerate(models.items()):
        distance = (m.params["D"]*df.D if name == "M1"
                    else m.params["U"]*df.U + m.params["V"]*df.V)
        age = m.params["A"]*df.A
        for ax, x, contribution, order, label in [
            (axes[row,0], df.mrt_distance_m, distance, order_d, "MRT distance (m)"),
            (axes[row,1], df.house_age_years, age, order_a, "House age (years)")]:
            partial = m.resid + contribution
            scatter(ax, x, partial, name)
            ax.plot(x.iloc[order], contribution.iloc[order], color=COLORS[name], lw=2, label="Model component")
            smooth(ax, x, partial)
            if name == "M2" and label.startswith("MRT"):
                ax.axvline(800, color="#777777", ls="--", lw=1)
            ax.set(title=f"{name} | {label.split(' (')[0]}", xlabel=label, ylabel="Component + residual")
            ax.legend(frameon=False, fontsize=8)
    save(fig, output, "02_partial_residuals")


def influence_figures(records, metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    for row, name in enumerate(SPECS):
        tab = records.loc[records.model == name]
        met = metrics.loc[metrics.model == name].iloc[0]
        ax, lev = axes[row]
        scatter(ax, tab.record_id, tab.cooks_distance, name)
        ax.axhline(met.cook_threshold_4_over_n, color=ORANGE, ls="--", lw=1.2, label="4/n screening threshold")
        ax.set(title=f"{name} | Cook's distance", xlabel="Transaction ID (not a time index)", ylabel="Cook's D")
        ax.legend(frameon=False, fontsize=8)
        top = tab.nlargest(3, "cooks_distance")
        for rec in top.itertuples():
            ax.annotate(str(rec.record_id), (rec.record_id, rec.cooks_distance), xytext=(4,4), textcoords="offset points", fontsize=8)
        scatter(lev, tab.leverage, tab.studentized_external, name)
        lev.axvline(met.leverage_threshold_2p_over_n, color=ORANGE, ls="--", lw=1)
        for y in [-3, 3]:
            lev.axhline(y, color=ORANGE, ls="--", lw=1)
        lev.axhline(0, color="#777777", lw=.8)
        for rec in top.itertuples():
            lev.annotate(str(rec.record_id), (rec.leverage, rec.studentized_external), xytext=(4,4), textcoords="offset points", fontsize=8)
        lev.set(title=f"{name} | Leverage and residuals", xlabel="Leverage", ylabel="External studentized residual")
    save(fig, output, "03_influence_diagnostics")


def dependence_figures(df, models, output):
    # Exact-coordinate mean residuals; all transactions contribute to the monthly plots.
    maps = {}
    for name, model in models.items():
        temp = df[["latitude", "longitude"]].copy()
        temp["residual"] = model.resid
        maps[name] = temp.groupby(["latitude","longitude"], as_index=False).residual.agg(["mean","size"]).reset_index(drop=True)
    limit = float(np.quantile(np.concatenate([np.abs(v["mean"].to_numpy()) for v in maps.values()]), .95))
    # Common robust colour range to reveal spatial patterns despite extreme residuals.
    # Only colour saturation changes; points and residual values remain unchanged.
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), layout="constrained")
    months = sorted(df.transaction_month.unique())
    for row, (name, model) in enumerate(models.items()):
        geo, time = axes[row]
        a = maps[name]
        plot = geo.scatter(a.longitude, a.latitude, c=a["mean"], s=15+8*a["size"],
                           norm=norm, cmap="RdBu_r", alpha=.85, edgecolor="white", linewidth=.3)
        geo.ticklabel_format(useOffset=False)
        geo.set_aspect(1/np.cos(np.deg2rad(df.latitude.mean())), adjustable="box")
        geo.set(title=f"{name} | Coordinate-group mean residual", xlabel="Longitude", ylabel="Latitude")
        data = [model.resid.loc[df.transaction_month == month].to_numpy() for month in months]
        time.boxplot(data, tick_labels=[m[2:] for m in months], patch_artist=True,
                     boxprops={"facecolor":"#D5E9E7"}, medianprops={"color":ORANGE},
                     flierprops={"markersize":3, "alpha":.6})
        time.tick_params(axis="x", rotation=45)
        time.axhline(0, color="#777777", ls="--", lw=1)
        time.set(title=f"{name} | Monthly residual distribution", xlabel="Transaction month (YY-MM)", ylabel="Residual (10,000 TWD/ping)")
    fig.colorbar(plot, ax=axes[:,0], shrink=.82, extend="both", label="Mean residual (10,000 TWD/ping)")
    save(fig, output, "04_spatial_temporal_residuals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--part2", type=Path, default=PART2)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    df, sha = load_data(args.input, args.part2)
    models = fit_models(df)
    tests, vif, metrics, records = diagnose(df, models)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, table in [("diagnostic_tests.csv", tests), ("vif.csv", vif),
                            ("diagnostic_summary.csv", metrics), ("influence_observations.csv", records)]:
        table.to_csv(args.output / filename, index=False, float_format="%.9g")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .16, "axes.axisbelow": True,
                         "font.size": 10})
    residual_figures(models, records, args.output)
    partial_residual_figures(df, models, args.output)
    influence_figures(records, metrics, args.output)
    dependence_figures(df, models, args.output)
    notes = [
        f"Verified Part 01 input SHA-256: {sha}",
        "M1/M2 fitted values and residuals reproduced from Part 02.",
        "Both models use 414 observations and 259 exact-coordinate clusters.",
        "RESET is a CR1 cluster-robust joint specification screen; clusters assumed independent.",
        "BP and JB p-values are nominal diagnostics, not cluster-robust inference.",
        "The Q-Q plot uses internal studentized residuals and a 45-degree reference.",
        "External studentized residuals, Cook's D and leverage are classical observation-level screens.",
        "Thresholds: Cook's D > 4/n; leverage > 2p/n (p includes intercept); |external studentized residual| > 3.",
        "Flags are not formal rejection rules; no observation is removed.",
        "Spatial and monthly residual plots are exploratory. They cannot establish independence.",
        "Map marker area increases with group size. Shared colour scale uses the pooled 95th percentile of absolute group mean residuals; larger magnitudes saturate (no point removed).",
        "A numerical p-value of zero, e.g. for Jarque-Bera, indicates floating-point underflow; report as p < 0.001.",
        "CR1 permits within-coordinate correlation and heteroskedasticity, not arbitrary cross-coordinate spatial dependence.",
        "Robust standard errors do not correct a misspecified conditional mean.",
        "No alternative model selection or sensitivity exclusions are performed in Part 03.",
    ]
    (args.output / "diagnostic_notes.txt").write_text("\n".join(notes)+"\n", encoding="utf-8")
    print(tests.to_string(index=False))
    print("\n", metrics.to_string(index=False))
    print("\nSaved diagnostics to", args.output)


if __name__ == "__main__":
    main()
