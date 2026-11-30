"""Evaluation suite: business review metrics, cost optimization, calibration, stability (PSI), SHAP explainability, and plotting."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraud.config import load_config, project_path

MEANING = {
    "ProductCD": "Product category of the purchase",
    "card4": "Card network",
    "card6": "Credit versus debit card",
    "DeviceType": "Mobile or desktop device",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "TransactionAmt": "Purchase amount",
    "log_amount": "Purchase amount on a log scale",
    "amt_cents": "Cents part of the price (odd cents can mean currency conversion)",
    "amt_is_whole": "Price is a round number",
    "hour_of_day": "Time of day (shifted clock)",
    "day_of_week": "Day of week (shifted calendar)",
    "has_identity": "A device/network record exists for this purchase",
    "addr1_missing": "Billing region is blank",
    "dist1_missing": "Distance field is blank",
    "d_missing_count": "How many time-gap (D) fields are blank",
    "m_missing_count": "How many match (M) fields are blank",
    "id_missing_count": "How many identity fields are blank",
    "email_match": "Buyer and recipient use the same email domain",
    "provider_match": "Buyer and recipient use the same email provider",
    "r_email_missing": "Recipient email is blank",
    "p_provider": "Purchaser email provider group",
    "r_provider": "Recipient email provider group",
    "device_family": "Device brand",
    "device_is_mobile": "Device is mobile",
    "DeviceInfo": "How common this device model is",
    "card1": "How common this card profile is",
    "card2": "How common this card issuer code is",
    "addr1": "How common this billing region is",
    "prior_count": "How many earlier purchases this card profile has",
    "seconds_since_prev": "Time since this card profile's previous purchase",
    "prior_mean_amount": "This card profile's usual purchase amount",
    "amount_vs_prior_mean": "This purchase compared with the profile's usual amount",
}


# =====================================================================
# 1. Ranking & Headline Evaluation Metrics
# =====================================================================

def top_k_report(y_true, score, amount, k: float) -> dict:
    """Evaluate precision, recall, and dollar capture at top k review capacity."""
    y = np.asarray(y_true)
    s = np.asarray(score, dtype="float64")
    a = np.asarray(amount, dtype="float64")

    n_review = max(1, int(round(len(y) * k)))
    top = np.argsort(-s, kind="stable")[:n_review]

    caught = y[top].sum()
    caught_dollars = a[top][y[top] == 1].sum()
    label = f"{k:.0%}" if (k * 100).is_integer() else f"{k:.1%}"
    total_fraud = max(y.sum(), 1)
    total_fraud_dollars = max(a[y == 1].sum(), 1e-9)

    return {
        f"precision@{label}": caught / n_review,
        f"recall@{label}": caught / total_fraud,
        f"dollars@{label}": caught_dollars / total_fraud_dollars,
    }


def evaluate(y_true, score, amount, budgets: list[float] | None = None) -> dict:
    """Compute primary evaluation metrics (PR-AUC, ROC-AUC, Precision/Recall@k)."""
    if budgets is None:
        review = load_config().get("review", {"capacity": 0.01, "extra_budgets": [0.05]})
        budgets = [review["capacity"], *review.get("extra_budgets", [])]
    metrics = {
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
    }
    for k in budgets:
        metrics.update(top_k_report(y_true, score, amount, k))
    return {name: round(float(value), 4) for name, value in metrics.items()}


def time_slices(n_rows: int, n_slices: int) -> list[np.ndarray]:
    """Partition chronological row indices into contiguous slices."""
    return np.array_split(np.arange(n_rows), n_slices)


def metrics_by_period(y_true, score, amount, n_slices: int = 3) -> pd.DataFrame:
    """Track metric degradation across consecutive temporal slices."""
    y = pd.Series(np.asarray(y_true))
    s = np.asarray(score)
    a = np.asarray(amount)
    rows = []
    for i, ids in enumerate(time_slices(len(y), n_slices), start=1):
        row = {"slice": i, "rows": len(ids), "fraud_rate": round(float(y.iloc[ids].mean()), 4)}
        row.update(evaluate(y.iloc[ids], s[ids], a[ids]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("slice")


# =====================================================================
# 2. Business Cost Optimization & Threshold Selection
# =====================================================================

def cost_at_budget(y_true, score, amount, budget: float, costs: dict | None = None) -> dict:
    """Calculate net financial cost: review labor + customer decline friction + uncaught fraud."""
    costs = costs or load_config().get(
        "costs",
        {"review_cost_per_alert": 5.0, "false_decline_cost": 10.0, "fraud_cost_multiplier": 1.0},
    )
    y = np.asarray(y_true)
    s = np.asarray(score, dtype="float64")
    a = np.asarray(amount, dtype="float64")

    n_review = max(1, int(round(len(y) * budget)))
    reviewed = np.zeros(len(y), dtype=bool)
    reviewed[np.argsort(-s, kind="stable")[:n_review]] = True

    frauds_caught = int((reviewed & (y == 1)).sum())
    review_cost = n_review * costs["review_cost_per_alert"]
    friction_cost = int((reviewed & (y == 0)).sum()) * costs["false_decline_cost"]
    missed_cost = float(a[(~reviewed) & (y == 1)].sum()) * costs["fraud_cost_multiplier"]
    no_model_cost = float(a[y == 1].sum()) * costs["fraud_cost_multiplier"]
    total = review_cost + friction_cost + missed_cost
    return {
        "budget": budget,
        "reviewed": n_review,
        "frauds_caught": frauds_caught,
        "review_cost": review_cost,
        "friction_cost": friction_cost,
        "missed_fraud_cost": missed_cost,
        "total_cost": total,
        "no_model_cost": no_model_cost,
        "savings": no_model_cost - total,
    }


def cost_curve(
    y_true, score, amount, budgets: list[float] | None = None, costs: dict | None = None
) -> pd.DataFrame:
    """Compute financial costs across a grid of candidate review budgets."""
    budgets = budgets or load_config().get("review", {}).get(
        "cost_scan", [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
    )
    return pd.DataFrame([cost_at_budget(y_true, score, amount, b, costs) for b in budgets])


def best_budget(curve: pd.DataFrame) -> pd.Series:
    """Identify the cost-optimal review budget minimizing total net financial loss."""
    return curve.loc[curve["total_cost"].idxmin()]


# =====================================================================
# 3. Probability Calibration
# =====================================================================

def calibration_table(y_true, score, n_bins: int = 10) -> pd.DataFrame:
    """Calculate mean predicted vs observed fraud rates across quantile score bins."""
    data = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(score, dtype="float64")})
    data["bin"] = pd.qcut(data["p"].rank(method="first"), n_bins, labels=False)
    table = data.groupby("bin").agg(
        rows=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")
    )
    return table.reset_index()


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Compute Expected Calibration Error (ECE) weighted by bin volume."""
    weights = table["rows"] / table["rows"].sum()
    return float((weights * (table["mean_predicted"] - table["observed_rate"]).abs()).sum())


def fit_calibrator(score_valid, y_valid) -> IsotonicRegression:
    """Fit a monotonic isotonic regression calibrator on validation scores."""
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(np.asarray(score_valid, dtype="float64"), np.asarray(y_valid))
    return calibrator


def brier(y_true, score) -> float:
    """Calculate mean squared probability error (Brier score)."""
    return float(brier_score_loss(y_true, score))


# =====================================================================
# 4. Population Stability Index (PSI) & Drift Monitoring
# =====================================================================

def psi(expected, actual, bins: int = 10) -> float:
    """Compute Population Stability Index between baseline and production distributions."""
    expected = pd.Series(np.asarray(expected, dtype="float64"))
    actual = pd.Series(np.asarray(actual, dtype="float64"))

    reference = expected.dropna()
    edges = (
        np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        if len(reference)
        else np.array([])
    )
    if len(edges) < 3:
        edges = np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf

    def shares(values: pd.Series) -> np.ndarray:
        counts = np.histogram(values.dropna(), bins=edges)[0].tolist()
        counts.append(int(values.isna().sum()))
        return np.array(counts, dtype="float64") / max(len(values), 1)

    e, a = np.clip(shares(expected), 1e-4, None), np.clip(shares(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi_table(
    reference: pd.DataFrame, other: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Rank numeric features by population drift magnitude."""
    rows = [(col, psi(reference[col], other[col])) for col in columns]
    out = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    out["status"] = pd.cut(
        out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "some shift", "large shift"]
    )
    return out.reset_index(drop=True)


# =====================================================================
# 5. Global & Local Explainability (SHAP & Reason Codes)
# =====================================================================

def raw_name(feature: str) -> str:
    """Extract raw column name stripped of pipeline prefix and encoding suffixes."""
    name = feature.split("__", 1)[-1]
    return name.split("_missingindicator")[0]


def describe_feature(feature: str) -> str:
    """Translate technical feature names into plain-language business meanings."""
    name = raw_name(feature)
    if name in MEANING:
        return MEANING[name]
    for known in MEANING:
        if name.startswith(known + "_"):
            return f"{MEANING[known]} (one category)"
    if name[:1] == "C" and name[1:].isdigit():
        return "Count feature (masked by provider)"
    if name[:1] == "D" and name[1:].isdigit():
        return "Time-gap feature (masked by provider)"
    if name[:1] == "V" and name[1:].isdigit():
        return "Vesta engineered feature (masked by provider)"
    if name[:1] == "M" and name[1:].isdigit():
        return "Card/address match flag"
    if name.startswith("id_"):
        return "Identity/device attribute"
    return "Domain feature"


def feature_importance(pipeline) -> pd.Series:
    """Extract feature importance (split gain for tree models, coefficients for linear)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_[0])
    return pd.Series(values, index=names).sort_values(ascending=False)


def _shap_values(model, matrix: pd.DataFrame, background: pd.DataFrame | None = None) -> np.ndarray:
    """Extract SHAP contribution values for the positive fraud class."""
    import shap

    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, matrix if background is None else background)
    else:
        explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[1]
    elif getattr(values, "ndim", 2) == 3:
        values = values[:, :, 1]
    return np.asarray(values)


def shap_for(pipeline, X: pd.DataFrame, n_rows: int = 3000, seed: int = 42):
    """Compute SHAP values on a sample of transactions."""
    sample = X.sample(min(n_rows, len(X)), random_state=seed)
    matrix = pipeline.named_steps["prep"].transform(sample)
    return _shap_values(pipeline.named_steps["model"], matrix), matrix, sample


def shap_importance(values: np.ndarray, matrix: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value across features."""
    return pd.Series(np.abs(values).mean(axis=0), index=matrix.columns).sort_values(ascending=False)


def reason_codes(
    pipeline, X_rows: pd.DataFrame, top_n: int = 3, background: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Generate top human-readable reason codes for flagged transactions."""
    prep = pipeline.named_steps["prep"]
    matrix = prep.transform(X_rows)
    background_matrix = None if background is None else prep.transform(background)
    values = _shap_values(pipeline.named_steps["model"], matrix, background_matrix)

    score = pipeline.predict_proba(X_rows)[:, 1]
    rows = []
    for i in range(len(X_rows)):
        order = np.argsort(-values[i])[:top_n]
        row = {"score": round(float(score[i]), 4)}
        for rank, j in enumerate(order, start=1):
            feature = matrix.columns[j]
            raw = raw_name(feature)
            shown = X_rows.iloc[i][raw] if raw in X_rows.columns else matrix.iloc[i, j]
            row[f"reason_{rank}"] = f"{describe_feature(feature)} (value: {shown})"
        rows.append(row)
    return pd.DataFrame(rows, index=X_rows.index)


# =====================================================================
# 6. Evaluation Plots and Statistical Utilities
# =====================================================================

def save_figure(fig, name: str) -> None:
    """Save figure artifact to reports/figures/."""
    directory = project_path(load_config().get("paths", {}).get("figures", "reports/figures"))
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=130, bbox_inches="tight")


def plot_calibration(table: pd.DataFrame, ax=None):
    """Plot reliability diagram comparing mean predicted risk against empirical fraud rate."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4.5))
    top = float(max(table["mean_predicted"].max(), table["observed_rate"].max()))
    ax.plot([0, top], [0, top], "--", color="black", label="Perfect Calibration")
    ax.plot(table["mean_predicted"], table["observed_rate"], "o-", color="steelblue", label="Model")
    ax.set_xlabel("Mean Predicted Risk")
    ax.set_ylabel("Observed Fraud Rate")
    ax.legend()
    return ax


def plot_cost_curve(curve: pd.DataFrame, ax=None):
    """Plot net financial cost curve vs review budget capacity."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(curve["budget"] * 100, curve["total_cost"], "o-", color="steelblue", label="With Model")
    ax.axhline(curve["no_model_cost"].iloc[0], ls="--", color="black", label="Baseline (No Model)")
    best = curve.loc[curve["total_cost"].idxmin()]
    ax.scatter(
        [best["budget"] * 100], [best["total_cost"]], color="indianred", zorder=3, label="Cost-Optimal"
    )
    ax.set_xlabel("Share of Transactions Reviewed (%)")
    ax.set_ylabel("Total Net Cost ($)")
    ax.legend()
    return ax


def _labels(index) -> list[str]:
    return ["blank" if str(v) == "nan" else str(v) for v in index]


def plot_rate_bars(table: pd.DataFrame, overall_rate: float, title: str, ax=None):
    """Bar chart of fraud rate per category with 95% Wilson confidence intervals."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    rate = table["fraud_rate_%"].to_numpy()
    error = np.vstack([rate - table["ci_low_%"], table["ci_high_%"] - rate])
    ax.bar(_labels(table.index), rate, yerr=error, color="steelblue", capsize=3)
    ax.axhline(overall_rate, ls="--", color="black", label=f"Overall {overall_rate:.2f}%")
    ax.set_title(title)
    ax.set_ylabel("Fraud rate %")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    return ax


def plot_daily_rate(df: pd.DataFrame, target: str = "isFraud", ax=None):
    """Plot daily fraud rate with 7-day rolling average."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.5))
    day = df["TransactionDT"] // 86_400
    daily = df.groupby(day)[target].mean() * 100
    ax.plot(daily.index, daily.values, alpha=0.35, color="indianred", label="Daily")
    ax.plot(daily.index, daily.rolling(7).mean(), color="darkred", label="7-Day Rolling Avg")
    ax.axhline(df[target].mean() * 100, ls="--", color="black", label="Overall Mean")
    ax.set_xlabel("Day Index")
    ax.set_ylabel("Fraud Rate %")
    ax.legend()
    return ax


def plot_amount_by_class(df: pd.DataFrame, target: str = "isFraud", ax=None):
    """Class-conditional density plot on log(1 + amount)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    data = pd.DataFrame(
        {"log_amount": np.log1p(df["TransactionAmt"].astype("float64")), target: df[target]}
    )
    sns.kdeplot(
        data=data, x="log_amount", hue=target, common_norm=False, fill=True, alpha=0.3, ax=ax
    )
    ax.set_xlabel("log(1 + amount)")
    return ax


def plot_rate_by_decile(df: pd.DataFrame, col: str, target: str = "isFraud", ax=None):
    """Fraud rate by deciles of a numeric column."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    deciles = pd.qcut(df[col], 10, duplicates="drop")
    rates = df.groupby(deciles, observed=True)[target].mean() * 100
    ax.bar(range(1, len(rates) + 1), rates.values, color="indianred")
    ax.axhline(df[target].mean() * 100, ls="--", color="black")
    ax.set_xlabel(f"{col} decile (1 = lowest)")
    ax.set_ylabel("Fraud rate %")
    return ax


def wilson_interval(successes, n, z: float = 1.96):
    """Compute 95% Wilson score interval for binomial proportions."""
    successes = np.asarray(successes, dtype="float64")
    n = np.asarray(n, dtype="float64")
    safe_n = np.where(n == 0, np.nan, n)
    p = successes / safe_n
    denominator = 1 + z**2 / safe_n
    centre = (p + z**2 / (2 * safe_n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / safe_n + z**2 / (4 * safe_n**2)) / denominator
    return centre - half_width, centre + half_width


def rate_table(
    df: pd.DataFrame, col: str, target: str = "isFraud", top: int = 10, min_rows: int = 300
) -> pd.DataFrame:
    """Fraud rate table per category with Wilson 95% confidence intervals."""
    grouped = df.groupby(col, observed=True, dropna=False)[target].agg(rows="size", frauds="sum")
    low, high = wilson_interval(grouped["frauds"], grouped["rows"])
    grouped["fraud_rate_%"] = grouped["frauds"] / grouped["rows"] * 100
    grouped["ci_low_%"] = low * 100
    grouped["ci_high_%"] = high * 100
    grouped = grouped[grouped["rows"] >= min_rows]
    return grouped.sort_values("rows", ascending=False).head(top).round(2)


def chi_square_cramers_v(df: pd.DataFrame, col: str, target: str = "isFraud") -> dict:
    """Compute Chi-Square and Cramer's V nominal association."""
    values = df[col].astype("object").where(df[col].notna(), "blank")
    table = pd.crosstab(values, df[target])
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"column": col, "chi2": chi2, "p_value": p_value, "dof": dof, "cramers_v": cramers_v}


def two_proportion_ztest(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Two-sample z-test for difference in proportions."""
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    standard_error = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / standard_error
    return {"rate_1": p1, "rate_2": p2, "z": z, "p_value": 2 * stats.norm.sf(abs(z))}


def univariate_auc(
    df: pd.DataFrame,
    columns: list[str],
    target: str = "isFraud",
    min_rows: int = 1000,
    sample_rows: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute single-feature ROC-AUC across candidate numeric columns."""
    data = (
        df.sample(sample_rows, random_state=seed) if sample_rows and sample_rows < len(df) else df
    )
    y_all = data[target]
    rows = []
    for col in columns:
        present = data[col].notna()
        y = y_all[present]
        if present.sum() < min_rows or y.nunique() < 2 or data.loc[present, col].nunique() < 2:
            continue
        auc = roc_auc_score(y, data.loc[present, col].astype("float64"))
        rows.append((col, auc, abs(auc - 0.5), present.mean() * 100))
    out = pd.DataFrame(rows, columns=["feature", "auc", "strength", "coverage_%"])
    return out.sort_values("strength", ascending=False).reset_index(drop=True)


def blank_vs_present(
    df: pd.DataFrame,
    columns: list[str],
    target: str = "isFraud",
    min_share: float = 0.01,
    max_share: float = 0.99,
) -> pd.DataFrame:
    """Measure fraud rate differential between blank and populated feature values."""
    y = df[target]
    rows = []
    for col in columns:
        blank = df[col].isna()
        share = blank.mean()
        if not (min_share < share < max_share):
            continue
        rows.append(
            (
                col,
                share * 100,
                y[blank].mean() * 100,
                y[~blank].mean() * 100,
                int(y[blank].sum()),
            )
        )
    out = pd.DataFrame(
        rows,
        columns=["column", "blank_%", "fraud_if_blank_%", "fraud_if_present_%", "frauds_if_blank"],
    )
    out["gap_pp"] = out["fraud_if_present_%"] - out["fraud_if_blank_%"]
    return out.reindex(out["gap_pp"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )
