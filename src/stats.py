from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def load_data(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    if "hour" not in df.columns:
        df["hour"] = df["date"].dt.hour.astype("float64")
    return df


def bootstrap_median(values, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype="float64")
    arr = arr[~np.isnan(arr)]
    medians = np.empty(n_boot)
    n = len(arr)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        medians[i] = np.median(sample)
    return np.percentile(medians, [2.5, 97.5])


def distribution_summary(series: pd.Series, n_boot: int = 2000) -> dict:
    s = series.dropna().astype("float64")
    log_s = np.log1p(s.clip(lower=0))
    # Для ускорения бутстрапа на 1.8М строк берём фиксированную подвыборку 100k, если строк > 200k
    sample_for_boot = s.sample(n=100_000, random_state=42) if len(s) > 200_000 else s
    ci_low, ci_high = bootstrap_median(sample_for_boot, n_boot=n_boot, seed=42)
    return {
        "Среднее": round(float(s.mean()), 4),
        "Медиана": float(s.median()),
        "Асимметрия в исходной шкале": round(float(s.skew()), 4),
        "Асимметрия после log1p": round(float(log_s.skew()), 4),
        "95% бутстрап-интервал медианы": f"[{ci_low:.2f}; {ci_high:.2f}]",
        "Число повторов бутстрапа": n_boot,
    }


def test_h1_arrest_hour(df: pd.DataFrame) -> dict:
    """H1: различается ли час преступления при наличии и отсутствии ареста."""
    a = df.loc[df["arrest"] == True, "hour"].dropna()
    b = df.loc[df["arrest"] == False, "hour"].dropna()
    stat, pval = mannwhitneyu(a, b, alternative="two-sided")
    med_diff = float(a.median() - b.median())
    return {
        "test": "Манна-Уитни",
        "stat": float(stat),
        "pvalue": float(pval),
        "med_true": float(a.median()),
        "med_false": float(b.median()),
        "effect": f"разность медиан = {med_diff:+.1f} ч ({a.median():.1f} vs {b.median():.1f})",
    }


def test_h2_top_types(df: pd.DataFrame, top_n: int = 5) -> dict:
    """H2: различается ли час преступления между топ-5 типами преступлений."""
    top_types = df["primary_type"].value_counts().head(top_n).index.tolist()
    groups = {t: df.loc[df["primary_type"] == t, "hour"].dropna() for t in top_types}
    stat, pval = kruskal(*groups.values())

    pairs = [(a, b) for i, a in enumerate(top_types) for b in top_types[i + 1 :]]
    raw_p = [mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs]
    reject, adj_p, _, _ = multipletests(raw_p, method="holm")

    return {
        "test": "Краскела-Уоллиса + Холм",
        "stat": float(stat),
        "pvalue": float(pval),
        "total_pairs": len(pairs),
        "significant_pairs": int(reject.sum()),
        "top_types": top_types,
        "medians": {k: float(v.median()) for k, v in groups.items()},
    }


def test_h3_arrest_share_date(df: pd.DataFrame, split_date: str = "2003-01-01") -> dict:
    """H3: изменилась ли доля арестов до и после 2003-01-01."""
    dt = pd.Timestamp(split_date)
    before = df[df["date"] < dt]["arrest"].dropna()
    after = df[df["date"] >= dt]["arrest"].dropna()
    count = np.array([int((before == True).sum()), int((after == True).sum())])
    nobs = np.array([len(before), len(after)])
    stat, pval = proportions_ztest(count, nobs)
    p1, p2 = count[0] / nobs[0] * 100, count[1] / nobs[1] * 100
    return {
        "test": "z-тест долей",
        "stat": float(stat),
        "pvalue": float(pval),
        "pct_before": round(p1, 2),
        "pct_after": round(p2, 2),
        "effect": f"разность долей = {p2 - p1:+.2f} п.п. ({p1:.2f}% -> {p2:.2f}%)",
    }