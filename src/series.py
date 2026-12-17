from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def build_monthly_series(parquet_path: Path, date_col: str = "date") -> pd.Series:
    df = pd.read_parquet(parquet_path, columns=[date_col])
    counts = df.set_index(date_col).resample("MS").size()
    counts.name = "records"
    return counts


def build_group_indices(
    parquet_path: Path,
    groups: list[str],
    date_col: str = "date",
    group_col: str = "primary_type",
) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path, columns=[date_col, group_col])
    df = df[df[group_col].isin(groups)]
    idx_df = {}
    for g in groups:
        s = df[df[group_col] == g].set_index(date_col).resample("MS").size()
        base = s.iloc[:4].mean()
        idx_df[g] = (s / base * 100.0).round(2) if base > 0 else s * 0.0
    return pd.DataFrame(idx_df)


def smooth_series(series: pd.Series, window: int = 3, alpha: float = 0.3) -> pd.DataFrame:
    return pd.DataFrame({
        "series": series,
        "rolling_mean": series.rolling(window, center=True).mean(),
        "rolling_median": series.rolling(window, center=True).median(),
        "ewm": series.ewm(alpha=alpha).mean(),
    })


def decompose_and_outliers(series: pd.Series, period: int = 12):
    parts = seasonal_decompose(series, model="additive", period=period)
    resid = parts.resid.dropna()
    spread = 1.4826 * (resid - resid.median()).abs().median()
    outliers = resid[(resid - resid.median()).abs() > 3 * spread]
    return parts, outliers


def find_changepoint(series: pd.Series, w: int = 6):
    diffs = {}
    for i in range(w, len(series) - w):
        before = series.iloc[i - w : i].mean()
        after = series.iloc[i : i + w].mean()
        diffs[series.index[i]] = abs(after - before)
    best_date = max(diffs, key=diffs.get)
    return best_date, float(diffs[best_date])


def naive_forecasts(series: pd.Series, h: int = 6, season: int = 12, k: int = 4):
    train, tail = series[:-h], series[-h:]
    last = np.repeat(train.iloc[-1], h)
    seasonal = train.iloc[-season:].to_numpy()[:h]
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return tail, {
        "Последнее значение": last,
        "Сезонный наивный прогноз": seasonal,
        f"Среднее за k={k}": mean_k,
    }


def calc_mae(fact, pred) -> float:
    return float(np.mean(np.abs(np.asarray(fact) - np.asarray(pred))))


def calc_mape(fact, pred) -> float | None:
    f = np.asarray(fact, dtype="float64")
    if (f == 0).any():
        return None
    return float(np.mean(np.abs((f - np.asarray(pred)) / f)) * 100.0)