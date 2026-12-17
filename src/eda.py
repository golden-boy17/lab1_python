import time
from pathlib import Path
import numpy as np
import pandas as pd


def load_clean_data(parquet_path: Path) -> pd.DataFrame:
    """Загружает очищенный датасет и добавляет числовой признак hour (0..23)."""
    df = pd.read_parquet(parquet_path)
    if "hour" not in df.columns:
        df["hour"] = df["date"].dt.hour.astype("float64")
    return df


def target_summary(series: pd.Series) -> dict:
    """Таблица 1: сводка целевой переменной."""
    s = series.dropna()
    q1 = float(s.quantile(0.25))
    median = float(s.median())
    mean = float(s.mean())
    q3 = float(s.quantile(0.75))
    if mean > median:
        skew = "вправо (среднее > медианы)"
    elif mean < median:
        skew = "влево (среднее < медианы)"
    else:
        skew = "симметрично"
    return {
        "Число наблюдений": int(s.count()),
        "Число пропусков": int(series.isna().sum()),
        "Минимум": float(s.min()),
        "Первый квартиль (Q1)": q1,
        "Медиана": median,
        "Среднее": round(mean, 4),
        "Третий квартиль (Q3)": q3,
        "Максимум": float(s.max()),
        "Скошенность": skew,
    }


def monthly_dynamics(df: pd.DataFrame, target_col: str = "hour") -> pd.DataFrame:
    """Таблица 2: динамика по месяцам с сохранением пустых периодов."""
    period = df["date"].dt.to_period("M")
    grouped = (
        df.groupby(period)[target_col]
        .agg(count="count", median="median", mean="mean")
    )
    full_range = pd.period_range(period.min(), period.max(), freq="M")
    grouped = grouped.reindex(full_range)
    grouped["count"] = grouped["count"].fillna(0).astype(int)
    grouped.index = grouped.index.to_timestamp()
    grouped.index.name = "period"
    return grouped.reset_index()


def group_aggregates(
    df: pd.DataFrame,
    group_col: str = "primary_type",
    target_col: str = "hour",
) -> pd.DataFrame:
    """Таблица 3: агрегаты по группам (все категории раздельно)."""
    g = df.groupby(group_col, observed=True)[target_col]
    res = pd.DataFrame({
        "count": g.size(),
        "median": g.median(),
        "mean": g.mean().round(3),
        "null_pct": (g.apply(lambda s: s.isna().mean()) * 100).round(2),
    })
    res["share_pct"] = (res["count"] / len(df) * 100).round(2)
    return res.sort_values("count", ascending=False).reset_index()


def anomaly_masks(series: pd.Series) -> dict:
    """Два правила аномалий: IQR (1.5 * размах) и z-оценка (|z| > 3)."""
    s = series.astype("float64")
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask_iqr = (s < lower) | (s > upper)

    mean = s.mean()
    std = s.std()
    mask_z = ((s - mean).abs() / std) > 3 if std and std > 0 else pd.Series(False, index=s.index)

    mask_both = mask_iqr & mask_z
    n = len(s)
    return {
        "iqr_mask": mask_iqr,
        "z_mask": mask_z,
        "both_mask": mask_both,
        "bounds_iqr": (float(lower), float(upper)),
        "table": pd.DataFrame([
            {
                "Правило": f"IQR [{lower:.2f}; {upper:.2f}]",
                "Число отмеченных": int(mask_iqr.sum()),
                "Доля, %": round(mask_iqr.sum() / n * 100, 4),
                "Совпало со вторым": int(mask_both.sum()),
            },
            {
                "Правило": "|z| > 3",
                "Число отмеченных": int(mask_z.sum()),
                "Доля, %": round(mask_z.sum() / n * 100, 4),
                "Совпало со вторым": int(mask_both.sum()),
            },
            {
                "Правило": "Пересечение",
                "Число отмеченных": int(mask_both.sum()),
                "Доля, %": round(mask_both.sum() / n * 100, 4),
                "Совпало со вторым": int(mask_both.sum()),
            },
        ]),
    }


def mean_loop(values) -> float:
    total = 0.0
    count = 0
    for value in values:
        if value == value:  # пропуск не равен себе
            total += float(value)
            count += 1
    return total / count


def mean_numpy(values) -> float:
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values) -> float:
    func(values)  # прогрев кэша
    marks = []
    for _ in range(3):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[1]