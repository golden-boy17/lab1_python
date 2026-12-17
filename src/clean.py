import logging
from pathlib import Path
import pandas as pd

from src.config import (
    RAW_CSV,
    INTERIM_PARQUET,
    TYPED_PARQUET,
    CLEAN_PARQUET,
    OPTIMAL_DTYPES,
    LOGS_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "cleaning.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    if "unnamed:_0" in df.columns:
        df = df.drop(columns=["unnamed:_0"])
    return df


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col, dtype in OPTIMAL_DTYPES.items():
        if col in df.columns:
            try:
                if dtype == "boolean":
                    df[col] = df[col].astype("boolean")
                elif dtype == "Int16":
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")
                else:
                    df[col] = df[col].astype(dtype)
            except Exception as e:
                log.warning("Не удалось привести %s к %s: %s", col, dtype, e)
    return df


def run_pipeline(raw_path: Path = RAW_CSV) -> None:
    log.info("Чтение исходного CSV: %s", raw_path)
    df = pd.read_csv(raw_path, low_memory=False, on_bad_lines="warn")
    raw_rows = len(df)
    raw_mem = df.memory_usage(deep=True).sum() / 1024**2
    log.info("Исходно: %d строк, %.2f МБ в памяти", raw_rows, raw_mem)

    df = standardize_columns(df)
    df.to_parquet(INTERIM_PARQUET, compression="snappy", index=False)

    # Приведение дат
    for date_col in ("date", "updated_on"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(
                df[date_col],
                format="%m/%d/%Y %I:%M:%S %p",
                errors="coerce",
            )

    # Оптимизация типов
    df = optimize_dtypes(df)
    typed_mem = df.memory_usage(deep=True).sum() / 1024**2
    df.to_parquet(TYPED_PARQUET, compression="snappy", index=False)
    log.info(
        "После оптимизации типов: %.2f МБ (экономия %.1f%%)",
        typed_mem,
        (1 - typed_mem / raw_mem) * 100,
    )

    # Удаление полных дубликатов и дубликатов по id
    before_dedup = len(df)
    df = df.drop_duplicates()
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"], keep="first")
    log.info("Удалено дубликатов: %d", before_dedup - len(df))

    # Удаление строк с пропусками в критичных полях
    crit_cols = [c for c in ("id", "date", "primary_type") if c in df.columns]
    before_drop = len(df)
    df = df.dropna(subset=crit_cols)
    log.info("Удалено строк с пустыми %s: %d", crit_cols, before_drop - len(df))

    # Сохранение очищенного датасета
    df.to_parquet(CLEAN_PARQUET, compression="snappy", index=False)
    clean_size = CLEAN_PARQUET.stat().st_size / 1024**2
    log.info(
        "Готово! Сохранено в %s: %d строк, размер файла %.2f МБ",
        CLEAN_PARQUET,
        len(df),
        clean_size,
    )


if __name__ == "__main__":
    run_pipeline()