import logging
import sqlite3
from pathlib import Path
import pandas as pd

from src.config import CLEAN_PARQUET, PROCESSED_DIR, LOGS_DIR

DB_PATH = PROCESSED_DIR / "crimes.db"
TABLE_NAME = "crimes"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "db_load.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


def load_parquet_to_sqlite(
    parquet_path: Path = CLEAN_PARQUET,
    db_path: Path = DB_PATH,
) -> None:
    log.info("Чтение %s", parquet_path)
    df = pd.read_parquet(parquet_path)

    # SQLite не поддерживает category и nullable Int16/boolean напрямую —
    # приводим их к базовым типам для корректной записи
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str)
        elif str(df[col].dtype) in ("Int16", "boolean"):
            df[col] = df[col].astype("object")

    log.info("Загрузка %d строк в SQLite: %s", len(df), db_path)
    with sqlite3.connect(db_path) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False, chunksize=50_000)

        log.info("Создание индексов...")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_year ON {TABLE_NAME} (year)")
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_primary_type ON {TABLE_NAME} (primary_type)"
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_district ON {TABLE_NAME} (district)"
        )
        conn.commit()

        count = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
        log.info("Проверка: в таблице '%s' записано %d строк", TABLE_NAME, count)

        db_size = db_path.stat().st_size / 1024**2
        log.info("Размер файла БД: %.2f МБ", db_size)

        # Быстрый аналитический запрос
        query = f"""
        SELECT primary_type, COUNT(*) AS cnt
        FROM {TABLE_NAME}
        GROUP BY primary_type
        ORDER BY cnt DESC
        LIMIT 5
        """
        top5 = pd.read_sql_query(query, conn)
        log.info("Топ-5 типов преступлений:\n%s", top5.to_string(index=False))


if __name__ == "__main__":
    load_parquet_to_sqlite()