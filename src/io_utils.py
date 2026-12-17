import time
import logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def make_sample_csv(raw_path: Path, sample_path: Path, n_rows: int = 200_000) -> None:
    """Потоковое создание отладочного среза без загрузки всего файла в память."""
    with open(raw_path, "r", encoding="utf-8", errors="replace") as fin, \
         open(sample_path, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i > n_rows:
                break
            fout.write(line)
    log.info("Создан срез %s (%d строк)", sample_path, n_rows)


def _median_time(func, repeats: int = 3) -> float:
    func()  # прогрев дискового кэша
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def benchmark_formats(csv_path: Path, out_dir: Path) -> pd.DataFrame:
    """Сравнение CSV, Pickle, Feather и Parquet (Таблица 6)."""
    df = pd.read_csv(csv_path, low_memory=False)
    pkl_path = out_dir / "bench.pkl"
    fth_path = out_dir / "bench.feather"
    pq_path = out_dir / "bench.parquet"
    cols3 = list(df.columns[:3])

    csv_size = csv_path.stat().st_size / 1024**2
    results = [
        {
            "format": "CSV (исходный)",
            "size_mb": round(csv_size, 2),
            "write_s": None,
            "read_s": round(_median_time(lambda: pd.read_csv(csv_path, low_memory=False)), 3),
            "ratio_to_csv": 1.00,
        },
        {
            "format": "Pickle",
            "write_s": round(_median_time(lambda: df.to_pickle(pkl_path)), 3),
            "read_s": round(_median_time(lambda: pd.read_pickle(pkl_path)), 3),
            "size_mb": round(pkl_path.stat().st_size / 1024**2, 2),
        },
        {
            "format": "Feather",
            "write_s": round(_median_time(lambda: df.to_feather(fth_path)), 3),
            "read_s": round(_median_time(lambda: pd.read_feather(fth_path)), 3),
            "size_mb": round(fth_path.stat().st_size / 1024**2, 2),
        },
        {
            "format": "Parquet (snappy)",
            "write_s": round(_median_time(lambda: df.to_parquet(pq_path, compression="snappy")), 3),
            "read_s": round(_median_time(lambda: pd.read_parquet(pq_path)), 3),
            "size_mb": round(pq_path.stat().st_size / 1024**2, 2),
        },
        {
            "format": "Parquet (3 столбца)",
            "write_s": None,
            "read_s": round(_median_time(lambda: pd.read_parquet(pq_path, columns=cols3)), 3),
            "size_mb": round(pq_path.stat().st_size / 1024**2, 2),
        },
    ]
    for r in results[1:]:
        r["ratio_to_csv"] = round(r["size_mb"] / csv_size, 2)

    return pd.DataFrame(results)