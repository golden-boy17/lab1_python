from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR = BASE_DIR / "logs"

RAW_CSV = RAW_DIR / "Chicago_Crimes_2001_to_2004.csv"
SAMPLE_CSV = INTERIM_DIR / "sample_200k.csv"
INTERIM_PARQUET = INTERIM_DIR / "source.parquet"
TYPED_PARQUET = INTERIM_DIR / "source_typed.parquet"
CLEAN_PARQUET = PROCESSED_DIR / "clean.parquet"

OPTIMAL_DTYPES = {
    "id": "int32",
    "case_number": "string",
    "block": "string",
    "iucr": "category",
    "primary_type": "category",
    "description": "category",
    "location_description": "category",
    "arrest": "boolean",
    "domestic": "boolean",
    "beat": "Int16",
    "district": "Int16",
    "ward": "Int16",
    "community_area": "Int16",
    "fbi_code": "category",
    "year": "int16",
    "latitude": "float32",
    "longitude": "float32",
}

for d in (INTERIM_DIR, PROCESSED_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)