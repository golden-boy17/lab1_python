import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PARQUET = ROOT / "data" / "processed" / "clean.parquet"
FEATURES_PARQUET = ROOT / "data" / "processed" / "features.parquet"

TOKEN_RE = re.compile(r"[a-z]+")
STOP_WORDS = {
    "the", "and", "for", "with", "from", "over", "under", "to", "of", "in", "on", "at", "by", "or",
}
NUM_ENTITY_RE = re.compile(r"\$\s?\d+|\d+\s?(?:oz|lb|gm|kg|mm|cal|mph|ft)", re.I)
CODE_ENTITY_RE = re.compile(r"\b[a-z]{1,2}\d{2,}\b", re.I)


def clean_text_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.lower().str.strip()


def tokenize(text: str) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]


def top_words_and_bigrams(texts: pd.Series, top_n: int = 30) -> tuple[list, list]:
    freq, pairs = Counter(), Counter()
    for t in clean_text_series(texts):
        ws = tokenize(t)
        freq.update(ws)
        pairs.update(zip(ws, ws[1:]))
    return freq.most_common(top_n), [(" ".join(p), c) for p, c in pairs.most_common(top_n)]


def top_tfidf_by_group(
    df: pd.DataFrame,
    text_col: str,
    group_col: str,
    groups: list[str],
    top_n: int = 5,
) -> dict[str, list[str]]:
    sub = df[df[group_col].isin(groups)].copy()
    texts = clean_text_series(sub[text_col])
    vec = TfidfVectorizer(max_features=2000, stop_words="english", min_df=5)
    X = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    overall_mean = np.asarray(X.mean(axis=0)).ravel()

    out = {}
    for g in groups:
        mask = (sub[group_col] == g).to_numpy()
        group_mean = np.asarray(X[mask].mean(axis=0)).ravel()
        diff = group_mean - overall_mean
        top_idx = np.argsort(diff)[::-1][:top_n]
        out[g] = [str(vocab[i]) for i in top_idx]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # Ключ и цели
    if "id" in df.columns:
        out["id"] = df["id"]
    out["hour"] = df["date"].dt.hour.astype("int16")
    out["primary_type"] = df["primary_type"].astype("string")
    out["arrest"] = df["arrest"].fillna(False).astype("int8")

    # 1. Дата (6 признаков)
    dt = df["date"]
    out["year"] = dt.dt.year.astype("int16")
    out["month"] = dt.dt.month.astype("int8")
    out["day"] = dt.dt.day.astype("int8")
    out["dayofweek"] = dt.dt.dayofweek.astype("int8")
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype("int8")
    out["days_since_start"] = (dt - dt.min()).dt.days.astype("int32")

    # 2. Исходные числовые (3 признака)
    for col in ["beat", "district", "ward", "community_area"]:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype("float32")

    # 3. Категории — частотное кодирование (4 признака)
    for col in ["primary_type", "description", "location_description", "iucr"]:
        if col in df.columns:
            freq = df[col].value_counts(normalize=True)
            out[f"{col}_freq"] = df[col].map(freq).fillna(0.0).astype("float32")

    # 4. Агрегаты по группе (БЕЗ использования целевой переменной hour!)
    if "district" in df.columns and "beat" in df.columns:
        dist_cnt = df["district"].value_counts()
        out["district_count"] = df["district"].map(dist_cnt).fillna(0).astype("int32")
        dist_beat_med = df.groupby("district", observed=True)["beat"].transform("median")
        out["district_beat_median"] = dist_beat_med.fillna(-1).astype("float32")
        out["beat_diff_from_dist_med"] = (out["beat"] - out["district_beat_median"]).astype("float32")

    # 5. Текст (из столбца description)
    txt = clean_text_series(df["description"]) if "description" in df.columns else pd.Series("", index=df.index)
    out["text_len"] = txt.str.len().astype("int32")
    out["word_count"] = txt.str.split().str.len().astype("int16")
    out["entity_num_count"] = txt.str.count(NUM_ENTITY_RE).astype("int8")
    out["entity_code_count"] = txt.str.count(CODE_ENTITY_RE).astype("int8")
    for kw in ["over", "under", "simple", "aggravated", "poss", "retail"]:
        out[f"has_{kw}"] = txt.str.contains(rf"\b{kw}\b", regex=True).astype("int8")

    # Простой флаг domestic
    if "domestic" in df.columns:
        out["domestic"] = df["domestic"].fillna(False).astype("int8")

    return out


def main() -> None:
    df = pd.read_parquet(CLEAN_PARQUET)
    feats = build_features(df)
    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(FEATURES_PARQUET, index=False)
    print(f"Сохранено {FEATURES_PARQUET}: {len(feats)} строк, {feats.shape[1]} колонок")


if __name__ == "__main__":
    main()