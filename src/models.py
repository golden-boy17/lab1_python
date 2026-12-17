import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PARQUET = ROOT / "data" / "processed" / "features.parquet"
MODELS_DIR = ROOT / "models"

NUMERIC_FEATURES = [
    "year", "month", "day", "dayofweek", "is_weekend", "days_since_start",
    "beat", "district", "ward", "community_area", "domestic",
    "primary_type_freq", "description_freq", "location_description_freq", "iucr_freq",
    "district_count", "district_beat_median", "beat_diff_from_dist_med",
    "text_len", "word_count", "entity_num_count", "entity_code_count",
    "has_over", "has_under", "has_simple", "has_aggravated", "has_poss", "has_retail",
]
CAT_FEATURES = ["primary_type"]

# Колонки, исключённые как ключ или источник утечки:
# id — технический ключ
# arrest — исключается при обучении регрессии (статус ареста может быть известен уже после события/реагирования)
# hour — исключается при классификации arrest (иначе пересечение целей)


def load_model_sample(parquet_path: Path = FEATURES_PARQUET, n_sample: int = 40_000, seed: int = 42) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("days_since_start").reset_index(drop=True)
    if len(df) > n_sample:
        # Берём стратифицированную по времени подвыборку с сохранением порядка
        idx = np.sort(np.random.default_rng(seed).choice(len(df), size=n_sample, replace=False))
        df = df.iloc[idx].reset_index(drop=True)
    return df


def split_time(df: pd.DataFrame, test_frac: float = 0.2):
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def train_regression_models(train_df: pd.DataFrame, test_df: pd.DataFrame):
    cols = [c for c in NUMERIC_FEATURES + CAT_FEATURES if c in train_df.columns]
    num_c = [c for c in NUMERIC_FEATURES if c in cols]
    cat_c = [c for c in CAT_FEATURES if c in cols]

    X_tr, y_tr = train_df[cols], train_df["hour"].astype("float64")
    X_te, y_te = test_df[cols], test_df["hour"].astype("float64")

    models = {
        "Baseline": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("reg", DummyRegressor(strategy="median"))]),
        "Линейная (Ridge)": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("reg", Ridge(alpha=10.0))]),
        "Деревья (HistGB)": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("reg", HistGradientBoostingRegressor(max_depth=8, random_state=42))]),
    }

    rows = []
    fitted = {}
    for name, pipe in models.items():
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="neg_mean_absolute_error")
        cv_mae = -cv
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        fitted[name] = pipe
        rows.append({
            "Задача": "Регрессия (hour)",
            "Модель": name,
            "CV MAE (среднее ± std)": f"{cv_mae.mean():.3f} ± {cv_mae.std():.3f}",
            "Тест MAE": round(float(mean_absolute_error(y_te, pred)), 3),
            "Тест RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
            "Тест R2": round(float(r2_score(y_te, pred)), 4),
        })
    return pd.DataFrame(rows), fitted["Деревья (HistGB)"], X_te, y_te


def train_classification_models(train_df: pd.DataFrame, test_df: pd.DataFrame):
    cols = [c for c in NUMERIC_FEATURES + CAT_FEATURES if c in train_df.columns]
    num_c = [c for c in NUMERIC_FEATURES if c in cols]
    cat_c = [c for c in CAT_FEATURES if c in cols]

    X_tr, y_tr = train_df[cols], train_df["arrest"].astype("int8")
    X_te, y_te = test_df[cols], test_df["arrest"].astype("int8")

    models = {
        "Baseline": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Линейная (LogReg)": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("clf", LogisticRegression(max_iter=500, random_state=42))]),
        "Деревья (HistGB)": Pipeline([("prep", make_preprocessor(num_c, cat_c)), ("clf", HistGradientBoostingClassifier(max_depth=8, random_state=42))]),
    }

    rows = []
    fitted = {}
    for name, pipe in models.items():
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="f1_macro")
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        fitted[name] = pipe
        rows.append({
            "Задача": "Классификация (arrest)",
            "Модель": name,
            "CV F1 macro (среднее ± std)": f"{cv.mean():.3f} ± {cv.std():.3f}",
            "Тест F1 macro": round(float(f1_score(y_te, pred, average="macro")), 3),
            "Тест Accuracy": round(float(accuracy_score(y_te, pred)), 3),
        })
    cm = confusion_matrix(y_te, fitted["Деревья (HistGB)"].predict(X_te))
    return pd.DataFrame(rows), fitted["Деревья (HistGB)"], X_te, y_te, cm


def tree_overfitting_curve(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    num_c = [c for c in NUMERIC_FEATURES if c in train_df.columns]
    X_tr, y_tr = train_df[num_c].fillna(0), train_df["hour"].astype("float64")
    X_te, y_te = test_df[num_c].fillna(0), test_df["hour"].astype("float64")

    rows = []
    for d in [1, 2, 4, 8, 16, None]:
        dt = DecisionTreeRegressor(max_depth=d, random_state=42)
        dt.fit(X_tr, y_tr)
        tr_mae = mean_absolute_error(y_tr, dt.predict(X_tr))
        te_mae = mean_absolute_error(y_te, dt.predict(X_te))
        rows.append({
            "Глубина дерева": str(d) if d is not None else "без ограничения",
            "Обучающая часть (MAE)": round(float(tr_mae), 3),
            "Тестовая часть (MAE)": round(float(te_mae), 3),
        })
    return pd.DataFrame(rows)


def compute_and_save_importance(model, X_test: pd.DataFrame, y_test: pd.Series, out_path: Path, n_top: int = 10) -> pd.DataFrame:
    res = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    top = sorted(zip(X_test.columns, res.importances_mean), key=lambda p: p[1], reverse=True)[:n_top]
    rows = [{"feature": str(n), "importance": float(v)} for n, v in top]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    return pd.DataFrame(rows)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_model_sample(FEATURES_PARQUET, n_sample=40_000, seed=42)
    train_df, test_df = split_time(df, test_frac=0.2)

    reg_t, reg_best, X_te_r, y_te_r = train_regression_models(train_df, test_df)
    clf_t, clf_best, X_te_c, y_te_c, _ = train_classification_models(train_df, test_df)

    joblib.dump(reg_best, MODELS_DIR / "regressor.joblib")
    joblib.dump(clf_best, MODELS_DIR / "classifier.joblib")
    imp_df = compute_and_save_importance(clf_best, X_te_c, y_te_c, MODELS_DIR / "importance.json", n_top=10)

    print("Модели сохранены в", MODELS_DIR)
    print(reg_t.to_string(index=False))
    print(clf_t.to_string(index=False))
    print("\nТоп-5 признаков (classification):\n", imp_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()