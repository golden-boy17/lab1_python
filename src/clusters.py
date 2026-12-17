from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "month", "dayofweek", "is_weekend",
    "beat", "district", "ward", "community_area", "domestic",
    "primary_type_freq", "description_freq", "location_description_freq",
    "text_len", "word_count", "entity_num_count",
    "has_over", "has_under", "has_simple", "has_aggravated", "has_poss", "has_retail",
]


def load_cluster_sample(parquet_path: Path, n_sample: int = 30_000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pd.read_parquet(parquet_path)
    cols = [c for c in CLUSTER_FEATURES if c in df.columns]
    sample = df.sample(n=min(n_sample, len(df)), random_state=seed).reset_index(drop=True)
    X_scaled = StandardScaler().fit_transform(sample[cols].fillna(0))
    return sample, X_scaled, cols


def search_kmeans(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 10, seed: int = 42) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)), random_state=seed)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    return pd.DataFrame(rows)


def run_dbscan(X_scaled: np.ndarray, eps: float = 2.0, min_samples: int = 15, seed: int = 42) -> dict:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)
    noise_share = float((labels == -1).mean() * 100.0)
    unique_clusters = sorted(set(labels) - {-1})
    sil = None
    if len(unique_clusters) >= 2:
        mask = labels != -1
        sil = float(silhouette_score(
            X_scaled[mask], labels[mask],
            sample_size=min(10_000, int(mask.sum())),
            random_state=seed,
        ))
    return {
        "eps": eps,
        "n_clusters": len(unique_clusters),
        "noise_pct": round(noise_share, 2),
        "silhouette": round(sil, 4) if sil is not None else None,
        "labels": labels,
    }


def fit_kmeans_and_pca(X_scaled: np.ndarray, k: int = 4, seed: int = 42):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X_scaled)
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)
    return labels, coords, pca.explained_variance_ratio_


def cluster_profiles(sample: pd.DataFrame, X_scaled: np.ndarray, cols: list[str], labels: np.ndarray) -> pd.DataFrame:
    z_df = pd.DataFrame(X_scaled, columns=cols)
    z_df["cluster"] = labels
    rows = []
    for c in sorted(set(labels)):
        mask = labels == c
        means = z_df.loc[mask, cols].mean()
        top_feats = means.abs().sort_values(ascending=False).head(3).index
        desc = ", ".join(
            f"{f} ({'выше' if means[f] > 0 else 'ниже'} ср., z={means[f]:+.2f})"
            for f in top_feats
        )
        rows.append({
            "Кластер": c,
            "Размер, %": round(float(mask.mean() * 100.0), 2),
            "Отличительные признаки": desc,
            "Медиана hour": float(sample.loc[mask, "hour"].median()),
        })
    return pd.DataFrame(rows)