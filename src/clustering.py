from __future__ import annotations

import logging
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import (
    CLUSTER_DIR, FCM_EPSILON, FCM_FUZZINESS, FCM_MAX_ITER,
    N_CLUSTERS, PCA_COMPONENTS,
)

logger = logging.getLogger(__name__)


class FuzzyCMeans:
    def __init__(
        self,
        n_clusters: int = N_CLUSTERS,
        m: float = FCM_FUZZINESS,
        max_iter: int = FCM_MAX_ITER,
        epsilon: float = FCM_EPSILON,
        random_state: int = 42,
    ) -> None:
        if m <= 1:
            raise ValueError(
                f"Fuzziness parameter m must be > 1 for fuzzy c-means, got {m}."
            )
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.random_state = random_state
        self.centers_: Optional[np.ndarray] = None
        self.membership_: Optional[np.ndarray] = None
        self.objective_history_: List[float] = []

    def _init_membership(self, n_samples: int) -> np.ndarray:
        rng = np.random.RandomState(self.random_state)
        return rng.dirichlet(np.ones(self.n_clusters), size=n_samples)

    def _compute_centers(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        Um = U ** self.m
        numerator = Um.T @ X
        denominator = Um.sum(axis=0, keepdims=True).T
        return numerator / denominator

    def _compute_distances(self, X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        X_sq = np.einsum('ij,ij->i', X, X)[:, None]
        C_sq = np.einsum('ij,ij->i', centers, centers)[None, :]
        cross = X @ centers.T
        dist_sq = np.maximum(X_sq + C_sq - 2.0 * cross, 0.0)
        return np.sqrt(dist_sq + 1e-10)

    def _update_membership(self, distances: np.ndarray) -> np.ndarray:
        exp = 2.0 / (self.m - 1.0)
        zero_mask = distances < 1e-10
        rows_with_zero = zero_mask.any(axis=1)
        inv_dist_exp = distances ** (-exp)
        denom = inv_dist_exp.sum(axis=1, keepdims=True)
        U = inv_dist_exp / denom
        if rows_with_zero.any():
            U[rows_with_zero] = zero_mask[rows_with_zero].astype(float)
        return U

    def _objective(self, X: np.ndarray, U: np.ndarray, centers: np.ndarray) -> float:
        d = self._compute_distances(X, centers)
        return float(np.sum((U ** self.m) * (d ** 2)))

    def fit(self, X: np.ndarray) -> "FuzzyCMeans":
        n_samples = X.shape[0]
        U = self._init_membership(n_samples)

        for iteration in range(self.max_iter):
            centers = self._compute_centers(X, U)
            distances = self._compute_distances(X, centers)
            U_new = self._update_membership(distances)
            obj = self._objective(X, U_new, centers)
            self.objective_history_.append(obj)
            max_delta = float(np.abs(U_new - U).max())
            U = U_new

            if (iteration + 1) % 10 == 0 or iteration == 0:
                logger.info(
                    "  FCM iter %3d | objective = %12.2f | max_delta_u = %.2e",
                    iteration + 1, obj, max_delta,
                )

            if max_delta < self.epsilon:
                logger.info("  Converged at iteration %d", iteration + 1)
                break
        else:
            logger.info("  Reached max_iter=%d", self.max_iter)

        self.centers_ = centers
        self.membership_ = U

        # Warn if memberships look degenerate (uniform across all clusters).
        mean_max_membership = float(np.max(U, axis=1).mean())
        if mean_max_membership < (1.0 / self.n_clusters) + 0.05:
            logger.warning(
                "FCM produced near-uniform memberships (mean max=%.4f, expected >%.4f). "
                "Consider re-running with different init, larger max_iter, or checking PCA output.",
                mean_max_membership, 1.0 / self.n_clusters,
            )
        return self

    def predict(self, X: np.ndarray, centers: Optional[np.ndarray] = None) -> np.ndarray:
        c = centers if centers is not None else self.centers_
        if c is None:
            raise RuntimeError("FCM is not fitted yet.")
        d = self._compute_distances(X, c)
        return self._update_membership(d)

    def hard_labels(self) -> np.ndarray:
        if self.membership_ is None:
            raise RuntimeError(
                "FCM is not fitted yet. Call fit() before hard_labels()."
            )
        return np.argmax(self.membership_, axis=1)


class ClusteringPipeline:
    def __init__(self, n_clusters: int = N_CLUSTERS, pca_components: int = PCA_COMPONENTS) -> None:
        self.n_clusters = n_clusters
        self.pca = PCA(n_components=pca_components, random_state=42)
        self.fcm = FuzzyCMeans(n_clusters=n_clusters)
        self.is_fitted = False

    def fit(self, embeddings: np.ndarray) -> "ClusteringPipeline":
        logger.info("PCA: %dd -> %dd ...", embeddings.shape[1], PCA_COMPONENTS)
        X_pca = self.pca.fit_transform(embeddings)
        explained = self.pca.explained_variance_ratio_.sum()
        logger.info("  Explained variance: %.1f%%", explained * 100)
        logger.info("FCM: k=%d, m=%s ...", self.n_clusters, self.fcm.m)
        self.fcm.fit(X_pca)
        self.is_fitted = True
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Pipeline not fitted.")
        X_pca = self.pca.transform(embeddings)
        return self.fcm.predict(X_pca)

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        self.fit(embeddings)
        return self.fcm.membership_

    @staticmethod
    def dominant_cluster(membership: np.ndarray) -> int:
        return int(np.argmax(membership))

    def save(self, directory: Path = CLUSTER_DIR) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "pipeline.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Clustering pipeline saved -> %s", path)

    @classmethod
    def load(cls, directory: Path = CLUSTER_DIR) -> "ClusteringPipeline":
        """
        Load a fitted pipeline from disk.

        Security note: this uses pickle.load, which can execute arbitrary code
        if the file has been tampered with. Only load pipeline.pkl files from
        the trusted data/ directory generated by python -m scripts.ingest on this machine.
        Never load a pipeline.pkl received from an untrusted source.
        """
        requested_dir = Path(directory).resolve()
        trusted_dir = CLUSTER_DIR.resolve()
        if requested_dir != trusted_dir:
            logger.warning(
                "Ignoring untrusted clustering directory %s; using %s instead.",
                requested_dir,
                trusted_dir,
            )

        path = CLUSTER_DIR / "pipeline.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"No clustering pipeline at {path}. Run python -m scripts.ingest first."
            )
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Clustering pipeline loaded <- %s", path)
        return obj


def elbow_analysis(
    embeddings: np.ndarray,
    k_range: range = range(5, 25, 2),
    max_iter_per_k: int = 60,
    sample_size: int = 4000,
) -> Dict:
    X = PCA(n_components=PCA_COMPONENTS, random_state=42).fit_transform(embeddings)
    rng = np.random.RandomState(42)
    sil_idx = rng.choice(len(X), min(sample_size, len(X)), replace=False)
    results: Dict = {"k": [], "objective": [], "silhouette": []}

    for k in k_range:
        logger.info("\nElbow sweep k=%d ...", k)
        fcm = FuzzyCMeans(n_clusters=k, max_iter=max_iter_per_k, random_state=42)
        fcm.fit(X)
        final_obj = fcm.objective_history_[-1]
        hard = fcm.hard_labels()
        sil = silhouette_score(X[sil_idx], hard[sil_idx], metric="euclidean")
        results["k"].append(k)
        results["objective"].append(round(final_obj, 4))
        results["silhouette"].append(round(float(sil), 6))
        logger.info("  k=%2d | objective=%12.2f | silhouette=%.4f", k, final_obj, sil)

    return results


def analyze_clusters(
    membership: np.ndarray,
    texts: List[str],
    labels: List[int],
    target_names: List[str],
    top_docs_per_cluster: int = 3,
) -> Dict:
    n, k = membership.shape
    eps = 1e-12
    if k <= 1:
        entropy = -np.sum(membership * np.log(membership + eps), axis=1)
        norm_entropy = np.zeros(n)
    else:
        entropy = -np.sum(membership * np.log(membership + eps), axis=1)
        norm_entropy = entropy / np.log(k)

    result: Dict = {
        "n_documents": n,
        "n_clusters": k,
        "entropy_stats": {
            "mean": round(float(entropy.mean()), 4),
            "std": round(float(entropy.std()), 4),
            "fraction_high_uncertainty": round(float((norm_entropy > 0.7).mean()), 4),
        },
    }

    clusters = []
    for c in range(k):
        mem_c = membership[:, c]
        top_idx = np.argsort(mem_c)[-top_docs_per_cluster:][::-1]
        core_docs = [
            {
                "text_preview": texts[i][:300].replace("\n", " "),
                "membership_degree": round(float(mem_c[i]), 4),
                "true_category": target_names[labels[i]],
            }
            for i in top_idx
        ]
        label_weight = np.zeros(len(target_names))
        for i, lbl in enumerate(labels):
            label_weight[lbl] += mem_c[i]
        label_weight /= label_weight.sum() + eps
        top5_labels = np.argsort(label_weight)[-5:][::-1]
        dominant_labels = {
            target_names[l]: round(float(label_weight[l]), 4) for l in top5_labels
        }
        clusters.append({
            "cluster_id": c,
            "effective_size": round(float(mem_c.sum()), 1),
            "dominant_newsgroup_labels": dominant_labels,
            "core_documents": core_docs,
        })

    result["clusters"] = clusters

    boundary_idx = np.argsort(norm_entropy)[-15:][::-1]
    boundary_cases = []
    for i in boundary_idx:
        top_k_clusters = np.argsort(membership[i])[-4:][::-1]
        boundary_cases.append({
            "text_preview": texts[i][:300].replace("\n", " "),
            "normalised_entropy": round(float(norm_entropy[i]), 4),
            "true_category": target_names[labels[i]],
            "top_cluster_memberships": {
                f"cluster_{c}": round(float(membership[i, c]), 4)
                for c in top_k_clusters
            },
        })

    result["boundary_cases"] = boundary_cases
    return result
