#!/usr/bin/env python3
"""
One-time ingestion script. Run before starting the API.

Usage: python -m scripts.ingest
"""

import json

import numpy as np

from src.clustering import ClusteringPipeline, analyze_clusters, elbow_analysis
from src.config import CLUSTER_DIR, DATA_DIR, N_CLUSTERS
from src.embedder import Embedder
from src.preprocess import load_dataset
from src.vector_store import VectorStore


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("Step 1 — Loading and cleaning the 20 Newsgroups corpus")
    print("=" * 60)
    texts, labels, target_names = load_dataset()

    print("\n" + "=" * 60)
    print("Step 2 — Embedding documents")
    print("=" * 60)
    emb_cache = DATA_DIR / "embeddings.npy"
    if emb_cache.exists():
        print(f"Loading cached embeddings from {emb_cache} ...")
        embeddings = np.load(str(emb_cache))
        if embeddings.shape[0] != len(texts):
            raise ValueError(
                f"Embedding cache {emb_cache} has {embeddings.shape[0]} rows "
                f"but corpus has {len(texts)} documents. "
                f"Delete {emb_cache} and re-run."
            )
    else:
        embedder = Embedder.get_instance()
        print(f"Embedding {len(texts):,} documents ...")
        embeddings = embedder.embed(texts, batch_size=256, show_progress=True)
        np.save(str(emb_cache), embeddings)
        print(f"Embeddings saved -> {emb_cache}  shape={embeddings.shape}")

    print("\n" + "=" * 60)
    print("Step 3 — Populating ChromaDB vector store")
    print("=" * 60)
    store = VectorStore()
    if store.is_populated():
        print(f"Vector store already has {store.count():,} documents — skipping.")
    else:
        ids = [f"doc_{i}" for i in range(len(texts))]
        metadatas = [
            {"label": int(labels[i]), "category": target_names[labels[i]]}
            for i in range(len(texts))
        ]
        store.add_documents(ids, embeddings, texts, metadatas)
        print(f"Vector store populated: {store.count():,} documents")

    print("\n" + "=" * 60)
    print("Step 4 — Elbow analysis (k selection evidence)")
    print("=" * 60)
    elbow_path = DATA_DIR / "elbow_results.json"
    if elbow_path.exists():
        print(f"Elbow results exist at {elbow_path} — skipping.")
        with open(elbow_path, encoding='utf-8') as f:
            elbow = json.load(f)
    else:
        elbow = elbow_analysis(embeddings, k_range=range(5, 25, 2))
        with open(elbow_path, "w", encoding='utf-8') as f:
            json.dump(elbow, f, indent=2)
        print(f"Elbow results saved -> {elbow_path}")

    print("\n  {:>4}  {:>14}  {:>12}".format("k", "FCM objective", "silhouette"))
    print("  " + "-" * 34)
    for k, obj, sil in zip(elbow["k"], elbow["objective"], elbow["silhouette"]):
        marker = " <- chosen" if k == N_CLUSTERS else ""
        print(f"  {k:>4}  {obj:>14.2f}  {sil:>12.6f}{marker}")

    print("\n" + "=" * 60)
    print(f"Step 5 — Fitting Fuzzy C-Means (k={N_CLUSTERS})")
    print("=" * 60)
    pipeline_path = CLUSTER_DIR / "pipeline.pkl"
    if pipeline_path.exists():
        print(f"Pipeline exists at {pipeline_path} — loading.")
        pipeline = ClusteringPipeline.load()
        # Defensively handle a pipeline that was saved before fitting completed
        if (
            not hasattr(pipeline, "fcm")
            or not hasattr(pipeline.fcm, "membership_")
            or pipeline.fcm.membership_ is None
        ):
            print("Loaded pipeline has no fitted membership — re-fitting ...")
            membership = pipeline.fit_transform(embeddings)
            pipeline.save()
        else:
            membership = pipeline.fcm.membership_
    else:
        pipeline = ClusteringPipeline(n_clusters=N_CLUSTERS)
        membership = pipeline.fit_transform(embeddings)
        pipeline.save()

    print("\n" + "=" * 60)
    print("Step 6 — Cluster analysis report")
    print("=" * 60)
    analysis_path = DATA_DIR / "cluster_analysis.json"
    if analysis_path.exists():
        print(f"Cluster analysis exists at {analysis_path} — skipping.")
    else:
        analysis = analyze_clusters(membership, texts, labels, target_names)
        with open(analysis_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"Cluster analysis saved -> {analysis_path}")

        es = analysis["entropy_stats"]
        print(f"\n  Entropy stats:")
        print(f"    mean: {es['mean']:.4f}  std: {es['std']:.4f}")
        print(f"    fraction uncertain (>0.7): {es['fraction_high_uncertainty']:.1%}")
        print(f"\n  Cluster summary:")
        for cl in analysis["clusters"]:
            labels_map = cl.get("dominant_newsgroup_labels") or {}
            top_label = next(iter(labels_map), "<no-label>")
            print(
                f"    cluster {cl['cluster_id']:2d} | "
                f"size ~{cl['effective_size']:6.0f} | "
                f"top label: {top_label}"
            )

    print("\n" + "=" * 60)
    print("Ingestion complete!")
    print("=" * 60)
    print("\nStart the API with:")
    print("  uvicorn app.main:app --host 0.0.0.0 --port 8000\n")


if __name__ == "__main__":
    main()
