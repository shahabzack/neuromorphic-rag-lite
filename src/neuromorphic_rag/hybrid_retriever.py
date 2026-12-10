"""Hybrid Dense + Sparse BM25 Reciprocal Rank Fusion (RRF) retriever with Qdrant support."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .lif_encoder import tokenize

EmbedderFn = Callable[[str], Sequence[float]]


@dataclass
class RetrievedDoc:
    """Single document hit combining hybrid RRF score and synaptic boost."""

    doc_id: str
    text: str
    score: float
    dense_score: float
    bm25_score: float
    synaptic_boost: float
    metadata: Dict[str, object] = field(default_factory=dict)


def default_hashed_embedder(text: str, dim: int = 128) -> np.ndarray:
    """Fast, deterministic CPU semantic+char-ngram embedder (zero GPU/API needed).

    Combines word-level tokens and character 3-grams via signed feature hashing
    so morphologically related English and Arabic terms map to nearby vectors.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * 1.4
        # Character 3-grams capture root/stem similarity without external models
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                gram = tok[i : i + 3]
                gh = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).hexdigest(), 16)
                vec[gh % dim] += (1.0 if ((gh >> 8) & 1) == 0 else -1.0) * 0.45

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


class HybridRetriever:
    """Qdrant-backed Hybrid Dense + BM25 RRF retriever with pure-NumPy fallback."""

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        collection_name: str = "neuromorphic_docs",
        vector_dim: int = 128,
        embedder: Optional[EmbedderFn] = None,
        use_qdrant: bool = True,
        rrf_k: int = 60,
    ) -> None:
        self.collection_name = collection_name
        self.vector_dim = int(vector_dim)
        self.rrf_k = int(rrf_k)
        self._embedder = embedder or (lambda t: default_hashed_embedder(t, dim=self.vector_dim))

        self._docs: Dict[str, Dict[str, object]] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._doc_tokens: Dict[str, List[str]] = {}
        self._df: Dict[str, int] = {}
        self._qdrant = None
        self.backend = "numpy-hybrid"

        if use_qdrant:
            self._init_qdrant(storage_path)

    def _init_qdrant(self, storage_path: Optional[str | Path]) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            if storage_path is None or str(storage_path) == ":memory:":
                client = QdrantClient(":memory:")
            else:
                qdir = Path(storage_path) / "qdrant"
                qdir.mkdir(parents=True, exist_ok=True)
                client = QdrantClient(path=str(qdir))

            existing = {c.name for c in client.get_collections().collections}
            if self.collection_name not in existing:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
                )
            else:
                # Hydrate existing points into BM25 & vector cache
                points, _ = client.scroll(
                    collection_name=self.collection_name,
                    limit=5000,
                    with_payload=True,
                    with_vectors=True,
                )
                for p in points:
                    payload = p.payload or {}
                    doc_id = str(payload.get("doc_id", p.id))
                    text = str(payload.get("text", ""))
                    meta = dict(payload.get("metadata", {}))
                    vec = np.asarray(p.vector, dtype=np.float32)
                    self._cache_doc(doc_id, text, vec, meta)

            self._qdrant = client
            self.backend = "qdrant-hybrid"
        except Exception:
            self._qdrant = None
            self.backend = "numpy-hybrid"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.asarray(self._embedder(text), dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.vector_dim:
            self.vector_dim = int(vec.shape[0])
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec

    def _cache_doc(
        self, doc_id: str, text: str, vec: np.ndarray, metadata: Dict[str, object]
    ) -> None:
        if doc_id in self._doc_tokens:
            for term in set(self._doc_tokens[doc_id]):
                self._df[term] = max(0, self._df.get(term, 1) - 1)
        toks = tokenize(text)
        self._docs[doc_id] = {"doc_id": doc_id, "text": text, "metadata": metadata}
        self._vectors[doc_id] = vec
        self._doc_tokens[doc_id] = toks
        for term in set(toks):
            self._df[term] = self._df.get(term, 0) + 1

    def add_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, object]] = None,
        vector: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Index one document into dense vector storage and BM25 sparse index.

        Optionally accepts a precomputed ``vector`` (e.g., from multimodal models like
        ``embeddinggemma-2`` or CLIP) for multimodal spiking memory nodes.
        """
        meta = dict(metadata or {})
        if vector is not None:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm
            if vec.shape[0] != self.vector_dim and len(self._vectors) == 0:
                self.vector_dim = int(vec.shape[0])
        else:
            vec = self._embed(text)
        self._cache_doc(doc_id, text, vec, meta)

        if self._qdrant is not None:
            try:
                from qdrant_client.models import PointStruct

                point_id = int(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).hexdigest(), 16) % (2**63 - 1)
                self._qdrant.upsert(
                    collection_name=self.collection_name,
                    points=[
                        PointStruct(
                            id=point_id,
                            vector=vec.tolist(),
                            payload={"doc_id": doc_id, "text": text, "metadata": meta},
                        )
                    ],
                )
            except Exception:
                pass
        return vec

    def _bm25_scores(self, query: str) -> Dict[str, float]:
        q_tokens = tokenize(query)
        n_docs = len(self._docs)
        if not q_tokens or n_docs == 0:
            return {}

        avgdl = sum(len(toks) for toks in self._doc_tokens.values()) / float(n_docs)
        avgdl = max(1.0, avgdl)
        k1, b = 1.5, 0.75

        scores: Dict[str, float] = {}
        for doc_id, toks in self._doc_tokens.items():
            if not toks:
                scores[doc_id] = 0.0
                continue
            tf_map: Dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            dl = len(toks)
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl)))
            scores[doc_id] = score
        return scores

    def _dense_scores(self, query: str, limit: int) -> Dict[str, float]:
        q_vec = self._embed(query)
        scores: Dict[str, float] = {}

        if self._qdrant is not None:
            try:
                res = self._qdrant.query_points(
                    collection_name=self.collection_name,
                    query=q_vec.tolist(),
                    limit=max(limit, len(self._docs)),
                    with_payload=True,
                )
                for pt in res.points:
                    did = str((pt.payload or {}).get("doc_id", pt.id))
                    scores[did] = float(pt.score)
                if scores:
                    return scores
            except Exception:
                pass

        for doc_id, dvec in self._vectors.items():
            scores[doc_id] = float(np.dot(q_vec, dvec))
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        synaptic_boosts: Optional[Dict[str, float]] = None,
        synaptic_weights: Optional[Dict[str, float]] = None,
        synaptic_alpha: float = 0.35,
    ) -> List[RetrievedDoc]:
        """Fuse dense vector scores, BM25 sparse scores, and STDP synaptic signals."""
        if not self._docs:
            return []

        dense_map = self._dense_scores(query, limit=max(top_k * 3, 20))
        bm25_map = self._bm25_scores(query)
        boosts = synaptic_boosts or {}
        weights = synaptic_weights or {}

        dense_rank = {
            did: rank + 1
            for rank, (did, _) in enumerate(
                sorted(dense_map.items(), key=lambda kv: kv[1], reverse=True)
            )
        }
        bm25_rank = {
            did: rank + 1
            for rank, (did, _) in enumerate(
                sorted(bm25_map.items(), key=lambda kv: kv[1], reverse=True)
            )
        }

        results: List[RetrievedDoc] = []
        for doc_id, entry in self._docs.items():
            d_score = dense_map.get(doc_id, 0.0)
            b_score = bm25_map.get(doc_id, 0.0)
            rrf = (1.0 / (self.rrf_k + dense_rank.get(doc_id, len(self._docs) + 1))) + (
                1.0 / (self.rrf_k + bm25_rank.get(doc_id, len(self._docs) + 1))
            )
            # Normalize RRF into [0, 1] range roughly and modulate by LIF + STDP plasticity
            norm_rrf = rrf * (self.rrf_k + 1) / 2.0
            base_lex = 0.55 * max(0.0, d_score) + 0.45 * (1.0 - math.exp(-0.5 * max(0.0, b_score)))
            syn_boost = float(boosts.get(doc_id, 0.0))
            syn_w = float(weights.get(doc_id, 0.45))
            # Online STDP & inhibitory modulation shifts score (negative weights actively suppress superseded docs)
            stdp_gain = (syn_w - 0.45) * 0.90 + max(-0.85, min(0.45, syn_boost * 0.18))
            final_score = max(0.0, 0.50 * norm_rrf + 0.50 * base_lex + synaptic_alpha * stdp_gain)

            results.append(
                RetrievedDoc(
                    doc_id=doc_id,
                    text=str(entry["text"]),
                    score=round(final_score, 4),
                    dense_score=round(d_score, 4),
                    bm25_score=round(b_score, 4),
                    synaptic_boost=round(syn_boost + (syn_w - 0.45), 4),
                    metadata=dict(entry.get("metadata", {})),  # type: ignore[arg-type]
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def get_vectors_3d(self) -> Dict[str, Tuple[float, float, float]]:
        """Project stored document embeddings into 3D coordinates via SVD/PCA."""
        ids = list(self._vectors.keys())
        if not ids:
            return {}
        mat = np.vstack([self._vectors[i] for i in ids]).astype(np.float64)
        mat = mat - mat.mean(axis=0, keepdims=True)

        if mat.shape[0] < 3:
            coords = np.zeros((mat.shape[0], 3), dtype=np.float64)
            for idx in range(mat.shape[0]):
                coords[idx, 0] = (idx - 0.5) * 1.4
                coords[idx, 1] = 0.6 if idx % 2 == 0 else -0.6
                coords[idx, 2] = 0.3 * idx
        else:
            u, s, _ = np.linalg.svd(mat, full_matrices=False)
            k = min(3, u.shape[1])
            coords = np.zeros((mat.shape[0], 3), dtype=np.float64)
            coords[:, :k] = u[:, :k] * s[:k]
            max_abs = float(np.max(np.abs(coords))) or 1.0
            coords = (coords / max_abs) * 2.2

        return {
            doc_id: (round(float(coords[i, 0]), 3), round(float(coords[i, 1]), 3), round(float(coords[i, 2]), 3))
            for i, doc_id in enumerate(ids)
        }

    def close(self) -> None:
        if self._qdrant is not None:
            try:
                self._qdrant.close()
            except Exception:
                pass
