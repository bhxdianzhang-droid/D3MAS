from __future__ import annotations

import hashlib
import logging
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from d3mas.config import EmbeddingConfig

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pairwise_cosine_matrix(vectors: Sequence[np.ndarray]) -> np.ndarray:
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    mat = np.vstack([v.astype(np.float32) for v in vectors])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normed = mat / norms
    return normed @ normed.T


class EmbeddingEngine:

    def __init__(self, config: Optional[EmbeddingConfig] = None) -> None:
        self.config = config or EmbeddingConfig()
        self.dim = self.config.dim
        self._cache: Dict[str, np.ndarray] = {}
        self._fastembed_model = None
        self._proj_matrix: Optional[np.ndarray] = None
        self._backend = self.config.backend

        if self._backend == "fastembed":
            try:
                from fastembed import TextEmbedding

                self._fastembed_model = TextEmbedding(model_name=self.config.model_name)
                logger.info(
                    "Loaded FastEmbed model '%s' -> projected dim=%d",
                    self.config.model_name,
                    self.dim,
                )
            except Exception as exc:
                logger.warning(
                    "FastEmbed unavailable (%s); falling back to deterministic hash embeddings.",
                    exc,
                )
                self._backend = "tfidf_svd"

    def _get_projection(self, src_dim: int) -> np.ndarray:
        if self._proj_matrix is None or self._proj_matrix.shape != (src_dim, self.dim):
            rng = np.random.default_rng(seed=20260525)
            raw = rng.standard_normal((src_dim, self.dim)).astype(np.float32)
            if src_dim >= self.dim:
                q, _ = np.linalg.qr(raw)
                self._proj_matrix = q[:, : self.dim].astype(np.float32)
            else:
                q, _ = np.linalg.qr(raw.T)
                self._proj_matrix = q[:, :src_dim].T.astype(np.float32)
        return self._proj_matrix

    def _project_and_normalize(self, vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32)
        if vec.shape[-1] != self.dim:
            proj = self._get_projection(vec.shape[-1])
            vec = vec @ proj
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec.astype(np.float32)

    def _hash_embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features: List[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.4))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def embed(self, text: str) -> np.ndarray:
        key = text.strip()
        if key in self._cache:
            return self._cache[key]
        if not key:
            zero = np.zeros(self.dim, dtype=np.float32)
            zero[0] = 1.0
            return zero

        if self._backend == "fastembed" and self._fastembed_model is not None:
            raw = next(self._fastembed_model.embed([key]))
            vec = self._project_and_normalize(np.asarray(raw, dtype=np.float32))
        else:
            vec = self._hash_embed(key)

        self._cache[key] = vec
        return vec

    def embed_batch(self, texts: Sequence[str]) -> List[np.ndarray]:
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        results: List[Optional[np.ndarray]] = [None] * len(texts)

        for i, text in enumerate(texts):
            key = text.strip()
            if key in self._cache:
                results[i] = self._cache[key]
            elif not key:
                z = np.zeros(self.dim, dtype=np.float32)
                z[0] = 1.0
                results[i] = z
            else:
                missing_indices.append(i)
                missing_texts.append(key)

        if missing_texts:
            if self._backend == "fastembed" and self._fastembed_model is not None:
                raw_vecs = list(self._fastembed_model.embed(missing_texts))
                for idx, txt, rv in zip(missing_indices, missing_texts, raw_vecs):
                    vec = self._project_and_normalize(np.asarray(rv, dtype=np.float32))
                    self._cache[txt] = vec
                    results[idx] = vec
            else:
                for idx, txt in zip(missing_indices, missing_texts):
                    vec = self._hash_embed(txt)
                    self._cache[txt] = vec
                    results[idx] = vec

        return [r for r in results if r is not None]
