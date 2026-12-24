from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from d3mas.graph.heterogeneous import EdgeType, HeterogeneousGraph, NodeType
from d3mas.llm.embeddings import cosine_similarity


@dataclass
class MessagePassingTrace:
    iterations_run: int = 0
    converged: bool = False
    delta_history: List[float] = field(default_factory=list)
    cross_layer_alignment: float = 0.0
    node_importance: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "iterations_run": self.iterations_run,
            "converged": self.converged,
            "delta_history": [round(x, 5) for x in self.delta_history],
            "cross_layer_alignment": round(self.cross_layer_alignment, 4),
        }


class HierarchicalMessagePasser:

    EDGE_WEIGHTS: Dict[EdgeType, float] = {
        EdgeType.DECOMPOSE: 0.90,
        EdgeType.TRIGGER: 0.95,
        EdgeType.DEPEND: 1.00,
        EdgeType.RETRIEVE: 0.85,
        EdgeType.GROUND: 0.95,
        EdgeType.RELATE: 0.70,
    }

    def __init__(
        self,
        dim: int = 512,
        num_layers: int = 3,
        max_iters: int = 5,
        convergence_eps: float = 1e-3,
        enable_hypergraph_attention: bool = True,
    ) -> None:
        self.dim = dim
        self.num_layers = num_layers
        self.max_iters = max_iters
        self.convergence_eps = convergence_eps
        self.enable_hypergraph_attention = enable_hypergraph_attention

        self._edge_transforms: Dict[EdgeType, np.ndarray] = {}
        rng = np.random.default_rng(seed=2026)
        for et in EdgeType:
            skew = rng.standard_normal((dim, dim)).astype(np.float32) * 0.04
            skew = 0.5 * (skew - skew.T)
            mat = np.eye(dim, dtype=np.float32) + skew
            self._edge_transforms[et] = mat

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            return v
        return (v / n).astype(np.float32)

    @staticmethod
    def _softmax(scores: List[float]) -> List[float]:
        if not scores:
            return []
        arr = np.asarray(scores, dtype=np.float32)
        arr = arr - float(np.max(arr))
        exp = np.exp(arr * 4.0)
        return (exp / float(np.sum(exp))).tolist()

    def _aggregate_neighbors(
        self,
        graph: HeterogeneousGraph,
        target_id: str,
        neighbor_pairs: List[Tuple[str, EdgeType, float]],
        embeddings: Dict[str, np.ndarray],
    ) -> np.ndarray | None:
        if not neighbor_pairs:
            return None
        h_target = embeddings[target_id]
        raw_scores: List[float] = []
        messages: List[np.ndarray] = []

        for src_id, etype, edge_w in neighbor_pairs:
            if src_id not in embeddings:
                continue
            h_src = embeddings[src_id]
            w_tau = self._edge_transforms[etype]
            msg = h_src @ w_tau
            alpha_tau = self.EDGE_WEIGHTS.get(etype, 0.8)
            attn_logit = alpha_tau * edge_w * (0.5 + 0.5 * cosine_similarity(h_target, msg))
            raw_scores.append(attn_logit)
            messages.append(msg)

        if not messages:
            return None

        attn_weights = self._softmax(raw_scores)
        agg = np.zeros(self.dim, dtype=np.float32)
        for w, m in zip(attn_weights, messages):
            agg += w * m
        return self._normalize(agg)

    def _hypergraph_attention_step(
        self, graph: HeterogeneousGraph, embeddings: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        if not graph.hyperedges:
            return embeddings

        updated_he_embs: Dict[str, np.ndarray] = {}
        for he_id, he in graph.hyperedges.items():
            valid_members = [mid for mid in he.member_ids if mid in embeddings]
            if not valid_members:
                updated_he_embs[he_id] = he.embedding
                continue
            logits = [cosine_similarity(he.embedding, embeddings[mid]) for mid in valid_members]
            weights = self._softmax(logits)
            agg = np.zeros(self.dim, dtype=np.float32)
            for w, mid in zip(weights, valid_members):
                agg += w * embeddings[mid]
            new_he = self._normalize(0.65 * he.embedding + 0.35 * agg)
            he.embedding = new_he
            updated_he_embs[he_id] = new_he

        new_embeddings = dict(embeddings)
        for nid, h_v in embeddings.items():
            incident = graph.get_incident_hyperedges(nid)
            if not incident:
                continue
            logits = [
                he.confidence * cosine_similarity(h_v, updated_he_embs[he.hyperedge_id])
                for he in incident
            ]
            weights = self._softmax(logits)
            agg = np.zeros(self.dim, dtype=np.float32)
            for w, he in zip(weights, incident):
                agg += w * updated_he_embs[he.hyperedge_id]
            new_embeddings[nid] = self._normalize(0.80 * h_v + 0.20 * agg)

        return new_embeddings

    def run(self, graph: HeterogeneousGraph) -> MessagePassingTrace:
        trace = MessagePassingTrace()
        if not graph.nodes or self.num_layers <= 0:
            return trace

        embeddings: Dict[str, np.ndarray] = {
            nid: self._normalize(node.embedding.copy()) for nid, node in graph.nodes.items()
        }

        iters = min(self.max_iters, max(1, self.num_layers))
        for step in range(iters):
            prev = {nid: vec.copy() for nid, vec in embeddings.items()}

            for node in graph.get_nodes_by_type(NodeType.MEMORY):
                nbrs = [
                    (e.src, e.edge_type, e.weight)
                    for e in graph.get_incoming_edges(node.node_id, (EdgeType.RELATE,))
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.75 * embeddings[node.node_id] + 0.25 * agg)

            for node in graph.get_nodes_by_type(NodeType.REASON):
                nbrs = [
                    (e.src, e.edge_type, e.weight)
                    for e in graph.get_incoming_edges(
                        node.node_id, (EdgeType.GROUND, EdgeType.DEPEND)
                    )
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.70 * embeddings[node.node_id] + 0.30 * agg)

            for node in graph.get_nodes_by_type(NodeType.TASK):
                upward_nbrs = [
                    (e.dst, e.edge_type, e.weight)
                    for e in graph.get_outgoing_edges(
                        node.node_id, (EdgeType.TRIGGER, EdgeType.DECOMPOSE)
                    )
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, upward_nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.72 * embeddings[node.node_id] + 0.28 * agg)

            for node in graph.get_nodes_by_type(NodeType.TASK):
                down_nbrs = [
                    (e.src, e.edge_type, e.weight)
                    for e in graph.get_incoming_edges(node.node_id, (EdgeType.DECOMPOSE,))
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, down_nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.75 * embeddings[node.node_id] + 0.25 * agg)

            for node in graph.get_nodes_by_type(NodeType.REASON):
                down_nbrs = [
                    (e.src, e.edge_type, e.weight)
                    for e in graph.get_incoming_edges(node.node_id, (EdgeType.TRIGGER,))
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, down_nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.75 * embeddings[node.node_id] + 0.25 * agg)

            for node in graph.get_nodes_by_type(NodeType.MEMORY):
                down_nbrs = [
                    (e.src, e.edge_type, e.weight)
                    for e in graph.get_incoming_edges(node.node_id, (EdgeType.RETRIEVE,))
                ]
                agg = self._aggregate_neighbors(graph, node.node_id, down_nbrs, embeddings)
                if agg is not None:
                    embeddings[node.node_id] = self._normalize(0.80 * embeddings[node.node_id] + 0.20 * agg)

            if self.enable_hypergraph_attention:
                embeddings = self._hypergraph_attention_step(graph, embeddings)

            deltas = [
                float(np.linalg.norm(embeddings[nid] - prev[nid])) for nid in embeddings
            ]
            mean_delta = float(np.mean(deltas)) if deltas else 0.0
            trace.delta_history.append(mean_delta)
            trace.iterations_run = step + 1
            if mean_delta < self.convergence_eps:
                trace.converged = True
                break

        for nid, vec in embeddings.items():
            graph.nodes[nid].embedding = vec

        root = graph.nodes.get("task_root")
        if root is not None:
            reason_nodes = graph.get_nodes_by_type(NodeType.REASON)
            mem_nodes = graph.get_nodes_by_type(NodeType.MEMORY)
            alignments: List[float] = []
            for n in reason_nodes + mem_nodes:
                sim = cosine_similarity(root.embedding, n.embedding)
                trace.node_importance[n.node_id] = round(sim, 4)
                if n.node_type == NodeType.REASON:
                    alignments.append(sim)
            trace.cross_layer_alignment = float(np.mean(alignments)) if alignments else 0.0

        return trace
