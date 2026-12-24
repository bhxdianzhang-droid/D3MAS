from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from d3mas.graph.heterogeneous import EdgeType, GraphNode, HeterogeneousGraph, NodeType
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


def _lexical_entity_overlap(query: str, text: str) -> float:
    import re

    q_toks = [w for w in re.findall(r"[a-zA-Z0-9]{3,}", query.lower()) if w not in _STOPWORDS]
    if not q_toks:
        return 0.0
    t_set = set(re.findall(r"[a-zA-Z0-9]{3,}", text.lower()))
    q_caps = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query)}
    hits = 0.0
    total_w = 0.0
    for tok in set(q_toks):
        w = 2.0 if tok in q_caps else 1.0
        total_w += w
        if tok in t_set:
            hits += w
    return hits / max(1e-6, total_w)


_STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "what", "which", "where",
    "when", "who", "whom", "whose", "how", "does", "did", "was", "were", "are",
    "has", "have", "had", "into", "about", "find", "identify", "determine", "step",
    "task", "subtask", "knowledge", "using", "based", "answer", "question", "name",
}
@dataclass
class LCARetrievalResult:
    anchor_nodes: List[GraphNode] = field(default_factory=list)
    lca_bridge_nodes: List[GraphNode] = field(default_factory=list)
    inter_cluster_links: List[Tuple[str, str, float]] = field(default_factory=list)
    reasoning_paths: List[List[str]] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)

    def all_unique_nodes(self) -> List[GraphNode]:
        seen: Set[str] = set()
        ordered: List[GraphNode] = []
        for n in list(self.anchor_nodes) + list(self.lca_bridge_nodes):
            if n.node_id not in seen:
                seen.add(n.node_id)
                ordered.append(n)
        return ordered


class HierarchicalMemoryIndex:

    def __init__(
        self,
        graph: HeterogeneousGraph,
        embedder: EmbeddingEngine,
        max_levels: int = 3,
        bridge_threshold: float = 0.50,
    ) -> None:
        self.graph = graph
        self.embedder = embedder
        self.max_levels = max_levels
        self.bridge_threshold = bridge_threshold

        self.parent_links: Dict[str, str] = {}
        self.pyramid_levels: Dict[int, List[str]] = {}
        self.cross_partition_bridges: Dict[Tuple[str, str], float] = {}
        self._indexed = False

    def _partition_cosine_clusters(self, embeddings: np.ndarray, max_k: int) -> np.ndarray:
        n = embeddings.shape[0]
        if n <= 3:
            return np.zeros(n, dtype=int)

        upper_k = max(2, min(max_k, n - 1))
        best_score = -2.0
        best_labels = np.zeros(n, dtype=int)

        for k in range(2, upper_k + 1):
            try:
                model = AgglomerativeClustering(
                    n_clusters=k,
                    metric="cosine",
                    linkage="average",
                )
                labels = model.fit_predict(embeddings)
                if len(set(labels)) < 2:
                    continue
                sil = float(silhouette_score(embeddings, labels, metric="cosine"))
                if sil > best_score:
                    best_score = sil
                    best_labels = labels
            except Exception:
                continue
        return best_labels

    def build_hierarchy(self, base_memory_ids: Optional[Sequence[str]] = None) -> Dict[int, int]:
        if base_memory_ids is None:
            frontier = [
                n.node_id
                for n in self.graph.get_nodes_by_type(NodeType.MEMORY)
                if n.metadata.get("hierarchy_level", 0) == 0
            ]
        else:
            frontier = list(base_memory_ids)

        self.parent_links.clear()
        self.pyramid_levels.clear()
        self.cross_partition_bridges.clear()

        if not frontier:
            self._indexed = True
            return {}

        self.pyramid_levels[0] = list(frontier)
        self._link_semantic_couplings(frontier, threshold=self.bridge_threshold + 0.08)

        level = 0
        while len(frontier) > 2 and level < self.max_levels - 1:
            vecs = np.vstack([self.graph.nodes[nid].embedding for nid in frontier])
            max_k = max(2, min(6, len(frontier) // 2))
            labels = self._partition_cosine_clusters(vecs, max_k=max_k)

            partitions: Dict[int, List[str]] = {}
            for nid, lbl in zip(frontier, labels):
                partitions.setdefault(int(lbl), []).append(nid)

            if len(partitions) <= 1:
                break

            next_level = level + 1
            next_frontier: List[str] = []

            for p_idx, members_ids in sorted(partitions.items()):
                members = [self.graph.nodes[mid] for mid in members_ids]
                centroid = np.mean([m.embedding for m in members], axis=0)
                c_norm = float(np.linalg.norm(centroid))
                if c_norm > 1e-12:
                    centroid = (centroid / c_norm).astype(np.float32)

                medoid_order = sorted(
                    members,
                    key=lambda m: cosine_similarity(m.embedding, centroid),
                    reverse=True,
                )
                digest = " ; ".join(m.content.strip().rstrip(".")[:140] for m in medoid_order[:3])
                summary_text = f"[Scale-L{next_level} Partition {p_idx}] {digest}"
                summary_emb = 0.55 * centroid + 0.45 * self.embedder.embed(summary_text)
                summary_emb = (summary_emb / max(float(np.linalg.norm(summary_emb)), 1e-12)).astype(
                    np.float32
                )

                owners = sorted({m.agent_id for m in members if m.agent_id})
                agg_id = f"mem_pyr_L{next_level}_{p_idx}"
                agg_node = GraphNode(
                    node_id=agg_id,
                    node_type=NodeType.MEMORY,
                    content=summary_text,
                    embedding=summary_emb,
                    layer=2,
                    agent_id=owners[0] if len(owners) == 1 else "shared_pyramid",
                    metadata={
                        "hierarchy_level": next_level,
                        "member_ids": members_ids,
                        "provenance_agents": owners,
                        "is_aggregate": True,
                    },
                )
                self.graph.add_node(agg_node)
                next_frontier.append(agg_id)

                for mid in members_ids:
                    self.parent_links[mid] = agg_id
                    self.graph.nodes[mid].metadata["parent_id"] = agg_id
                    self.graph.add_edge(
                        mid,
                        agg_id,
                        EdgeType.RELATE,
                        weight=float(cosine_similarity(self.graph.nodes[mid].embedding, summary_emb)),
                        metadata={"relation": "pyramid_up", "level": next_level},
                    )

            self._link_semantic_couplings(
                next_frontier, threshold=self.bridge_threshold, record_bridges=True
            )
            self.pyramid_levels[next_level] = next_frontier
            frontier = next_frontier
            level = next_level

        if len(frontier) > 1:
            apex_level = level + 1
            members = [self.graph.nodes[mid] for mid in frontier]
            centroid = np.mean([m.embedding for m in members], axis=0)
            centroid = (centroid / max(float(np.linalg.norm(centroid)), 1e-12)).astype(np.float32)
            apex_id = f"mem_apex_L{apex_level}"
            apex_node = GraphNode(
                node_id=apex_id,
                node_type=NodeType.MEMORY,
                content=f"[Memory Pyramid Apex] Coordinating {len(self.pyramid_levels[0])} base facts across {len(frontier)} partitions.",
                embedding=centroid,
                layer=2,
                agent_id="shared_apex",
                metadata={
                    "hierarchy_level": apex_level,
                    "member_ids": frontier,
                    "is_aggregate": True,
                    "is_root": True,
                },
            )
            self.graph.add_node(apex_node)
            for mid in frontier:
                self.parent_links[mid] = apex_id
                self.graph.nodes[mid].metadata["parent_id"] = apex_id
                self.graph.add_edge(
                    mid,
                    apex_id,
                    EdgeType.RELATE,
                    weight=0.85,
                    metadata={"relation": "pyramid_up", "level": apex_level},
                )
            self.pyramid_levels[apex_level] = [apex_id]

        self._indexed = True
        return {lvl: len(ids) for lvl, ids in self.pyramid_levels.items()}

    def _link_semantic_couplings(
        self, node_ids: Sequence[str], threshold: float, record_bridges: bool = False
    ) -> None:
        for u, v in combinations(node_ids, 2):
            sim = cosine_similarity(self.graph.nodes[u].embedding, self.graph.nodes[v].embedding)
            if sim >= threshold:
                rel_kind = "cross_partition_bridge" if record_bridges else "semantic_coupling"
                self.graph.add_edge(u, v, EdgeType.RELATE, weight=sim, metadata={"relation": rel_kind})
                self.graph.add_edge(v, u, EdgeType.RELATE, weight=sim, metadata={"relation": rel_kind})
                if record_bridges:
                    self.cross_partition_bridges[(u, v)] = sim
                    self.cross_partition_bridges[(v, u)] = sim

    def trace_ancestry(self, node_id: str) -> List[str]:
        chain = [node_id]
        seen = {node_id}
        curr = node_id
        while curr in self.parent_links:
            parent = self.parent_links[curr]
            if parent in seen:
                break
            chain.append(parent)
            seen.add(parent)
            curr = parent
        return chain

    def route_ancestor_bridges(
        self, anchor_ids: Sequence[str]
    ) -> Tuple[List[List[str]], List[str], List[Tuple[str, str, float]]]:
        paths: List[List[str]] = []
        bridge_ids: List[str] = []
        seen_bridges: Set[str] = set()
        links: List[Tuple[str, str, float]] = []

        anchor_set = set(anchor_ids)
        for u, v in combinations(anchor_ids, 2):
            u_chain = self.trace_ancestry(u)
            v_chain = self.trace_ancestry(v)
            v_pos = {nid: idx for idx, nid in enumerate(v_chain)}

            left_leg: List[str] = []
            right_leg: List[str] = []
            for nid in u_chain:
                left_leg.append(nid)
                if nid in v_pos:
                    right_leg = v_chain[: v_pos[nid]]
                    break
            route = left_leg + list(reversed(right_leg))
            paths.append(route)

            for nid in route:
                if nid not in anchor_set and nid not in seen_bridges:
                    node = self.graph.nodes.get(nid)
                    if node is not None and not node.metadata.get("is_root", False):
                        seen_bridges.add(nid)
                        bridge_ids.append(nid)

            for x, y in combinations(set(route), 2):
                if (x, y) in self.cross_partition_bridges:
                    links.append((x, y, self.cross_partition_bridges[(x, y)]))

        return paths, bridge_ids, links

    def retrieve_lca(
        self,
        query: str,
        *,
        top_k: int = 5,
        threshold: float = 0.65,
        exclude_ids: Optional[Set[str]] = None,
        duplicate_penalty: float = 0.14,
        max_bridges: int = 2,
    ) -> LCARetrievalResult:
        if not self._indexed:
            self.build_hierarchy()

        seen_global = exclude_ids or set()
        base_ids = self.pyramid_levels.get(0, [])
        if not base_ids:
            return LCARetrievalResult()

        q_vec = self.embedder.embed(query)
        scored: List[Tuple[str, float, float]] = []
        for nid in base_ids:
            node = self.graph.nodes[nid]
            dense_sim = cosine_similarity(node.embedding, q_vec)
            lex_sim = _lexical_entity_overlap(query, node.content)
            raw_sim = 0.88 * dense_sim + 0.12 * lex_sim
            eff_sim = raw_sim - (duplicate_penalty if nid in seen_global else 0.0)
            scored.append((nid, eff_sim, raw_sim))
        scored.sort(key=lambda item: item[1], reverse=True)

        selected = [(nid, raw_s) for nid, eff_s, raw_s in scored if eff_s >= threshold][:top_k]
        if len(selected) < min(top_k, len(scored)):
            soft_floor = max(0.28, threshold - 0.34)
            for nid, eff_s, raw_s in scored:
                if len(selected) >= top_k:
                    break
                if nid in seen_global and raw_s < max(0.55, threshold - 0.08):
                    continue
                if eff_s >= soft_floor and all(nid != x[0] for x in selected):
                    selected.append((nid, raw_s))

        anchor_ids = [nid for nid, _ in selected]
        anchor_nodes = [self.graph.nodes[nid] for nid in anchor_ids]
        score_map = {nid: s for nid, s in selected}

        paths, bridge_ids, links = self.route_ancestor_bridges(anchor_ids)
        ranked_bridges = sorted(
            bridge_ids,
            key=lambda bid: cosine_similarity(self.graph.nodes[bid].embedding, q_vec),
            reverse=True,
        )[:max_bridges]
        bridge_nodes = [self.graph.nodes[bid] for bid in ranked_bridges]
        for bn in bridge_nodes:
            score_map[bn.node_id] = cosine_similarity(bn.embedding, q_vec)

        return LCARetrievalResult(
            anchor_nodes=anchor_nodes,
            lca_bridge_nodes=bridge_nodes,
            inter_cluster_links=links,
            reasoning_paths=paths,
            scores=score_map,
        )
