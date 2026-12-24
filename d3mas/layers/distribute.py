from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from d3mas.core.agents import AgentProfile, assign_agent_by_capability
from d3mas.graph.heterogeneous import EdgeType, GraphNode, HeterogeneousGraph, NodeType
from d3mas.graph.hierarchical_memory import HierarchicalMemoryIndex, LCARetrievalResult
from d3mas.graph.hypergraph_memory import HypergraphWorkingMemory
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


@dataclass
class MemoryRetrievalRecord:
    agent_id: str
    reasoning_node_id: str
    query: str
    retrieved_node_ids: List[str] = field(default_factory=list)
    lca_bridge_ids: List[str] = field(default_factory=list)
    hyperedge_ids: List[str] = field(default_factory=list)
    provenance_map: Dict[str, str] = field(default_factory=dict)
    context_text: str = ""


class DistributedMemoryLayer:

    def __init__(
        self,
        graph: HeterogeneousGraph,
        embedder: EmbeddingEngine,
        agents: List[AgentProfile],
        *,
        top_k: int = 5,
        similarity_threshold: float = 0.65,
        enable_hierarchical_lca: bool = True,
        enable_hypergraph_memory: bool = True,
    ) -> None:
        self.graph = graph
        self.embedder = embedder
        self.agents = agents
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.enable_hierarchical_lca = enable_hierarchical_lca
        self.enable_hypergraph_memory = enable_hypergraph_memory

        self.agent_subgraphs: Dict[str, List[str]] = {a.agent_id: [] for a in agents}
        self.global_retrieved_ids: Set[str] = set()
        self.retrieval_history: List[MemoryRetrievalRecord] = []
        self._mem_counter = 0

        self.hierarchy_index = HierarchicalMemoryIndex(graph, embedder)
        self.working_memory = HypergraphWorkingMemory(graph, embedder)
        self._hierarchy_dirty = False

    def ingest_facts(
        self,
        facts: Sequence[str],
        *,
        noisy_flags: Optional[Sequence[bool]] = None,
        owner_hint: Optional[str] = None,
    ) -> List[str]:
        clean_facts = [f.strip() for f in facts if f and f.strip()]
        if not clean_facts:
            return []

        flags = list(noisy_flags) if noisy_flags is not None else [False] * len(clean_facts)
        vecs = self.embedder.embed_batch(clean_facts)
        added_ids: List[str] = []
        load_counts = {aid: len(nids) for aid, nids in self.agent_subgraphs.items()}

        for fact, vec, is_noisy in zip(clean_facts, vecs, flags):
            self._mem_counter += 1
            nid = f"mem_{self._mem_counter:03d}"
            if owner_hint and owner_hint in self.agent_subgraphs:
                owner_id = owner_hint
            else:
                owner, _ = assign_agent_by_capability(
                    vec, self.agents, assignment_counts=load_counts, load_penalty=0.03
                )
                owner_id = owner.agent_id
            load_counts[owner_id] = load_counts.get(owner_id, 0) + 1

            node = GraphNode(
                node_id=nid,
                node_type=NodeType.MEMORY,
                content=fact,
                embedding=vec,
                layer=2,
                agent_id=owner_id,
                metadata={
                    "hierarchy_level": 0,
                    "is_noisy": bool(is_noisy),
                    "provenance": owner_id,
                    "access_count": 0,
                },
            )
            self.graph.add_node(node)
            self.agent_subgraphs.setdefault(owner_id, []).append(nid)
            added_ids.append(nid)

        self._hierarchy_dirty = True
        return added_ids

    def finalize_index(self) -> Dict[int, int]:
        base_ids = [
            n.node_id
            for n in self.graph.get_nodes_by_type(NodeType.MEMORY)
            if n.metadata.get("hierarchy_level", 0) == 0
        ]
        if self.enable_hierarchical_lca and len(base_ids) >= 8:
            summary = self.hierarchy_index.build_hierarchy(base_ids)
        else:
            self.hierarchy_index._link_semantic_couplings(base_ids, threshold=0.60)
            summary = {0: len(base_ids)}
        self._hierarchy_dirty = False
        return summary

    def retrieve(
        self,
        *,
        query: str,
        agent_id: str,
        reasoning_node_id: Optional[str] = None,
        avoid_global_duplicates: bool = True,
        use_memory_layer: bool = True,
    ) -> MemoryRetrievalRecord:
        rec = MemoryRetrievalRecord(
            agent_id=agent_id,
            reasoning_node_id=reasoning_node_id or "",
            query=query,
        )
        if not use_memory_layer:
            self.retrieval_history.append(rec)
            return rec

        base_nodes = [
            n
            for n in self.graph.get_nodes_by_type(NodeType.MEMORY)
            if n.metadata.get("hierarchy_level", 0) == 0
        ]
        if self._hierarchy_dirty and base_nodes:
            self.finalize_index()

        exclude: Set[str] = set(self.global_retrieved_ids) if avoid_global_duplicates else set()

        selected_nodes: List[GraphNode] = []
        bridge_nodes: List[GraphNode] = []
        scores: Dict[str, float] = {}

        if base_nodes:
            if self.enable_hierarchical_lca and len(base_nodes) >= 8:
                lca_res: LCARetrievalResult = self.hierarchy_index.retrieve_lca(
                    query,
                    top_k=self.top_k,
                    threshold=self.similarity_threshold,
                    exclude_ids=exclude,
                    duplicate_penalty=0.14,
                    max_bridges=2,
                )
                selected_nodes = lca_res.anchor_nodes
                bridge_nodes = lca_res.lca_bridge_nodes
                scores = lca_res.scores
            else:
                q_vec = self.embedder.embed(query)
                candidates: List[Tuple[GraphNode, float]] = []
                for node in base_nodes:
                    if node.node_id in exclude:
                        continue
                    sim = cosine_similarity(node.embedding, q_vec)
                    candidates.append((node, sim))
                candidates.sort(key=lambda x: x[1], reverse=True)
                filtered = [(n, s) for n, s in candidates if s >= self.similarity_threshold][
                    : self.top_k
                ]
                if len(filtered) < min(self.top_k, len(candidates)):
                    soft_floor = max(0.32, self.similarity_threshold - 0.30)
                    for n, s in candidates:
                        if len(filtered) >= self.top_k:
                            break
                        if s >= soft_floor and all(n.node_id != x[0].node_id for x in filtered):
                            filtered.append((n, s))
                selected_nodes = [n for n, _ in filtered]
                scores = {n.node_id: s for n, s in filtered}

        hyper_hits = []
        if self.enable_hypergraph_memory and self.graph.hyperedges:
            hyper_hits = self.working_memory.query_relevant_hyperedges(
                query, top_k=2, min_sim=max(0.45, self.similarity_threshold - 0.15)
            )
            rec.hyperedge_ids = [he.hyperedge_id for he, _ in hyper_hits]

        context_lines: List[str] = []
        for node in selected_nodes:
            rec.retrieved_node_ids.append(node.node_id)
            rec.provenance_map[node.node_id] = node.agent_id or "shared"
            node.metadata["access_count"] = int(node.metadata.get("access_count", 0)) + 1
            self.global_retrieved_ids.add(node.node_id)
            sim = scores.get(node.node_id, 0.0)
            context_lines.append(
                f"- [{node.node_id}|{node.agent_id}|{sim:.2f}]: {node.content[:1200]}"
            )

        for bn in bridge_nodes:
            rec.lca_bridge_ids.append(bn.node_id)
            context_lines.append(f"- [LCA {bn.node_id}]: {bn.content[:360]}")

        if hyper_hits:
            context_lines.append(
                "Shared Hypergraph Consensus:\n"
                + self.working_memory.format_compact_context(hyper_hits)
            )

        rec.context_text = "\n".join(context_lines)
        self.retrieval_history.append(rec)
        return rec

    def link_reasoning_and_memory(
        self, reasoning_node_id: str, retrieval_rec: MemoryRetrievalRecord
    ) -> None:
        if reasoning_node_id not in self.graph.nodes:
            return
        for mid in retrieval_rec.retrieved_node_ids + retrieval_rec.lca_bridge_ids:
            if mid not in self.graph.nodes:
                continue
            sim = cosine_similarity(
                self.graph.nodes[reasoning_node_id].embedding, self.graph.nodes[mid].embedding
            )
            w = max(0.1, sim)
            self.graph.add_edge(reasoning_node_id, mid, EdgeType.RETRIEVE, weight=w)
            self.graph.add_edge(mid, reasoning_node_id, EdgeType.GROUND, weight=w)
