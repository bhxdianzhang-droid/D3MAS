from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from d3mas.graph.heterogeneous import HeterogeneousGraph, HyperEdge
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


@dataclass
class MemoryEvolutionStats:
    registers: int = 0
    consolidations: int = 0
    syntheses: int = 0
    dedup_prevented: int = 0
    evolution_log: List[Dict[str, object]] = field(default_factory=list)

    @property
    def inserts(self) -> int:
        return self.registers

    @property
    def updates(self) -> int:
        return self.consolidations

    @property
    def merges(self) -> int:
        return self.syntheses

    def to_dict(self) -> Dict[str, object]:
        return {
            "registers": self.registers,
            "consolidations": self.consolidations,
            "syntheses": self.syntheses,
            "dedup_prevented": self.dedup_prevented,
            "num_events": len(self.evolution_log),
        }


class HypergraphWorkingMemory:

    def __init__(
        self,
        graph: HeterogeneousGraph,
        embedder: EmbeddingEngine,
        consolidate_threshold: float = 0.80,
        synthesize_threshold: float = 0.68,
    ) -> None:
        self.graph = graph
        self.embedder = embedder
        self.consolidate_threshold = consolidate_threshold
        self.synthesize_threshold = synthesize_threshold
        self.stats = MemoryEvolutionStats()
        self._seq = 0

    def _allocate_id(self) -> str:
        self._seq += 1
        return f"che_{self._seq:03d}"

    def _hyperedge_affinity(
        self,
        cand_emb: np.ndarray,
        cand_concepts: Set[str],
        existing: HyperEdge,
    ) -> float:
        sem_sim = cosine_similarity(cand_emb, existing.embedding)
        ex_concepts = set(existing.involved_objects)
        jaccard = len(cand_concepts & ex_concepts) / max(1, len(cand_concepts | ex_concepts))
        return 0.76 * sem_sim + 0.24 * jaccard

    def evolve_from_observation(
        self,
        *,
        involved_objects: Sequence[str],
        description: str,
        member_node_ids: Sequence[str],
        agent_id: str,
        confidence: float = 1.0,
    ) -> Tuple[str, str]:
        clean_desc = description.strip()
        concepts = sorted({c.strip().upper() for c in involved_objects if c.strip()}) or ["CORE_FACT"]
        concept_set = set(concepts)
        emb = self.embedder.embed(f"[{' | '.join(concepts)}] {clean_desc}")

        best_id: Optional[str] = None
        best_affinity = -1.0
        for he_id, he in self.graph.hyperedges.items():
            aff = self._hyperedge_affinity(emb, concept_set, he)
            if aff > best_affinity:
                best_affinity = aff
                best_id = he_id

        if best_id is not None and best_affinity >= self.consolidate_threshold:
            target = self.graph.hyperedges[best_id]
            target.involved_objects = sorted(set(target.involved_objects) | concept_set)
            target.member_ids = list(dict.fromkeys(list(target.member_ids) + list(member_node_ids)))
            target.provenance_agents = list(dict.fromkeys(list(target.provenance_agents) + [agent_id]))

            if cosine_similarity(emb, target.embedding) < 0.93 and clean_desc not in target.description:
                target.description = f"{target.description} [Corroborated by {agent_id}: {clean_desc}]"[:620]

            w_old = target.confidence / max(1e-6, target.confidence + confidence)
            blended = w_old * target.embedding + (1.0 - w_old) * emb
            target.embedding = (blended / max(float(np.linalg.norm(blended)), 1e-12)).astype(np.float32)
            target.confidence = min(1.0, max(target.confidence, confidence) + 0.05)
            target.version += 1

            self.stats.consolidations += 1
            self.stats.dedup_prevented += 1
            self.stats.evolution_log.append(
                {
                    "op": "CONSOLIDATE",
                    "hyperedge_id": best_id,
                    "agent_id": agent_id,
                    "affinity": round(best_affinity, 4),
                }
            )
            return "CONSOLIDATE", best_id

        he_id = self._allocate_id()
        he = HyperEdge(
            hyperedge_id=he_id,
            member_ids=list(dict.fromkeys(member_node_ids)),
            involved_objects=concepts,
            description=clean_desc[:520],
            embedding=emb,
            provenance_agents=[agent_id],
            confidence=confidence,
            version=1,
        )
        self.graph.upsert_hyperedge(he)
        self.stats.registers += 1
        self.stats.evolution_log.append(
            {
                "op": "REGISTER",
                "hyperedge_id": he_id,
                "agent_id": agent_id,
                "num_concepts": len(concepts),
            }
        )
        return "REGISTER", he_id

    def reorganize_and_merge(self) -> List[str]:
        he_ids = list(self.graph.hyperedges.keys())
        if len(he_ids) < 2:
            return []

        created_ids: List[str] = []
        consumed: Set[str] = set()

        for i, aid in enumerate(he_ids):
            if aid in consumed or aid not in self.graph.hyperedges:
                continue
            seed = self.graph.hyperedges[aid]
            bundle = [seed]

            for bid in he_ids[i + 1 :]:
                if bid in consumed or bid not in self.graph.hyperedges:
                    continue
                cand = self.graph.hyperedges[bid]
                shared = set(seed.involved_objects) & set(cand.involved_objects)
                sim = cosine_similarity(seed.embedding, cand.embedding)
                if (shared and sim >= self.synthesize_threshold) or sim >= 0.88:
                    bundle.append(cand)

            if len(bundle) >= 2:
                all_concepts = sorted({c for h in bundle for c in h.involved_objects})
                all_members = list(dict.fromkeys(m for h in bundle for m in h.member_ids))
                all_agents = list(dict.fromkeys(a for h in bundle for a in h.provenance_agents))
                fused_desc = " => ".join(
                    dict.fromkeys(h.description.strip().rstrip(".") for h in bundle)
                )
                weights = np.asarray([h.confidence for h in bundle], dtype=np.float32)
                weights = weights / max(float(np.sum(weights)), 1e-6)
                centroid = sum(w * h.embedding for w, h in zip(weights, bundle))
                centroid = (centroid / max(float(np.linalg.norm(centroid)), 1e-12)).astype(np.float32)

                new_id = self._allocate_id()
                fused = HyperEdge(
                    hyperedge_id=new_id,
                    member_ids=all_members,
                    involved_objects=all_concepts,
                    description=f"[Consensus Hyperedge] {fused_desc}"[:700],
                    embedding=centroid,
                    provenance_agents=all_agents,
                    confidence=min(1.0, float(np.mean([h.confidence for h in bundle])) + 0.08),
                    version=max(h.version for h in bundle) + 1,
                    metadata={"synthesized_from": [h.hyperedge_id for h in bundle]},
                )
                for old in bundle:
                    consumed.add(old.hyperedge_id)
                    self.graph.remove_hyperedge(old.hyperedge_id)
                self.graph.upsert_hyperedge(fused)
                created_ids.append(new_id)
                self.stats.syntheses += 1
                self.stats.evolution_log.append(
                    {
                        "op": "SYNTHESIZE",
                        "new_hyperedge_id": new_id,
                        "from": [h.hyperedge_id for h in bundle],
                        "num_concepts": len(all_concepts),
                    }
                )
        return created_ids

    def query_relevant_hyperedges(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_sim: float = 0.45,
        exclude_agent_only: Optional[str] = None,
    ) -> List[Tuple[HyperEdge, float]]:
        if not self.graph.hyperedges:
            return []
        q_vec = self.embedder.embed(query)
        scored: List[Tuple[HyperEdge, float]] = []
        for he in self.graph.hyperedges.values():
            if exclude_agent_only is not None and he.provenance_agents == [exclude_agent_only]:
                continue
            sim = cosine_similarity(he.embedding, q_vec)
            if sim >= min_sim:
                prov_bonus = min(0.10, 0.04 * (len(he.provenance_agents) - 1))
                scored.append((he, sim * (0.85 + 0.15 * he.confidence) + prov_bonus))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def format_compact_context(self, hyperedges: Sequence[Tuple[HyperEdge, float]]) -> str:
        if not hyperedges:
            return ""
        lines = []
        for he, score in hyperedges:
            objs = ", ".join(he.involved_objects[:6])
            provs = ",".join(he.provenance_agents)
            lines.append(
                f"- [{he.hyperedge_id}|agents:{provs}|rel:{score:.2f}|concepts:({objs})]: {he.description}"
            )
        return "\n".join(lines)
