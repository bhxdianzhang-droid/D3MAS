from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from d3mas.core.agents import AgentProfile, assign_agent_by_capability
from d3mas.graph.heterogeneous import EdgeType, GraphNode, HeterogeneousGraph, NodeType
from d3mas.llm.client import LLMClient, extract_json
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


@dataclass
class SubTaskSpec:
    node_id: str
    title: str
    description: str
    depends_on: List[str] = field(default_factory=list)
    required_knowledge: str = ""
    assigned_agent_id: str = ""
    capability_score: float = 0.0


class TaskDecomposer:

    def __init__(
        self,
        llm: LLMClient,
        embedder: EmbeddingEngine,
        max_subtasks: int = 4,
        task_redundancy_threshold: float = 0.80,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.max_subtasks = max_subtasks
        self.task_redundancy_threshold = task_redundancy_threshold

    async def decompose(
        self,
        query: str,
        *,
        task_type: str,
        graph: HeterogeneousGraph,
        agents: List[AgentProfile],
        use_task_layer: bool = True,
        pruning_enabled: bool = True,
    ) -> Tuple[GraphNode, List[SubTaskSpec], int]:
        root_emb = self.embedder.embed(query)
        root_node = GraphNode(
            node_id="task_root",
            node_type=NodeType.TASK,
            content=query,
            embedding=root_emb,
            layer=0,
            agent_id="coordinator",
            metadata={"task_type": task_type, "is_root": True, "depth": 0},
        )
        graph.add_node(root_node)

        if not use_task_layer:
            agent, score = assign_agent_by_capability(root_emb, agents)
            spec = SubTaskSpec(
                node_id="task_1",
                title="Direct Solve",
                description=query,
                depends_on=[],
                required_knowledge=query[:180],
                assigned_agent_id=agent.agent_id,
                capability_score=score,
            )
            child_node = GraphNode(
                node_id="task_1",
                node_type=NodeType.TASK,
                content=query,
                embedding=root_emb,
                layer=0,
                agent_id=agent.agent_id,
                metadata={"title": spec.title, "depends_on": [], "depth": 1},
            )
            graph.add_node(child_node)
            graph.add_edge("task_root", "task_1", EdgeType.DECOMPOSE, weight=1.0)
            return root_node, [spec], 0

        domain_hint = self._domain_hint(task_type)
        prompt = (
            "You are the Layer-0 Task Decomposer of D3MAS. Break the query below into "
            f"2 to {self.max_subtasks} MINIMAL, NON-OVERLAPPING, dependency-ordered atomic sub-problems.\n"
            "Rules:\n"
            "(1) Zero duplicated work; (2) Explicit `depends_on` IDs; (3) Keep each description <= 25 words;\n"
            "(4) CRITICAL: Preserve ALL exact proper nouns, titles, entities, and numbers from the Query verbatim inside `description` and `required_knowledge`.\n"
            f"Domain guidance: {domain_hint}\n\n"
            f"Query:\n{query}\n\n"
            'Return ONLY valid JSON: {"subtasks":[{"id":"t1","title":"...","description":"...","depends_on":[],"required_knowledge":"..."}]}'
        )

        resp = await self.llm.complete(
            prompt,
            system="Output strict, ultra-concise JSON for hierarchical task decomposition.",
            temperature=0.1,
            max_tokens=420,
        )
        parsed = extract_json(resp.content)
        raw_subtasks = (
            parsed.get("subtasks", [])
            if isinstance(parsed, dict) and isinstance(parsed.get("subtasks"), list)
            else []
        )

        if not raw_subtasks:
            raw_subtasks = self._fallback_subtasks(query, task_type)

        raw_subtasks = raw_subtasks[: self.max_subtasks]

        kept_specs: List[SubTaskSpec] = []
        kept_embeddings: List[tuple[str, object]] = []
        id_remap: Dict[str, str] = {}
        pruned_count = 0
        assignment_counts: Dict[str, int] = {}

        for idx, item in enumerate(raw_subtasks, start=1):
            if not isinstance(item, dict):
                continue
            orig_id = str(item.get("id") or f"t{idx}").strip()
            title = str(item.get("title") or f"Sub-task {idx}").strip()
            desc = str(item.get("description") or "").strip()
            if not desc:
                continue
            req_know = str(item.get("required_knowledge") or title).strip()
            deps_raw = item.get("depends_on") or []
            if not isinstance(deps_raw, list):
                deps_raw = []

            full_text = f"{title}: {desc}"
            emb = self.embedder.embed(full_text)

            mapped_deps = []
            for d in deps_raw:
                mapped = id_remap.get(str(d).strip())
                if mapped and mapped != f"task_{len(kept_specs) + 1}" and mapped not in mapped_deps:
                    mapped_deps.append(mapped)

            eff_thresh = (
                max(self.task_redundancy_threshold, 0.88)
                if task_type in ("humaneval", "mmlu", "arc")
                else self.task_redundancy_threshold
            )
            if pruning_enabled and kept_embeddings and not mapped_deps:
                dup_target: Optional[str] = None
                for prev_id, prev_emb in kept_embeddings:
                    if cosine_similarity(emb, prev_emb) >= eff_thresh:
                        dup_target = prev_id
                        break
                if dup_target is not None:
                    id_remap[orig_id] = dup_target
                    pruned_count += 1
                    continue

            node_id = f"task_{len(kept_specs) + 1}"
            id_remap[orig_id] = node_id
            mapped_deps = [m for m in mapped_deps if m != node_id]

            agent, cap_score = assign_agent_by_capability(
                emb, agents, assignment_counts=assignment_counts
            )
            assignment_counts[agent.agent_id] = assignment_counts.get(agent.agent_id, 0) + 1

            spec = SubTaskSpec(
                node_id=node_id,
                title=title,
                description=desc,
                depends_on=mapped_deps,
                required_knowledge=req_know,
                assigned_agent_id=agent.agent_id,
                capability_score=cap_score,
            )
            kept_specs.append(spec)
            kept_embeddings.append((node_id, emb))

            node = GraphNode(
                node_id=node_id,
                node_type=NodeType.TASK,
                content=full_text,
                embedding=emb,
                layer=0,
                agent_id=agent.agent_id,
                metadata={
                    "title": title,
                    "depends_on": mapped_deps,
                    "required_knowledge": req_know,
                    "capability_score": round(cap_score, 4),
                    "depth": 1,
                },
            )
            graph.add_node(node)
            graph.add_edge(
                "task_root",
                node_id,
                EdgeType.DECOMPOSE,
                weight=max(0.1, cosine_similarity(root_emb, emb)),
            )
            for dep_id in mapped_deps:
                graph.add_edge(
                    dep_id,
                    node_id,
                    EdgeType.DECOMPOSE,
                    weight=0.9,
                    metadata={"relation": "task_prerequisite"},
                )

        if not kept_specs:
            agent, score = assign_agent_by_capability(root_emb, agents)
            spec = SubTaskSpec(
                node_id="task_1",
                title="Core Analysis",
                description=query,
                depends_on=[],
                required_knowledge=query[:180],
                assigned_agent_id=agent.agent_id,
                capability_score=score,
            )
            kept_specs.append(spec)
            graph.add_node(
                GraphNode(
                    node_id="task_1",
                    node_type=NodeType.TASK,
                    content=query,
                    embedding=root_emb,
                    layer=0,
                    agent_id=agent.agent_id,
                    metadata={"title": spec.title, "depends_on": [], "depth": 1},
                )
            )
            graph.add_edge("task_root", "task_1", EdgeType.DECOMPOSE, weight=1.0)

        return root_node, kept_specs, pruned_count

    @staticmethod
    def _domain_hint(task_type: str) -> str:
        if task_type == "humaneval":
            return (
                "Split into: (t1) analyze function signature, invariants, and tricky edge cases; "
                "(t2) design optimal algorithm and implement complete Python function (depends_on t1); "
                "(t3) trace edge-case tests and verify correctness (depends_on t2)."
            )
        if task_type in ("mmlu", "arc"):
            return (
                "Split into a 3-node complementary DAG: "
                "(t1, depends_on=[]) primary formal derivation from governing principles and equations; "
                "(t2, depends_on=[]) complementary alternative derivation or dimensional/boundary/elimination analysis independent of t1; "
                "(t3, depends_on=['t1','t2']) cross-branch discrepancy audit reconciling t1 and t2 to confirm the single best option."
            )
        if task_type == "commongen":
            return (
                "Split into: (t1) identify a natural real-world scenario linking all required concepts cleanly; "
                "(t2) draft a concise, grammatical sentence incorporating every required concept (depends_on t1); "
                "(t3) verify every concept appears naturally and polish clarity (depends_on t2)."
            )
        if task_type == "multihop":
            return (
                "Split into sequential reasoning hops (e.g., t1 identify intermediate entity, "
                "t2 resolve second-hop attribute using t1, t3 synthesize final grounded answer)."
            )
        return "Split into 2-3 minimal non-overlapping logical sub-problems with explicit depends_on links."

    @staticmethod
    def _fallback_subtasks(query: str, task_type: str) -> List[dict]:
        if task_type == "humaneval":
            return [
                {
                    "id": "t1",
                    "title": "Specification & Edge Cases",
                    "description": f"Extract exact input/output invariants and boundary cases for: {query[:300]}",
                    "depends_on": [],
                    "required_knowledge": "algorithm specification and edge cases",
                },
                {
                    "id": "t2",
                    "title": "Python Implementation",
                    "description": "Write a clean, correct Python implementation satisfying all invariants from t1.",
                    "depends_on": ["t1"],
                    "required_knowledge": "Python algorithms and data structures",
                },
                {
                    "id": "t3",
                    "title": "Verification & Edge-Case Audit",
                    "description": "Trace corner cases on the implementation from t2 and catch any logic bugs.",
                    "depends_on": ["t2"],
                    "required_knowledge": "unit testing and debugging",
                },
            ]
        return [
            {
                "id": "t1",
                "title": "Key Principles & Fact Extraction",
                "description": f"Identify core domain principles, definitions, or entities needed for: {query[:260]}",
                "depends_on": [],
                "required_knowledge": query[:140],
            },
            {
                "id": "t2",
                "title": "Step-by-Step Deduction",
                "description": "Build on t1's conclusions to derive the solution and eliminate wrong alternatives.",
                "depends_on": ["t1"],
                "required_knowledge": query[:140],
            },
            {
                "id": "t3",
                "title": "Consistency Verification",
                "description": "Double-check t2's derivation for logical or factual errors and confirm the final answer.",
                "depends_on": ["t2"],
                "required_knowledge": "verification",
            },
        ]
