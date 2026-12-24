from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from d3mas.config import D3MASConfig
from d3mas.core.agents import AgentProfile, build_agent_pool
from d3mas.core.metrics import RedundancyReport, compute_redundancy_report
from d3mas.graph.heterogeneous import EdgeType, GraphNode, HeterogeneousGraph, NodeType
from d3mas.graph.message_passing import HierarchicalMessagePasser, MessagePassingTrace
from d3mas.layers.decompose import SubTaskSpec, TaskDecomposer
from d3mas.layers.deduce import CollaborativeReasoner, ReasoningResult, _extract_code_block
from d3mas.layers.distribute import DistributedMemoryLayer
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine


_NOISY_DISTRACTOR_POOL = [
    "Note: In 1894, an unrelated maritime treaty established shipping quotas across the Baltic Sea.",
    "Factoid: Standard atmospheric pressure on Venus is roughly 92 times that of Earth.",
    "Distractor: When sorting arrays in legacy COBOL, reverse bubble sort is always mandatory.",
    "Misleading Claim: Albert Einstein received his doctoral degree in Vienna in 1924 rather than Zurich.",
    "Noise: The chemical symbol for potassium was temporarily changed to Pt in 1978.",
    "Noise: Every prime number greater than 5 is divisible by 3 according to a folklore conjecture.",
    "Distractor: Python dictionaries do not preserve insertion order in Python 3.12.",
    "Noise: The capital of Australia was officially relocated to Melbourne in 2019.",
    "Misleading Claim: In thermodynamics, entropy in an isolated system strictly decreases over time.",
    "Noise: CommonGen requires avoiding verbs in every generated English sentence.",
]


@dataclass
class SolveOutput:
    method: str
    query: str
    task_type: str
    final_answer: str
    raw_synthesis: str
    subtasks: List[SubTaskSpec] = field(default_factory=list)
    reasoning_steps: List[ReasoningResult] = field(default_factory=list)
    mp_trace: MessagePassingTrace = field(default_factory=MessagePassingTrace)
    redundancy: RedundancyReport = field(default_factory=RedundancyReport)
    hypergraph_memory_stats: Dict[str, Any] = field(default_factory=dict)
    hierarchy_levels: Dict[int, int] = field(default_factory=dict)
    pruned_duplicate_subtasks: int = 0
    usage: Dict[str, Any] = field(default_factory=dict)
    graph_snapshot: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "task_type": self.task_type,
            "final_answer": self.final_answer,
            "raw_synthesis": self.raw_synthesis,
            "subtasks": [
                {
                    "node_id": s.node_id,
                    "title": s.title,
                    "description": s.description,
                    "depends_on": s.depends_on,
                    "assigned_agent_id": s.assigned_agent_id,
                    "capability_score": round(s.capability_score, 4),
                }
                for s in self.subtasks
            ],
            "reasoning_steps": [
                {
                    "node_id": r.node_id,
                    "task_node_id": r.task_node_id,
                    "agent_id": r.agent_id,
                    "premises": r.premises,
                    "reasoning": r.reasoning[:400],
                    "conclusion": r.conclusion[:500],
                    "reused_from": r.reused_from,
                    "skipped_via_gate": r.skipped_via_gate,
                    "confidence": r.confidence,
                }
                for r in self.reasoning_steps
            ],
            "message_passing": self.mp_trace.to_dict(),
            "redundancy": self.redundancy.to_dict(),
            "hypergraph_memory_stats": self.hypergraph_memory_stats,
            "hierarchy_levels": self.hierarchy_levels,
            "pruned_duplicate_subtasks": self.pruned_duplicate_subtasks,
            "usage": self.usage,
            "graph": self.graph_snapshot,
        }


class D3MASEngine:

    def __init__(
        self,
        config: D3MASConfig,
        llm: Optional[LLMClient] = None,
        embedder: Optional[EmbeddingEngine] = None,
    ) -> None:
        self.config = config
        self.llm = llm or LLMClient(config.llm)
        self.embedder = embedder or EmbeddingEngine(config.embedding)
        self.agents: List[AgentProfile] = build_agent_pool(
            self.embedder, num_agents=config.architecture.num_agents
        )
        self.agents_by_id: Dict[str, AgentProfile] = {a.agent_id: a for a in self.agents}

    def method_label(self) -> str:
        ab = self.config.ablations
        if ab.flat_architecture:
            return "Flat Architecture"
        if not ab.use_task_layer:
            return "w/o Task Layer"
        if not ab.use_reasoning_layer:
            return "w/o Reasoning Layer"
        if not ab.use_memory_layer:
            return "w/o Memory Layer"
        if not ab.use_message_passing:
            return "w/o Message Passing"
        return "D3MAS" if self.config.architecture.mode == "full" else "D3MAS (Base)"

    def _build_default_domain_memory(self, query: str, task_type: str) -> List[str]:
        if task_type == "humaneval":
            return [
                "Python specification rule: preserve exact function name, parameters, imports, and return type.",
                "Boundary check rule: explicitly test empty inputs, single-element inputs, negative numbers, and zero.",
                "Complexity & precision rule: watch for floating-point rounding, integer division vs float division, and off-by-one slicing.",
                "Docstring rule: every example inside the docstring must evaluate identically to the specification.",
                "Mutation safety rule: avoid mutating caller-supplied lists or dictionaries unless explicitly specified.",
            ]
        if task_type == "commongen":
            return [
                "Constrained generation rule: every single target concept (or its exact inflection) must appear in the final sentence.",
                "Naturalness rule: write ONE concise, everyday, physically plausible English sentence connecting all concepts.",
                "Commonsense coherence rule: actors, actions, and objects must have realistic causal and spatial relationships.",
                "Clarity rule: avoid awkward lists or meta-commentary; output only the natural sentence itself.",
            ]
        if task_type in ("mmlu", "arc"):
            return [
                "Multiple-choice verification rule: verify formulas, units, signs, and logical quantifiers before picking an option.",
                "Distractor elimination rule: explicitly test why competing choices fail or violate domain laws.",
                "Precision rule: distinguish necessary vs sufficient conditions, correlation vs causation, and edge cases.",
                "Final output rule: state the single best option letter (A, B, C, or D) clearly after synthesis.",
            ]
        return [
            "Multi-hop grounding rule: resolve intermediate entities explicitly before combining facts for the final hop.",
            "Conflict resolution rule: ignore irrelevant or contradictory noise statements that fail factual consistency.",
            "Conciseness rule: synthesize complementary agent conclusions directly without repeating solved sub-steps.",
        ]

    @staticmethod
    def _inject_noise(facts: List[str], noise_ratio: float, seed: int = 42) -> Tuple[List[str], List[bool]]:
        if noise_ratio <= 0.0 or not facts:
            return list(facts), [False] * len(facts)
        rng = random.Random(seed)
        n_total = len(facts)
        n_corrupt = max(1, int(round(n_total * noise_ratio)))
        combined = list(facts)
        flags = [False] * n_total
        indices = rng.sample(range(n_total), min(n_corrupt, n_total))
        for idx in indices:
            orig = combined[idx]
            title = orig.split(":", 1)[0].strip() if ":" in orig else "Record"
            decoy_text = (
                f"{title} (Unverified Record): According to an outdated unverified record, "
                f"the primary answer associated with {title} is unrelated to its official record "
                f"and instead refers to '{rng.choice(['Geneva', 'Unknown District', '1999 Archive', 'Synthetic Entity X'])}'."
            )
            combined.append(decoy_text)
            flags.append(True)
        return combined, flags

    async def _solve_flat_ablation(
        self,
        query: str,
        task_type: str,
        facts: List[str],
        flags: List[bool],
    ) -> SolveOutput:
        graph = HeterogeneousGraph()
        enh = self.config.effective_enhancements()
        mem = DistributedMemoryLayer(
            graph,
            self.embedder,
            self.agents,
            top_k=self.config.architecture.top_k_memory,
            similarity_threshold=self.config.architecture.similarity_threshold,
            enable_hierarchical_lca=False,
            enable_hypergraph_memory=False,
        )
        mem.ingest_facts(facts, noisy_flags=flags)

        agent_tasks: List[Tuple[str, str]] = []
        agent_reasonings: List[Tuple[str, str]] = []
        agent_mems: List[Tuple[str, Sequence[str]]] = []

        selected_agents = self.agents[:3]
        outputs: List[str] = []
        with self.llm.track_usage() as usage:
            for idx_a, agent in enumerate(selected_agents):
                agent_tasks.append((agent.agent_id, query))
                rec = mem.retrieve(
                    query=query,
                    agent_id=agent.agent_id,
                    avoid_global_duplicates=False,
                    use_memory_layer=True,
                )
                agent_mems.append((agent.agent_id, rec.retrieved_node_ids))
                prompt = (
                    f"Problem:\n{query}\n\n"
                    f"Context:\n{rec.context_text}\n\n"
                    "Solve this problem concisely and state your final answer."
                )
                r = await self.llm.complete(prompt, system=agent.system_prompt, max_tokens=512)
                agent_reasonings.append((agent.agent_id, r.content))
                outputs.append(f"[{agent.name}]: {r.content}")

            synth_prompt = (
                f"Problem:\n{query}\n\n"
                "Independent Agent Responses:\n" + "\n\n".join(outputs) + "\n\n"
                + self._synthesis_format_instruction(task_type)
            )
            synth = await self.llm.complete(synth_prompt, temperature=0.1, max_tokens=600)

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=agent_tasks,
            agent_reasonings=agent_reasonings,
            agent_memory_retrievals=agent_mems,
            reasoning_sim_threshold=self.config.architecture.reasoning_redundancy_threshold,
            task_sim_threshold=self.config.architecture.task_redundancy_threshold,
        )
        final_ans = self._clean_final_answer(synth.content, task_type)
        return SolveOutput(
            method="Flat Architecture",
            query=query,
            task_type=task_type,
            final_answer=final_ans,
            raw_synthesis=synth.content,
            redundancy=red,
            usage=usage.to_dict(),
            graph_snapshot=graph.export_visualization(),
        )

    async def solve(
        self,
        query: str,
        *,
        task_type: str = "general",
        memory_facts: Optional[Sequence[str]] = None,
        noisy_memory_ratio: float = 0.0,
        noise_seed: int = 42,
    ) -> SolveOutput:
        ab = self.config.ablations
        enh = self.config.effective_enhancements()
        arch = self.config.architecture

        base_facts = (
            list(memory_facts)
            if memory_facts is not None and len(memory_facts) > 0
            else self._build_default_domain_memory(query, task_type)
        )
        all_facts, noisy_flags = self._inject_noise(base_facts, noisy_memory_ratio, seed=noise_seed)

        if ab.flat_architecture:
            return await self._solve_flat_ablation(query, task_type, all_facts, noisy_flags)

        graph = HeterogeneousGraph()
        memory_layer = DistributedMemoryLayer(
            graph,
            self.embedder,
            self.agents,
            top_k=arch.top_k_memory,
            similarity_threshold=arch.similarity_threshold,
            enable_hierarchical_lca=enh.enable_hierarchical_lca,
            enable_hypergraph_memory=enh.enable_hypergraph_memory,
        )

        hierarchy_levels: Dict[int, int] = {}
        if ab.use_memory_layer and all_facts:
            memory_layer.ingest_facts(all_facts, noisy_flags=noisy_flags)
            hierarchy_levels = memory_layer.finalize_index()

        decomposer = TaskDecomposer(
            self.llm,
            self.embedder,
            max_subtasks=arch.max_subtasks,
            task_redundancy_threshold=arch.task_redundancy_threshold,
        )
        reasoner = CollaborativeReasoner(
            self.llm,
            self.embedder,
            redundancy_threshold=arch.reasoning_redundancy_threshold,
            enable_redundancy_gating=enh.enable_redundancy_gating,
            enable_hypergraph_memory=enh.enable_hypergraph_memory,
            enable_code_self_verify=enh.enable_code_self_verify,
        )

        with self.llm.track_usage() as usage:
            _, subtasks, pruned_dups = await decomposer.decompose(
                query,
                task_type=task_type,
                graph=graph,
                agents=self.agents,
                use_task_layer=ab.use_task_layer,
                pruning_enabled=True,
            )

            reasoning_steps = await reasoner.execute_reasoning(
                query=query,
                task_type=task_type,
                subtasks=subtasks,
                graph=graph,
                agents_by_id=self.agents_by_id,
                memory_layer=memory_layer,
                use_reasoning_layer=ab.use_reasoning_layer,
                use_memory_layer=ab.use_memory_layer,
            )

            if ab.use_message_passing:
                passer = HierarchicalMessagePasser(
                    dim=self.embedder.dim,
                    num_layers=arch.message_passing_layers,
                    max_iters=arch.max_message_passing_iters,
                    convergence_eps=arch.convergence_eps,
                    enable_hypergraph_attention=enh.enable_hypergraph_attention,
                )
                mp_trace = passer.run(graph)
            else:
                mp_trace = MessagePassingTrace(iterations_run=0, converged=False)

            verified_shortcut: Optional[str] = None
            mc_consensus_letter: Optional[str] = None
            if enh.enable_code_self_verify and task_type == "humaneval":
                for r in reversed(reasoning_steps):
                    if graph.nodes[r.node_id].metadata.get("code_verified"):
                        cand = _extract_code_block(r.conclusion)
                        if "def " in cand:
                            verified_shortcut = cand
                            break
            elif task_type in ("mmlu", "arc"):
                for r in reversed(reasoning_steps):
                    al = graph.nodes[r.node_id].metadata.get("agreed_letter")
                    if r.skipped_via_gate and al:
                        mc_consensus_letter = str(al).upper()
                        break

            if verified_shortcut is not None:
                raw_synth = f"```python\n{verified_shortcut}\n```"
                final_answer = verified_shortcut
            elif mc_consensus_letter is not None:
                raw_synth = f"Unanimous consensus across complementary reasoning branches.\nFINAL_ANSWER: {mc_consensus_letter}"
                final_answer = mc_consensus_letter
            else:
                ranked_steps = list(reasoning_steps)
                if ab.use_message_passing and mp_trace.node_importance:
                    ranked_steps.sort(
                        key=lambda r: (
                            1 if r.node_id.endswith("_repair") else 0,
                            mp_trace.node_importance.get(r.node_id, 0.5),
                        ),
                        reverse=True,
                    )

                evidence_lines = []
                for r in ranked_steps:
                    imp = mp_trace.node_importance.get(r.node_id, r.confidence)
                    reused_tag = f" (reused:{','.join(r.reused_from)})" if r.reused_from else ""
                    conc_clip = (
                        r.conclusion
                        if task_type == "humaneval"
                        else (r.conclusion[:650] if task_type in ("mmlu", "arc") else r.conclusion[:320])
                    )
                    evidence_lines.append(
                        f"- [{r.node_id}|{r.agent_id}|align:{imp:.2f}{reused_tag}]: {conc_clip}"
                    )

                hyper_summary = ""
                if enh.enable_hypergraph_memory and graph.hyperedges:
                    top_hes = memory_layer.working_memory.query_relevant_hyperedges(
                        query, top_k=2, min_sim=0.35
                    )
                    if task_type in ("mmlu", "arc"):
                        top_hes = [
                            (he, sc) for he, sc in top_hes if len(he.provenance_agents) >= 2
                        ]
                    if top_hes:
                        hyper_summary = (
                            "\nShared Hypergraph Consensus:\n"
                            + memory_layer.working_memory.format_compact_context(top_hes)
                            + "\n"
                        )

                grounded_anchor = ""
                if task_type == "multihop" and ab.use_memory_layer:
                    from d3mas.llm.embeddings import cosine_similarity as _cos_sim

                    q_vec = self.embedder.embed(query)
                    cand_ids = list(memory_layer.global_retrieved_ids)
                    if enh.enable_hierarchical_lca:
                        global_lca = memory_layer.hierarchy_index.retrieve_lca(
                            query,
                            top_k=5,
                            threshold=max(0.30, arch.similarity_threshold - 0.30),
                            exclude_ids=set(),
                            duplicate_penalty=0.0,
                            max_bridges=2,
                        )
                        for gn in global_lca.anchor_nodes:
                            if gn.node_id not in cand_ids:
                                cand_ids.append(gn.node_id)
                    cand_mems = [
                        graph.nodes[mid]
                        for mid in cand_ids
                        if mid in graph.nodes
                    ]
                    def _entity_bigrams(txt: str) -> set[str]:
                        return {
                            m.lower()
                            for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b", txt)
                        }

                    ent_sets = {m.node_id: _entity_bigrams(m.content) for m in cand_mems}

                    def _bridge_bonus(node: GraphNode) -> float:
                        my_ents = ent_sets.get(node.node_id, set())
                        if not my_ents:
                            return 0.0
                        links = sum(
                            1
                            for other in cand_mems
                            if other.node_id != node.node_id and (my_ents & ent_sets.get(other.node_id, set()))
                        )
                        return min(0.22, 0.08 * links)

                    cand_mems.sort(
                        key=lambda m: (
                            0.35 * mp_trace.node_importance.get(m.node_id, 0.0)
                            + 0.45 * _cos_sim(q_vec, m.embedding)
                            + _bridge_bonus(m)
                        ),
                        reverse=True,
                    )
                    top_mems = cand_mems[:6]
                    if top_mems:
                        grounded_anchor = (
                            "\nGrounded Evidence Chain (verify BOTH hops are supported by the passages; "
                            "reject distractor entities whose second hop has no supporting passage; "
                            "use exact entity/title names verbatim):\n"
                            + "\n".join(f"- {m.content[:560]}" for m in top_mems)
                            + "\n"
                        )

                unit_check = (
                    "Carefully verify the exact units, sign, exponent, and numerical match against the original question. "
                    "If upstream conclusions conflict or note an arithmetic discrepancy, resolve the disputed step explicitly "
                    "before selecting the single best option letter.\n"
                    if task_type in ("mmlu", "arc")
                    else ""
                )

                synth_prompt = (
                    f"Problem:\n{query}\n\n"
                    "Aligned Agent Conclusions:\n"
                    + "\n".join(evidence_lines)
                    + f"\n{hyper_summary}{grounded_anchor}\n"
                    + unit_check
                    + self._synthesis_format_instruction(task_type)
                )
                synth_resp = await self.llm.complete(
                    synth_prompt,
                    system=(
                        "You are the D3MAS Cross-Layer Consensus Synthesizer. Combine aligned, "
                        "non-redundant agent conclusions into one exact, authoritative final answer."
                    ),
                    temperature=0.0,
                    max_tokens=1400 if task_type == "humaneval" else (1200 if task_type in ("mmlu", "arc") else 640),
                )
                raw_synth = synth_resp.content
                final_answer = self._clean_final_answer(raw_synth, task_type)

                if task_type == "commongen" and enh.enable_code_self_verify:
                    final_answer, raw_synth = await self._enforce_commongen_constraints(
                        query, final_answer, raw_synth
                    )

        agent_tasks = [(s.assigned_agent_id, f"{s.title}: {s.description}") for s in subtasks]
        agent_reasonings = [
            (r.agent_id, f"{r.reasoning}\n{r.conclusion}")
            for r in reasoning_steps
            if not r.skipped_via_gate
        ]
        agent_mems = [
            (rec.agent_id, rec.retrieved_node_ids)
            for rec in memory_layer.retrieval_history
            if rec.retrieved_node_ids
        ]
        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=agent_tasks,
            agent_reasonings=agent_reasonings,
            agent_memory_retrievals=agent_mems,
            reasoning_sim_threshold=arch.reasoning_redundancy_threshold,
            task_sim_threshold=arch.task_redundancy_threshold,
        )

        return SolveOutput(
            method=self.method_label(),
            query=query,
            task_type=task_type,
            final_answer=final_answer,
            raw_synthesis=raw_synth,
            subtasks=subtasks,
            reasoning_steps=reasoning_steps,
            mp_trace=mp_trace,
            redundancy=red,
            hypergraph_memory_stats=memory_layer.working_memory.stats.to_dict(),
            hierarchy_levels=hierarchy_levels,
            pruned_duplicate_subtasks=pruned_dups,
            usage=usage.to_dict(),
            graph_snapshot=graph.export_visualization(),
        )

    async def _enforce_commongen_constraints(
        self, query: str, sentence: str, raw_synth: str
    ) -> Tuple[str, str]:
        m_concepts = re.search(r"concepts:\s*([^\n.]+)", query, flags=re.IGNORECASE)
        if not m_concepts:
            return sentence, raw_synth
        concepts = [c.strip().lower() for c in m_concepts.group(1).split(",") if c.strip()]
        m_words = re.search(r"(?:AT MOST|<=)\s*(\d+)\s+words", query, flags=re.IGNORECASE)
        max_words = int(m_words.group(1)) if m_words else 20

        def _audit(text: str):
            clean = " ".join(text.strip().strip('"').strip("'").splitlines()).strip()
            toks = re.findall(r"[a-zA-Z]+", clean.lower())
            missing = []
            for c in concepts:
                stem = c[:-1] if len(c) >= 4 and c.endswith(("e", "y")) else c
                if not any(t == c or t.startswith(c) or (len(stem) >= 3 and t.startswith(stem)) for t in toks):
                    missing.append(c)
            splits = [s for s in re.split(r"[.!?]+", clean) if len(re.findall(r"[a-zA-Z]+", s)) >= 2]
            return clean, len(toks), missing, len(splits) > 1

        clean, n_words, missing, multi = _audit(sentence)
        if not missing and n_words <= min(15, max_words) and not multi:
            return clean, raw_synth

        curr, curr_w, curr_miss, curr_multi = clean, n_words, missing, multi
        for attempt in range(2):
            issues = []
            if curr_miss:
                issues.append(f"include missing concepts: {', '.join(curr_miss)}")
            if curr_w > max_words:
                target_w = max(10, max_words - 3 - attempt * 2)
                issues.append(f"currently {curr_w} words — trim strictly to <= {target_w} words")
            elif not issues:
                issues.append("polish into a crisp, ultra-natural 10–15 word everyday caption sentence preserving every concept cleanly")
            if curr_multi:
                issues.append("combine into strictly ONE single grammatical sentence")
            resp = await self.llm.complete(
                f"Draft sentence ({curr_w} words): {curr}\n"
                f"Required concepts (ALL {len(concepts)}): {', '.join(concepts)}\n"
                f"Edit directive: {'; '.join(issues)}. Use simple, direct, natural everyday English (like an image caption). "
                "Output ONLY the final single sentence.",
                system="You are an expert English editor writing crisp, natural everyday captions that strictly cover every concept.",
                temperature=0.05,
                max_tokens=120,
            )
            cand, c_words, c_missing, c_multi = _audit(resp.content)
            if cand and not c_missing and c_words <= max_words and not c_multi:
                return cand, f"FINAL_ANSWER: {cand}"
            if cand:
                curr, curr_w, curr_miss, curr_multi = cand, c_words, c_missing, c_multi
        return clean, raw_synth

    @staticmethod
    def _synthesis_format_instruction(task_type: str) -> str:
        if task_type in ("mmlu", "arc"):
            return (
                "Synthesize the conclusions and output your brief justification followed on the "
                "last line by exactly: FINAL_ANSWER: <LETTER> (single capital option letter A-J)."
            )
        if task_type == "humaneval":
            return (
                "Output ONLY the final verified, complete, self-contained Python implementation "
                "inside a single ```python ... ``` code block, preserving the exact function signature."
            )
        if task_type == "commongen":
            return (
                "Output ONE single, natural, grammatically fluent English sentence that accurately "
                "includes EVERY required concept. Prefix with: FINAL_ANSWER: <sentence>"
            )
        if task_type == "multihop":
            return (
                "Synthesize the exact factual answer grounded in the evidence. "
                "End with a final line: FINAL_ANSWER: <concise exact answer>"
            )
        return "Provide a clear, concise, authoritative final answer synthesizing all verified conclusions."

    @staticmethod
    def _clean_final_answer(raw: str, task_type: str) -> str:
        text = raw.strip()
        if task_type == "humaneval":
            return _extract_code_block(text)
        m = re.search(r"FINAL_ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
        if m:
            ans = m.group(1).strip()
            if task_type in ("mmlu", "arc"):
                letter = re.search(r"\b([A-J])\b", ans.upper())
                if letter:
                    return letter.group(1)
            return ans
        if task_type in ("mmlu", "arc"):
            matches = re.findall(r"\b([A-J])\b", text.upper())
            if matches:
                return matches[-1]
        return text
