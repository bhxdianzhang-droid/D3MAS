from __future__ import annotations

import asyncio
from collections import Counter
from typing import List, Optional, Sequence, Tuple

from d3mas.core.engine import D3MASEngine, SolveOutput
from d3mas.core.metrics import compute_redundancy_report
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


def _uncoordinated_retrieve(
    embedder: EmbeddingEngine,
    query: str,
    memory_facts: Optional[Sequence[str]],
    top_k: int = 5,
) -> Tuple[List[str], str]:
    if not memory_facts:
        return [], ""
    facts = [f.strip() for f in memory_facts if f and f.strip()]
    if not facts:
        return [], ""
    q_vec = embedder.embed(query)
    f_vecs = embedder.embed_batch(facts)
    scored = sorted(
        [(f"mem_{i+1:03d}", facts[i], cosine_similarity(q_vec, f_vecs[i])) for i in range(len(facts))],
        key=lambda x: x[2],
        reverse=True,
    )[:top_k]
    ids = [s[0] for s in scored]
    ctx = "Retrieved Knowledge:\n" + "\n".join(f"- [{s[0]}] {s[1]}" for s in scored) + "\n\n"
    return ids, ctx


class MajorityVotingBaseline:

    name = "Majority Voting"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine, num_agents: int = 4) -> None:
        self.llm = llm
        self.embedder = embedder
        self.num_agents = num_agents

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        roles = [
            "Analytical Reasoner",
            "Domain Specialist",
            "Formal Logic Analyst",
            "Critical Problem Solver",
        ][: self.num_agents]

        agent_tasks: List[Tuple[str, str]] = []
        agent_mems: List[Tuple[str, Sequence[str]]] = []

        async def _run_one(idx: int, role: str):
            aid = f"voter_{idx+1}"
            m_ids, m_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
            agent_tasks.append((aid, f"{role}: {query}"))
            agent_mems.append((aid, m_ids))
            r = await self.llm.complete(
                f"{m_ctx}Problem:\n{query}\n\nSolve independently.\n{fmt}",
                system=f"You are a {role}.",
                temperature=0.45,
                max_tokens=1200,
                seed=200 + idx,
            )
            return aid, r.content

        with self.llm.track_usage() as usage:
            results = await asyncio.gather(*[_run_one(i, role) for i, role in enumerate(roles)])

        candidates = [D3MASEngine._clean_final_answer(txt, task_type) for _, txt in results]
        if task_type in ("mmlu", "arc", "multihop"):
            counts = Counter(c.strip().upper() for c in candidates if c.strip())
            win = counts.most_common(1)[0][0] if counts else ""
            final_ans = next((c for c in candidates if c.strip().upper() == win), candidates[0])
            raw = results[0][1]
        else:
            vecs = self.embedder.embed_batch(candidates)
            best_i = max(
                range(len(vecs)),
                key=lambda i: sum(float(vecs[i] @ vecs[j]) for j in range(len(vecs)) if j != i),
            )
            final_ans = candidates[best_i]
            raw = results[best_i][1]

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=agent_tasks,
            agent_reasonings=results,
            agent_memory_retrievals=agent_mems,
        )
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=final_ans,
            raw_synthesis=raw,
            redundancy=red,
            usage=usage.to_dict(),
        )


class MetaGPTBaseline:

    name = "MetaGPT"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine) -> None:
        self.llm = llm
        self.embedder = embedder

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        m1_ids, m1_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m2_ids, m2_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m3_ids, m3_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)

        with self.llm.track_usage() as usage:
            pm = await self.llm.complete(
                f"{m1_ctx}Problem:\n{query}\n\n"
                "As Architect, analyze the full requirements, outline the complete solution plan, "
                "and propose an initial answer.",
                system="You are a MetaGPT Product Manager & Architect.",
                temperature=0.2,
                max_tokens=1000,
            )
            eng = await self.llm.complete(
                f"{m2_ctx}Problem:\n{query}\n\nArchitect Plan:\n{pm.content}\n\n"
                f"As Lead Engineer, solve the problem thoroughly following the plan.\n{fmt}",
                system="You are a MetaGPT Lead Engineer.",
                temperature=0.15,
                max_tokens=1300,
            )
            qa = await self.llm.complete(
                f"{m3_ctx}Problem:\n{query}\n\nArchitect Plan:\n{pm.content}\n\n"
                f"Engineer Output:\n{eng.content}\n\n"
                f"As QA Reviewer, audit every step, correct any flaw, and output the final answer.\n{fmt}",
                system="You are a MetaGPT QA Reviewer.",
                temperature=0.1,
                max_tokens=1300,
            )

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=[
                ("pm", f"Analyze and solve: {query}"),
                ("engineer", f"Implement solution for: {query}"),
                ("qa", f"Verify and finalize solution for: {query}"),
            ],
            agent_reasonings=[("pm", pm.content), ("engineer", eng.content), ("qa", qa.content)],
            agent_memory_retrievals=[("pm", m1_ids), ("engineer", m2_ids), ("qa", m3_ids)],
        )
        ans = D3MASEngine._clean_final_answer(qa.content, task_type)
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=qa.content,
            redundancy=red,
            usage=usage.to_dict(),
        )


class AutoGenBaseline:

    name = "AutoGen"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine, rounds: int = 2) -> None:
        self.llm = llm
        self.embedder = embedder
        self.rounds = rounds

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        m_a_ids, m_a_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m_b_ids, m_b_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m_c_ids, m_c_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)

        transcript: List[str] = []
        reasonings: List[Tuple[str, str]] = []
        tasks: List[Tuple[str, str]] = []

        with self.llm.track_usage() as usage:
            for r_idx in range(self.rounds):
                hist = "\n\n".join(transcript) if transcript else "(No prior messages)"
                tasks.append((f"agent_A_r{r_idx}", f"Solve and discuss: {query}"))
                resp_a = await self.llm.complete(
                    f"{m_a_ctx}Problem:\n{query}\n\nGroup Chat History:\n{hist}\n\n"
                    "Respond with your reasoning and current solution.",
                    system="You are Assistant A in an AutoGen multi-agent group chat.",
                    temperature=0.3,
                    max_tokens=900,
                )
                transcript.append(f"Assistant A (Round {r_idx+1}): {resp_a.content}")
                reasonings.append((f"agent_A_r{r_idx}", resp_a.content))

                hist = "\n\n".join(transcript)
                tasks.append((f"agent_B_r{r_idx}", f"Critique and solve: {query}"))
                resp_b = await self.llm.complete(
                    f"{m_b_ctx}Problem:\n{query}\n\nGroup Chat History:\n{hist}\n\n"
                    "Critique Assistant A's points, propose corrections if needed, and state your answer.",
                    system="You are Assistant B (Critic) in an AutoGen multi-agent group chat.",
                    temperature=0.25,
                    max_tokens=900,
                )
                transcript.append(f"Assistant B (Round {r_idx+1}): {resp_b.content}")
                reasonings.append((f"agent_B_r{r_idx}", resp_b.content))

            mod = await self.llm.complete(
                f"{m_c_ctx}Problem:\n{query}\n\nFull Group Chat:\n"
                + "\n\n".join(transcript)
                + f"\n\nAs Group Moderator, output the final consensus answer.\n{fmt}",
                system="You are the AutoGen Group Chat Moderator.",
                temperature=0.1,
                max_tokens=1300,
            )

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=tasks,
            agent_reasonings=reasonings,
            agent_memory_retrievals=[
                ("agent_A", m_a_ids),
                ("agent_B", m_b_ids),
                ("moderator", m_c_ids),
            ],
        )
        ans = D3MASEngine._clean_final_answer(mod.content, task_type)
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=mod.content,
            redundancy=red,
            usage=usage.to_dict(),
        )


class MACNETBaseline:

    name = "MACNET"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine) -> None:
        self.llm = llm
        self.embedder = embedder

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        m1_ids, m1_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m2_ids, m2_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)
        m3_ids, m3_ctx = _uncoordinated_retrieve(self.embedder, query, memory_facts)

        with self.llm.track_usage() as usage:
            n1_coro = self.llm.complete(
                f"{m1_ctx}Problem:\n{query}\n\nSolve using formal analytical reasoning.",
                system="You are DAG Node 1 (Formal Analyst) in MACNET.",
                temperature=0.2,
                max_tokens=1000,
            )
            n2_coro = self.llm.complete(
                f"{m2_ctx}Problem:\n{query}\n\nSolve using alternative verification and intuition.",
                system="You are DAG Node 2 (Alternative Reasoner) in MACNET.",
                temperature=0.35,
                max_tokens=1000,
            )
            n1, n2 = await asyncio.gather(n1_coro, n2_coro)

            n3 = await self.llm.complete(
                f"{m3_ctx}Problem:\n{query}\n\nNode 1 Solution:\n{n1.content}\n\n"
                f"Node 2 Solution:\n{n2.content}\n\n"
                "Compare both DAG branches, resolve contradictions, and verify correctness.",
                system="You are DAG Node 3 (Verification Critic) in MACNET.",
                temperature=0.1,
                max_tokens=900,
            )

            sink = await self.llm.complete(
                f"Problem:\n{query}\n\nNode 1:\n{n1.content}\n\nNode 2:\n{n2.content}\n\n"
                f"Critic Analysis:\n{n3.content}\n\n{fmt}",
                system="You are the MACNET Sink Aggregator.",
                temperature=0.05,
                max_tokens=1300,
            )

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=[
                ("dag_n1", f"Solve formally: {query}"),
                ("dag_n2", f"Solve alternatively: {query}"),
                ("dag_n3", f"Compare solutions for: {query}"),
            ],
            agent_reasonings=[("dag_n1", n1.content), ("dag_n2", n2.content), ("dag_n3", n3.content)],
            agent_memory_retrievals=[("dag_n1", m1_ids), ("dag_n2", m2_ids), ("dag_n3", m3_ids)],
        )
        ans = D3MASEngine._clean_final_answer(sink.content, task_type)
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=sink.content,
            redundancy=red,
            usage=usage.to_dict(),
        )
