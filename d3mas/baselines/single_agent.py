from __future__ import annotations

import asyncio
from collections import Counter
from typing import List, Optional, Sequence

from d3mas.baselines.multi_agent import _uncoordinated_retrieve
from d3mas.core.engine import D3MASEngine, SolveOutput
from d3mas.core.metrics import compute_redundancy_report
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine


def _format_memory_block(
    embedder: EmbeddingEngine,
    query: str,
    memory_facts: Optional[Sequence[str]],
    top_k: int = 5,
) -> str:
    if not memory_facts:
        return ""
    _, ctx = _uncoordinated_retrieve(embedder, query, memory_facts, top_k=top_k)
    return ctx


class ZeroShotBaseline:
    name = "Zero-shot"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine) -> None:
        self.llm = llm
        self.embedder = embedder

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        mem = _format_memory_block(self.embedder, query, memory_facts)
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        prompt = f"{mem}Problem:\n{query}\n\nGive the direct final answer concisely without step-by-step derivation.\n{fmt}"
        with self.llm.track_usage() as usage:
            resp = await self.llm.complete(prompt, temperature=0.1, max_tokens=1200)
        ans = D3MASEngine._clean_final_answer(resp.content, task_type)
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=resp.content,
            usage=usage.to_dict(),
        )


class CoTBaseline:
    name = "CoT"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine) -> None:
        self.llm = llm
        self.embedder = embedder

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        mem = _format_memory_block(self.embedder, query, memory_facts)
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        prompt = (
            f"{mem}Problem:\n{query}\n\n"
            "Let's think step by step carefully before answering.\n"
            f"{fmt}"
        )
        with self.llm.track_usage() as usage:
            resp = await self.llm.complete(prompt, temperature=0.15, max_tokens=1400)
        ans = D3MASEngine._clean_final_answer(resp.content, task_type)
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=resp.content,
            usage=usage.to_dict(),
        )


class CoTSCBaseline:

    name = "CoT-SC"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine, num_samples: int = 5) -> None:
        self.llm = llm
        self.embedder = embedder
        self.num_samples = num_samples

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        mem = _format_memory_block(self.embedder, query, memory_facts)
        fmt = D3MASEngine._synthesis_format_instruction(task_type)
        prompt = (
            f"{mem}Problem:\n{query}\n\n"
            "Think step by step and derive the solution carefully.\n"
            f"{fmt}"
        )

        with self.llm.track_usage() as usage:
            coros = [
                self.llm.complete(
                    prompt,
                    temperature=0.65,
                    max_tokens=1200,
                    seed=1000 + i,
                )
                for i in range(self.num_samples)
            ]
            resps = await asyncio.gather(*coros)

        candidates = [D3MASEngine._clean_final_answer(r.content, task_type) for r in resps]
        if task_type in ("mmlu", "arc", "multihop"):
            norm_counts = Counter(c.strip().upper() for c in candidates if c.strip())
            best_norm = norm_counts.most_common(1)[0][0] if norm_counts else ""
            final_ans = next(
                (c for c in candidates if c.strip().upper() == best_norm), candidates[0]
            )
            raw = resps[0].content
        else:
            vecs = self.embedder.embed_batch(candidates)
            best_idx = 0
            best_sim = -1.0
            for i, vi in enumerate(vecs):
                avg_s = sum(float(vi @ vj) for j, vj in enumerate(vecs) if j != i)
                if avg_s > best_sim:
                    best_sim = avg_s
                    best_idx = i
            final_ans = candidates[best_idx]
            raw = resps[best_idx].content

        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=[(f"path_{i}", query) for i in range(self.num_samples)],
            agent_reasonings=[(f"path_{i}", r.content) for i, r in enumerate(resps)],
            agent_memory_retrievals=[
                (f"path_{i}", [f"m_{k}" for k in range(min(5, len(memory_facts or [])))])
                for i in range(self.num_samples)
            ],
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


class ReflexionBaseline:

    name = "Reflexion"

    def __init__(self, llm: LLMClient, embedder: EmbeddingEngine) -> None:
        self.llm = llm
        self.embedder = embedder

    async def solve(
        self, query: str, *, task_type: str = "general", memory_facts: Optional[Sequence[str]] = None
    ) -> SolveOutput:
        mem = _format_memory_block(self.embedder, query, memory_facts)
        fmt = D3MASEngine._synthesis_format_instruction(task_type)

        with self.llm.track_usage() as usage:
            draft = await self.llm.complete(
                f"{mem}Problem:\n{query}\n\nProvide an initial step-by-step solution.\n{fmt}",
                temperature=0.2,
                max_tokens=1200,
            )
            critique = await self.llm.complete(
                f"Problem:\n{query}\n\nInitial Attempt:\n{draft.content}\n\n"
                "Critically inspect this attempt for logic errors, missed edge cases, wrong arithmetic, "
                "or missed constraints. Write concise verbal feedback.",
                temperature=0.1,
                max_tokens=512,
            )
            refined = await self.llm.complete(
                f"{mem}Problem:\n{query}\n\nPrevious Attempt:\n{draft.content}\n\n"
                f"Self-Reflection Feedback:\n{critique.content}\n\n"
                f"Produce the improved final answer.\n{fmt}",
                temperature=0.1,
                max_tokens=1400,
            )

        ans = D3MASEngine._clean_final_answer(refined.content, task_type)
        red = compute_redundancy_report(
            embedder=self.embedder,
            agent_tasks=[("actor_1", query), ("actor_2", query)],
            agent_reasonings=[("actor_1", draft.content), ("actor_2", refined.content)],
            agent_memory_retrievals=[
                ("actor_1", [f"m_{k}" for k in range(min(5, len(memory_facts or [])))]),
                ("actor_2", [f"m_{k}" for k in range(min(5, len(memory_facts or [])))]),
            ],
        )
        return SolveOutput(
            method=self.name,
            query=query,
            task_type=task_type,
            final_answer=ans,
            raw_synthesis=refined.content,
            redundancy=red,
            usage=usage.to_dict(),
        )
