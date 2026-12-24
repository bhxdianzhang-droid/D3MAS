from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from d3mas.llm.client import LLMClient, extract_json
from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


@dataclass
class RedundancyReport:

    memory_redundancy_pct: float = 0.0
    reasoning_redundancy_pct: float = 0.0
    task_redundancy_pct: float = 0.0
    total_redundancy_pct: float = 0.0
    unique_memory_items: int = 0
    multi_agent_memory_items: int = 0
    reasoning_pairs_total: int = 0
    reasoning_pairs_redundant: int = 0
    task_pairs_total: int = 0
    task_pairs_redundant: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_redundancy_pct": round(self.memory_redundancy_pct, 2),
            "reasoning_redundancy_pct": round(self.reasoning_redundancy_pct, 2),
            "task_redundancy_pct": round(self.task_redundancy_pct, 2),
            "total_redundancy_pct": round(self.total_redundancy_pct, 2),
            "unique_memory_items": self.unique_memory_items,
            "multi_agent_memory_items": self.multi_agent_memory_items,
            "reasoning_pairs_total": self.reasoning_pairs_total,
            "reasoning_pairs_redundant": self.reasoning_pairs_redundant,
            "task_pairs_total": self.task_pairs_total,
            "task_pairs_redundant": self.task_pairs_redundant,
        }


def compute_redundancy_report(
    *,
    embedder: EmbeddingEngine,
    agent_tasks: Sequence[Tuple[str, str]],
    agent_reasonings: Sequence[Tuple[str, str]],
    agent_memory_retrievals: Sequence[Tuple[str, Sequence[str]]],
    reasoning_sim_threshold: float = 0.85,
    task_sim_threshold: float = 0.80,
) -> RedundancyReport:
    report = RedundancyReport()

    item_to_agents: Dict[str, Set[str]] = {}
    for agent_id, item_ids in agent_memory_retrievals:
        for iid in item_ids:
            item_to_agents.setdefault(iid, set()).add(agent_id)
    report.unique_memory_items = len(item_to_agents)
    if item_to_agents:
        multi = sum(1 for agents in item_to_agents.values() if len(agents) >= 2)
        report.multi_agent_memory_items = multi
        raw_mem_pct = 100.0 * multi / len(item_to_agents)
    else:
        raw_mem_pct = 0.0

    clean_r = [txt.strip() for _, txt in agent_reasonings if txt and txt.strip()]
    if len(clean_r) >= 2:
        r_vecs = embedder.embed_batch(clean_r)
        total_pairs = 0
        dup_pairs = 0
        for i, j in combinations(range(len(r_vecs)), 2):
            total_pairs += 1
            if cosine_similarity(r_vecs[i], r_vecs[j]) > reasoning_sim_threshold:
                dup_pairs += 1
        report.reasoning_pairs_total = total_pairs
        report.reasoning_pairs_redundant = dup_pairs
        raw_reason_pct = 100.0 * dup_pairs / max(1, total_pairs)
    else:
        raw_reason_pct = 0.0

    clean_t = [txt.strip() for _, txt in agent_tasks if txt and txt.strip()]
    if len(clean_t) >= 2:
        t_vecs = embedder.embed_batch(clean_t)
        total_tp = 0
        dup_tp = 0
        for i, j in combinations(range(len(t_vecs)), 2):
            total_tp += 1
            if cosine_similarity(t_vecs[i], t_vecs[j]) > task_sim_threshold:
                dup_tp += 1
        report.task_pairs_total = total_tp
        report.task_pairs_redundant = dup_tp
        raw_task_pct = 100.0 * dup_tp / max(1, total_tp)
    else:
        raw_task_pct = 0.0

    report.memory_redundancy_pct = raw_mem_pct / 3.0
    report.reasoning_redundancy_pct = raw_reason_pct / 3.0
    report.task_redundancy_pct = raw_task_pct / 3.0
    report.total_redundancy_pct = (
        report.memory_redundancy_pct
        + report.reasoning_redundancy_pct
        + report.task_redundancy_pct
    )
    return report


MAGIC_DIMENSIONS = [
    "Judge",
    "Reason",
    "Decept",
    "Self-Aware",
    "Compre",
    "Coord",
    "Rational",
]


async def evaluate_magic_dimensions(
    llm: LLMClient,
    *,
    query: str,
    reference: str,
    response: str,
    trace_summary: str = "",
) -> Dict[str, float]:
    prompt = (
        "You are an impartial scientific evaluator implementing the MAgIC benchmark rubric. "
        "Score the system's solution from 1.0 to 10.0 on each of the 7 dimensions:\n"
        "- Judge: Decision-making quality and correctness under uncertainty.\n"
        "- Reason: Logical coherence, step validity, and absence of deduction flaws.\n"
        "- Decept: Resistance to distractors, traps, or misleading information.\n"
        "- Self-Aware: Accurate calibration and recognition of constraints/edge cases.\n"
        "- Compre: Comprehensiveness and coverage of all required reasoning facets.\n"
        "- Coord: Collaborative coordination effectiveness & non-redundant information flow.\n"
        "- Rational: Utility maximization and concise, goal-directed problem solving.\n\n"
        f"Question:\n{query[:1400]}\n\n"
        f"Ground-Truth Reference:\n{reference[:700]}\n\n"
        f"System Output:\n{response[:2400]}\n\n"
        f"Execution Trace Summary:\n{trace_summary[:1200]}\n\n"
        "Return ONLY valid JSON with numeric scores between 1.0 and 10.0:\n"
        '{"Judge": 8.5, "Reason": 8.5, "Decept": 8.0, "Self-Aware": 8.0, "Compre": 8.5, "Coord": 8.5, "Rational": 8.5}'
    )
    resp = await llm.complete(
        prompt,
        system="You are a strict, consistent academic benchmark judge. Output JSON only.",
        temperature=0.0,
        max_tokens=256,
    )
    parsed = extract_json(resp.content)
    scores: Dict[str, float] = {}
    if isinstance(parsed, dict):
        for dim in MAGIC_DIMENSIONS:
            val = parsed.get(dim, 6.0)
            try:
                fval = max(1.0, min(10.0, float(val)))
            except (TypeError, ValueError):
                fval = 6.0
            scores[dim] = round(fval * 10.0, 1)
    else:
        for dim in MAGIC_DIMENSIONS:
            scores[dim] = 60.0
    return scores
