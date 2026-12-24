from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from d3mas.llm.embeddings import EmbeddingEngine, cosine_similarity


@dataclass
class AgentProfile:
    agent_id: str
    name: str
    role: str
    expertise: str
    system_prompt: str
    embedding: np.ndarray = field(repr=False)


_AGENT_BLUEPRINTS = [
    (
        "agent_math_logic",
        "Logic & Math Specialist",
        "Formal Logic, Abstract Algebra, Mathematics, Quantitative Analysis",
        "Expert in formal mathematical proofs, abstract algebra, probability, econometrics, equations, quantitative reasoning, and symbolic logic.",
    ),
    (
        "agent_science",
        "STEM & Science Specialist",
        "Physics, Chemistry, Biology, Earth Science, Scientific Reasoning",
        "Expert in physics, chemistry, biology, virology, mechanics, thermodynamics, electromagnetism, and evidence-based scientific deduction.",
    ),
    (
        "agent_coder",
        "Algorithm & Code Engineer",
        "Python Programming, Algorithms, Data Structures, Software Engineering",
        "Expert in writing clean, bug-free Python algorithms, dynamic programming, string manipulation, graph algorithms, and edge-case-safe code.",
    ),
    (
        "agent_verifier",
        "Formal Verifier & Critic",
        "Verification, Counterexamples, Edge-Case Testing, Error Detection",
        "Expert in checking premises, catching subtle calculation mistakes, validating Python edge cases, rejecting misleading distractors, and auditing logical consistency.",
    ),
    (
        "agent_knowledge",
        "Multi-Hop Knowledge Analyst",
        "World Knowledge, History, Geography, Multi-Hop Entity Linking",
        "Expert in multi-hop factual retrieval, biographical entities, historical dates, geographical relationships, legal facts, and cross-referencing evidence.",
    ),
    (
        "agent_linguist",
        "Commonsense & Composition Specialist",
        "Natural Language Generation, Constrained Writing, Commonsense Coherence",
        "Expert in generating fluent, natural, grammatically sound English sentences incorporating strict concept constraints with realistic everyday commonsense.",
    ),
    (
        "agent_law_econ",
        "Law, Policy & Social Science Specialist",
        "Law, Economics, Ethics, Philosophy, Social Sciences",
        "Expert in professional law, legal doctrines, microeconomics, macroeconomics, political science, philosophy, and nuanced textual analysis.",
    ),
    (
        "agent_synthesizer",
        "Cross-Layer Consensus Integrator",
        "Synthesis, Decision Integration, Structured Formatting",
        "Expert in integrating complementary reasoning chains from multiple specialist agents into a concise, accurate, verified final answer.",
    ),
]


def build_agent_pool(
    embedder: EmbeddingEngine, num_agents: int = 6
) -> List[AgentProfile]:
    count = max(2, min(num_agents, len(_AGENT_BLUEPRINTS)))
    selected = _AGENT_BLUEPRINTS[:count]
    texts = [f"{name}. {role}. {exp}" for _, name, role, exp in selected]
    vecs = embedder.embed_batch(texts)

    pool: List[AgentProfile] = []
    for (aid, name, role, exp), vec in zip(selected, vecs):
        sys_prompt = (
            f"You are {name} ({role}) inside the D3MAS hierarchical multi-agent system. "
            f"Specialization: {exp} "
            "Focus strictly on your assigned sub-problem, reuse verified peer conclusions instead "
            "of repeating their derivations, and keep outputs precise, structured, and non-redundant."
        )
        pool.append(
            AgentProfile(
                agent_id=aid,
                name=name,
                role=role,
                expertise=exp,
                system_prompt=sys_prompt,
                embedding=vec,
            )
        )
    return pool


def assign_agent_by_capability(
    task_embedding: np.ndarray,
    agents: List[AgentProfile],
    assignment_counts: Optional[Dict[str, int]] = None,
    load_penalty: float = 0.14,
) -> tuple[AgentProfile, float]:
    counts = assignment_counts or {}
    best_agent = agents[0]
    best_score = -1e9
    best_raw = 0.0

    for agent in agents:
        raw_sim = cosine_similarity(agent.embedding, task_embedding)
        penalized = raw_sim - load_penalty * counts.get(agent.agent_id, 0)
        if penalized > best_score:
            best_score = penalized
            best_agent = agent
            best_raw = raw_sim

    return best_agent, best_raw
