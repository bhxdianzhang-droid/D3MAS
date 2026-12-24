from __future__ import annotations

import numpy as np

from d3mas.config import EmbeddingConfig
from d3mas.core.agents import build_agent_pool
from d3mas.core.metrics import compute_redundancy_report
from d3mas.graph import (
    EdgeType,
    GraphNode,
    HeterogeneousGraph,
    HierarchicalMemoryIndex,
    HierarchicalMessagePasser,
    HypergraphWorkingMemory,
    NodeType,
)
from d3mas.layers.distribute import DistributedMemoryLayer
from d3mas.llm.embeddings import EmbeddingEngine


def _test_embedder() -> EmbeddingEngine:
    return EmbeddingEngine(EmbeddingConfig(backend="tfidf_svd", dim=128))


def test_hierarchical_lca_memory_retrieval():
    emb = _test_embedder()
    g = HeterogeneousGraph()
    agents = build_agent_pool(emb, num_agents=4)
    mem = DistributedMemoryLayer(
        g,
        emb,
        agents,
        top_k=3,
        similarity_threshold=0.10,
        enable_hierarchical_lca=True,
        enable_hypergraph_memory=True,
    )
    facts = [
        "Albert Einstein earned his doctorate at the University of Zurich in 1905.",
        "The University of Zurich is located in Zurich, Switzerland.",
        "Zurich has an approximate population of 430,000 residents.",
        "Geneva is the second-most populous city in Switzerland.",
        "Python lists support O(1) amortized append operations.",
        "Quicksort has an average-case time complexity of O(n log n).",
        "Binary search operates on sorted arrays in O(log n) time.",
        "Hash tables provide expected O(1) lookup latency.",
    ]
    mem.ingest_facts(facts)
    levels = mem.finalize_index()

    assert levels[0] == 8
    assert len(levels) >= 2

    lca = mem.hierarchy_index.retrieve_lca(
        "Einstein doctorate University of Zurich population", top_k=3, threshold=0.05
    )
    assert len(lca.anchor_nodes) >= 1
    assert len(lca.reasoning_paths) >= 1


def test_hypergraph_working_memory_evolution():
    emb = _test_embedder()
    g = HeterogeneousGraph()
    hg = HypergraphWorkingMemory(g, emb, consolidate_threshold=0.72, synthesize_threshold=0.40)

    op1, id1 = hg.evolve_from_observation(
        involved_objects=["EINSTEIN", "UNIVERSITY OF ZURICH"],
        description="Einstein earned his doctorate at the University of Zurich.",
        member_node_ids=["reason_1"],
        agent_id="agent_knowledge",
    )
    assert op1 == "REGISTER"

    op2, id2 = hg.evolve_from_observation(
        involved_objects=["EINSTEIN", "UNIVERSITY OF ZURICH"],
        description="Einstein earned his doctorate at the University of Zurich in 1905.",
        member_node_ids=["reason_2"],
        agent_id="agent_verifier",
    )
    assert op2 == "CONSOLIDATE"
    assert id2 == id1
    assert hg.stats.dedup_prevented >= 1

    op3, _ = hg.evolve_from_observation(
        involved_objects=["UNIVERSITY OF ZURICH", "ZURICH", "POPULATION"],
        description="University of Zurich is in Zurich which has population 430,000.",
        member_node_ids=["reason_3"],
        agent_id="agent_knowledge",
    )
    assert op3 == "REGISTER"
    merged = hg.reorganize_and_merge()
    assert len(merged) >= 1
    assert hg.stats.syntheses >= 1


def test_bidirectional_and_hypergraph_message_passing():
    emb = _test_embedder()
    g = HeterogeneousGraph()
    t0 = GraphNode("task_root", NodeType.TASK, "Find Einstein PhD city population", emb.embed("Find Einstein PhD city population"), 0)
    t1 = GraphNode("task_1", NodeType.TASK, "Find Einstein PhD university", emb.embed("Find Einstein PhD university"), 0)
    r1 = GraphNode("reason_1", NodeType.REASON, "University of Zurich", emb.embed("University of Zurich doctorate"), 1)
    m1 = GraphNode("mem_001", NodeType.MEMORY, "Einstein doctorate University of Zurich", emb.embed("Einstein doctorate University of Zurich"), 2)
    for n in (t0, t1, r1, m1):
        g.add_node(n)
    g.add_edge("task_root", "task_1", EdgeType.DECOMPOSE)
    g.add_edge("task_1", "reason_1", EdgeType.TRIGGER)
    g.add_edge("reason_1", "mem_001", EdgeType.RETRIEVE)
    g.add_edge("mem_001", "reason_1", EdgeType.GROUND)

    hg = HypergraphWorkingMemory(g, emb)
    hg.evolve_from_observation(
        involved_objects=["EINSTEIN", "ZURICH"],
        description="Einstein earned PhD in Zurich",
        member_node_ids=["task_1", "reason_1", "mem_001"],
        agent_id="agent_knowledge",
    )

    passer = HierarchicalMessagePasser(dim=128, num_layers=3, max_iters=5, enable_hypergraph_attention=True)
    trace = passer.run(g)
    assert trace.iterations_run >= 1
    assert len(trace.delta_history) == trace.iterations_run
    assert "reason_1" in trace.node_importance
    assert np.isfinite(trace.cross_layer_alignment)


def test_redundancy_metrics_distinguish_coordinated_vs_duplicated():
    emb = _test_embedder()
    bad = compute_redundancy_report(
        embedder=emb,
        agent_tasks=[("a1", "Solve algebra equation x^2=4"), ("a2", "Solve algebra equation x^2=4")],
        agent_reasonings=[("a1", "Taking square root gives x=2 or x=-2"), ("a2", "Taking square root gives x=2 or x=-2")],
        agent_memory_retrievals=[("a1", ["m1", "m2"]), ("a2", ["m1", "m2"])],
    )
    good = compute_redundancy_report(
        embedder=emb,
        agent_tasks=[("a1", "Identify polynomial degree and domain"), ("a2", "Verify numerical roots and edge cases")],
        agent_reasonings=[("a1", "The polynomial has degree 2 over real numbers."), ("a2", "Substituting 2 and -2 yields zero residual.")],
        agent_memory_retrievals=[("a1", ["m1"]), ("a2", ["m2"])],
    )
    assert bad.total_redundancy_pct > good.total_redundancy_pct
    assert bad.total_redundancy_pct > 80.0
    assert good.total_redundancy_pct < 15.0
