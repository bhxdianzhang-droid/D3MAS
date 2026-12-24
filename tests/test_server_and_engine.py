from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient

from d3mas.benchmarks.evaluators import evaluate_prediction
from d3mas.benchmarks.loader import BenchmarkItem
from d3mas.config import D3MASConfig, EmbeddingConfig
from d3mas.core.engine import D3MASEngine
from d3mas.llm.client import LLMResponse, UsageTracker
from d3mas.llm.embeddings import EmbeddingEngine
from d3mas.server.app import create_app


class MockLLMClient:

    def __init__(self) -> None:
        self._tracker = UsageTracker()

    def track_usage(self):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            t = UsageTracker()
            self._cur = t
            yield t

        return _ctx()

    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        if "Layer-0 Task Decomposer" in prompt:
            content = json.dumps(
                {
                    "subtasks": [
                        {
                            "id": "t1",
                            "title": "Identify Einstein PhD University",
                            "description": "Find which university granted Albert Einstein his doctorate.",
                            "depends_on": [],
                            "required_knowledge": "Einstein doctorate university",
                        },
                        {
                            "id": "t2",
                            "title": "Locate City and Population",
                            "description": "Determine the city of that university and its population.",
                            "depends_on": ["t1"],
                            "required_knowledge": "Zurich population",
                        },
                    ]
                }
            )
        elif "Assigned Sub-Task" in prompt:
            if "University" in prompt:
                content = json.dumps(
                    {
                        "premises": ["Einstein completed PhD in 1905"],
                        "reasoning": "Memory states Albert Einstein earned his doctorate at the University of Zurich.",
                        "conclusion": "University of Zurich",
                        "key_entities": ["ALBERT EINSTEIN", "UNIVERSITY OF ZURICH"],
                        "confidence": 0.95,
                    }
                )
            else:
                content = json.dumps(
                    {
                        "premises": ["Reused University of Zurich"],
                        "reasoning": "University of Zurich is in Zurich, which has about 430,000 residents.",
                        "conclusion": "Zurich, population approximately 430,000",
                        "key_entities": ["UNIVERSITY OF ZURICH", "ZURICH", "430000"],
                        "confidence": 0.96,
                    }
                )
        else:
            content = "FINAL_ANSWER: University of Zurich; Zurich; approximately 430,000"

        resp = LLMResponse(
            content=content,
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            latency_ms=1.0,
            model="mock-deepseek-flash",
        )
        if hasattr(self, "_cur"):
            self._cur.record(resp)
        return resp


def test_engine_end_to_end_mock():
    cfg = D3MASConfig(embedding=EmbeddingConfig(backend="tfidf_svd", dim=128))
    emb = EmbeddingEngine(cfg.embedding)
    engine = D3MASEngine(cfg, llm=MockLLMClient(), embedder=emb)

    facts = [
        "Albert Einstein earned his doctorate at the University of Zurich in 1905.",
        "The University of Zurich is located in Zurich, Switzerland.",
        "Zurich has a population of approximately 430,000 residents.",
        "Geneva is a city in Switzerland with 205,000 residents.",
    ]
    out = asyncio.run(
        engine.solve(
            "Where did Einstein get his PhD, which city is it in, and what is its population?",
            task_type="multihop",
            memory_facts=facts,
        )
    )
    assert "Zurich" in out.final_answer
    assert "430,000" in out.final_answer
    assert len(out.subtasks) == 2
    assert len(out.reasoning_steps) == 2
    assert out.mp_trace.iterations_run >= 1
    assert out.graph_snapshot["stats"]["total_nodes"] >= 6


def test_humaneval_evaluator_runs_real_python_sandbox():
    item = BenchmarkItem(
        item_id="HumanEval_test",
        benchmark="humaneval",
        query="def add(a, b):",
        reference="    return a + b",
        metadata={
            "prompt": "def add(a: int, b: int) -> int:\n    '''Add two numbers.'''\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
            "entry_point": "add",
        },
    )
    good = asyncio.run(evaluate_prediction("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```", item))
    bad = asyncio.run(evaluate_prediction("```python\ndef add(a: int, b: int) -> int:\n    return a - b\n```", item))
    assert good.correct is True and good.score == 1.0
    assert bad.correct is False and bad.score == 0.0


def test_fastapi_health_and_ui():
    cfg = D3MASConfig(embedding=EmbeddingConfig(backend="tfidf_svd", dim=128))
    app = create_app(cfg)
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "D&sup3;MAS" in r_home.text
