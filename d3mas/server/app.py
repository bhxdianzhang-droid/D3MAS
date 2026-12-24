from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from d3mas import __version__
from d3mas.baselines import (
    AutoGenBaseline,
    CoTBaseline,
    CoTSCBaseline,
    MACNETBaseline,
    MajorityVotingBaseline,
    MetaGPTBaseline,
    ReflexionBaseline,
    ZeroShotBaseline,
)
from d3mas.config import D3MASConfig, load_config
from d3mas.core.engine import D3MASEngine
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"


class SolveRequest(BaseModel):
    query: str = Field(..., min_length=2)
    task_type: Literal["general", "mmlu", "humaneval", "arc", "commongen", "multihop"] = "general"
    mode: Literal["full", "base"] = "full"
    memory_facts: Optional[List[str]] = None
    noisy_memory_ratio: float = Field(default=0.0, ge=0.0, le=0.5)
    num_agents: Optional[int] = Field(default=None, ge=2, le=8)
    top_k_memory: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    message_passing_layers: Optional[int] = Field(default=None, ge=0, le=10)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=2)
    task_type: Literal["general", "mmlu", "humaneval", "arc", "commongen", "multihop"] = "general"
    memory_facts: Optional[List[str]] = None
    baselines: List[str] = Field(default_factory=lambda: ["Zero-shot", "MetaGPT", "AutoGen", "MACNET"])


class _RuntimeState:
    def __init__(self, config: Optional[D3MASConfig] = None) -> None:
        self.base_config = config or load_config()
        self._embedder: Optional[EmbeddingEngine] = None
        self._llm: Optional[LLMClient] = None

    @property
    def embedder(self) -> EmbeddingEngine:
        if self._embedder is None:
            self._embedder = EmbeddingEngine(self.base_config.embedding)
        return self._embedder

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(self.base_config.llm)
        return self._llm


def create_app(config: Optional[D3MASConfig] = None) -> FastAPI:
    state = _RuntimeState(config)
    application = FastAPI(
        title="D3MAS API",
        description="D3MAS: Decompose, Deduce, and Distribute for Enhanced Knowledge Sharing in Multi-Agent Systems (AAMAS 2026)",
        version=__version__,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", response_class=HTMLResponse)
    async def index() -> Any:
        html_path = STATIC_DIR / "index.html"
        if html_path.exists():
            return FileResponse(html_path)
        return HTMLResponse("<h1>D3MAS Server Running</h1><p>Open /docs for API.</p>")

    @application.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model": state.base_config.llm.model,
            "base_url": state.base_config.llm.base_url,
            "embedding_backend": state.base_config.embedding.backend,
            "embedding_model": state.base_config.embedding.model_name,
            "embedding_dim": state.base_config.embedding.dim,
            "default_mode": state.base_config.architecture.mode,
            "api_key_configured": bool(state.base_config.llm.api_key),
        }

    @application.post("/api/solve")
    async def solve(req: SolveRequest) -> Dict[str, Any]:
        cfg = state.base_config.model_copy(deep=True)
        cfg.architecture.mode = req.mode
        if req.num_agents is not None:
            cfg.architecture.num_agents = req.num_agents
        if req.top_k_memory is not None:
            cfg.architecture.top_k_memory = req.top_k_memory
        if req.similarity_threshold is not None:
            cfg.architecture.similarity_threshold = req.similarity_threshold
        if req.message_passing_layers is not None:
            cfg.architecture.message_passing_layers = req.message_passing_layers

        try:
            engine = D3MASEngine(cfg, llm=state.llm, embedder=state.embedder)
            out = await engine.solve(
                req.query,
                task_type=req.task_type,
                memory_facts=req.memory_facts,
                noisy_memory_ratio=req.noisy_memory_ratio,
            )
            return out.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/compare")
    async def compare(req: CompareRequest) -> Dict[str, Any]:
        baseline_map = {
            "Zero-shot": lambda: ZeroShotBaseline(state.llm, state.embedder),
            "CoT": lambda: CoTBaseline(state.llm, state.embedder),
            "CoT-SC": lambda: CoTSCBaseline(state.llm, state.embedder),
            "Reflexion": lambda: ReflexionBaseline(state.llm, state.embedder),
            "Majority Voting": lambda: MajorityVotingBaseline(state.llm, state.embedder),
            "MetaGPT": lambda: MetaGPTBaseline(state.llm, state.embedder),
            "AutoGen": lambda: AutoGenBaseline(state.llm, state.embedder),
            "MACNET": lambda: MACNETBaseline(state.llm, state.embedder),
        }

        try:
            cfg_full = state.base_config.model_copy(deep=True)
            cfg_full.architecture.mode = "full"
            engine_full = D3MASEngine(cfg_full, llm=state.llm, embedder=state.embedder)

            coros = [
                engine_full.solve(
                    req.query, task_type=req.task_type, memory_facts=req.memory_facts
                )
            ]
            for bname in req.baselines:
                if bname in baseline_map:
                    runner = baseline_map[bname]()
                    coros.append(
                        runner.solve(
                            req.query, task_type=req.task_type, memory_facts=req.memory_facts
                        )
                    )

            outputs = await asyncio.gather(*coros)
            ours = outputs[0]
            others = outputs[1:]
            base_reds = [
                o.redundancy.total_redundancy_pct
                for o in others
                if o.redundancy.total_redundancy_pct > 0
            ]
            avg_base_red = sum(base_reds) / len(base_reds) if base_reds else 0.0
            red_reduction = (
                100.0 * (avg_base_red - ours.redundancy.total_redundancy_pct) / avg_base_red
                if avg_base_red > 0
                else 0.0
            )
            return {
                "query": req.query,
                "task_type": req.task_type,
                "d3mas": ours.to_dict(),
                "baselines": [o.to_dict() for o in others],
                "summary": {
                    "d3mas_redundancy_pct": round(ours.redundancy.total_redundancy_pct, 2),
                    "avg_baseline_redundancy_pct": round(avg_base_red, 2),
                    "redundancy_reduction_pct": round(red_reduction, 2),
                },
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.get("/api/results")
    async def get_results() -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for fname in ("benchmark_summary.json", "ablation_analysis.json"):
            fpath = RESULTS_DIR / fname
            if fpath.exists():
                payload[fname.replace(".json", "")] = json.loads(fpath.read_text(encoding="utf-8"))
        return payload

    return application


app = create_app()
