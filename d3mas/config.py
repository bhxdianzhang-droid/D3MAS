from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    model: str = Field(default="deepseek-flash")
    base_url: str = Field(default="https://api.deepseek.com/v1")
    api_key: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1536, ge=16)
    thinking_mode: Literal["disabled", "enabled"] = Field(default="disabled")
    reasoning_effort: Optional[Literal["low", "high", "max"]] = Field(default="low")
    timeout_seconds: float = Field(default=90.0)
    max_retries: int = Field(default=4)
    concurrency: int = Field(default=8, ge=1)
    enable_cache: bool = Field(default=True)
    cache_path: str = Field(default="results/llm_cache.sqlite")


class EmbeddingConfig(BaseModel):
    backend: Literal["fastembed", "tfidf_svd"] = Field(default="fastembed")
    model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    dim: int = Field(default=512, ge=64, le=2048)


class ArchitectureConfig(BaseModel):
    mode: Literal["full", "base"] = Field(default="full")
    num_agents: int = Field(default=6, ge=2, le=12)
    max_subtasks: int = Field(default=4, ge=1, le=8)
    max_decomp_depth: int = Field(default=2, ge=1, le=4)
    top_k_memory: int = Field(default=5, ge=1, le=25)
    similarity_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    reasoning_redundancy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    task_redundancy_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    message_passing_layers: int = Field(default=3, ge=0, le=10)
    max_message_passing_iters: int = Field(default=5, ge=1, le=15)
    convergence_eps: float = Field(default=1e-3)


class EnhancementsConfig(BaseModel):
    enable_hierarchical_lca: bool = Field(default=True)
    enable_hypergraph_memory: bool = Field(default=True)
    enable_hypergraph_attention: bool = Field(default=True)
    enable_redundancy_gating: bool = Field(default=True)
    enable_code_self_verify: bool = Field(default=True)


class AblationConfig(BaseModel):
    use_task_layer: bool = Field(default=True)
    use_reasoning_layer: bool = Field(default=True)
    use_memory_layer: bool = Field(default=True)
    use_message_passing: bool = Field(default=True)
    flat_architecture: bool = Field(default=False)


class ServerConfig(BaseModel):
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)


class D3MASConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    architecture: ArchitectureConfig = Field(default_factory=ArchitectureConfig)
    enhancements: EnhancementsConfig = Field(default_factory=EnhancementsConfig)
    ablations: AblationConfig = Field(default_factory=AblationConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def effective_enhancements(self) -> EnhancementsConfig:
        if self.architecture.mode == "base":
            return EnhancementsConfig(
                enable_hierarchical_lca=False,
                enable_hypergraph_memory=False,
                enable_hypergraph_attention=False,
                enable_redundancy_gating=False,
                enable_code_self_verify=False,
            )
        return self.enhancements


def load_config(config_path: Optional[str | Path] = None) -> D3MASConfig:
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env", override=False)

    data: dict = {}
    if config_path is None:
        default_yaml = project_root / "configs" / "default.yaml"
        if default_yaml.exists():
            config_path = default_yaml
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

    cfg = D3MASConfig(**data)

    if env_key := os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"):
        cfg.llm.api_key = env_key
    if env_base := os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL"):
        cfg.llm.base_url = env_base
    if env_model := os.getenv("D3MAS_MODEL"):
        cfg.llm.model = env_model
    if env_effort := os.getenv("D3MAS_REASONING_EFFORT"):
        if env_effort in ("low", "high", "max"):
            cfg.llm.reasoning_effort = env_effort
    if env_eb := os.getenv("D3MAS_EMBEDDING_BACKEND"):
        if env_eb in ("fastembed", "tfidf_svd"):
            cfg.embedding.backend = env_eb
    if env_em := os.getenv("D3MAS_EMBEDDING_MODEL"):
        cfg.embedding.model_name = env_em
    if env_dim := os.getenv("D3MAS_EMBEDDING_DIM"):
        cfg.embedding.dim = int(env_dim)

    return cfg
