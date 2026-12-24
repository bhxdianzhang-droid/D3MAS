from __future__ import annotations

import argparse
import asyncio
import json
from typing import List, Optional

import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from d3mas.baselines import (
    AutoGenBaseline,
    CoTBaseline,
    MACNETBaseline,
    MetaGPTBaseline,
    ZeroShotBaseline,
)
from d3mas.benchmarks.loader import prepare_all_benchmarks
from d3mas.config import load_config
from d3mas.core.engine import D3MASEngine
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine

console = Console()


async def _cmd_solve(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    cfg.architecture.mode = args.mode
    engine = D3MASEngine(cfg)
    out = await engine.solve(
        args.query,
        task_type=args.task_type,
        memory_facts=args.fact or None,
    )
    console.print(Panel(out.final_answer, title=f"{out.method} — Final Answer", border_style="green"))
    tbl = Table(title="D3MAS Execution Telemetry")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="white")
    tbl.add_row("Total Redundancy", f"{out.redundancy.total_redundancy_pct:.2f}%")
    tbl.add_row(
        "Mem / Reason / Task Redundancy",
        f"{out.redundancy.memory_redundancy_pct:.2f}% / {out.redundancy.reasoning_redundancy_pct:.2f}% / {out.redundancy.task_redundancy_pct:.2f}%",
    )
    tbl.add_row("Tokens (Prompt / Completion / Total)", f"{out.usage['prompt_tokens']} / {out.usage['completion_tokens']} / {out.usage['total_tokens']}")
    tbl.add_row("Message Passing Iterations / Alignment", f"{out.mp_trace.iterations_run} iters / {out.mp_trace.cross_layer_alignment:.4f}")
    tbl.add_row("Hypergraph Memory Ops (Register/Consolidate/Synthesize)", json.dumps(out.hypergraph_memory_stats))
    console.print(tbl)


async def _cmd_compare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    llm = LLMClient(cfg.llm)
    embedder = EmbeddingEngine(cfg.embedding)

    cfg_full = cfg.model_copy(deep=True)
    cfg_full.architecture.mode = "full"
    engine_full = D3MASEngine(cfg_full, llm=llm, embedder=embedder)

    runners = [
        ("D3MAS", engine_full),
        ("Zero-shot", ZeroShotBaseline(llm, embedder)),
        ("CoT", CoTBaseline(llm, embedder)),
        ("MetaGPT", MetaGPTBaseline(llm, embedder)),
        ("AutoGen", AutoGenBaseline(llm, embedder)),
        ("MACNET", MACNETBaseline(llm, embedder)),
    ]
    selected = [
        r for r in runners if r[0] == "D3MAS" or r[0] in set(args.baselines)
    ]
    outputs = await asyncio.gather(
        *[
            r[1].solve(args.query, task_type=args.task_type, memory_facts=args.fact or None)
            for r in selected
        ]
    )

    tbl = Table(title="D3MAS vs Baselines — Live Comparison")
    tbl.add_column("Method", style="bold cyan")
    tbl.add_column("Redundancy (%)", justify="right")
    tbl.add_column("Tokens", justify="right")
    tbl.add_column("Final Answer", overflow="fold")
    for out in outputs:
        tbl.add_row(
            out.method,
            f"{out.redundancy.total_redundancy_pct:.1f}%",
            str(out.usage.get("total_tokens", 0)),
            out.final_answer[:180],
        )
    console.print(tbl)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="d3mas", description="D3MAS Multi-Agent CLI")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Solve a single query with D3MAS")
    p_solve.add_argument("query", help="Input question or problem")
    p_solve.add_argument("--mode", choices=["full", "base"], default="full")
    p_solve.add_argument("--task-type", default="general")
    p_solve.add_argument("--fact", action="append", help="Optional memory fact (repeatable)")

    p_cmp = sub.add_parser("compare", help="Compare D3MAS side-by-side vs baselines")
    p_cmp.add_argument("query", help="Input question or problem")
    p_cmp.add_argument("--task-type", default="general")
    p_cmp.add_argument("--fact", action="append", help="Optional memory fact (repeatable)")
    p_cmp.add_argument(
        "--baselines",
        nargs="+",
        default=["Zero-shot", "MetaGPT", "AutoGen", "MACNET"],
    )

    p_serve = sub.add_parser("serve", help="Start FastAPI server + interactive Web UI")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    p_data = sub.add_parser("prepare-data", help="Download and cache benchmark JSONL splits")
    p_data.add_argument("--limit", type=int, default=25)
    p_data.add_argument("--refresh", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "solve":
        asyncio.run(_cmd_solve(args))
    elif args.command == "compare":
        asyncio.run(_cmd_compare(args))
    elif args.command == "serve":
        uvicorn.run("d3mas.server.app:app", host=args.host, port=args.port, reload=False)
    elif args.command == "prepare-data":
        counts = prepare_all_benchmarks(limit_per_benchmark=args.limit, refresh=args.refresh)
        console.print("[bold green]Prepared benchmarks:[/bold green]", counts)


if __name__ == "__main__":
    main()
