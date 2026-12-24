from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.table import Table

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
from d3mas.benchmarks import BenchmarkItem, evaluate_prediction, load_benchmark
from d3mas.config import D3MASConfig, load_config
from d3mas.core.engine import D3MASEngine
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_methods(
    cfg: D3MASConfig, llm: LLMClient, embedder: EmbeddingEngine, selected: List[str] | None = None
):
    cfg_full = cfg.model_copy(deep=True)
    cfg_full.architecture.mode = "full"

    all_methods = [
        ("Zero-shot", "Single-agent", ZeroShotBaseline(llm, embedder)),
        ("CoT", "Single-agent", CoTBaseline(llm, embedder)),
        ("CoT-SC", "Single-agent", CoTSCBaseline(llm, embedder, num_samples=5)),
        ("Reflexion", "Single-agent", ReflexionBaseline(llm, embedder)),
        ("Majority Voting", "Multi-agent (Flat)", MajorityVotingBaseline(llm, embedder, num_agents=4)),
        ("MetaGPT", "Multi-agent (Chain)", MetaGPTBaseline(llm, embedder)),
        ("AutoGen", "Multi-agent (Debate)", AutoGenBaseline(llm, embedder, rounds=2)),
        ("MACNET", "Multi-agent (DAG)", MACNETBaseline(llm, embedder)),
        ("D3MAS", "D3MAS (Ours)", D3MASEngine(cfg_full, llm=llm, embedder=embedder)),
    ]
    if selected:
        allow = set(selected)
        return [m for m in all_methods if m[0] in allow]
    return all_methods


async def evaluate_one(
    method_name: str,
    category: str,
    runner: Any,
    item: BenchmarkItem,
    judge_llm: LLMClient,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out = await runner.solve(
        item.query,
        task_type=item.benchmark,
        memory_facts=item.memory_facts or None,
    )
    elapsed_s = time.perf_counter() - t0
    score = await evaluate_prediction(
        out.final_answer,
        item,
        judge_llm=judge_llm if item.benchmark == "commongen" else None,
    )
    return {
        "method": method_name,
        "category": category,
        "benchmark": item.benchmark,
        "item_id": item.item_id,
        "query": item.query,
        "reference": item.reference,
        "final_answer": out.final_answer,
        "raw_synthesis": out.raw_synthesis[:1200],
        "correct": score.correct,
        "score": score.score,
        "eval_details": score.details,
        "redundancy": out.redundancy.to_dict(),
        "usage": out.usage,
        "elapsed_s": round(elapsed_s, 2),
        "subtasks": [
            {
                "node_id": s.node_id,
                "title": s.title,
                "depends_on": s.depends_on,
                "assigned_agent_id": s.assigned_agent_id,
            }
            for s in out.subtasks
        ],
        "reasoning_steps": [
            {
                "node_id": r.node_id,
                "agent_id": r.agent_id,
                "reused_from": r.reused_from,
                "skipped_via_gate": r.skipped_via_gate,
                "conclusion": r.conclusion[:400],
            }
            for r in out.reasoning_steps
        ],
        "mp_trace": out.mp_trace.to_dict(),
        "hypergraph_memory_stats": out.hypergraph_memory_stats,
        "hierarchy_levels": out.hierarchy_levels,
        "pruned_duplicate_subtasks": out.pruned_duplicate_subtasks,
    }


def _bootstrap_std(scores: List[float], n_boot: int = 200) -> float:
    if len(scores) <= 1:
        return 0.0
    import random

    rng = random.Random(42)
    means = []
    n = len(scores)
    for _ in range(n_boot):
        sample = [scores[rng.randrange(n)] for _ in range(n)]
        means.append(100.0 * sum(sample) / n)
    return round(statistics.pstdev(means), 1)


async def run_suite(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    cfg.llm.thinking_mode = args.thinking
    if args.effort:
        cfg.llm.reasoning_effort = args.effort
    if args.concurrency:
        cfg.llm.concurrency = args.concurrency

    llm = LLMClient(cfg.llm)
    embedder = EmbeddingEngine(cfg.embedding)
    methods = build_methods(cfg, llm, embedder, selected=args.methods)

    benchmarks = args.benchmarks
    per_bench_limits: Dict[str, int] = {}
    for spec in args.benchmark_limits or []:
        if "=" in spec:
            k, v = spec.split("=", 1)
            per_bench_limits[k.strip().lower()] = int(v.strip())

    items_by_bench: Dict[str, List[BenchmarkItem]] = {}
    for b in benchmarks:
        b_limit = 0 if args.full_dataset else per_bench_limits.get(b.lower(), args.limit)
        items_by_bench[b] = load_benchmark(
            b, limit=b_limit, refresh=args.full_dataset or args.refresh_datasets
        )
        console.print(f"[cyan]Loaded {len(items_by_bench[b])} items for benchmark: {b}[/cyan]")

    evals_dir = RESULTS_DIR / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    legacy_trace = evals_dir / "benchmark_traces.jsonl"
    if legacy_trace.exists() and not args.methods:
        legacy_trace.unlink()
    all_records: List[Dict[str, Any]] = []

    sem = asyncio.Semaphore(args.item_parallel)

    async def _guarded(m_name: str, cat: str, runner: Any, item: BenchmarkItem):
        async with sem:
            return await evaluate_one(m_name, cat, runner, item, llm)

    for b in benchmarks:
        items = items_by_bench[b]
        bench_trace_path = evals_dir / f"traces_{b}.jsonl"
        bench_records: List[Dict[str, Any]] = []
        console.print(f"\n[bold yellow]=== Running Benchmark: {b.upper()} ({len(items)} items) ===[/bold yellow]")
        for m_name, cat, runner in methods:
            t0 = time.perf_counter()
            recs = await asyncio.gather(*[_guarded(m_name, cat, runner, it) for it in items])
            bench_records.extend(recs)
            all_records.extend(recs)
            acc = 100.0 * sum(r["score"] for r in recs) / max(1, len(recs))
            exact = 100.0 * sum(1 for r in recs if r["correct"]) / max(1, len(recs))
            avg_red = sum(r["redundancy"]["total_redundancy_pct"] for r in recs) / max(1, len(recs))
            tot_tok = sum(r["usage"].get("total_tokens", 0) for r in recs)
            dt = time.perf_counter() - t0
            console.print(
                f"  [green]{m_name:<20}[/green] score={acc:5.1f}% (strict={exact:5.1f}%) | "
                f"red={avg_red:5.1f}% | tokens={tot_tok:7d} | {dt:5.1f}s"
            )
            with open(bench_trace_path, "w", encoding="utf-8") as f:
                for r in bench_records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_rows: List[Dict[str, Any]] = []
    meta_tokens_ref = 1.0
    for m_name, cat, _ in methods:
        m_recs = [r for r in all_records if r["method"] == m_name]
        if m_name == "MetaGPT" and m_recs:
            meta_tokens_ref = max(1.0, sum(r["usage"].get("total_tokens", 0) for r in m_recs))

    for m_name, cat, _ in methods:
        m_recs = [r for r in all_records if r["method"] == m_name]
        row: Dict[str, Any] = {"method": m_name, "category": cat, "benchmarks": {}}
        bench_scores = []
        for b in benchmarks:
            b_recs = [r for r in m_recs if r["benchmark"] == b]
            scores = [float(r["score"]) for r in b_recs]
            mean_pct = round(100.0 * sum(scores) / max(1, len(scores)), 1)
            strict_pct = round(100.0 * sum(1 for r in b_recs if r["correct"]) / max(1, len(b_recs)), 1)
            std_pct = _bootstrap_std(scores)
            prompt_tok = sum(r["usage"].get("prompt_tokens", 0) for r in b_recs)
            total_tok = sum(r["usage"].get("total_tokens", 0) for r in b_recs)
            row["benchmarks"][b] = {
                "score_pct": mean_pct,
                "strict_acc_pct": strict_pct,
                "std_pct": std_pct,
                "prompt_tokens": prompt_tok,
                "total_tokens": total_tok,
                "n": len(b_recs),
            }
            bench_scores.append(mean_pct)

        row["avg_score_pct"] = round(sum(bench_scores) / max(1, len(bench_scores)), 1)
        row["redundancy"] = {
            "memory_pct": round(
                sum(r["redundancy"]["memory_redundancy_pct"] for r in m_recs) / max(1, len(m_recs)), 2
            ),
            "reasoning_pct": round(
                sum(r["redundancy"]["reasoning_redundancy_pct"] for r in m_recs) / max(1, len(m_recs)), 2
            ),
            "task_pct": round(
                sum(r["redundancy"]["task_redundancy_pct"] for r in m_recs) / max(1, len(m_recs)), 2
            ),
            "total_pct": round(
                sum(r["redundancy"]["total_redundancy_pct"] for r in m_recs) / max(1, len(m_recs)), 2
            ),
        }
        tot_tok = sum(r["usage"].get("total_tokens", 0) for r in m_recs)
        prompt_tok = sum(r["usage"].get("prompt_tokens", 0) for r in m_recs)
        row["total_tokens"] = tot_tok
        row["prompt_tokens"] = prompt_tok
        row["efficiency_gain_vs_metagpt_pct"] = round(
            100.0 * (meta_tokens_ref - tot_tok) / meta_tokens_ref, 1
        )
        summary_rows.append(row)

    payload = {
        "model": cfg.llm.model,
        "thinking_mode": cfg.llm.thinking_mode,
        "reasoning_effort": cfg.llm.reasoning_effort,
        "embedding_model": cfg.embedding.model_name,
        "embedding_dim": cfg.embedding.dim,
        "items_per_benchmark": {b: len(items_by_bench[b]) for b in benchmarks},
        "total_items": sum(len(items_by_bench[b]) for b in benchmarks),
        "benchmarks": benchmarks,
        "results": summary_rows,
    }
    summary_path = RESULTS_DIR / "benchmark_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tbl = Table(title=f"D3MAS Evaluation Results ({cfg.llm.model})")
    tbl.add_column("Method", style="bold cyan")
    for b in benchmarks:
        tbl.add_column(b.upper(), justify="right")
    tbl.add_column("Avg", justify="right", style="bold green")
    tbl.add_column("Redund%", justify="right")
    tbl.add_column("Tokens", justify="right")
    for row in summary_rows:
        vals = [f"{row['benchmarks'][b]['score_pct']:.1f}" for b in benchmarks]
        tbl.add_row(
            row["method"],
            *vals,
            f"{row['avg_score_pct']:.1f}",
            f"{row['redundancy']['total_pct']:.1f}%",
            str(row["total_tokens"]),
        )
    console.print("\n")
    console.print(tbl)
    console.print(f"\nSaved summary -> {summary_path}\nSaved traces  -> {evals_dir}/traces_<benchmark>.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D3MAS benchmark evaluation suite")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["mmlu", "humaneval", "multihop", "commongen"],
    )
    parser.add_argument("--limit", type=int, default=100, help="Default items per benchmark (0 = full official split)")
    parser.add_argument(
        "--benchmark-limits",
        nargs="*",
        default=None,
        help="Optional per-benchmark overrides, e.g. mmlu=300 humaneval=0 multihop=300 commongen=0",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Download and evaluate the complete official HuggingFace splits for all selected benchmarks",
    )
    parser.add_argument("--refresh-datasets", action="store_true", help="Force refresh datasets from HuggingFace")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--thinking", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--effort", choices=["low", "high", "max"], default="low")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--item-parallel", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
