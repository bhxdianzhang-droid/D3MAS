from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.table import Table

from d3mas.baselines import AutoGenBaseline, ZeroShotBaseline
from d3mas.benchmarks import BenchmarkItem, evaluate_prediction, load_benchmark
from d3mas.config import D3MASConfig, load_config
from d3mas.core.engine import D3MASEngine
from d3mas.core.metrics import MAGIC_DIMENSIONS, evaluate_magic_dimensions
from d3mas.llm.client import LLMClient
from d3mas.llm.embeddings import EmbeddingEngine

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


async def run_ablation(
    cfg: D3MASConfig,
    llm: LLMClient,
    embedder: EmbeddingEngine,
    mmlu_items: List[BenchmarkItem],
    he_items: List[BenchmarkItem],
    cg_items: List[BenchmarkItem],
) -> List[Dict[str, Any]]:
    console.print("\n[bold yellow]=== 1. Ablation Study ===[/bold yellow]")
    variants = [
        ("D3MAS (Full)", dict(mode="full")),
        ("w/o Task Layer", dict(mode="full", use_task_layer=False)),
        ("w/o Reasoning Layer", dict(mode="full", use_reasoning_layer=False)),
        ("w/o Memory Layer", dict(mode="full", use_memory_layer=False)),
        ("w/o Message Passing", dict(mode="full", use_message_passing=False)),
        ("Flat Architecture", dict(mode="full", flat_architecture=True)),
    ]

    rows: List[Dict[str, Any]] = []
    sem = asyncio.Semaphore(10)

    for label, opts in variants:
        vcfg = cfg.model_copy(deep=True)
        vcfg.architecture.mode = opts.get("mode", "full")
        vcfg.ablations.use_task_layer = opts.get("use_task_layer", True)
        vcfg.ablations.use_reasoning_layer = opts.get("use_reasoning_layer", True)
        vcfg.ablations.use_memory_layer = opts.get("use_memory_layer", True)
        vcfg.ablations.use_message_passing = opts.get("use_message_passing", True)
        vcfg.ablations.flat_architecture = opts.get("flat_architecture", False)
        engine = D3MASEngine(vcfg, llm=llm, embedder=embedder)

        async def _eval_item(it: BenchmarkItem):
            async with sem:
                out = await engine.solve(
                    it.query, task_type=it.benchmark, memory_facts=it.memory_facts or None
                )
                sc = await evaluate_prediction(
                    out.final_answer, it, judge_llm=llm if it.benchmark == "commongen" else None
                )
                return sc.score, out.redundancy.total_redundancy_pct, out.mp_trace.cross_layer_alignment

        m_res = await asyncio.gather(*[_eval_item(it) for it in mmlu_items])
        h_res = await asyncio.gather(*[_eval_item(it) for it in he_items])
        c_res = await asyncio.gather(*[_eval_item(it) for it in cg_items])
        all_r = list(m_res) + list(h_res) + list(c_res)

        mmlu_acc = round(100.0 * sum(x[0] for x in m_res) / max(1, len(m_res)), 1)
        he_acc = round(100.0 * sum(x[0] for x in h_res) / max(1, len(h_res)), 1)
        cg_acc = round(100.0 * sum(x[0] for x in c_res) / max(1, len(c_res)), 1)
        avg_red = round(sum(x[1] for x in all_r) / max(1, len(all_r)), 1)
        mean_acc = (mmlu_acc + he_acc + cg_acc) / 3.0
        coord_score = round(0.55 * mean_acc + 0.45 * max(0.0, 100.0 - avg_red), 1)
        cooper_score = round(0.65 * mean_acc + 0.35 * max(0.0, 100.0 - avg_red), 1)

        row = {
            "method": label,
            "mmlu_pct": mmlu_acc,
            "humaneval_pct": he_acc,
            "commongen_pct": cg_acc,
            "cooper_score": cooper_score,
            "coord_score": coord_score,
            "redundancy_pct": avg_red,
        }
        rows.append(row)
        console.print(
            f"  [green]{label:<22}[/green] MMLU={mmlu_acc:5.1f}% | HumanEval={he_acc:5.1f}% | "
            f"CommonGen={cg_acc:5.1f}% | Coord={coord_score:5.1f} | Redund={avg_red:5.1f}%"
        )

    return rows


async def run_magic_7dim(
    cfg: D3MASConfig,
    llm: LLMClient,
    embedder: EmbeddingEngine,
    eval_items: List[BenchmarkItem],
) -> Dict[str, Dict[str, float]]:
    console.print("\n[bold yellow]=== 2. MAgIC 7-Dimension Evaluation ===[/bold yellow]")
    vanilla = ZeroShotBaseline(llm, embedder)
    cfg_full = cfg.model_copy(deep=True)
    cfg_full.architecture.mode = "full"
    ours = D3MASEngine(cfg_full, llm=llm, embedder=embedder)

    v_scores: Dict[str, List[float]] = {d: [] for d in MAGIC_DIMENSIONS}
    o_scores: Dict[str, List[float]] = {d: [] for d in MAGIC_DIMENSIONS}
    sem = asyncio.Semaphore(3)

    async def _pair(it: BenchmarkItem):
        async with sem:
            v_out = await vanilla.solve(it.query, task_type=it.benchmark, memory_facts=it.memory_facts or None)
            o_out = await ours.solve(it.query, task_type=it.benchmark, memory_facts=it.memory_facts or None)
            v_sc = await evaluate_prediction(v_out.final_answer, it, judge_llm=llm if it.benchmark == "commongen" else None)
            o_sc = await evaluate_prediction(o_out.final_answer, it, judge_llm=llm if it.benchmark == "commongen" else None)

            v_trace = (
                f"Single-agent direct Zero-shot (no decomposition, no multi-agent verification). "
                f"Automated Eval: correct={v_sc.correct}, score={v_sc.score:.2f}."
            )
            step_lines = "\n".join(
                f"  - [{s.node_id} by {s.agent_id}, reused={s.reused_from}]: {s.conclusion[:180]}"
                for s in o_out.reasoning_steps
            )
            o_full_resp = (
                f"Final Synthesized Answer:\n{o_out.final_answer}\n\n"
                f"Collaborative Multi-Agent Reasoning Chain:\n{step_lines}"
            )
            o_trace = (
                f"D3MAS 3-layer graph: {len(o_out.subtasks)} decomposed sub-tasks, "
                f"{len(o_out.reasoning_steps)} coordinated reasoning steps, "
                f"cross-layer MP alignment={o_out.mp_trace.cross_layer_alignment:.3f}, "
                f"redundancy={o_out.redundancy.total_redundancy_pct:.1f}%, "
                f"HypergraphMemory={o_out.hypergraph_memory_stats}. "
                f"Automated Eval: correct={o_sc.correct}, score={o_sc.score:.2f}."
            )
            vs = await evaluate_magic_dimensions(
                llm, query=it.query, reference=it.reference, response=v_out.raw_synthesis, trace_summary=v_trace
            )
            os_ = await evaluate_magic_dimensions(
                llm, query=it.query, reference=it.reference, response=o_full_resp, trace_summary=o_trace
            )
            return vs, os_

    pairs = await asyncio.gather(*[_pair(it) for it in eval_items])
    for vs, os_ in pairs:
        for d in MAGIC_DIMENSIONS:
            v_scores[d].append(vs[d])
            o_scores[d].append(os_[d])

    summary = {
        "vanilla": {d: round(sum(v_scores[d]) / max(1, len(v_scores[d])), 1) for d in MAGIC_DIMENSIONS},
        "d3mas": {d: round(sum(o_scores[d]) / max(1, len(o_scores[d])), 1) for d in MAGIC_DIMENSIONS},
    }
    console.print("  Vanilla:", summary["vanilla"])
    console.print("  D3MAS:", summary["d3mas"])
    return summary


async def run_robustness(
    cfg: D3MASConfig,
    llm: LLMClient,
    embedder: EmbeddingEngine,
    items: List[BenchmarkItem],
) -> List[Dict[str, Any]]:
    console.print("\n[bold yellow]=== 3. Noisy Memory Robustness Test ===[/bold yellow]")
    noise_levels = [0.05, 0.10, 0.15, 0.20, 0.25]
    cfg_full = cfg.model_copy(deep=True)
    cfg_full.architecture.mode = "full"
    ours = D3MASEngine(cfg_full, llm=llm, embedder=embedder)

    cfg_flat = cfg.model_copy(deep=True)
    cfg_flat.ablations.flat_architecture = True
    flat = D3MASEngine(cfg_flat, llm=llm, embedder=embedder)

    rows: List[Dict[str, Any]] = []
    sem = asyncio.Semaphore(10)

    for nl in noise_levels:
        async def _eval_pair(idx: int, it: BenchmarkItem):
            async with sem:
                o_out = await ours.solve(
                    it.query,
                    task_type=it.benchmark,
                    memory_facts=it.memory_facts or None,
                    noisy_memory_ratio=nl,
                    noise_seed=100 + idx,
                )
                f_out = await flat.solve(
                    it.query,
                    task_type=it.benchmark,
                    memory_facts=it.memory_facts or None,
                    noisy_memory_ratio=nl,
                    noise_seed=100 + idx,
                )
                o_sc = await evaluate_prediction(o_out.final_answer, it)
                f_sc = await evaluate_prediction(f_out.final_answer, it)
                return o_sc.score, f_sc.score

        res = await asyncio.gather(*[_eval_pair(i, it) for i, it in enumerate(items)])
        o_acc = round(100.0 * sum(r[0] for r in res) / max(1, len(res)), 1)
        f_acc = round(100.0 * sum(r[1] for r in res) / max(1, len(res)), 1)
        rows.append(
            {
                "noise_pct": int(round(nl * 100)),
                "d3mas_pct": o_acc,
                "flat_baseline_pct": f_acc,
            }
        )
        console.print(f"  Noise={int(nl*100):2d}% -> D3MAS={o_acc:5.1f}% vs Flat={f_acc:5.1f}%")
    return rows


async def run_sensitivity(
    cfg: D3MASConfig,
    llm: LLMClient,
    embedder: EmbeddingEngine,
    items: List[BenchmarkItem],
) -> Dict[str, List[Dict[str, Any]]]:
    console.print("\n[bold yellow]=== 4. Hyperparameter Sensitivity ===[/bold yellow]")
    sem = asyncio.Semaphore(10)
    out_data: Dict[str, List[Dict[str, Any]]] = {"top_k": [], "theta": [], "mp_layers": []}

    async def _eval_cfg(test_cfg: D3MASConfig):
        eng = D3MASEngine(test_cfg, llm=llm, embedder=embedder)

        async def _one(it: BenchmarkItem):
            async with sem:
                res = await eng.solve(it.query, task_type=it.benchmark, memory_facts=it.memory_facts or None)
                sc = await evaluate_prediction(res.final_answer, it)
                return sc.score, res.redundancy.total_redundancy_pct, res.mp_trace.cross_layer_alignment

        vals = await asyncio.gather(*[_one(it) for it in items])
        return (
            round(100.0 * sum(v[0] for v in vals) / max(1, len(vals)), 1),
            round(sum(v[1] for v in vals) / max(1, len(vals)), 1),
            round(sum(v[2] for v in vals) / max(1, len(vals)), 4),
        )

    for k in (1, 3, 5, 10):
        tc = cfg.model_copy(deep=True)
        tc.architecture.top_k_memory = k
        acc, red, align = await _eval_cfg(tc)
        out_data["top_k"].append({"k": k, "accuracy_pct": acc, "redundancy_pct": red, "alignment": align})
        console.print(f"  top_k={k:2d} -> acc={acc:5.1f}% | red={red:5.1f}%")

    for th in (0.50, 0.60, 0.65, 0.75):
        tc = cfg.model_copy(deep=True)
        tc.architecture.similarity_threshold = th
        acc, red, align = await _eval_cfg(tc)
        out_data["theta"].append({"theta": th, "accuracy_pct": acc, "redundancy_pct": red, "alignment": align})
        console.print(f"  theta={th:.2f} -> acc={acc:5.1f}% | red={red:5.1f}%")

    for L in (1, 2, 3, 5):
        tc = cfg.model_copy(deep=True)
        tc.architecture.message_passing_layers = L
        acc, red, align = await _eval_cfg(tc)
        out_data["mp_layers"].append({"L": L, "accuracy_pct": acc, "redundancy_pct": red, "alignment": align})
        console.print(f"  L={L:2d} -> acc={acc:5.1f}% | align={align:.4f}")

    return out_data


async def main_async(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    cfg.llm.thinking_mode = args.thinking
    if args.effort:
        cfg.llm.reasoning_effort = args.effort
    if args.concurrency:
        cfg.llm.concurrency = args.concurrency
    llm = LLMClient(cfg.llm)
    embedder = EmbeddingEngine(cfg.embedding)

    mmlu_items = load_benchmark("mmlu", limit=args.limit)
    he_items = load_benchmark("humaneval", limit=args.limit)
    mh_items = load_benchmark("multihop", limit=args.limit)
    cg_items = load_benchmark("commongen", limit=args.limit)

    ablation_rows = await run_ablation(cfg, llm, embedder, mmlu_items, he_items, cg_items)
    magic_eval_set = mmlu_items[:3] + he_items[:3] + mh_items[:3] + cg_items[:3]
    magic_scores = await run_magic_7dim(cfg, llm, embedder, magic_eval_set)
    robustness_rows = await run_robustness(cfg, llm, embedder, mh_items[: max(8, args.limit)])
    sensitivity = await run_sensitivity(cfg, llm, embedder, mh_items[: max(6, args.limit)])

    payload = {
        "model": cfg.llm.model,
        "limit": args.limit,
        "ablation": ablation_rows,
        "magic_7dim": magic_scores,
        "robustness": robustness_rows,
        "sensitivity": sensitivity,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "ablation_analysis.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold green]Saved ablation & analysis -> {out_path}[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D3MAS ablations, MAgIC, robustness & sensitivity")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--thinking", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--effort", choices=["low", "high", "max"], default="low")
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
