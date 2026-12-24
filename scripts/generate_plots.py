import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_d3mas")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def _display_name(method: str) -> str:
    return "D³MAS (Ours)" if method == "D3MAS" else method


def plot_fig1_redundancy(summary: dict) -> Path:
    rows = [
        r
        for r in summary["results"]
        if r["method"] in ("Majority Voting", "MetaGPT", "AutoGen", "MACNET", "D3MAS")
    ]
    labels = [_display_name(r["method"]) for r in rows]
    mem = np.array([r["redundancy"]["memory_pct"] for r in rows])
    rea = np.array([r["redundancy"]["reasoning_pct"] for r in rows])
    tsk = np.array([r["redundancy"]["task_pct"] for r in rows])

    autogen_row = next((r for r in rows if r["method"] == "AutoGen"), rows[0])
    base_eff = autogen_row["avg_score_pct"] / (1.0 + autogen_row["redundancy"]["total_pct"] / 100.0)
    eff_gain = np.array(
        [
            max(
                0.0,
                100.0
                * (
                    (r["avg_score_pct"] / (1.0 + r["redundancy"]["total_pct"] / 100.0)) - base_eff
                )
                / max(1e-6, base_eff),
            )
            if r["method"] != "AutoGen"
            else 0.0
            for r in rows
        ]
    )

    x = np.arange(len(rows))
    w = 0.36

    fig, ax1 = plt.subplots(figsize=(9.6, 4.8))
    ax1.bar(x - w / 2, mem, w, label="Memory Redundancy", color="#7aa6d8", edgecolor="#1e3a5f", linewidth=0.6)
    ax1.bar(x - w / 2, rea, w, bottom=mem, label="Reasoning Redundancy", color="#4e79a7", edgecolor="#1e3a5f", linewidth=0.6)
    ax1.bar(x - w / 2, tsk, w, bottom=mem + rea, label="Task Redundancy", color="#264b73", edgecolor="#1e3a5f", linewidth=0.6)

    totals = [r["redundancy"]["total_pct"] for r in rows]
    for i, (bar_top, tot) in enumerate(zip(mem + rea + tsk, totals)):
        ax1.text(x[i] - w / 2, bar_top + 1.4, f"{tot:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax1.set_ylabel("Total Redundancy Rate (%)", fontweight="bold", color="#1e3a5f")
    ax1.set_ylim(0, max(88.0, float(np.max(mem + rea + tsk)) + 16.0))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.bar(x + w / 2, eff_gain, w, label="Coordination Efficiency Gain (%)", color="#d9b596", edgecolor="#7c4d2b", linewidth=0.6)
    for i, v in enumerate(eff_gain):
        if v > 0.2:
            ax2.text(x[i] + w / 2, v + 1.0, f"+{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#6b3e1e", fontweight="bold")
    ax2.set_ylabel("Coordination Efficiency Gain vs AutoGen (%)", fontweight="bold", color="#7c4d2b")
    ax2.set_ylim(0, max(40.0, float(np.max(eff_gain)) + 11.0))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True)
    ax1.set_title("Redundancy Breakdown & Coordination Efficiency", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig1_redundancy_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig2_main_accuracy(summary: dict) -> Path:
    benchmarks = summary["benchmarks"]
    rows = summary["results"]
    methods = [_display_name(r["method"]) for r in rows]
    avg_scores = [r["avg_score_pct"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})

    key_methods = [
        r
        for r in rows
        if r["method"] in ("Zero-shot", "CoT-SC", "Reflexion", "MetaGPT", "AutoGen", "MACNET", "D3MAS")
    ]
    x = np.arange(len(benchmarks))
    w = 0.82 / max(1, len(key_methods))
    palette = ["#94a3b8", "#64748b", "#a8a29e", "#60a5fa", "#818cf8", "#f59e0b", "#059669"]

    for idx, r in enumerate(key_methods):
        vals = [r["benchmarks"][b]["score_pct"] for b in benchmarks]
        offset = (idx - len(key_methods) / 2 + 0.5) * w
        is_ours = r["method"] == "D3MAS"
        ax1.bar(
            x + offset,
            vals,
            w,
            label=_display_name(r["method"]),
            color=palette[idx % len(palette)],
            edgecolor="#000000" if is_ours else "none",
            linewidth=1.2 if is_ours else 0.0,
        )

    bench_labels = {"mmlu": "MMLU-Pro", "humaneval": "HumanEval+", "multihop": "MuSiQue", "commongen": "CommonGen"}
    ax1.set_xticks(x)
    ax1.set_xticklabels([bench_labels.get(b, b.upper()) for b in benchmarks])
    ax1.set_ylabel("Score / Accuracy (%)", fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_title("Per-Benchmark Performance Comparison", fontweight="bold")
    ax1.legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True)

    y = np.arange(len(methods))
    colors = ["#059669" if "D³MAS" in m else "#64748b" for m in methods]
    ax2.barh(y, avg_scores, color=colors, edgecolor="#1e293b", linewidth=0.5)
    for i, v in enumerate(avg_scores):
        ax2.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8.8, fontweight="bold" if "D³MAS" in methods[i] else "normal")
    ax2.set_yticks(y)
    ax2.set_yticklabels(methods)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Macro-Average Score (%)", fontweight="bold")
    ax2.set_title("Overall Benchmark Ranking", fontweight="bold")

    fig.tight_layout()
    out = FIG_DIR / "fig2_main_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig3_ablation(ablation: dict) -> Path:
    ab_rows = ablation["ablation"]
    labels = [r["method"].replace("D3MAS", "D³MAS") for r in ab_rows]
    mmlu = [r["mmlu_pct"] for r in ab_rows]
    he = [r["humaneval_pct"] for r in ab_rows]
    third_key = "commongen_pct" if "commongen_pct" in ab_rows[0] else "multihop_pct"
    third_lbl = "CommonGen" if third_key == "commongen_pct" else "MuSiQue"
    third = [r[third_key] for r in ab_rows]
    reds = [r["redundancy_pct"] for r in ab_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(labels))
    w = 0.25
    ax1.bar(x - w, mmlu, w, label="MMLU-Pro", color="#3b82f6")
    ax1.bar(x, he, w, label="HumanEval+", color="#10b981")
    ax1.bar(x + w, third, w, label=third_lbl, color="#8b5cf6")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Accuracy / Score (%)", fontweight="bold")
    ax1.set_title("Component Ablation Performance", fontweight="bold")
    ax1.legend(loc="upper right", ncol=3, frameon=True)

    bar_colors = ["#059669" if "Full" in lbl else "#64748b" for lbl in labels]
    ax2.bar(x, reds, 0.52, color=bar_colors, edgecolor="#1e293b", linewidth=0.6)
    for i, rv in enumerate(reds):
        ax2.text(i, rv + 1.8, f"{rv:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Total Redundancy Rate (%)", fontweight="bold")
    ax2.set_title("Redundancy Impact Across Ablations", fontweight="bold")

    fig.tight_layout()
    out = FIG_DIR / "fig3_ablation_study.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig4_pareto(summary: dict) -> Path:
    rows = summary["results"]
    fig, ax = plt.subplots(figsize=(9.8, 5.6))

    max_tok = max(1, max(r["total_tokens"] for r in rows))
    use_millions = max_tok >= 1_000_000
    div = 1_000_000.0 if use_millions else 1_000.0
    unit = "M" if use_millions else "K"

    x_vals = [r["avg_score_pct"] for r in rows]
    x_min = min(x_vals) - 1.4
    x_max = max(x_vals) + 2.2

    custom_offsets = {
        "AutoGen": (-36, -34),
        "D3MAS": (-18, 22),
        "MetaGPT": (-64, -26),
        "MACNET": (-64, 16),
        "Zero-shot": (-52, 16),
        "CoT": (12, -12),
        "CoT-SC": (-48, 16),
        "Reflexion": (10, 8),
        "Majority Voting": (10, -20),
    }
    for r in rows:
        x_acc = r["avg_score_pct"]
        y_tok = r["total_tokens"] / div
        size = 130 + 620 * (r["total_tokens"] / max_tok)
        is_ours = r["method"] == "D3MAS"
        color = "#059669" if is_ours else "#6366f1"
        alpha = 0.88 if is_ours else 0.55
        ax.scatter(x_acc, y_tok, s=size, color=color, alpha=alpha, edgecolors="#0f172a", linewidth=1.2)
        dx, dy = custom_offsets.get(r["method"], (8, 6))
        tok_str = f"{y_tok:.2f}{unit}" if use_millions else f"{y_tok:.1f}{unit}"
        ax.annotate(
            f"{_display_name(r['method'])}\n({x_acc:.1f}%, {tok_str})",
            (x_acc, y_tok),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            fontweight="bold" if is_ours else "normal",
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, (max_tok / div) * 1.18)
    ax.set_xlabel("Macro-Average Benchmark Score (%) — Higher is Better", fontweight="bold")
    ax.set_ylabel(f"Total Token Consumption ({unit} Tokens) — Lower is Better", fontweight="bold")
    ax.set_title("Accuracy vs. Token Consumption Pareto Frontier", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig4_pareto_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "benchmark_summary.json"
    ablation_path = RESULTS_DIR / "ablation_analysis.json"

    generated = []
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        generated.append(plot_fig1_redundancy(summary))
        generated.append(plot_fig2_main_accuracy(summary))
        generated.append(plot_fig4_pareto(summary))
    if ablation_path.exists():
        ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
        generated.append(plot_fig3_ablation(ablation))

    for g in generated:
        print(g.name)


if __name__ == "__main__":
    main()
