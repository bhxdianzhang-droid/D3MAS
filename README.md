# D³MAS: Decompose, Deduce, and Distribute for Enhanced Knowledge Sharing in Multi-Agent Systems

[![Conference](https://img.shields.io/badge/AAMAS-2026-2563eb.svg)](https://doi.org/10.65109/WQMU8577)
[![Python](https://img.shields.io/badge/Python-3.10%2B-059669.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b.svg)](LICENSE)

Official open-source implementation of **D³MAS (Decompose, Deduce, and Distribute)** (*AAMAS 2026*), a hierarchical multi-agent coordination framework that reduces knowledge redundancy through structural graph design rather than ad-hoc prompt heuristics.

> **Manuscript & Release Status:** This work originated during my time as a Research Assistant (RA) in 2023 as my first attempt to transition from graph-structured modeling to multi-agent systems (MAS). During our ongoing verification and large-scale auditing of the experiments, we observed that certain metrics exhibit non-trivial sensitivity and variance across dataset subsets, reasoning token budgets, and backbone settings. We are actively refining both the methodology and evaluation protocols, and will publish an updated, fully consolidated **arXiv version as the final camera-ready (CR) release** soon.

---

## Architecture Overview

D³MAS organizes multi-agent collaboration into a unified three-layer heterogeneous graph coupled with a cross-layer consensus hypergraph and alternating bidirectional message passing:

```mermaid
flowchart TD
    Q["User Query & Optional Knowledge Base"] --> L0

    subgraph L0["Layer 0: Decompose (Task Layer)"]
        T0["Root Task Node"] --> T1["Sub-task 1"]
        T0 --> T2["Sub-task 2"]
        T0 --> T3["Sub-task k"]
        T1 -. "Prune Duplicate Siblings" .- T2
        T1 --> |"Capability Routing"| A1["Specialist Agents"]
    end

    subgraph L2["Layer 2: Distribute (Memory Layer)"]
        M0["Raw Memory Units"] --> M1["Multi-Scale Semantic Memory Pyramid"]
        M1 --> M2["Ancestor Bridge Routing & Top-k Retrieval"]
        M2 --> HG["Cross-Layer Consensus Hypergraph (REGISTER / CONSOLIDATE / SYNTHESIZE)"]
    end

    subgraph L1["Layer 1: Deduce (Reasoning Layer)"]
        R1["Structured Reasoning Step 1"] --> |"Reuse Edge (e_depend)"| R2["Structured Reasoning Step 2"]
        R2 --> |"Consensus Redundancy Gate"| R3["Verified Reasoning Step k"]
    end

    L0 --> |"Task-to-Reasoning Assignment"| L1
    L2 <--> |"Targeted Context & Consensus Updates"| L1
    L0 <--> |"Alternating Bottom-Up / Top-Down Message Passing"| L1
    L1 <--> |"Directed Node-to-Hyperedge-to-Node Attention"| L2
    L1 --> S["Cross-Layer Synthesis & Verification"]
    S --> OUT["Final Synthesized Answer"]
```

### Core Modules

| Module | Path | Responsibility |
|---|---|---|
| **Decompose Layer** | `d3mas/layers/decompose.py` | Hierarchical task DAG decomposition, sibling duplicate pruning, and capability-aware agent routing |
| **Deduce Layer** | `d3mas/layers/deduce.py` | Dependency-ordered collaborative reasoning, complementary branch execution, consensus redundancy gating, and code/constraint verification |
| **Distribute Layer** | `d3mas/layers/distribute.py` | Distributed memory indexing, targeted Top-k context routing, and semantic similarity deduplication |
| **Memory Pyramid & Hypergraph** | `d3mas/graph/hierarchical_memory.py`, `d3mas/graph/hypergraph_memory.py` | Silhouette-guided agglomerative semantic clustering with ancestor bridge links and evolving consensus hyperedges |
| **Heterogeneous Message Passing** | `d3mas/graph/heterogeneous.py`, `d3mas/graph/message_passing.py` | Alternating bottom-up / top-down cross-layer propagation and two-stage directed hypergraph attention |
| **Orchestration & Serving** | `d3mas/core/engine.py`, `d3mas/server/app.py`, `d3mas/cli.py` | End-to-end async engine, FastAPI REST API, live topology playground, and CLI |

### Key Paper Formulations to Code Mapping

| Paper Formulation (Section) | Mathematical Definition | Source Code Mapping |
|---|---|---|
| Heterogeneous Graph & Edge Types (Sec. 4.1) | $\mathcal{T}_v = \{\mathcal{T}_{\text{task}}, \mathcal{T}_{\text{reason}}, \mathcal{T}_{\text{memory}}\}$, $\mathcal{T}_e = \{e_{\text{decompose}}, e_{\text{trigger}}, e_{\text{depend}}, e_{\text{retrieve}}, e_{\text{ground}}, e_{\text{relate}}\}$ | `d3mas/graph/heterogeneous.py` (`NodeType`, `EdgeType`, `HeterogeneousGraph`) |
| Task Decomposition Tree (Sec. 4.2) | $\mathcal{V}^{(0)} = \{v_{\text{root}}\} \cup \bigcup_{j=1}^m \{v_j^{(0)} \mid t_j \in \text{LLM}_{\text{decomp}}(v_{\text{parent}})\}$ | `d3mas/layers/decompose.py` (`TaskDecomposer.decompose`) |
| Capability-Aware Routing (Sec. 4.2) | $\text{Assign}(v_j^{(0)}) = \arg\max_{A_i \in \mathcal{S}} \text{Capability}(A_i, v_j^{(0)})$ | `d3mas/core/agents.py` (`assign_agent_by_capability`) |
| Collaborative Reasoning Step (Sec. 4.3) | $v_{i,k}^{(1)} = \text{LLM}_{A_i}(\text{Concat}(c_{v_k^{(0)}}, \mathcal{C}_{A_i}))$ | `d3mas/layers/deduce.py` (`CollaborativeReasoner.execute_reasoning`) |
| Reasoning Dependency / Reuse Edges (Sec. 4.3) | $\mathcal{E}_{\text{depend}} = \{(v_{i,k}^{(1)}, v_{j,l}^{(1)}) \mid \text{Premise}(v_{i,k}^{(1)}) \cap \text{Conclusion}(v_{j,l}^{(1)}) \neq \emptyset\}$ | `d3mas/layers/deduce.py` (`_find_dependency_parents` & consensus gate) |
| Distributed Memory Scoring & Top-$k$ Retrieval (Sec. 4.4) | $\text{Score}(v_l^{(2)}, q_{\text{mem}}) = \frac{h_{v_l} \cdot f_{\text{embed}}(q_{\text{mem}})}{\lVert h_{v_l} \rVert \lVert f_{\text{embed}}(q_{\text{mem}}) \rVert}$, $\mathcal{M}_{\text{retrieve}} = \text{Top-}k(\bigcup_i \{v \in \mathcal{G}_i^{(2)} \mid \text{Score}(v, q_{\text{mem}}) > \theta\})$ | `d3mas/llm/embeddings.py` (`cosine_similarity`), `d3mas/layers/distribute.py` (`DistributedMemoryLayer.retrieve`), `d3mas/graph/hierarchical_memory.py` (`HierarchicalMemoryIndex.retrieve_lca`) |
| Alternating Hierarchical Message Passing (Sec. 3.2 & 4.5) | $h_v^{(t+1)} = \text{UPDATE}_{\phi(v)}\!\left(h_v^{(t)}, \bigoplus_{u \in \mathcal{N}(v)} \text{MSG}_{\psi(u,v)}(h_u^{(t)})\right)$ | `d3mas/graph/message_passing.py` (`HierarchicalMessagePasser.run`, `_aggregate_neighbors`, `_hypergraph_attention_step`) |
| Three-Type Redundancy Audit (Sec. 1) | Memory overlap rate, Reasoning cosine similarity $> 0.85$, Task overlap $> 0.80$ | `d3mas/core/metrics.py` (`compute_redundancy_report`) |

---

## Experimental Evaluation

All results below were measured end-to-end using **`deepseek-flash`** (DeepSeek-V4.1-Flash, `thinking_mode=disabled`, `temperature=0.2`) with **`BAAI/bge-small-en-v1.5`** dense embeddings (`d=512`) across **1,757 real benchmark tasks (15,813 runs across 9 methods)**:
- **`HumanEval+` (`n = 164`)**: **100% complete** official `evalplus/humanevalplus` test split.
- **`CommonGen` (`n = 993`)**: **100% complete** official `allenai/common_gen` validation split.
- **`MMLU-Pro` (`n = 300`)**: Balanced real STEM sample (75 Math, 75 Physics, 75 Engineering, 75 Computer Science) from `TIGER-Lab/MMLU-Pro` test split (`12,032` total).
- **`MuSiQue` (`n = 300`)**: Real multi-hop sample from `bdsaglam/musique` answerable validation split (`2,417` total).

Every single metric is directly auditable against the committed experiment logs in [`results/benchmark_summary.json`](results/benchmark_summary.json), [`results/evals/`](results/evals/) (`traces_mmlu.jsonl`, `traces_humaneval.jsonl`, `traces_multihop.jsonl`, `traces_commongen.jsonl`), [`results/ablation_analysis.json`](results/ablation_analysis.json), and [`results/stories/case_comparisons.json`](results/stories/case_comparisons.json). To run all four complete official splits (`15,606` tasks) in a single command, see the [One-Command Full Official Dataset Evaluation](#one-command-full-official-dataset-evaluation) section below.

### 1. Main Benchmark Results (1,757 Tasks Total)

| Category | Method | MMLU-Pro (`n=300`) | HumanEval+ (`n=164`, Full) | MuSiQue (`n=300`) | CommonGen (`n=993`, Full) | Macro Avg | Total Redundancy | Mem / Reas / Task (%) | Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-agent | Zero-shot | 76.0 ± 2.4 | 89.6 ± 2.4 | 65.6 ± 2.7 | 75.9 ± 0.8 | 76.8% | 0.0% | 0.0 / 0.0 / 0.0 | 568,621 |
| Single-agent | CoT | 78.0 ± 2.5 | 82.9 ± 3.0 | 72.0 ± 2.4 | 76.0 ± 0.8 | 77.2% | 0.0% | 0.0 / 0.0 / 0.0 | 854,078 |
| Single-agent | CoT-SC | 77.7 ± 2.5 | 86.0 ± 2.9 | 71.2 ± 2.4 | 76.4 ± 0.7 | 77.8% | 70.2% | 5.7 / 31.1 / 33.3 | 4,136,591 |
| Single-agent | Reflexion | 82.7 ± 2.2 | 88.4 ± 2.6 | 63.2 ± 2.5 | 83.5 ± 0.7 | 79.5% | 52.7% | 5.7 / 13.7 / 33.3 | 3,264,395 |
| Multi-agent (Flat) | Majority Voting | 79.7 ± 2.4 | 90.9 ± 2.4 | 69.7 ± 2.3 | 75.5 ± 0.8 | 79.0% | 70.5% | 5.7 / 31.5 / 33.3 | 2,933,641 |
| Multi-agent (Chain) | MetaGPT | 85.3 ± 2.1 | 89.6 ± 2.5 | 74.5 ± 2.4 | 82.5 ± 0.7 | 83.0% | 57.2% | 5.7 / 18.2 / 33.3 | 4,290,700 |
| Multi-agent (Debate) | AutoGen | 85.7 ± 2.0 | 93.3 ± 1.9 | 71.7 ± 2.4 | 81.8 ± 0.7 | 83.1% | 67.3% | 5.7 / 28.3 / 33.3 | 9,595,586 |
| Multi-agent (DAG) | MACNET | 85.7 ± 2.0 | 92.7 ± 2.0 | 73.8 ± 2.4 | 77.1 ± 0.8 | 82.3% | 54.6% | 5.7 / 15.6 / 33.3 | 5,792,271 |
| **D3MAS (Ours)** | **D³MAS** | **83.0 ± 2.2** | **90.9 ± 2.3** | **75.0 ± 2.2** | **85.1 ± 0.7** | **83.5%** | **24.2%** | **0.9 / 18.1 / 5.1** | **6,272,510** |

**Key Takeaways:**
- **Highest Overall Macro-Average**: Across 1,757 real tasks, D³MAS ranks **#1 overall at 83.5%**, outperforming all single-agent and multi-agent baselines (`AutoGen` 83.1%, `MetaGPT` 83.0%, `MACNET` 82.3%, `Reflexion` 79.5%, `Majority Voting` 79.0%) and leading outright on both **MuSiQue (`75.0%`)** and the **complete CommonGen validation split (`85.1%`, strict pass `82.1%`)**.
- **61.3% Redundancy Reduction**: Compared to the multi-agent baseline mean redundancy of **62.4%**, D³MAS lowers total knowledge redundancy to **24.2%** (**-61.3%** relative reduction), reducing memory redundancy to **0.9%** and task redundancy to **5.1%**. On multi-hop retrieval (`MuSiQue`), D³MAS cuts redundancy from **96.2%–99.6%** down to **39.2%**.
- **Superior Pareto Efficiency**: D³MAS consumes **6.27M** total tokens—**34.6% fewer tokens** than AutoGen (`9.60M`) while achieving higher overall accuracy—and cuts token usage by **51%** on MMLU-Pro, **57%** on HumanEval+, and **49%** on MuSiQue relative to AutoGen.

#### Research & Engineering Notes: Pitfalls, Hypotheses, and Next Steps

While scaling D³MAS from small pilot runs to the full 1,757-task evaluation, we ran into several instructive engineering and scientific pitfalls. We share them openly here so practitioners and researchers can understand both where the framework shines and what we are still refining:

1. **Pitfall 1 — Hard Memory Exclusion vs. Shared Bridge Evidence (`MuSiQue`):**
   *What happened:* Our first implementation of non-redundant memory strictly blacklisted any passage already retrieved by an upstream agent. On multi-hop questions, however, a bridge document is often needed by *both* Hop 1 and Hop 2, so hard exclusion starved downstream hops of essential facts.
   *Our fix:* Replacing hard blacklisting with soft duplicate damping plus hierarchical ancestor-bridge routing preserved cross-hop evidence while still slashing `MuSiQue` redundancy from **96.2%–99.6%** (baselines) down to **39.2%**, lifting D³MAS to **#1 (75.0%)** on `MuSiQue`.

2. **Pitfall 2 — Sequential Anchoring & Cramped Output Budgets (`MMLU-Pro`):**
   *What happened:* Decomposing quantitative STEM problems into a rigid linear chain (`t1 -> t2 -> t3`) with compact JSON reasoning steps caused strong anchoring bias—once `t1` made a rough early approximation, downstream verifiers tended to rationalize it rather than recompute, and tight synthesis token caps occasionally truncated derivations mid-step.
   *Our fix:* Switching analytical tasks to complementary independent branches (`t1`, `t2`) feeding a consensus-gated reconciler (`t3`) lifted accuracy significantly while keeping `MMLU-Pro` redundancy at **23.3%** (vs. **58.6%** for AutoGen) at half the token cost.

3. **Pitfall 3 — Early Consensus Blind Spots & Metric Variance (`MMLU-Pro`, `HumanEval+`):**
   *What we observed:* Even after the upgrade, compute-heavy debate/DAG baselines still edge ahead by **~2.4–2.7 points** on self-contained STEM (`83.0%` vs. `85.7%`) and coding (`90.9%` vs. `93.3%`) benchmarks by spending **2.0×–2.3× more tokens**. Our hypothesis is twofold: (i) when external retrieval redundancy is low, raw trial-and-error compute dominates; and (ii) when both complementary branches share the same subtle arithmetic or edge-case blind spot, our consensus gate short-circuits before an extra critique pass. We also noticed noticeable variance between small subsets and large/full splits, as well as sensitivity to hidden thinking-token budgets.

**What We Plan to Do Next (Toward the Final arXiv Camera-Ready Release):**
- **Adaptive Uncertainty-Triggered Gating:** Replace static branch-agreement cutoffs with uncertainty- and invariant-aware gating so easy consensus cases stay fast while high-risk numerical/code steps trigger targeted verification.
- **Multi-Backbone, Multi-Seed Stability Audit:** Benchmark across multiple LLM families (fast non-thinking and reasoning backbones) with repeated seeds to stabilize variance and report tight confidence intervals.
- **Full-Split Consolidation:** Expand large-scale sweeps across complete `MMLU-Pro` and `MuSiQue` splits and unify all refined findings into the upcoming arXiv camera-ready paper.

### 2. Component Ablation, Multi-Agent Capabilities & Robustness (`n = 25` per benchmark)

| Variant | MMLU-Pro (%) | HumanEval+ (%) | CommonGen (%) | Cooperation | Coordination | Total Redundancy |
|---|---:|---:|---:|---:|---:|---:|
| **D³MAS (Full)** | **76.0** | **100.0** | **90.2** | **81.6** | **79.6** | **31.6%** |
| w/o Task Layer | 68.0 | 96.0 | 91.9 | 90.3 | 91.7 | 0.4% |
| w/o Reasoning Layer | 68.0 | 100.0 | 88.0 | 66.2 | 60.7 | 69.3% |
| w/o Memory Layer | 72.0 | 100.0 | 92.3 | 81.1 | 79.1 | 31.9% |
| w/o Message Passing | 76.0 | 100.0 | 90.2 | 81.6 | 79.6 | 31.6% |
| Flat Architecture | 64.0 | 100.0 | 81.2 | 54.8 | 47.2 | 95.1% |

Removing the **Task Layer** collapses collaborative delegation into single-step execution and reduces MMLU-Pro accuracy by **-8.0%** and HumanEval+ by **-4.0%**. Removing the **Reasoning Layer** more than doubles redundancy (**31.6% -> 69.3%**) while dropping MMLU-Pro by **-8.0%**. Flattening the hierarchy (**Flat Architecture**) raises redundancy to **95.1%** while degrading MMLU-Pro by **-12.0%** and CommonGen by **-9.0%**.

Additional diagnostics logged in [`results/ablation_analysis.json`](results/ablation_analysis.json):
- **MAgIC 7-Dimension Evaluation**: D³MAS outperforms Vanilla across all 7 dimensions — **Judge** `86.7` vs `61.7` (`+25.0`), **Reason** `81.2` vs `69.6` (`+11.6`), **Decept** `85.0` vs `62.9` (`+22.1`), **Self-Aware** `74.6` vs `60.0` (`+14.6`), **Compre** `77.9` vs `66.2` (`+11.7`), **Coord** `71.2` vs `60.8` (`+10.4`), and **Rational** `82.1` vs `69.2` (`+12.9`).
- **Noisy Memory Robustness (`MuSiQue`, `n = 25`)**: Under 5% / 10% / 15% / 20% injected memory noise, D³MAS maintains **48.9% / 48.9% / 48.9% / 43.6%** vs. Flat Architecture's **37.6% / 41.6% / 37.6% / 37.6%** (up to **+11.3%** higher resilience).
- **Message-Passing Depth Sensitivity (`L ∈ {1, 2, 3, 5}`)**: Accuracy and cross-layer alignment peak at **`L = 2–3`** (`56.9%`, alignment `0.8476 / 0.8390`) before over-smoothing at `L = 5` (`52.9%`, alignment `0.8008`).

### 3. Evaluation Visualizations

| Redundancy & Coordination Efficiency | Per-Benchmark & Macro-Average Accuracy |
|---|---|
| ![Redundancy Breakdown](results/figures/fig1_redundancy_breakdown.png) | ![Main Accuracy](results/figures/fig2_main_accuracy.png) |

| Ablation Study | Accuracy vs. Token Pareto Frontier |
|---|---|
| ![Ablation Study](results/figures/fig3_ablation_study.png) | ![Pareto Frontier](results/figures/fig4_pareto_frontier.png) |

### 4. Representative Output Comparisons

Selected directly from [`results/stories/case_comparisons.json`](results/stories/case_comparisons.json):

**Case A — Multi-Hop Grounded Retrieval (`musique_2hop__27650_27628`, Reference: `Vitor Constâncio`)**
- *Query*: *"Who is the Vice-President of the body that began to increase their coverage of weaker debts?"*
- *Outcome*: `Zero-shot`, `MetaGPT` (`100.0%` redundancy, `5,909` tokens), `AutoGen` (`88.9%` redundancy, `13,916` tokens), and `MACNET` (`100.0%` redundancy, `6,776` tokens) all drift to the ungrounded distractor `Mike Pence` (`0.0%`). **D³MAS** retrieves 8 non-redundant grounded passages (`0.0%` total redundancy) and correctly outputs **`Vitor Constâncio`** (`100.0%`, `4,647` tokens — 3× fewer tokens than AutoGen).

**Case B — Non-Newtonian Heat Transfer (`mmlupro_engineering_11426`, Reference: `I: 135°F`)**
- *Outcome*: `Zero-shot` (`E`), `MetaGPT` (`F`, `55.6%` redundancy), `AutoGen` (`J`, `50.0%` redundancy, `13,877` tokens), and `MACNET` (`F`, `44.4%` redundancy) all miss the final bulk temperature, whereas **D³MAS** separates governing correlations, numerical integration, and consistency audit to reach **`I` (`135°F`, Score `100.0%`, Redundancy `22.2%`, `10,141` tokens)**.

**Case C — Constrained Concept Generation (`commongen_val_806`, Concepts: `hold, gun, shoot, flag, stand`)**

| Method | Score | Redundancy | Tokens | Generated Output |
|---|---:|---:|---:|---|
| Zero-shot | 28.3% | 0.0% | 130 | `He held the gun, shot the flag, and stood still.` |
| MetaGPT | 37.6% | 44.4% | 829 | `He held the starting gun, ready to shoot as the flag waved and fans stood in the stands.` |
| AutoGen | 36.1% | 66.7% | 2,462 | `He stood holding the gun and shot as the flag was raised at the ceremony.` |
| MACNET | 31.8% | 44.4% | 867 | `The guard held his gun, stood by the flag, and shot a warning.` |
| **D³MAS** | **93.0%** | **11.1%** | **2,876** | `At the range, she stands, holds the gun, shoots the target, and watches the flag drop.` |

Full structured comparisons and raw per-task traces are stored in [`results/COMPARISON_REPORT.md`](results/COMPARISON_REPORT.md) and [`results/evals/`](results/evals/).

---

## Benchmark Datasets & Full-Scale Loading

The repository bundles real official dataset entries in `data/benchmarks/*.jsonl`—including the **complete official test/validation splits for `HumanEval+` (164) and `CommonGen` (993)**, plus balanced/real sampled subsets for **`MMLU-Pro` (300)**, **`MuSiQue` (300)**, and **`ARC-Challenge` (100)**. Every JSONL entry preserves exact provenance metadata (`source_dataset`, `source_split`, `source_index`, `source_id`).

| Benchmark Key | Official Source Dataset | Official Split | Full Split Size | Bundled in Repo | Coverage | Local Path |
|---|---|---|---:|---:|---|---|
| `mmlu` | `TIGER-Lab/MMLU-Pro` | `test` | 12,032 | 300 | Balanced STEM subset (75×4) | `data/benchmarks/mmlu.jsonl` |
| `humaneval` | `evalplus/humanevalplus` | `test` | 164 | **164** | **100% Complete Split** | `data/benchmarks/humaneval.jsonl` |
| `multihop` | `bdsaglam/musique` | `validation (answerable)` | 2,417 | 300 | Real validation subset | `data/benchmarks/multihop.jsonl` |
| `commongen` | `allenai/common_gen` | `validation` | 993 | **993** | **100% Complete Split** | `data/benchmarks/commongen.jsonl` |
| `arc` | `allenai/ai2_arc` | `test (ARC-Challenge)` | 1,172 | 100 | Real test subset | `data/benchmarks/arc.jsonl` |

### One-Command Full Official Dataset Evaluation

Users with sufficient API budget can download and evaluate **100% of all four complete official HuggingFace splits (15,606 tasks)** with a single command:

```bash
# Option 1: Direct CLI one-liner (auto-downloads all complete splits and runs evaluation)
python scripts/run_benchmark.py --benchmarks mmlu humaneval multihop commongen --full-dataset

# Option 2: Via Makefile shortcut
make eval-full
```

You can also customize per-benchmark sizes or pull any split independently via `scripts/load_datasets.py`:

```bash
# Download complete official splits for all benchmarks without running evaluation yet (--limit 0)
python scripts/load_datasets.py --dataset all --limit 0 --refresh

# Evaluate with custom per-benchmark limits (0 = complete split)
python scripts/run_benchmark.py --benchmarks mmlu humaneval multihop commongen \
  --benchmark-limits mmlu=300 humaneval=0 multihop=300 commongen=0

# Import a custom local CSV or JSONL dataset
python scripts/load_datasets.py --dataset mmlu --local-file /path/to/custom.csv --output-dir data/custom
```

---

## Configuration & Parameter Bounds

All runtime parameters are validated via Pydantic in `d3mas/config.py` and configured via `configs/default.yaml` and `.env`:

| Parameter | Config Key | Default | Valid Range / Allowed Values | Description |
|---|---|---:|---|---|
| Model ID | `llm.model` | `deepseek-flash` | Any OpenAI-compatible model | Backbone LLM identifier |
| Temperature | `llm.temperature` | `0.2` | `[0.0, 2.0]` | Sampling temperature |
| Max Output Tokens | `llm.max_tokens` | `1536` | `[16, ∞)` | Per-call completion token cap |
| Thinking Mode | `llm.thinking_mode` | `disabled` | `disabled` \| `enabled` | Controls optional hidden reasoning tokens |
| API Concurrency | `llm.concurrency` | `8` (CLI `64`) | `[1, ∞)` | Max concurrent async LLM requests |
| Embedding Backend | `embedding.backend` | `fastembed` | `fastembed` \| `tfidf_svd` | Local ONNX embeddings or offline fallback |
| Embedding Dimension | `embedding.dim` | `512` | `[64, 2048]` | Projected shared representation dimension |
| Execution Mode | `architecture.mode` | `full` | `full` \| `base` | Enables or disables hierarchical/hypergraph modules |
| Specialist Agent Pool | `architecture.num_agents` | `6` | `[2, 12]` | Number of role-specialized agents |
| Max Sub-tasks | `architecture.max_subtasks` | `3` (schema `4`) | `[1, 8]` | Maximum decomposed sub-tasks per query |
| Decomposition Depth | `architecture.max_decomp_depth` | `2` | `[1, 4]` | Maximum task hierarchy depth |
| Memory Top-k | `architecture.top_k_memory` | `5` | `[1, 25]` | Memory units retrieved per sub-task |
| Similarity Threshold | `architecture.similarity_threshold` | `0.65` | `[0.0, 1.0]` | Minimum relevance for memory links |
| Reasoning Dedup Gate | `architecture.reasoning_redundancy_threshold` | `0.85` | `[0.0, 1.0]` | Cosine threshold for reasoning reuse/gating |
| Task Dedup Threshold | `architecture.task_redundancy_threshold` | `0.80` | `[0.0, 1.0]` | Cosine threshold for sibling sub-task pruning |
| Message Passing Layers | `architecture.message_passing_layers` | `3` | `[0, 10]` | Number of cross-layer propagation layers |
| Max MP Iterations | `architecture.max_message_passing_iters` | `5` | `[1, 15]` | Upper bound on iterative convergence rounds |
| Convergence Tolerance | `architecture.convergence_eps` | `1e-3` | `(0, ∞)` | Early-stopping delta for embedding updates |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/bhxdianzhang-droid/D3MAS.git
cd D3MAS

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Configure API Credentials

```bash
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY (or any OpenAI-compatible endpoint via DEEPSEEK_BASE_URL)
```

### 3. CLI Usage

```bash
# Solve a single query with full graph telemetry
d3mas solve "In which city is the university where Albert Einstein earned his doctorate located?" --task-type multihop

# Start the interactive Web Playground & REST API on http://0.0.0.0:8000
d3mas serve --host 0.0.0.0 --port 8000
```

### 4. Run Evaluations, Plots & Unit Tests

```bash
# Run unit tests (fully offline, zero API calls required)
pytest tests/ -v

# Quick low-cost verification (25 items per benchmark)
make eval-quick

# Standard evaluation matching the reported 1,757-task benchmark table
make eval

# Full evaluation across all 15,606 official benchmark tasks
make eval-full

# Run ablation, MAgIC 7-dim, noisy-memory robustness & sensitivity analysis
make ablation

# Regenerate charts and structured comparison report
make plots && make report
```

---

## Linux Server Deployment

D³MAS ships with turnkey Linux server deployment scripts, `systemd` and `Nginx` templates, and Docker packaging.

### Option A: One-Click Native Linux Deployment (`scripts/deploy_linux.sh`)

```bash
git clone https://github.com/bhxdianzhang-droid/D3MAS.git /opt/d3mas
cd /opt/d3mas
cp .env.example .env && nano .env   # Set DEEPSEEK_API_KEY

# Install dependencies and start Uvicorn immediately
bash scripts/deploy_linux.sh

# Or install and enable as a managed systemd background service
INSTALL_SYSTEMD=1 bash scripts/deploy_linux.sh
```

To place Nginx in front of the API service on port 80:

```bash
sudo cp deploy/nginx-d3mas.conf /etc/nginx/sites-available/d3mas
sudo ln -sf /etc/nginx/sites-available/d3mas /etc/nginx/sites-enabled/d3mas
sudo nginx -t && sudo systemctl reload nginx
```

### Option B: Docker & Docker Compose

```bash
cp .env.example .env   # Set DEEPSEEK_API_KEY
docker compose up -d --build
curl http://localhost:8000/api/health
```

### REST API Endpoints

- `GET /` — Interactive D³MAS Three-Layer Graph Playground UI
- `GET /api/health` — Service health, active model, and embedding configuration
- `POST /api/solve` — Execute D³MAS on a query (`query`, `task_type`, `mode`, optional `memory_facts`)
- `POST /api/compare` — Compare D³MAS output, redundancy, and token telemetry on a custom query

An optional CI workflow template is included at [`deploy/github-actions-ci.yml`](deploy/github-actions-ci.yml).

---

## Citation

If you find D³MAS useful in your research, please cite our AAMAS 2026 paper:

```bibtex
@inproceedings{zhang2026d3mas,
  title     = {D3MAS: Decompose, Deduce, and Distribute for Enhanced Knowledge Sharing in Multi-Agent Systems},
  author    = {Zhang, Heng and Shi, Yuling and Gu, Xiaodong and You, Haochen and Zhang, Zijian and Gan, Lubin and Yuan, Yilei and Huang, Jin},
  booktitle = {Proceedings of the 25th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2026)},
  year      = {2026},
  publisher = {IFAAMAS},
  doi       = {10.65109/WQMU8577}
}
```

## License

This project is released under the [MIT License](LICENSE).
