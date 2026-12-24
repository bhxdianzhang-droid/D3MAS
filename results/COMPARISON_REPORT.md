# D³MAS Evaluation & Architectural Summary

- **Model**: `deepseek-flash` (`thinking_mode=disabled`)
- **Embeddings**: `BAAI/bge-small-en-v1.5` ($d=512$)
- **Benchmarks**: `TIGER-Lab/MMLU-Pro` (`n=300`), `evalplus/humanevalplus` (`n=164`, full official test split), `bdsaglam/musique` (`n=300`), and `allenai/common_gen` (`n=993`, full official validation split) — **1757 total tasks**.

## 1. Main Benchmark Evaluation

D³MAS achieves **83.5%** macro-average accuracy while reducing multi-agent knowledge redundancy from an average of **62.4%** down to **24.2%** (**-61.3%** relative reduction).

| Category | Method | MMLU | HUMANEVAL | MULTIHOP | COMMONGEN | Macro Avg | Total Redund (%) | Mem / Reas / Task (%) | Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-agent | Zero-shot | 76.0 ± 2.4 | 89.6 ± 2.4 | 65.6 ± 2.7 | 75.9 ± 0.8 | 76.8% | 0.0% | 0.0 / 0.0 / 0.0 | 568,621 |
| Single-agent | CoT | 78.0 ± 2.5 | 82.9 ± 3.0 | 72.0 ± 2.4 | 76.0 ± 0.8 | 77.2% | 0.0% | 0.0 / 0.0 / 0.0 | 854,078 |
| Single-agent | CoT-SC | 77.7 ± 2.5 | 86.0 ± 2.9 | 71.2 ± 2.4 | 76.4 ± 0.7 | 77.8% | 70.2% | 5.7 / 31.1 / 33.3 | 4,136,591 |
| Single-agent | Reflexion | 82.7 ± 2.2 | 88.4 ± 2.6 | 63.2 ± 2.5 | 83.5 ± 0.7 | 79.5% | 52.7% | 5.7 / 13.7 / 33.3 | 3,264,395 |
| Multi-agent (Flat) | Majority Voting | 79.7 ± 2.4 | 90.9 ± 2.4 | 69.7 ± 2.3 | 75.5 ± 0.8 | 79.0% | 70.5% | 5.7 / 31.5 / 33.3 | 2,933,641 |
| Multi-agent (Chain) | MetaGPT | 85.3 ± 2.1 | 89.6 ± 2.5 | 74.5 ± 2.4 | 82.5 ± 0.7 | 83.0% | 57.2% | 5.7 / 18.2 / 33.3 | 4,290,700 |
| Multi-agent (Debate) | AutoGen | 85.7 ± 2.0 | 93.3 ± 1.9 | 71.7 ± 2.4 | 81.8 ± 0.7 | 83.1% | 67.3% | 5.7 / 28.3 / 33.3 | 9,595,586 |
| Multi-agent (DAG) | MACNET | 85.7 ± 2.0 | 92.7 ± 2.0 | 73.8 ± 2.4 | 77.1 ± 0.8 | 82.3% | 54.6% | 5.7 / 15.6 / 33.3 | 5,792,271 |
| D3MAS (Ours) | **D³MAS (Ours)** | **83.0 ± 2.2** | **90.9 ± 2.3** | **75.0 ± 2.2** | **85.1 ± 0.7** | **83.5%** | 24.2% | 0.9 / 18.1 / 5.1 | 6,272,510 |

## 2. Ablation Study

| Variant | MMLU-Pro (%) | HumanEval+ (%) | CommonGen (%) | Cooper. | Coord. | Redundancy (%) |
|---|---:|---:|---:|---:|---:|---:|
| **D³MAS (Full)** | **76.0** | **100.0** | **90.2** | 81.6 | 79.6 | 31.6% |
| w/o Task Layer | 68.0 | 96.0 | 91.9 | 90.3 | 91.7 | 0.4% |
| w/o Reasoning Layer | 68.0 | 100.0 | 88.0 | 66.2 | 60.7 | 69.3% |
| w/o Memory Layer | 72.0 | 100.0 | 92.3 | 81.1 | 79.1 | 31.9% |
| w/o Message Passing | 76.0 | 100.0 | 90.2 | 81.6 | 79.6 | 31.6% |
| Flat Architecture | 64.0 | 100.0 | 81.2 | 54.8 | 47.2 | 95.1% |

## 3. Representative Output Comparisons

### Example 1: [MMLU] `mmlupro_engineering_11426`

- **Query**: [MMLU-Pro | Category: Engineering] Question: A non-Newtonian power-law fluid is flowing in a tube which is heatedby steam condensing outside the tube. Calculate the outletbulk fluid temperature for laminar flow, given the followingdata. Rat
- **Reference**: `I`

| Method | Score | Redundancy (%) | Tokens | Output Preview |
|---|---:|---:|---:|---|
| Zero-shot | 0.0% | 0.0% | 397 | `E` |
| MetaGPT | 0.0% | 55.6% | 7,905 | `F` |
| AutoGen | 0.0% | 50.0% | 13,877 | `J` |
| MACNET | 0.0% | 44.4% | 10,050 | `F` |
| **D³MAS (Ours)** | **100.0%** | **22.2%** | **10,141** | `I` |

### Example 2: [COMMONGEN] `commongen_val_806`

- **Query**: Write ONE short, natural, everyday English sentence (strictly 1 sentence, <= 20 words) that uses ALL of these concepts: hold, gun, shoot, flag, stand. Requirements: include every concept (exact word or natural inflection) in a realistic eve
- **Reference**: `{"concepts": ["hold", "gun", "shoot", "flag", "stand"], "targets": ["The man stands by a flag holds his gun and shoots.", "Under a flag, a person holds a gun and shoots while stand`

| Method | Score | Redundancy (%) | Tokens | Output Preview |
|---|---:|---:|---:|---|
| Zero-shot | 28.3% | 0.0% | 130 | `He held the gun, shot the flag, and stood still.` |
| MetaGPT | 37.6% | 44.4% | 829 | `He held the starting gun, ready to shoot as the flag waved and fans stood in the stands.` |
| AutoGen | 36.1% | 66.7% | 2,462 | `He stood holding the gun and shot as the flag was raised at the ceremony.` |
| MACNET | 31.8% | 44.4% | 867 | `The guard held his gun, stood by the flag, and shot a warning.` |
| **D³MAS (Ours)** | **93.0%** | **11.1%** | **2,876** | `At the range, she stands, holds the gun, shoots the target, and watches the flag drop.` |
