import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "benchmarks"


@dataclass
class BenchmarkItem:
    item_id: str
    benchmark: str
    query: str
    reference: str
    source_dataset: str = ""
    source_split: str = ""
    source_index: int = -1
    source_id: str = ""
    memory_facts: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "benchmark": self.benchmark,
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "source_index": self.source_index,
            "source_id": self.source_id,
            "query": self.query,
            "reference": self.reference,
            "memory_facts": self.memory_facts,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkItem":
        meta = dict(data.get("metadata") or {})
        return cls(
            item_id=str(data["item_id"]),
            benchmark=str(data["benchmark"]),
            query=str(data["query"]),
            reference=str(data["reference"]),
            source_dataset=str(data.get("source_dataset") or meta.get("source_dataset") or ""),
            source_split=str(data.get("source_split") or meta.get("source_split") or ""),
            source_index=int(data.get("source_index", -1)),
            source_id=str(data.get("source_id") or data["item_id"]),
            memory_facts=list(data.get("memory_facts") or []),
            metadata=meta,
        )


def _save_items(path: Path, items: List[BenchmarkItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")


def _load_items(path: Path) -> List[BenchmarkItem]:
    items: List[BenchmarkItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(BenchmarkItem.from_dict(json.loads(line)))
    return items


def _fetch_mmlu_pro(limit: int = 25) -> List[BenchmarkItem]:
    from datasets import load_dataset

    target_cats = ["math", "physics", "engineering", "computer science"]
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")

    if limit <= 0:
        items: List[BenchmarkItem] = []
        for idx, row in enumerate(ds):
            opts = row["options"][:10]
            ans_letter = str(row["answer"]).strip().upper()
            cat = str(row.get("category", "")).lower()
            choice_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts))
            q_text = f"[MMLU-Pro | Category: {cat.title()}]\nQuestion: {row['question']}\n\nChoices:\n{choice_lines}"
            items.append(
                BenchmarkItem(
                    item_id=f"mmlupro_{cat.replace(' ', '_')}_{row['question_id']}",
                    benchmark="mmlu",
                    source_dataset="TIGER-Lab/MMLU-Pro",
                    source_split="test",
                    source_index=idx,
                    source_id=str(row["question_id"]),
                    query=q_text,
                    reference=ans_letter,
                    metadata={"category": cat, "question_id": row["question_id"], "num_choices": len(opts)},
                )
            )
        return items

    per_cat = max(4, (limit + len(target_cats) - 1) // len(target_cats))
    buckets: Dict[str, List[tuple[int, dict]]] = {c: [] for c in target_cats}
    fallback_buckets: Dict[str, List[tuple[int, dict]]] = {c: [] for c in target_cats}
    for idx, row in enumerate(ds):
        cat = str(row.get("category", "")).lower()
        if cat in buckets and len(row.get("options", [])) == 10:
            if len(row.get("question", "")) >= 120 and len(buckets[cat]) < per_cat * 8:
                buckets[cat].append((idx, row))
            elif len(fallback_buckets[cat]) < per_cat * 4:
                fallback_buckets[cat].append((idx, row))
        if all(len(v) >= per_cat * 8 for v in buckets.values()):
            break

    cat_lists: Dict[str, List[BenchmarkItem]] = {c: [] for c in target_cats}
    for cat in target_cats:
        pool = list(buckets[cat])
        if len(pool) < per_cat:
            seen_idx = {i for i, _ in pool}
            for pair in fallback_buckets[cat]:
                if pair[0] not in seen_idx:
                    pool.append(pair)
                    seen_idx.add(pair[0])
        rows = sorted(
            pool,
            key=lambda pair: (
                sum(ch.isdigit() or ch in "=^$()\\/" for ch in pair[1]["question"]),
                len(pair[1]["question"]),
            ),
            reverse=True,
        )[:per_cat]
        for orig_idx, row in rows:
            opts = row["options"][:10]
            ans_letter = str(row["answer"]).strip().upper()
            choice_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts))
            q_text = f"[MMLU-Pro | Category: {cat.title()}]\nQuestion: {row['question']}\n\nChoices:\n{choice_lines}"
            cat_lists[cat].append(
                BenchmarkItem(
                    item_id=f"mmlupro_{cat.replace(' ', '_')}_{row['question_id']}",
                    benchmark="mmlu",
                    source_dataset="TIGER-Lab/MMLU-Pro",
                    source_split="test",
                    source_index=orig_idx,
                    source_id=str(row["question_id"]),
                    query=q_text,
                    reference=ans_letter,
                    metadata={"category": cat, "question_id": row["question_id"], "num_choices": len(opts)},
                )
            )
    items = []
    for i in range(per_cat):
        for cat in target_cats:
            if i < len(cat_lists[cat]) and len(items) < limit:
                items.append(cat_lists[cat][i])
    return items[:limit]


def _fetch_humaneval_plus(limit: int = 25) -> List[BenchmarkItem]:
    from datasets import load_dataset

    ds = load_dataset("evalplus/humanevalplus", split="test")
    indexed_rows = list(enumerate(ds))
    if limit > 0:
        indexed_rows.sort(key=lambda pair: len(pair[1]["canonical_solution"]), reverse=True)
        selected = indexed_rows[:limit]
    else:
        selected = indexed_rows

    items: List[BenchmarkItem] = []
    for orig_idx, row in selected:
        items.append(
            BenchmarkItem(
                item_id=row["task_id"].replace("/", "_"),
                benchmark="humaneval",
                source_dataset="evalplus/humanevalplus",
                source_split="test",
                source_index=orig_idx,
                source_id=str(row["task_id"]),
                query=(
                    "Complete the following Python function accurately so it handles ALL boundary, "
                    "type, precision, and algorithmic edge cases:\n\n"
                    f"```python\n{row['prompt']}\n```"
                ),
                reference=row["canonical_solution"],
                metadata={
                    "task_id": row["task_id"],
                    "prompt": row["prompt"],
                    "test": row["test"],
                    "entry_point": row["entry_point"],
                },
            )
        )
    return items


def _fetch_musique(limit: int = 25) -> List[BenchmarkItem]:
    from datasets import load_dataset

    items: List[BenchmarkItem] = []
    ds = load_dataset("bdsaglam/musique", "answerable", split="validation")
    candidates: List[tuple[int, dict]] = []
    cand_ids = set()
    scan_cap = max(500, limit * 4) if limit > 0 else len(ds)
    for idx in range(min(scan_cap, len(ds))):
        row = ds[idx]
        decomp = row.get("question_decomposition") or []
        paras = row.get("paragraphs") or []
        if limit <= 0 or (len(decomp) >= 3 and len(paras) >= 15):
            rid = str(row["id"])
            if rid not in cand_ids:
                cand_ids.add(rid)
                candidates.append((idx, row))
        if limit > 0 and len(candidates) >= limit * 2:
            break

    if limit > 0 and len(candidates) < limit:
        for idx, row in enumerate(ds):
            if len(candidates) >= limit * 2:
                break
            rid = str(row["id"])
            if rid not in cand_ids and len(row.get("paragraphs") or []) >= 15:
                cand_ids.add(rid)
                candidates.append((idx, row))

    seen_ids = set()
    for orig_idx, row in candidates:
        if limit > 0 and len(items) >= limit:
            break
        rid = str(row["id"])
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        paras = row["paragraphs"]
        facts = [f"{p['title']}: {p['paragraph_text']}" for p in paras]
        items.append(
            BenchmarkItem(
                item_id=f"musique_{rid}",
                benchmark="multihop",
                source_dataset="bdsaglam/musique",
                source_split="validation (answerable)",
                source_index=orig_idx,
                source_id=rid,
                query=row["question"],
                reference=str(row["answer"]),
                memory_facts=facts,
                metadata={
                    "hops": len(row.get("question_decomposition") or []),
                    "aliases": list(row.get("answer_aliases") or []),
                    "num_passages": len(facts),
                },
            )
        )
    return items[:limit] if limit > 0 else items


def _fetch_commongen_official(limit: int = 25) -> List[BenchmarkItem]:
    import io
    import time
    import httpx
    import pandas as pd

    parquet_url = (
        "https://huggingface.co/api/datasets/allenai/common_gen/parquet/default/validation/0.parquet"
    )
    last_err = None
    df = None
    for attempt in range(5):
        try:
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                resp = client.get(parquet_url)
                resp.raise_for_status()
                df = pd.read_parquet(io.BytesIO(resp.content))
                break
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 ** attempt, 8.0))
    if df is None:
        raise RuntimeError(f"Failed to download CommonGen parquet: {last_err}")
    grouped = (
        df.groupby("concept_set_idx")
        .agg({"concepts": "first", "target": list})
        .reset_index()
    )
    grouped["n_concepts"] = grouped["concepts"].apply(len)
    subset = grouped[grouped["n_concepts"] >= 5].reset_index(drop=True) if limit > 0 else grouped

    slice_df = subset.iloc[:limit] if limit > 0 else subset
    items: List[BenchmarkItem] = []
    for _, row in slice_df.iterrows():
        cidx = int(row["concept_set_idx"])
        concepts = [str(c) for c in list(row["concepts"])]
        targets = [str(t) for t in list(row["target"])]
        items.append(
            BenchmarkItem(
                item_id=f"commongen_val_{cidx}",
                benchmark="commongen",
                source_dataset="allenai/common_gen",
                source_split="validation",
                source_index=cidx,
                source_id=str(cidx),
                query=(
                    "Write ONE short, natural, everyday English sentence (strictly 1 sentence, <= 20 words) "
                    f"that uses ALL of these concepts: {', '.join(concepts)}.\n"
                    "Requirements: include every concept (exact word or natural inflection) in a realistic "
                    "everyday scene matching standard concise caption style."
                ),
                reference=json.dumps({"concepts": concepts, "targets": targets, "max_words": 20}),
                metadata={
                    "concept_set_idx": cidx,
                    "concepts": concepts,
                    "targets": targets,
                    "max_words": 20,
                },
            )
        )
    return items


def _fetch_arc(limit: int = 25) -> List[BenchmarkItem]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", streaming=True)
    candidates: List[tuple[int, dict]] = []
    scan_cap = max(400, limit * 4) if limit > 0 else 100000
    for idx, row in enumerate(ds):
        if idx >= scan_cap:
            break
        labels = row["choices"]["label"]
        if set(labels) <= {"A", "B", "C", "D", "E"}:
            candidates.append((idx, row))
    if limit > 0:
        candidates.sort(key=lambda pair: len(pair[1]["question"]), reverse=True)
        selected = candidates[:limit]
    else:
        selected = candidates

    items: List[BenchmarkItem] = []
    for orig_idx, row in selected:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        choice_lines = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
        q_text = f"Science Question: {row['question']}\n\nChoices:\n{choice_lines}"
        items.append(
            BenchmarkItem(
                item_id=f"arc_{row['id']}",
                benchmark="arc",
                source_dataset="allenai/ai2_arc",
                source_split="test (ARC-Challenge)",
                source_index=orig_idx,
                source_id=str(row["id"]),
                query=q_text,
                reference=str(row["answerKey"]).strip().upper(),
                metadata={"arc_id": row["id"], "labels": labels},
            )
        )
    return items


def load_benchmark(
    name: str,
    limit: int = 20,
    refresh: bool = False,
) -> List[BenchmarkItem]:
    name = name.lower()
    cache_file = DATA_DIR / f"{name}.jsonl"
    if cache_file.exists() and not refresh:
        cached = _load_items(cache_file)
        if limit <= 0 or len(cached) >= limit:
            return cached if limit <= 0 else cached[:limit]

    fetchers = {
        "mmlu": _fetch_mmlu_pro,
        "humaneval": _fetch_humaneval_plus,
        "multihop": _fetch_musique,
        "commongen": _fetch_commongen_official,
        "arc": _fetch_arc,
    }
    if name not in fetchers:
        raise ValueError(f"Unknown benchmark '{name}'. Supported: {list(fetchers)}")

    fetch_n = 0 if limit <= 0 else max(limit, 25)
    items = fetchers[name](limit=fetch_n)
    _save_items(cache_file, items)
    return items if limit <= 0 else items[:limit]


def prepare_all_benchmarks(limit_per_benchmark: int = 25, refresh: bool = False) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for name in ("mmlu", "humaneval", "multihop", "commongen", "arc"):
        items = load_benchmark(name, limit=limit_per_benchmark, refresh=refresh)
        counts[name] = len(items)
    return counts
