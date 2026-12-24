import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from d3mas.benchmarks.loader import BenchmarkItem, _save_items, load_benchmark


def load_local_file(path: Path, benchmark: str, limit: int = 0) -> List[BenchmarkItem]:
    items: List[BenchmarkItem] = []
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit > 0 and len(items) >= limit:
                    break
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                items.append(_row_to_item(row, benchmark, path.name, idx))
    elif suffix == ".csv":
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                if limit > 0 and len(items) >= limit:
                    break
                items.append(_row_to_item(row, benchmark, path.name, idx))
    else:
        raise ValueError(f"Unsupported local file format: {suffix}. Expected .csv or .jsonl")
    return items


def _row_to_item(row: Dict, benchmark: str, source_name: str, idx: int) -> BenchmarkItem:
    item_id = str(row.get("item_id") or row.get("id") or f"{benchmark}_local_{idx:04d}")
    query = str(row.get("query") or row.get("question") or row.get("prompt") or "").strip()
    reference = str(row.get("reference") or row.get("answer") or row.get("target") or "").strip()
    facts_raw = row.get("memory_facts") or row.get("context") or []
    if isinstance(facts_raw, str):
        try:
            parsed = json.loads(facts_raw)
            memory_facts = [str(x) for x in parsed] if isinstance(parsed, list) else [facts_raw]
        except json.JSONDecodeError:
            memory_facts = [s.strip() for s in facts_raw.split("||") if s.strip()]
    elif isinstance(facts_raw, list):
        memory_facts = [str(x) for x in facts_raw]
    else:
        memory_facts = []
    return BenchmarkItem(
        item_id=item_id,
        benchmark=benchmark,
        source_dataset=str(row.get("source_dataset") or f"local:{source_name}"),
        source_split=str(row.get("source_split") or "custom"),
        source_index=int(row.get("source_index", idx)),
        source_id=str(row.get("source_id") or item_id),
        query=query,
        reference=reference,
        memory_facts=memory_facts,
        metadata={k: v for k, v in row.items() if k not in ("item_id", "query", "reference", "memory_facts")},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load official HuggingFace datasets at any scale (or import local CSV/JSONL) into D3MAS JSONL format."
    )
    parser.add_argument(
        "--dataset",
        choices=["mmlu", "humaneval", "multihop", "commongen", "arc", "all"],
        default="all",
    )
    parser.add_argument("--limit", type=int, default=100, help="Items per dataset (0 = full official split)")
    parser.add_argument("--refresh", action="store_true", help="Force re-download from HuggingFace")
    parser.add_argument("--local-file", type=str, default=None, help="Optional local CSV or JSONL dataset file")
    parser.add_argument("--output-dir", type=str, default="data/benchmarks")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.local_file:
        if args.dataset == "all":
            raise ValueError("Specify a concrete --dataset name when importing --local-file")
        src = Path(args.local_file)
        items = load_local_file(src, benchmark=args.dataset, limit=args.limit)
        out_path = out_dir / f"{args.dataset}.jsonl"
        _save_items(out_path, items)
        print(f"Imported {len(items)} items from {src} -> {out_path}")
        return

    targets = ["mmlu", "humaneval", "multihop", "commongen", "arc"] if args.dataset == "all" else [args.dataset]
    for name in targets:
        items = load_benchmark(name, limit=args.limit, refresh=args.refresh)
        out_path = out_dir / f"{name}.jsonl"
        _save_items(out_path, items)
        sample = items[0] if items else None
        src_desc = f"{sample.source_dataset} [{sample.source_split}]" if sample else "empty"
        print(f"Saved {len(items)} items for '{name}' ({src_desc}) -> {out_path}")


if __name__ == "__main__":
    main()
