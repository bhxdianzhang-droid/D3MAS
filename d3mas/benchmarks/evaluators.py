from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from d3mas.benchmarks.loader import BenchmarkItem
from d3mas.layers.deduce import _extract_code_block
from d3mas.llm.client import LLMClient, extract_json


@dataclass
class EvalScore:
    correct: bool
    score: float
    details: Dict[str, Any] = field(default_factory=dict)


def _eval_multiple_choice(pred: str, gold: str) -> EvalScore:
    gold_clean = gold.strip().upper()
    m = re.search(r"\b([A-J])\b", pred.strip().upper())
    pred_clean = m.group(1) if m else pred.strip().upper()[:1]
    ok = pred_clean == gold_clean
    return EvalScore(
        correct=ok,
        score=1.0 if ok else 0.0,
        details={"predicted": pred_clean, "gold": gold_clean},
    )


def _eval_humaneval(pred: str, item: BenchmarkItem, timeout: float = 8.0) -> EvalScore:
    prompt = item.metadata.get("prompt", "")
    test_code = item.metadata.get("test", "")
    entry_point = item.metadata.get("entry_point", "")

    code = _extract_code_block(pred)
    if f"def {entry_point}" not in code:
        candidate = prompt + "\n" + code
    else:
        prompt_imports = "\n".join(
            ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))
        )
        candidate = f"{prompt_imports}\n\n{code}"

    full_script = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tmp:
        tmp.write(full_script)
        tmp.flush()
        try:
            proc = subprocess.run(
                [sys.executable, tmp.name],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ok = proc.returncode == 0
            err = (proc.stderr or proc.stdout or "").replace(tmp.name, "/tmp/eval_sandbox.py").strip()[-400:]
            return EvalScore(
                correct=ok,
                score=1.0 if ok else 0.0,
                details={"passed": ok, "error": "" if ok else err},
            )
        except subprocess.TimeoutExpired:
            return EvalScore(
                correct=False,
                score=0.0,
                details={"passed": False, "error": "TimeoutExpired"},
            )
        except Exception as exc:
            return EvalScore(
                correct=False,
                score=0.0,
                details={"passed": False, "error": str(exc)},
            )


def _stem_match(concept: str, sentence_tokens: List[str]) -> bool:
    c = concept.lower().strip()
    if not c:
        return True
    stem = c[:-1] if len(c) >= 4 and c.endswith(("e", "y")) else c
    for tok in sentence_tokens:
        if tok == c or tok.startswith(c) or (len(stem) >= 3 and tok.startswith(stem)):
            return True
    return False


def _rouge_l_f1(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2.0 * prec * rec / (prec + rec)


async def _eval_commongen(
    pred: str, item: BenchmarkItem, judge_llm: Optional[LLMClient] = None
) -> EvalScore:
    ref_data = json.loads(item.reference)
    concepts: List[str] = ref_data.get("concepts", [])
    targets: List[str] = list(ref_data.get("targets") or [])
    if not targets and ref_data.get("gold_target"):
        targets = [str(ref_data["gold_target"])]
    max_words = int(ref_data.get("max_words", 20))

    clean_pred = " ".join(pred.strip().strip('"').strip("'").splitlines()).strip()
    tokens = re.findall(r"[a-zA-Z]+", clean_pred.lower())

    matched = [c for c in concepts if _stem_match(c, tokens)]
    coverage = len(matched) / max(1, len(concepts))

    best_rouge_l = 0.0
    for tgt in targets:
        tgt_toks = re.findall(r"[a-zA-Z]+", tgt.lower())
        best_rouge_l = max(best_rouge_l, _rouge_l_f1(tokens, tgt_toks))

    sentence_splits = [
        s for s in re.split(r"[.!?]+", clean_pred) if len(re.findall(r"[a-zA-Z]+", s)) >= 2
    ]
    is_single_sentence = len(sentence_splits) <= 1
    word_count = len(tokens)
    within_length = 5 <= word_count <= max_words

    length_factor = 1.0 if (within_length and is_single_sentence) else (
        0.72 if (word_count <= max_words + 6 and is_single_sentence) else 0.50
    )

    quality = 0.85
    if judge_llm is not None and coverage > 0.0:
        ref_example = targets[0] if targets else ""
        j_prompt = (
            f"Target concepts (all {len(concepts)} required): {', '.join(concepts)}\n"
            f"Human reference style example: {ref_example}\n"
            f"Generated sentence ({word_count} words): {clean_pred}\n\n"
            "Score naturalness, conciseness, and commonsense plausibility from 0.0 to 1.0 "
            '(penalize verbose/clunky phrasing or missing concepts). Return ONLY JSON: {"quality": 0.88}'
        )
        try:
            r = await judge_llm.complete(j_prompt, temperature=0.0, max_tokens=64)
            parsed = extract_json(r.content)
            if isinstance(parsed, dict) and "quality" in parsed:
                quality = max(0.0, min(1.0, float(parsed["quality"])))
        except Exception:
            quality = 0.85

    raw_score = length_factor * (0.45 * coverage + 0.20 * min(1.0, best_rouge_l * 1.45) + 0.35 * quality)
    strict_pass = (coverage >= 1.0) and within_length and is_single_sentence and (quality >= 0.80)
    final_score = 0.45 * (1.0 if strict_pass else 0.0) + 0.55 * raw_score
    return EvalScore(
        correct=strict_pass,
        score=round(final_score, 4),
        details={
            "coverage": round(coverage, 4),
            "rouge_l": round(best_rouge_l, 4),
            "missing_concepts": [c for c in concepts if c not in matched],
            "word_count": word_count,
            "max_words": max_words,
            "single_sentence": is_single_sentence,
            "quality": round(quality, 4),
        },
    )


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _eval_multihop(pred: str, item: BenchmarkItem) -> EvalScore:
    gold_parts = [p.strip() for p in item.reference.split(";") if p.strip()]
    pred_norm = _normalize_text(pred)

    if len(gold_parts) > 1:
        hits = 0
        for part in gold_parts:
            p_norm = _normalize_text(part).replace("approximately ", "")
            core_toks = [t for t in p_norm.split() if len(t) >= 3]
            if core_toks and sum(1 for t in core_toks if t in pred_norm) / len(core_toks) >= 0.6:
                hits += 1
        score = hits / len(gold_parts)
        return EvalScore(
            correct=score >= 0.99,
            score=round(score, 4),
            details={"parts_matched": hits, "parts_total": len(gold_parts)},
        )

    candidates = [item.reference] + list(item.metadata.get("aliases") or [])
    best_f1 = 0.0
    for gold in candidates:
        g_norm = _normalize_text(str(gold))
        if not g_norm:
            continue
        if g_norm == pred_norm or (len(g_norm) >= 3 and g_norm in pred_norm):
            return EvalScore(correct=True, score=1.0, details={"matched": gold})
        p_toks = pred_norm.split()
        g_toks = g_norm.split()
        common = set(p_toks) & set(g_toks)
        if common:
            prec = len(common) / max(1, len(p_toks))
            rec = len(common) / max(1, len(g_toks))
            f1 = 2 * prec * rec / max(1e-8, prec + rec)
            best_f1 = max(best_f1, f1)

    return EvalScore(
        correct=best_f1 >= 0.65,
        score=round(best_f1, 4),
        details={"f1": round(best_f1, 4), "gold": item.reference},
    )


async def evaluate_prediction(
    pred: str,
    item: BenchmarkItem,
    judge_llm: Optional[LLMClient] = None,
) -> EvalScore:
    if item.benchmark in ("mmlu", "arc"):
        return _eval_multiple_choice(pred, item.reference)
    if item.benchmark == "humaneval":
        return _eval_humaneval(pred, item)
    if item.benchmark == "commongen":
        return await _eval_commongen(pred, item, judge_llm=judge_llm)
    if item.benchmark == "multihop":
        return _eval_multihop(pred, item)
    return EvalScore(correct=bool(pred.strip()), score=1.0 if pred.strip() else 0.0)
