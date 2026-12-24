from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from d3mas.config import LLMConfig


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    model: str = ""


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    total_latency_ms: float = 0.0

    def record(self, resp: LLMResponse) -> None:
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.reasoning_tokens += resp.reasoning_tokens
        self.total_tokens += resp.total_tokens
        self.api_calls += 1
        if resp.cached:
            self.cache_hits += 1
        self.total_latency_ms += resp.latency_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


_ACTIVE_TRACKERS: contextvars.ContextVar[tuple[UsageTracker, ...]] = contextvars.ContextVar(
    "_ACTIVE_TRACKERS", default=()
)


class _DiskCache:

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock, sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            return json.loads(row[0])

    def set(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock, sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, response_json, created_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), time.time()),
            )


class LLMClient:

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        if not config.api_key:
            raise ValueError(
                "No LLM API key configured. Set DEEPSEEK_API_KEY in .env or environment."
            )
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
        )
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._cache: Optional[_DiskCache] = (
            _DiskCache(config.cache_path) if config.enable_cache else None
        )
        self.global_usage = UsageTracker()

    @contextmanager
    def track_usage(self):
        tracker = UsageTracker()
        current = _ACTIVE_TRACKERS.get()
        token = _ACTIVE_TRACKERS.set(current + (tracker,))
        try:
            yield tracker
        finally:
            _ACTIVE_TRACKERS.reset(token)

    def _make_cache_key(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        thinking_mode: str,
        reasoning_effort: Optional[str],
        seed: Optional[int],
    ) -> str:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": round(temperature, 4),
            "max_tokens": max_tokens,
            "thinking_mode": thinking_mode,
            "reasoning_effort": reasoning_effort if thinking_mode == "enabled" else None,
            "seed": seed,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        use_cache: bool = True,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        temp = self.config.temperature if temperature is None else temperature
        mtok = self.config.max_tokens if max_tokens is None else max_tokens
        t_mode = self.config.thinking_mode
        effort = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort

        cache_key = self._make_cache_key(messages, temp, mtok, t_mode, effort, seed)
        if use_cache and self._cache is not None:
            hit = self._cache.get(cache_key)
            if hit is not None:
                resp = LLMResponse(
                    content=hit["content"],
                    reasoning_content=hit.get("reasoning_content", ""),
                    prompt_tokens=hit.get("prompt_tokens", 0),
                    completion_tokens=hit.get("completion_tokens", 0),
                    reasoning_tokens=hit.get("reasoning_tokens", 0),
                    total_tokens=hit.get("total_tokens", 0),
                    latency_ms=0.5,
                    cached=True,
                    model=hit.get("model", self.config.model),
                )
                self._record_usage(resp)
                return resp

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
        }
        if "deepseek" in self.config.model.lower():
            if t_mode == "disabled":
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            elif effort:
                kwargs["extra_body"] = {"reasoning_effort": effort}

        last_err: Optional[Exception] = None
        async with self._semaphore:
            for attempt in range(self.config.max_retries):
                t0 = time.perf_counter()
                try:
                    completion = await self._client.chat.completions.create(**kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    choice = completion.choices[0]
                    content = (choice.message.content or "").strip()
                    reasoning_content = getattr(choice.message, "reasoning_content", None) or ""
                    usage = completion.usage
                    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                    details = getattr(usage, "completion_tokens_details", None)
                    r_tok = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0

                    resp = LLMResponse(
                        content=content,
                        reasoning_content=reasoning_content,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        latency_ms=latency_ms,
                        cached=False,
                        model=completion.model or self.config.model,
                    )
                    if use_cache and self._cache is not None and content:
                        self._cache.set(
                            cache_key,
                            {
                                "content": resp.content,
                                "reasoning_content": resp.reasoning_content,
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "reasoning_tokens": resp.reasoning_tokens,
                                "total_tokens": resp.total_tokens,
                                "model": resp.model,
                            },
                        )
                    self._record_usage(resp)
                    return resp
                except Exception as exc:
                    last_err = exc
                    backoff = min(2.0 ** attempt, 12.0)
                    await asyncio.sleep(backoff)

        raise RuntimeError(f"LLM request failed after {self.config.max_retries} retries: {last_err}")

    async def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        use_cache: bool = True,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            use_cache=use_cache,
            seed=seed,
        )

    def _record_usage(self, resp: LLMResponse) -> None:
        self.global_usage.record(resp)
        for tracker in _ACTIVE_TRACKERS.get():
            tracker.record(resp)


def extract_json(text: str) -> Optional[Any]:
    if not text:
        return None
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start_idx = cleaned.find(open_ch)
        if start_idx == -1:
            continue
        depth = 0
        in_str = False
        escape = False
        for i in range(start_idx, len(cleaned)):
            ch = cleaned[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start_idx : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    return None
