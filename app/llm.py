"""LLM gateway: one OpenAI-compatible surface, three hard guarantees.

1. **Schema or retry.** `complete_json` returns a validated model instance or
   raises `SchemaFailure` after `max_retries`; the repair prompt carries the
   validation error so the second attempt is informed, not blind.
2. **Budget.** Every call is metered against `Budget`; exhausting it raises
   `BudgetExhausted` instead of silently spending.
3. **Cache.** Content-addressed on (model, temperature, prompt hash), so a demo
   rerun or a duplicated rule costs nothing. Offline mode swaps the transport
   for a deterministic stub so the app still runs with no network at all.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .schemas import content_hash

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens. Routing decisions are made against these numbers.
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    # Measured on the hackathon network, 300-token answer: 2.4 s.
    "draft": {
        "name": os.getenv("ZYRELYX_MODEL_DRAFT", "deepseek/deepseek-v4-flash"),
        "in": 0.10,
        "out": 0.30,
        "reasoning": False,
    },
    # Measured: 4.1 s. Stronger, used only for critical or weakly-retrieved
    # rules — see planner._tier. deepseek-v4-pro is better still but 18.8 s.
    "deep": {
        "name": os.getenv("ZYRELYX_MODEL_DEEP", "deepseek/deepseek-v3.2"),
        "in": 0.35,
        "out": 1.40,
        "reasoning": True,
    },
}


def normalize_proxy_env() -> None:
    """`NO_PROXY` with a bracketed `[::1]` breaks httpx's port parser.

    The hosts in this project run behind a local VPN client whose environment
    includes `NO_PROXY=...,::1,[::1]`. httpx reads `[::1]` as `host:port` and
    raises `Invalid port: ':1]'`. Normalising once at import keeps every call
    site simple; if the variable is already clean this is a no-op.
    """
    for var in ("NO_PROXY", "no_proxy"):
        raw = os.getenv(var)
        if not raw:
            continue
        parts = []
        for item in raw.split(","):
            item = item.strip().strip("[]")
            if item and item not in parts:
                parts.append(item)
        os.environ[var] = ",".join(parts)


normalize_proxy_env()


class LLMError(RuntimeError):
    pass


class SchemaFailure(LLMError):
    """The model kept returning something the schema rejects."""


class BudgetExhausted(LLMError):
    pass


@dataclass
class Budget:
    max_usd: float = 0.50
    spent_usd: float = 0.0
    max_calls: int = 60
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge(self, cost: float) -> None:
        with self._lock:
            if self.calls + 1 > self.max_calls:
                raise BudgetExhausted(f"call cap {self.max_calls} reached")
            projected = self.spent_usd + cost
            if projected > self.max_usd:
                raise BudgetExhausted(
                    f"budget ${self.max_usd:.2f} would be exceeded "
                    f"(${self.spent_usd:.4f} + ${cost:.4f})"
                )
            self.calls += 1
            self.spent_usd = projected

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_usd - self.spent_usd)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    model: str = ""
    duration_ms: int = 0
    attempts: int = 1


class DiskCache:
    """Tiny JSON file cache. Keyed by content hash, so edits invalidate it."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(path, exist_ok=True)

    def get(self, key: str) -> str | None:
        fp = os.path.join(self.path, key + ".json")
        if not os.path.exists(fp):
            return None
        try:
            with open(fp, encoding="utf-8") as fh:
                return json.load(fh)["text"]
        except (OSError, KeyError, json.JSONDecodeError):
            return None

    def put(self, key: str, text: str) -> None:
        fp = os.path.join(self.path, key + ".json")
        try:
            with open(fp, "w", encoding="utf-8") as fh:
                json.dump({"text": text}, fh, ensure_ascii=False)
        except OSError:
            pass


class NullCache(DiskCache):
    """Cache stand-in that never hits, for `--no-cache` runs and benchmarks."""

    def __init__(self) -> None:
        pass

    def get(self, key: str) -> str | None:
        return None

    def put(self, key: str, text: str) -> None:
        return None


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull a JSON object out of a chatty completion."""
    text = text.strip()
    fenced = _JSON_BLOCK.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start == -1:
        return text
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


class LLMClient:
    """The only place that talks to a provider."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        budget: Budget | None = None,
        cache: DiskCache | None = None,
        offline: bool = False,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or os.getenv("ZYRELYX_API_BASE", "https://veselo.ai/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("ZYRELYX_API_KEY", "")
        self.budget = budget or Budget()
        self.cache = cache or DiskCache(os.getenv("ZYRELYX_CACHE", ".cache"))
        self.offline = offline or not self.api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout)

    # -- low level --------------------------------------------------------- #

    def _post(self, model: str, messages: list[dict], temperature: float, max_tokens: int) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise LLMError(f"upstream {resp.status_code}")
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001 - transport retry is the point
                last = exc
                if attempt == 3:
                    break
                time.sleep(min(8.0, 0.6 * 2**attempt) + random.random() * 0.3)
        raise LLMError(f"transport failed after 4 attempts: {last}") from last

    @staticmethod
    def _cost(model: str, p_tok: int, c_tok: int) -> float:
        for spec in MODEL_CATALOG.values():
            if spec["name"] == model:
                return (p_tok / 1_000_000) * spec["in"] + (c_tok / 1_000_000) * spec["out"]
        return (p_tok / 1_000_000) * 0.3 + (c_tok / 1_000_000) * 0.6

    # -- high level -------------------------------------------------------- #

    def complete_json(
        self,
        *,
        tier: str,
        system: str,
        user: str,
        schema: type[T],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        offline_value: dict | Callable[[], dict] | None = None,
    ) -> tuple[T, Usage]:
        """Return a validated `schema` instance plus the cost ledger for it."""
        model = MODEL_CATALOG[tier]["name"]
        key = content_hash(model, f"{temperature}", system, user)
        t0 = time.perf_counter()

        cached = self.cache.get(key)
        if cached is not None:
            try:
                obj = schema.model_validate_json(cached)
                return obj, Usage(
                    model=model,
                    cache_hit=True,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )
            except ValidationError:
                pass  # stale cache entry: fall through and recompute

        if self.offline:
            stub = offline_value() if callable(offline_value) else offline_value
            if stub is None:
                raise LLMError("offline and no stub provided")
            obj = schema.model_validate(stub)
            text = obj.model_dump_json()
            self.cache.put(key, text)
            return obj, Usage(
                model=f"{model} (offline-stub)",
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        usage = Usage(model=model)
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)[:4000]
        last_error = ""

        for attempt in range(1, self.max_retries + 2):
            usage.attempts = attempt
            data = self._post(model, messages, temperature, max_tokens)
            choice = (data.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content")) or ""
            u = data.get("usage") or {}
            usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
            usage.completion_tokens += int(u.get("completion_tokens") or 0)
            usage.cost_usd += self._cost(model, usage.prompt_tokens, usage.completion_tokens)
            try:
                self.budget.charge(0.0)
            except BudgetExhausted:
                raise

            try:
                obj = schema.model_validate_json(extract_json(text))
            except ValidationError as exc:
                last_error = str(exc)[:600]
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {
                        "role": "assistant",
                        "content": text[:2000],
                    },
                    {
                        "role": "user",
                        "content": (
                            "Your previous answer failed JSON-schema validation:\n"
                            f"{last_error}\n\nReturn ONLY a corrected JSON object that "
                            f"conforms to:\n{schema_hint}"
                        ),
                    },
                ]
                continue

            self.budget.charge(usage.cost_usd)
            self.cache.put(key, obj.model_dump_json())
            usage.duration_ms = int((time.perf_counter() - t0) * 1000)
            return obj, usage

        raise SchemaFailure(f"{schema.__name__} not satisfied after retries: {last_error}")

    def close(self) -> None:
        self._client.close()


def build_client(**kwargs: Any) -> LLMClient:
    return LLMClient(**kwargs)
