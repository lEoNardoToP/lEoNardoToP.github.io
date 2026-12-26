from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from time import perf_counter, monotonic
from typing import Callable, Protocol, Sequence

from .tracing import OpenTelemetryTracing, TraceSpan


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    prompt: str
    model: str = "mock"
    max_tokens: int = 64
    client_id: str = "default"
    deadline_ms: float | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.prompt:
            raise ValueError("prompt must not be empty")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not self.model.strip() or not self.client_id.strip():
            raise ValueError("model and client_id must be nonempty")
        if self.deadline_ms is not None and (not isfinite(self.deadline_ms) or self.deadline_ms <= 0):
            raise ValueError("deadline_ms must be finite and positive")


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    text: str
    cached: bool
    batch_id: int | None
    latency_ms: float


class BatchModel(Protocol):
    def generate_batch(self, prompts: Sequence[str]) -> list[str]:
        """Generate one output for each prompt, preserving order."""


def validate_outputs(outputs: object, expected: int) -> None:
    # Validate the whole batch before caching any part of it.
    if (not isinstance(outputs, list) or len(outputs) != expected
            or any(not isinstance(output, str) for output in outputs)):
        raise RuntimeError("model must return one string per prompt in a list")


class MockModel:
    """Deterministic model used to test the runtime without network or GPU access."""

    def generate_batch(self, prompts: Sequence[str]) -> list[str]:
        return [f"mock-response:{prompt[::-1]}" for prompt in prompts]


class TTLCache:
    def __init__(
        self,
        ttl_seconds: float = 60.0,
        time_fn: Callable[[], float] = monotonic,
        max_entries: int = 4096,
    ) -> None:
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._time_fn = time_fn
        self._items: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def get(self, key: str) -> str | None:
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self._time_fn() >= expires_at:
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return value

    def put(self, key: str, value: str) -> None:
        self._items[key] = (self._time_fn() + self._ttl_seconds, value)
        self._items.move_to_end(key)
        # Unique prompts must not grow a long-running server without bound.
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


@dataclass
class RuntimeMetrics:
    requests: int = 0
    model_calls: int = 0
    cache_hits: int = 0
    batches: int = 0
    total_batch_size: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=2048))

    def snapshot(self) -> dict[str, float | int]:
        average_batch_size = (
            self.total_batch_size / self.batches if self.batches else 0.0
        )
        average_latency_ms = (
            sum(self.latencies_ms) / len(self.latencies_ms)
            if self.latencies_ms
            else 0.0
        )
        return {
            "requests": self.requests,
            "model_calls": self.model_calls,
            "cache_hits": self.cache_hits,
            "batches": self.batches,
            "average_batch_size": average_batch_size,
            "average_latency_ms": average_latency_ms,
        }


class InferenceRuntime:
    """Small synchronous reference runtime for batching, caching and metrics."""

    def __init__(
        self,
        model: BatchModel,
        max_batch_size: int = 4,
        cache: TTLCache | None = None,
        *,
        tracing: OpenTelemetryTracing | None = None,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        self._tracing = tracing
        self._model = model
        self._max_batch_size = max_batch_size
        # An empty cache is falsey because it defines __len__; preserve its TTL and clock.
        self._cache = cache if cache is not None else TTLCache()
        self._next_batch_id = 1
        self.metrics = RuntimeMetrics()

    @staticmethod
    def _cache_key(request: InferenceRequest) -> str:
        # Tenant isolation is intentional: two clients must never reuse the
        # same cached result even when their prompts happen to match.
        # Canonical JSON avoids ambiguous delimiter-based encodings.
        payload = json.dumps(
            [request.client_id, request.model, request.max_tokens, request.prompt],
            ensure_ascii=False, separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def submit(self, request: InferenceRequest) -> InferenceResult:
        return self.submit_many([request])[0]

    def submit_many(self, requests: Sequence[InferenceRequest]) -> list[InferenceResult]:
        spans = [self._tracing.request(request.max_tokens) if self._tracing is not None else None
                 for request in requests]
        try:
            return self._submit_many(requests, spans)
        finally:
            # Earlier chunks may already have completed/cached results when a
            # later one fails. End only unfinished item spans as errors; their
            # absent batch links distinguish work that was never attempted.
            for span in spans:
                if span is not None:
                    span.finish('error')

    def _submit_many(self, requests: Sequence[InferenceRequest], spans: list[TraceSpan | None]) -> list[InferenceResult]:
        if not requests:
            return []

        self.metrics.requests += len(requests)
        results: list[InferenceResult | None] = [None] * len(requests)
        misses: list[tuple[int, InferenceRequest, str]] = []
        enqueued_at: dict[int, float] = {}

        for index, request in enumerate(requests):
            started = perf_counter()
            key = self._cache_key(request)
            cached_value = self._cache.get(key)
            if cached_value is None:
                misses.append((index, request, key))
                enqueued_at[index] = started
                if spans[index] is not None:
                    spans[index].event('infermesh.enqueued')
                continue

            latency_ms = (perf_counter() - started) * 1000.0
            self.metrics.cache_hits += 1
            self.metrics.latencies_ms.append(latency_ms)
            results[index] = InferenceResult(
                request_id=request.request_id,
                text=cached_value,
                cached=True,
                batch_id=None,
                latency_ms=latency_ms,
            )

            if spans[index] is not None:
                spans[index].finish('cache_hit')

        # Keep backend call order stable while never mixing different model
        # identities or generation budgets in the same batch. This matters
        # when a backend opts in to configured token generation.
        chunks: list[list[tuple[int, InferenceRequest, str]]] = []
        for miss in misses:
            if (not chunks or len(chunks[-1]) >= self._max_batch_size
                    or (chunks[-1][0][1].model, chunks[-1][0][1].max_tokens)
                    != (miss[1].model, miss[1].max_tokens)):
                chunks.append([])
            chunks[-1].append(miss)

        for chunk in chunks:
            batch_id = self._next_batch_id
            self._next_batch_id += 1
            batch_started = perf_counter()
            batch_span = self._tracing.batch([spans[item[0]] for item in chunk]) if self._tracing is not None else None
            attempt_span = self._tracing.attempt(batch_span, 1) if self._tracing is not None else None
            outcome = 'error'
            try:
                for index, _, _ in chunk:
                    if spans[index] is not None:
                        spans[index].event('infermesh.dispatched', {
                            'infermesh.queue_ms': (batch_started - enqueued_at[index]) * 1000,
                        })
                prompts = [item[1].prompt for item in chunk]
                configured = getattr(self._model, "generate_batch_with_max_tokens", None)
                with attempt_span.activate() if attempt_span is not None else nullcontext():
                    if callable(configured):
                        outputs = configured(prompts, max_tokens=chunk[0][1].max_tokens)
                    else:
                        outputs = self._model.generate_batch(prompts)
                validate_outputs(outputs, len(chunk))
                outcome = 'success'
            finally:
                if attempt_span is not None:
                    attempt_span.finish(outcome)
                if batch_span is not None:
                    batch_span.finish(outcome)

            batch_latency_ms = (perf_counter() - batch_started) * 1000.0
            self.metrics.model_calls += 1
            self.metrics.batches += 1
            self.metrics.total_batch_size += len(chunk)

            for (index, request, key), output in zip(chunk, outputs, strict=True):
                self._cache.put(key, output)
                self.metrics.latencies_ms.append(batch_latency_ms)
                results[index] = InferenceResult(
                    request_id=request.request_id,
                    text=output,
                    cached=False,
                    batch_id=batch_id,
                    latency_ms=batch_latency_ms,
                )

                if spans[index] is not None:
                    spans[index].finish('success')

        if any(result is None for result in results):
            raise RuntimeError("runtime failed to produce every requested result")
        return [result for result in results if result is not None]
