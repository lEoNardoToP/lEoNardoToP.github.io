"""Optional API-only instrumentation; applications own SDK and export policy."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable


class TraceSpan:
    """A once-ended handle whose ordinary instrumentation failures are contained."""

    def __init__(self, owner: OpenTelemetryTracing, span: Any):
        self.owner = owner
        self.span = span
        self.ended = False
        self.context = owner._safe(lambda: span.get_span_context()) if span is not None else None

    def event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        if self.span is not None and not self.ended:
            self.owner._safe(lambda: self.span.add_event(name, attributes=attributes))

    def attribute(self, name: str, value: Any) -> None:
        if self.span is not None and not self.ended:
            self.owner._safe(lambda: self.span.set_attribute(name, value))

    def finish(self, outcome: str) -> None:
        if self.ended:
            return
        self.ended = True
        if self.span is None:
            return
        self.owner._safe(lambda: self.span.set_attribute('infermesh.outcome', outcome))
        if outcome in {'error', 'retryable_error', 'closed', 'overloaded', 'client_rejected', 'circuit_open', 'deadline'}:
            self.owner._safe(lambda: self.span.set_status(self.owner._trace.StatusCode.ERROR))
        # Do not record exceptions: their message/stack may contain user data.
        self.owner._safe(lambda: self.span.end())

    @contextmanager
    def activate(self):
        if self.span is None:
            yield
            return
        token = self.owner._safe(lambda: self.owner._context.attach(
            self.owner._trace.set_span_in_context(self.span, self.owner._context.Context())
        ))
        try:
            yield
        finally:
            if token is not None:
                self.owner._safe(lambda: self.owner._context.detach(token))


class OpenTelemetryTracing:
    """Inject an application's tracer without installing a global provider.

    No prompt/output/exception text or request/client/model identifiers are
    emitted. Callbacks run synchronously: use a bounded SDK BatchSpanProcessor
    for network exporters. This adapter cannot preempt arbitrary slow hooks.
    """

    def __init__(self, tracer: Any):
        # Default InferMesh imports stay usable without any OTel dependency.
        from opentelemetry import context, trace
        self._context, self._trace = context, trace
        self._tracer = tracer
        self.errors = 0

    def _safe(self, function: Callable[[], Any]) -> Any:
        try:
            return function()
        except Exception:
            self.errors += 1
            return None

    def _start(self, name: str, arguments: Callable[[], dict[str, Any]]) -> TraceSpan:
        span = self._safe(lambda: self._tracer.start_span(name, **arguments()))
        return TraceSpan(self, span)

    def request(self, max_tokens: int) -> TraceSpan:
        # start_span inherits this caller's context without making the new
        # request span current in unrelated scheduler tasks.
        return self._start('infermesh.request', lambda: {
            'attributes': {'infermesh.max_tokens': max_tokens},
        })

    @contextmanager
    def incoming_traceparent(self, headers: list[str]):
        """Extract one bounded v00 header into an empty context, without baggage."""
        def extract():
            from .child_tracing import valid_traceparent
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
            carrier = {'traceparent': headers[0]} if len(headers) == 1 and valid_traceparent(headers[0]) else {}
            return TraceContextTextMapPropagator().extract(carrier, context=self._context.Context())
        context = self._safe(extract)
        if context is None:
            context = self._context.Context()
        token = self._safe(lambda: self._context.attach(context))
        try:
            yield
        finally:
            if token is not None:
                self._safe(lambda: self._context.detach(token))

    def stream_request(self, max_tokens: int) -> TraceSpan:
        return self._start('infermesh.stream_request', lambda: {
            'attributes': {'infermesh.max_tokens': max_tokens},
        })

    def stream_execution(self, request: TraceSpan | None) -> TraceSpan:
        return self._start('infermesh.stream_execution', lambda: {
            'context': self._trace.set_span_in_context(request.span, self._context.Context())
                       if request is not None and request.span is not None else self._context.Context(),
        })

    def batch(self, requests: list[TraceSpan | None]) -> TraceSpan:
        return self._start('infermesh.batch', lambda: {
            'context': self._context.Context(),
            'links': [self._trace.Link(item.context) for item in requests
                      if item is not None and item.context is not None and item.context.is_valid],
            'attributes': {'infermesh.batch_size': len(requests)},
        })

    def attempt(self, batch: TraceSpan | None, ordinal: int) -> TraceSpan:
        return self._start('infermesh.model_attempt', lambda: {
            'context': self._trace.set_span_in_context(batch.span, self._context.Context())
                       if batch is not None and batch.span is not None else self._context.Context(),
            'attributes': {'infermesh.attempt': ordinal},
        })

    def pool_execution(self, request: TraceSpan | None) -> TraceSpan:
        return self.pool_batch_execution([request])

    def pool_batch_execution(self, requests: list[TraceSpan | None]) -> TraceSpan:
        return self._start('infermesh.pool_execution', lambda: {
            'context': self._context.Context(),
            'links': [self._trace.Link(request.context) for request in requests if request is not None
                      and request.context is not None and request.context.is_valid],
            'attributes': {'infermesh.batch_size': len(requests)},
        })

    def worker_call(self, execution: TraceSpan | None, slot: int) -> TraceSpan:
        return self._start('infermesh.worker_call', lambda: {
            'context': self._trace.set_span_in_context(execution.span, self._context.Context())
                       if execution is not None and execution.span is not None else self._context.Context(),
            'attributes': {'infermesh.worker_slot': slot},
        })
