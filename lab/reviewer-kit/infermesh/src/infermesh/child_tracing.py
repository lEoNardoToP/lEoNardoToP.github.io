"""Opt-in child SDK boundary; ordinary telemetry faults never execute model policy."""
from __future__ import annotations
import re
from urllib.parse import urlsplit


def validate_endpoint(endpoint: str | None) -> None:
    if endpoint is None:return
    if (not isinstance(endpoint,str) or not endpoint or len(endpoint)>2048
            or any(c.isspace() or ord(c)<32 or ord(c)==127 for c in endpoint)):
        raise ValueError('child OTLP endpoint must be an absolute HTTP(S) URL')
    try:
        parsed=urlsplit(endpoint)
        valid=(parsed.scheme in {'http','https'} and parsed.hostname and parsed.port != 0
               and parsed.username is None and parsed.password is None
               and not parsed.query and not parsed.fragment)
    except ValueError:
        valid=False
    if not valid:raise ValueError('invalid child OTLP endpoint')


def inject_traceparent() -> str | None:
    try:
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
        carrier={};TraceContextTextMapPropagator().inject(carrier)
        value=carrier.get('traceparent')
        return value if valid_traceparent(value) else None
    except Exception:
        return None


def valid_traceparent(value: object) -> bool:
    # Only the current v00, 55-character header crosses this private protocol.
    # The official propagator performs semantic ID validation when extracting.
    return isinstance(value,str) and re.fullmatch(r'00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}',value) is not None


class ChildTracing:
    def __init__(self,endpoint: str):
        self.provider=None;self.telemetry=None
        try:
            import os
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from .tracing import OpenTelemetryTracing
            # This worker owns a small, explicit resource. Automatic detectors
            # can add environment metadata and block cold startup on extra work.
            self.provider=TracerProvider(resource=Resource({
                'service.name':'infermesh-child','process.pid':os.getpid(),
            }))
            self.provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=endpoint,timeout=0.5),
                max_queue_size=64,max_export_batch_size=16,schedule_delay_millis=250,
            ))
            self.telemetry=OpenTelemetryTracing(self.provider.get_tracer('infermesh.child'))
        except Exception:
            # Parent supervision still bounds cold startup and shutdown.
            self.telemetry=None

    def start(self,header: object):
        if self.telemetry is None:return None
        def arguments():
            from opentelemetry.context import Context
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
            carrier={'traceparent':header} if valid_traceparent(header) else {}
            return {'context':TraceContextTextMapPropagator().extract(carrier,context=Context())}
        return self.telemetry._start('infermesh.child_model',arguments)

    def close(self):
        if self.provider is not None:
            try:self.provider.shutdown()
            except Exception:pass
