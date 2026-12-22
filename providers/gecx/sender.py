"""Send converted spans to LangSmith's OTLP endpoint.

Rebuilds OpenTelemetry SDK spans with the converter's explicit IDs and timestamps, encodes
them as OTLP protobuf and posts them. A trace goes in two requests, its root span first
(see ``send_trace``).
"""
from __future__ import annotations

import time

import requests

from providers.gecx.convert import SpanRecord

SCOPE_NAME = "langsmith.gecx"
SCOPE_VERSION = "0.1.0"
RESOURCE = {"service.name": "gecx"}


class DestinationError(RuntimeError):
    """LangSmith refused the request for a reason no other trace would avoid (auth, routing)."""


def to_readable_spans(records: list[SpanRecord]) -> list:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import Event, ReadableSpan
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope
    from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

    resource = Resource(RESOURCE)
    scope = InstrumentationScope(SCOPE_NAME, SCOPE_VERSION)
    flags = TraceFlags(TraceFlags.SAMPLED)
    spans = []
    for record in records:
        trace_id = int(record.trace_id, 16)
        parent = (
            SpanContext(trace_id, int(record.parent_span_id, 16), False, flags) if record.parent_span_id else None
        )
        spans.append(ReadableSpan(
            name=record.name,
            context=SpanContext(trace_id, int(record.span_id, 16), False, flags),
            parent=parent,
            resource=resource,
            attributes=dict(record.attributes),
            events=[Event(e["name"], dict(e.get("attributes") or {}), e.get("time_ns")) for e in record.events],
            kind=SpanKind.INTERNAL,
            status=Status(getattr(StatusCode, record.status, StatusCode.UNSET),
                          record.status_message if record.status == "ERROR" else None),
            start_time=record.start_ns,
            end_time=record.end_ns,
            instrumentation_scope=scope,
        ))
    return spans


def encode_request(records: list[SpanRecord]) -> bytes:
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    return encode_spans(to_readable_spans(records)).SerializeToString()


def destination_headers(api_key: str, project: str | None = None, agent_id: str | None = None,
                        agent_environment: str | None = None, workspace_id: str | None = None) -> dict:
    """Route to a LangSmith agent environment when ``agent_id`` is given, else to a tracing project.

    LangSmith rejects requests that mix the project header with the agent headers.
    """
    headers = {"Content-Type": "application/x-protobuf", "x-api-key": api_key}
    if workspace_id:
        headers["X-Tenant-Id"] = workspace_id
    if agent_id:
        headers["Langsmith-Agent-Id"] = agent_id
        headers["Langsmith-Agent-Environment"] = agent_environment or "production"
    elif project:
        headers["Langsmith-Project"] = project
    else:
        raise ValueError("a LangSmith project or agent ID is required")
    return headers


def describe_destination(project: str | None, agent_id: str | None, agent_environment: str | None) -> str:
    if agent_id:
        return f"LangSmith agent '{agent_id}' ({agent_environment or 'production'})"
    return f"LangSmith project '{project}'"


def _error_text(response) -> str:
    """The message in a LangSmith error response, which is protobuf for OTLP requests."""
    if response.headers.get("Content-Type", "").startswith("application/x-protobuf"):
        from google.rpc.status_pb2 import Status
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

        for message_type, read in (
            (ExportTraceServiceResponse, lambda m: m.partial_success.error_message),
            (Status, lambda m: m.message),
        ):
            message = message_type()
            try:
                message.ParseFromString(response.content)
            except Exception:
                continue
            if read(message):
                return read(message)
    return response.text[:500]


def post_otlp(body: bytes, headers: dict, base_url: str = "https://api.smith.langchain.com",
              max_retries: int = 4, session=None) -> tuple[str, str]:
    """Post one OTLP protobuf request; return (status, detail).

    status is "sent", "conflict" (HTTP 409: LangSmith already has runs with some of these
    span IDs, as after an earlier export of the same turns) or "failed". LangSmith answers
    HTTP 422 for a trace that starts more than 24 hours from now; that is "failed" with its
    message as the detail.
    """
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

    url = f"{base_url.rstrip('/')}/otel/v1/traces"
    detail = ""
    for attempt in range(max_retries):
        try:
            response = (session or requests).post(url, headers=headers, data=body, timeout=60)
        except requests.RequestException as error:
            detail = str(error)
        else:
            if response.status_code < 300:
                result = ExportTraceServiceResponse()
                if response.content:
                    try:
                        result.ParseFromString(response.content)
                    except Exception:
                        pass
                if result.partial_success.rejected_spans:
                    partial = result.partial_success
                    return "failed", f"{partial.rejected_spans} span(s) rejected: {partial.error_message}"
                return "sent", ""
            detail = f"HTTP {response.status_code}: {_error_text(response)}"
            if response.status_code == 409:
                return "conflict", detail
            if response.status_code in (400, 401, 403, 404, 415):
                raise DestinationError(detail)
            if response.status_code != 429 and response.status_code < 500:
                return "failed", detail
        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)
    return "failed", detail


def send_trace(records: list[SpanRecord], headers: dict, base_url: str = "https://api.smith.langchain.com",
               session=None) -> tuple[str, str]:
    """Send the spans of one trace in two requests: the root span, then the others.

    LangSmith accepts a request that holds a whole trace (HTTP 200) and then, for roughly one
    run in a hundred, never stores the run. Sending the run again is refused as a duplicate,
    so the gap cannot be repaired afterwards. With the root span sent first on its own we
    have not seen a run go missing. See "Limits" in the README for the numbers.

    Returns (status, detail) like ``post_otlp``. A root span LangSmith already has does not
    stop the other spans from being sent, so a run that stopped between the two requests is
    completed by the next one.
    """
    roots = [r for r in records if r.parent_span_id is None]
    others = [r for r in records if r.parent_span_id is not None]
    if not roots or not others:
        return post_otlp(encode_request(records), headers, base_url, session=session)
    status, detail = post_otlp(encode_request(roots), headers, base_url, session=session)
    if status == "failed":
        return status, detail
    rest_status, rest_detail = post_otlp(encode_request(others), headers, base_url, session=session)
    if rest_status == "failed":
        return "failed", f"root span {status}, other spans failed: {rest_detail}"
    if status == "conflict" and rest_status == "conflict":
        return "conflict", detail
    return "sent", ""
