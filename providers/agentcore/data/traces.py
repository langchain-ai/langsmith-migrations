"""Replay recent AgentCore traces into LangSmith through its OTLP endpoint."""
from __future__ import annotations

import datetime as dt
import json
import time

import requests

from config import (
    AGENTCORE_END_TIME,
    AGENTCORE_LOOKBACK_HOURS,
    AGENTCORE_START_TIME,
    LS_AGENT_ENVIRONMENT,
    LS_AGENT_ID,
    LS_API_KEY,
    LS_BASE,
    LS_WORKSPACE_ID,
    NUM_TRACES_TO_REPLAY,
)
from utils.agentcore import (
    fetch_payload_logs,
    find_recent_trace_ids,
    retrieve_traces,
    to_otel_trace_id,
)

INGEST_WINDOW = dt.timedelta(hours=23)
STRANDS_SCOPE = "strands.telemetry.tracer"
BOTOCORE_BEDROCK_SCOPE = "opentelemetry.instrumentation.botocore.bedrock-runtime"
LLM_OPERATIONS = {"chat", "text_completion", "generate_content"}
EVENT_ROLES = {
    "gen_ai.system.message": "system",
    "gen_ai.user.message": "user",
    "gen_ai.assistant.message": "assistant",
    "gen_ai.tool.message": "tool",
}
SOURCE_METADATA = "langsmith.metadata."
MAX_TRACES_PER_RUNTIME = 1000
DROPPED_ATTRIBUTES = {"net.peer.ip", "net.peer.port", "client.address", "client.port", "http.client_ip"}
SECRET_ATTRIBUTE_MARKERS = ("access_key", "secret", "password", "authorization", "cookie", "session_token", "api_key")


def _event_attributes(name: str, body) -> dict:
    """Turn an ADOT GenAI log record body into the span event attributes LangSmith reads."""
    if not isinstance(body, dict):
        return {"content": body if isinstance(body, str) else json.dumps(body, default=str)}
    attrs = {k: v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str) for k, v in body.items()}
    if name in EVENT_ROLES:
        attrs.setdefault("role", EVENT_ROLES[name])
    return attrs


def payload_events_by_span(records: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Group GenAI payload log records into span events keyed by (trace ID, span ID)."""
    events: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        name = record.get("eventName") or (record.get("attributes") or {}).get("event.name")
        if not name or not name.startswith("gen_ai."):
            continue
        key = (to_otel_trace_id(record.get("traceId", "")), record.get("spanId", ""))
        events.setdefault(key, []).append({
            "name": name,
            "timeUnixNano": int(record.get("timeUnixNano") or record.get("observedTimeUnixNano") or 0),
            "attributes": _event_attributes(name, record.get("body")),
        })
    return events


def _trace_bounds(spans: list[dict]) -> tuple[int, int]:
    starts = [int(s["startTimeUnixNano"]) for s in spans]
    ends = [int(s.get("endTimeUnixNano") or s["startTimeUnixNano"]) for s in spans]
    return min(starts), max(ends)


def plan_time_shifts(traces: list[dict], now: dt.datetime) -> dict[str, int]:
    """Nanosecond shifts that move traces into LangSmith's 24-hour ingest window.

    When any trace starts too long ago, every trace is moved onto a timeline ending a
    minute before now, oldest first and one second apart, keeping order and durations.
    """
    bounds = {t["id"]: _trace_bounds(t["spans"]) for t in traces if t["spans"]}
    if not bounds:
        return {}
    now_ns = int(now.timestamp() * 1e9)
    oldest_allowed = now_ns - int(INGEST_WINDOW.total_seconds() * 1e9)
    if min(start for start, _ in bounds.values()) >= oldest_allowed:
        return {trace_id: 0 for trace_id in bounds}
    shifts = {}
    cursor = now_ns - 60 * 10**9
    for trace_id, (start, end) in sorted(bounds.items(), key=lambda kv: kv[1][0], reverse=True):
        new_start = cursor - (end - start)
        shifts[trace_id] = new_start - start
        cursor = new_start - 10**9
    return shifts


def _session_id(spans: list[dict]) -> str | None:
    for span in spans:
        value = (span.get("attributes") or {}).get("session.id")
        if value:
            return str(value)
    return None


def _attr_value(value):
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return value
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return value
    return json.dumps(value, default=str)


def _is_dropped(key: str) -> bool:
    lowered = key.lower()
    return key in DROPPED_ATTRIBUTES or any(marker in lowered for marker in SECRET_ATTRIBUTE_MARKERS)


def _attrs(values: dict) -> dict:
    """OTEL attributes for LangSmith, without credentials and caller network addresses."""
    return {k: _attr_value(v) for k, v in (values or {}).items() if v is not None and not _is_dropped(k)}


def _readable_span(span: dict, span_ids: set[str], shift: int, events: list[dict], extra: dict):
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import Event, ReadableSpan
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope
    from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

    trace_id = int(to_otel_trace_id(span["traceId"]), 16)
    flags = TraceFlags(TraceFlags.SAMPLED)
    parent_id = span.get("parentSpanId")
    parent = SpanContext(trace_id, int(parent_id, 16), False, flags) if parent_id in span_ids else None
    attributes = dict(span.get("attributes") or {})
    attributes.update(extra)
    if shift:
        attributes[SOURCE_METADATA + "agentcore_start_time"] = _iso(int(span["startTimeUnixNano"]))
    status = span.get("status") or {}
    code = str(status.get("code", "UNSET")).upper().replace("STATUS_CODE_", "")
    kind = str(span.get("kind", "INTERNAL")).upper().replace("SPAN_KIND_", "")
    scope = span.get("scope") or {}
    start = int(span["startTimeUnixNano"])
    return ReadableSpan(
        name=span.get("name", ""),
        context=SpanContext(trace_id, int(span["spanId"], 16), False, flags),
        parent=parent,
        resource=Resource(_attrs((span.get("resource") or {}).get("attributes"))),
        attributes=_attrs(attributes),
        events=[
            Event(e.get("name", ""), _attrs(e.get("attributes")), int(e.get("timeUnixNano") or start) + shift)
            for e in list(span.get("events") or []) + events
        ],
        kind=getattr(SpanKind, kind, SpanKind.INTERNAL),
        status=Status(getattr(StatusCode, code, StatusCode.UNSET), status.get("message")),
        start_time=start + shift,
        end_time=int(span.get("endTimeUnixNano") or start) + shift,
        instrumentation_scope=InstrumentationScope(scope.get("name", ""), scope.get("version")),
    )


def _iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9, tz=dt.timezone.utc).isoformat()


class _Collector:
    """SpanExporter that keeps what it is given, to read spans back out of the Strands exporter."""

    def __init__(self):
        self.spans = []

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _normalize_strands(spans: list) -> list:
    """Run Strands spans through the LangSmith SDK's Strands exporter so they match live Strands tracing."""
    strands = [s for s in spans if s.instrumentation_scope and s.instrumentation_scope.name == STRANDS_SCOPE]
    if not strands:
        return spans
    from langsmith.integrations.strands_agents import LangSmithSpanExporter

    collector = _Collector()
    LangSmithSpanExporter(collector).export(strands)
    converted = {s.context.span_id: s for s in collector.spans}
    return [converted.get(s.context.span_id, s) for s in spans]


def _is_llm(span: dict) -> bool:
    attributes = span.get("attributes") or {}
    kind = attributes.get("langsmith.span.kind")
    if kind:
        return kind == "llm"
    return attributes.get("gen_ai.operation.name") in LLM_OPERATIONS


def _usage_key(span: dict) -> tuple:
    attributes = span.get("attributes") or {}
    return attributes.get("gen_ai.usage.input_tokens"), attributes.get("gen_ai.usage.output_tokens")


def duplicate_llm_spans(spans: list[dict]) -> set[str]:
    """ADOT's botocore model calls that repeat an agent framework's own LLM span.

    Strands and LangChain record each model call themselves, and ADOT records the same
    Bedrock request again as a child or sibling span with identical token usage. Left as
    an LLM run, LangSmith would count those tokens twice.
    """
    framework = [s for s in spans if _is_llm(s) and (s.get("scope") or {}).get("name") != BOTOCORE_BEDROCK_SCOPE]
    duplicates = set()
    for span in spans:
        if (span.get("scope") or {}).get("name") != BOTOCORE_BEDROCK_SCOPE or not _is_llm(span):
            continue
        usage = _usage_key(span)
        start, end = int(span["startTimeUnixNano"]), int(span.get("endTimeUnixNano") or span["startTimeUnixNano"])
        if usage == (None, None):
            continue
        for other in framework:
            if (
                _usage_key(other) == usage
                and int(other["startTimeUnixNano"]) <= start
                and int(other.get("endTimeUnixNano") or other["startTimeUnixNano"]) >= end
            ):
                duplicates.add(span["spanId"])
                break
    return duplicates


def to_readable_spans(trace: dict, payload_events: dict, shift: int = 0) -> list:
    """Rebuild one AgentCore trace as OpenTelemetry SDK spans ready for OTLP export."""
    spans = trace["spans"]
    span_ids = {s["spanId"] for s in spans}
    session_id = _session_id(spans)
    extra = {SOURCE_METADATA + "source": "aws-bedrock-agentcore"}
    if session_id:
        extra[SOURCE_METADATA + "session_id"] = session_id
    duplicates = duplicate_llm_spans(spans)
    duplicate_extra = {"langsmith.span.kind": "chain", SOURCE_METADATA + "agentcore_duplicate_llm_call": True}
    readable = [
        _readable_span(
            span, span_ids, shift,
            payload_events.get((to_otel_trace_id(span["traceId"]), span["spanId"]), []),
            {**extra, **duplicate_extra} if span["spanId"] in duplicates else extra,
        )
        for span in spans
    ]
    return _normalize_strands(readable)


def encode_request(spans: list) -> bytes:
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    return encode_spans(spans).SerializeToString()


def destination_headers(project_name: str | None) -> dict:
    """Route to the LangSmith Agent environment when LANGSMITH_AGENT_ID is set, else to a tracing project."""
    headers = {"Content-Type": "application/x-protobuf", "x-api-key": LS_API_KEY}
    if LS_WORKSPACE_ID:
        headers["X-Tenant-Id"] = LS_WORKSPACE_ID
    if LS_AGENT_ID:
        headers["Langsmith-Agent-Id"] = LS_AGENT_ID
        headers["Langsmith-Agent-Environment"] = LS_AGENT_ENVIRONMENT
    else:
        headers["Langsmith-Project"] = project_name
    return headers


def describe_destination(project_name: str | None) -> str:
    if LS_AGENT_ID:
        return f"LangSmith agent '{LS_AGENT_ID}' ({LS_AGENT_ENVIRONMENT})"
    return f"LangSmith project '{project_name}'"


class DestinationError(RuntimeError):
    """LangSmith refused the request for a reason no other trace would avoid (auth, routing)."""


def _error_text(resp) -> str:
    if resp.headers.get("Content-Type", "").startswith("application/x-protobuf"):
        from google.rpc.status_pb2 import Status

        status = Status()
        try:
            status.ParseFromString(resp.content)
            return status.message
        except Exception:
            pass
    return resp.text[:500]


def post_otlp(body: bytes, headers: dict, max_retries: int = 4) -> tuple[str, str]:
    """Send one OTLP protobuf request to LangSmith; return (status, detail).

    status is "imported", "conflict" (HTTP 409: LangSmith already has runs with some of these
    span IDs, usually from an earlier import) or "failed".
    """
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

    url = f"{LS_BASE.rstrip('/')}/otel/v1/traces"
    detail = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, data=body, timeout=60)
        except requests.RequestException as exc:
            detail = str(exc)
        else:
            if resp.status_code < 300:
                result = ExportTraceServiceResponse()
                if resp.content:
                    result.ParseFromString(resp.content)
                if result.partial_success.rejected_spans:
                    partial = result.partial_success
                    return "failed", f"{partial.rejected_spans} span(s) rejected: {partial.error_message}"
                return "imported", ""
            detail = f"HTTP {resp.status_code}: {_error_text(resp)}"
            if resp.status_code == 409:
                return "conflict", detail
            if resp.status_code in (400, 401, 403, 404, 415):
                raise DestinationError(detail)
            if resp.status_code != 429 and resp.status_code < 500:
                return "failed", detail
        time.sleep(2 ** attempt)
    return "failed", detail


def _parse_time(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def source_window(now: dt.datetime) -> tuple[int, int, str]:
    """Epoch-second bounds of the traces to read: AGENTCORE_START_TIME/END_TIME, else the lookback."""
    end = _parse_time(AGENTCORE_END_TIME) if AGENTCORE_END_TIME else now
    if AGENTCORE_START_TIME:
        start = _parse_time(AGENTCORE_START_TIME)
        label = f"between {start.isoformat()} and {end.isoformat()}"
    else:
        start = end - dt.timedelta(hours=AGENTCORE_LOOKBACK_HOURS)
        label = f"in the {AGENTCORE_LOOKBACK_HOURS}h before {end.isoformat()}" if AGENTCORE_END_TIME else f"in the last {AGENTCORE_LOOKBACK_HOURS}h"
    if start >= end:
        raise ValueError(f"AgentCore trace window is empty: {start.isoformat()} is not before {end.isoformat()}")
    return int(start.timestamp()), int(end.timestamp()), label


def default_project_name(runtime: dict) -> str:
    return f"agentcore-{runtime['name']}"


def migrate_traces(runtime: dict, project_name: str | None = None, now: dt.datetime | None = None) -> dict:
    """Replay the most recent NUM_TRACES_TO_REPLAY traces of one runtime endpoint."""
    limit = min(int(NUM_TRACES_TO_REPLAY or 0), MAX_TRACES_PER_RUNTIME)
    if limit <= 0:
        print("        ! NUM_TRACES_TO_REPLAY is 0 (or unset), so no traces will be replayed. Set it in .env.")
        return {"requested": 0, "found": 0, "imported": 0, "duplicates": 0, "failed": []}
    now = now or dt.datetime.now(dt.timezone.utc)
    start, end, window = source_window(now)
    project_name = project_name or default_project_name(runtime)

    trace_ids = find_recent_trace_ids(runtime["log_group"], start, end, limit)
    print(f"        • found {len(trace_ids)} trace(s) {window} (limit {limit})")
    if not trace_ids:
        return {"requested": limit, "found": 0, "imported": 0, "duplicates": 0, "failed": []}
    traces = [t for t in retrieve_traces(trace_ids, start, end) if t["spans"]]
    for trace in traces:
        trace["id"] = to_otel_trace_id(trace["id"] or trace["spans"][0]["traceId"])
    missing = sorted(set(trace_ids) - {t["id"] for t in traces})
    if missing:
        print(f"        ! {len(missing)} trace(s) not returned by X-Ray: {', '.join(missing)}")

    first = min(_trace_bounds(t["spans"])[0] for t in traces) // 10**9 - 300 if traces else start
    last = max(_trace_bounds(t["spans"])[1] for t in traces) // 10**9 + 300 if traces else end
    payloads = payload_events_by_span(fetch_payload_logs(runtime["log_group"], [t["id"] for t in traces], first, last))
    shifts = plan_time_shifts(traces, now)
    if any(shifts.values()):
        print(
            "        • traces older than 23h: LangSmith only accepts runs that start within 24 hours, "
            "so they are moved to the last few minutes (original start in metadata.agentcore_start_time)"
        )

    headers = destination_headers(project_name)
    destination = describe_destination(project_name)
    imported, duplicates, failed = 0, 0, list(missing)
    for trace in traces:
        try:
            status, detail = post_otlp(encode_request(to_readable_spans(trace, payloads, shifts.get(trace["id"], 0))), headers)
        except DestinationError as exc:
            print(f"        ! {destination} refused the import, stopping: {exc}")
            failed.extend(t["id"] for t in traces[traces.index(trace):])
            break
        if status == "imported":
            imported += 1
        elif status == "conflict":
            duplicates += 1
        else:
            failed.append(trace["id"])
            print(f"        ! trace {trace['id']} failed: {detail}")
    print(f"        + imported {imported}/{len(trace_ids)} trace(s) into {destination}")
    if duplicates:
        print(
            f"        • {duplicates} trace(s) skipped: LangSmith already has runs with their span IDs (HTTP 409),"
            " usually from an earlier import. Run the validator to confirm those runs are complete."
        )
    return {
        "requested": limit,
        "found": len(trace_ids),
        "imported": imported,
        "duplicates": duplicates,
        "failed": failed,
        "destination": destination,
    }
