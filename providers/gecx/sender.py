"""Send converted spans to LangSmith.

Two ways, chosen by ``GECX_SEND_API``:

- ``runs`` (default): each span becomes a LangSmith run, and the whole trace is posted in
  one multipart request to ``/runs/multipart`` (see ``send_trace_runs``).
- ``otel``: rebuilds OpenTelemetry SDK spans with the converter's explicit IDs and
  timestamps, encodes them as OTLP protobuf and posts them to ``/otel/v1/traces``, the
  root span first (see ``send_trace``).

Each gives a turn the same run IDs every time, so a turn already exported is refused (HTTP
409) and counted as such. The two ways use different run IDs (see ``run_id_of``), so keep
to one for a destination.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import time
import uuid

import requests
from requests.adapters import HTTPAdapter

from providers.gecx.convert import METADATA, SpanRecord, iso_time

SCOPE_NAME = "langsmith.gecx"
SCOPE_VERSION = "0.1.0"
RESOURCE = {"service.name": "gecx"}


# Longest wait between two tries of one request, whatever LangSmith's Retry-After says.
MAX_BACKOFF_SECONDS = 60


def http_session(pool_size: int = 1) -> requests.Session:
    """A session whose connection pool holds a connection per worker, so none is reopened."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=2, pool_maxsize=max(pool_size, 1))
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def backoff_seconds(attempt: int, response=None) -> float:
    """How long to wait before try ``attempt + 1``: LangSmith's Retry-After if it gave one,
    otherwise exponential with jitter, so workers that were refused together don't retry together."""
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after:
        try:
            return min(float(retry_after), MAX_BACKOFF_SECONDS)
        except ValueError:
            pass  # an HTTP date; fall back to our own backoff
    return min(2 ** attempt, MAX_BACKOFF_SECONDS) * random.uniform(0.5, 1.5)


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
              max_retries: int = 6, session=None) -> tuple[str, str]:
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
        response = None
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
            time.sleep(backoff_seconds(attempt, response))
    return "failed", detail


def send_trace(records: list[SpanRecord], headers: dict, base_url: str = "https://api.smith.langchain.com",
               session=None, spans_per_request: int | None = None) -> tuple[str, str]:
    """Send the spans of one trace: the root span on its own, then the others in requests of
    at most ``spans_per_request`` spans (all of them in one request when it is None or 0).

    LangSmith accepts a request that holds many spans (HTTP 200) and then, for some of them,
    never stores the run; sending the run again is refused as a duplicate, so the gap cannot
    be repaired afterwards. In our tests the loss grew with the number of spans in a request,
    never hit a root span sent on its own, and never hit a span sent on its own. See
    "Limits" in the README for the numbers.

    Returns (status, detail) like ``post_otlp``: "conflict" only when LangSmith already had
    every part. A root span LangSmith already has does not stop the other spans from being
    sent, so a turn that stopped part way is completed by the next export.
    """
    roots = [r for r in records if r.parent_span_id is None]
    others = [r for r in records if r.parent_span_id is not None]
    if not roots or not others:
        return post_otlp(encode_request(records), headers, base_url, session=session)
    size = spans_per_request or len(others)
    groups = [roots] + [others[start:start + size] for start in range(0, len(others), size)]
    statuses = []
    for index, group in enumerate(groups):
        status, detail = post_otlp(encode_request(group), headers, base_url, session=session)
        if status == "failed":
            return "failed", detail if index == 0 else f"root span {statuses[0]}, other spans failed: {detail}"
        statuses.append(status)
    if all(status == "conflict" for status in statuses):
        return "conflict", "every span was already received"
    return "sent", ""


# --- LangSmith's own run ingestion (POST /runs/multipart) ------------------------------
#
# The same spans, sent as LangSmith runs instead of OTLP. The OTLP endpoint turns span
# attributes into run fields; here the sender does that itself, producing the same names,
# types, inputs, outputs, metadata, tags, token counts and threads, so the validator works
# the same for both. Run IDs differ: see run_id_of.


def otlp_run_id_of(span_id: str) -> str:
    """The run ID LangSmith's OTLP endpoint gives a span: its 8-byte span ID, zero-padded."""
    return str(uuid.UUID("0" * 16 + span_id))


def run_id_of(record: SpanRecord) -> str:
    """A UUID v7 for the span, the same every time the turn is exported.

    LangSmith recommends UUID v7 run IDs: the first 48 bits are the span's start in
    milliseconds, so a trace's runs sort by time. The other 74 bits come from a hash of the
    trace and span IDs, which are derived from the source. The time is when GECX started the
    span, even when the export moved the trace (``--replay-timestamps``), so replaying a turn
    again gives the same IDs. With 74 hashed bits, IDs stay unique far beyond the billions of
    runs at which the OTLP endpoint's 64-bit IDs start colliding.
    """
    milliseconds = (record.source_start_ns // 1_000_000) & (2**48 - 1)
    digest = hashlib.sha256(bytes.fromhex(record.trace_id) + bytes.fromhex(record.span_id)).digest()
    rand_a = int.from_bytes(digest[:2], "big") & 0x0FFF
    rand_b = int.from_bytes(digest[2:10], "big") & (2**62 - 1)
    return str(uuid.UUID(int=milliseconds << 80 | 0x7 << 76 | rand_a << 64 | 0b10 << 62 | rand_b))


_time = iso_time


def _json_field(value, key: str):
    if value is None:
        return None
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        parsed = value
    return parsed if isinstance(parsed, dict) else {key: parsed}


def run_of_record(record: SpanRecord, dotted_order: str, trace_run_id: str, destination: dict,
                  run_ids: dict[str, str]) -> dict:
    """One span as a LangSmith run payload, with inputs, outputs and events still inline.

    ``run_ids`` maps the trace's span IDs to run IDs.
    """
    attributes = record.attributes
    metadata = {key[len(METADATA):]: value for key, value in attributes.items() if key.startswith(METADATA)}
    metadata["OTEL_TRACE_ID"], metadata["OTEL_SPAN_ID"] = record.trace_id, record.span_id
    if "gen_ai.request.model" in attributes:
        metadata["ls_model_name"] = attributes["gen_ai.request.model"]
    if "gen_ai.system" in attributes:
        metadata["ls_provider"] = attributes["gen_ai.system"]
    usage = {name: attributes[f"gen_ai.usage.{name}"] for name in ("input_tokens", "output_tokens", "total_tokens")
             if f"gen_ai.usage.{name}" in attributes}
    if usage:
        if "gen_ai.usage.reasoning.output_tokens" in attributes:
            usage["output_token_details"] = {"reasoning": attributes["gen_ai.usage.reasoning.output_tokens"]}
        metadata["usage_metadata"] = usage
    tags = attributes.get("langsmith.span.tags")
    run = {
        "id": run_ids[record.span_id],
        "trace_id": trace_run_id,
        "dotted_order": dotted_order,
        "name": record.name,
        "run_type": attributes.get("langsmith.span.kind", "chain"),
        "start_time": _time(record.start_ns),
        "end_time": _time(record.end_ns),
        "extra": {"metadata": metadata},
        "tags": [tags] if isinstance(tags, str) else list(tags or []),
        "inputs": _json_field(attributes.get("input.value"), "input") or {},
        "outputs": _json_field(attributes.get("output.value"), "output") or {},
        **destination,
    }
    if record.parent_span_id:
        run["parent_run_id"] = run_ids[record.parent_span_id]
    if record.status == "ERROR":
        run["error"] = record.status_message or "error"
        run["status"] = "error"
    if record.events:
        run["events"] = [
            {"name": event["name"], "time": _time(event["time_ns"]), "kwargs": dict(event.get("attributes") or {})}
            for event in record.events
        ]
    return run


def runs_of_trace(records: list[SpanRecord], destination: dict) -> list[dict]:
    """The runs of one trace, parents before children, each with its dotted order."""
    by_span = {record.span_id: record for record in records}
    run_ids = {record.span_id: run_id_of(record) for record in records}
    dotted: dict[str, str] = {}

    def order_of(record: SpanRecord) -> str:
        if record.span_id not in dotted:
            own = dt.datetime.fromtimestamp(record.start_ns // 10**9, tz=dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
            own += f"{(record.start_ns % 10**9) // 1000:06d}Z{run_ids[record.span_id]}"
            parent = by_span.get(record.parent_span_id) if record.parent_span_id else None
            dotted[record.span_id] = f"{order_of(parent)}.{own}" if parent else own
        return dotted[record.span_id]

    root = next((record for record in records if record.parent_span_id is None), records[0])
    trace_run_id = run_ids[root.span_id]
    ordered = sorted(records, key=lambda record: order_of(record).count("."))
    return [run_of_record(record, order_of(record), trace_run_id, destination, run_ids) for record in ordered]


def encode_multipart(runs: list[dict]) -> tuple[bytes, str]:
    """A multipart/form-data body: ``post.<id>`` for each run, with inputs, outputs and events as
    their own parts. Every part carries Content-Type and Content-Length, as the endpoint requires."""
    boundary = uuid.uuid4().hex
    chunks = []
    for run in runs:
        run = dict(run)
        pieces = {field: run.pop(field) for field in ("inputs", "outputs", "events") if field in run}
        parts = [(f"post.{run['id']}", run)] + [(f"post.{run['id']}.{field}", value) for field, value in pieces.items()]
        for name, value in parts:
            data = json.dumps(value, default=str).encode("utf-8")
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data + b"\r\n"
            )
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def runs_destination(api_key: str, project: str | None = None, agent_id: str | None = None,
                     agent_environment: str | None = None, workspace_id: str | None = None,
                     base_url: str = "https://api.smith.langchain.com", session=None) -> tuple[dict, dict]:
    """Headers and the run fields that route each run: the project by name, or the agent
    environment's tracing project, looked up once."""
    headers = {"x-api-key": api_key}
    if workspace_id:
        headers["X-Tenant-Id"] = workspace_id
    if agent_id:
        response = (session or requests).get(f"{base_url.rstrip('/')}/api/v1/agents/{agent_id}", headers=headers,
                                             timeout=30)
        if response.status_code >= 300:
            raise DestinationError(f"agent {agent_id}: HTTP {response.status_code}: {_error_text(response)}")
        for environment in response.json().get("environments", []):
            if environment["environment"].lower() == (agent_environment or "production").lower():
                return headers, {"session_id": environment["tracer_session_id"]}
        raise DestinationError(f"agent {agent_id} has no {agent_environment or 'production'} environment")
    if not project:
        raise ValueError("a LangSmith project or agent ID is required")
    return headers, {"session_name": project}


def post_runs(runs: list[dict], headers: dict, base_url: str = "https://api.smith.langchain.com",
              max_retries: int = 6, session=None) -> tuple[str, str]:
    """Post runs to /runs/multipart; return (status, detail) like ``post_otlp``."""
    body, content_type = encode_multipart(runs)
    url = f"{base_url.rstrip('/')}/runs/multipart"
    detail = ""
    for attempt in range(max_retries):
        response = None
        try:
            response = (session or requests).post(url, headers={**headers, "Content-Type": content_type},
                                                  data=body, timeout=60)
        except requests.RequestException as error:
            detail = str(error)
        else:
            if response.status_code < 300:
                return "sent", ""
            detail = f"HTTP {response.status_code}: {_error_text(response)}"
            if response.status_code == 409:
                return "conflict", detail
            if response.status_code in (401, 403, 404):
                raise DestinationError(detail)
            if response.status_code not in (408, 429) and response.status_code < 500:
                return "failed", detail
        if attempt < max_retries - 1:
            time.sleep(backoff_seconds(attempt, response))
    return "failed", detail


def send_trace_runs(records: list[SpanRecord], headers: dict, destination: dict,
                    base_url: str = "https://api.smith.langchain.com", session=None) -> tuple[str, str]:
    """Send one trace as LangSmith runs, in a single request."""
    return post_runs(runs_of_trace(records, destination), headers, base_url, session=session)
