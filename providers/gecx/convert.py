"""Convert one GECX turn into trace spans for LangSmith.

Pure module: standard library only, no Google, OpenTelemetry or network imports. Readers
produce the turn shape below; the sender turns the returned ``SpanRecord`` list into OTLP.

A turn is a dict:

    {
        "project": "my-project", "location": "us", "app": "app-id",
        "conversation": "conversation-id",
        "turn_index": 1,                      # 1-based position in the conversation
        "conversation_meta": {...},           # optional Conversation fields (entryAgent, source, ...)
        "messages": [...],                    # google.cloud.ces Message objects as JSON
        "root_span": {...} or None,           # google.cloud.ces Span as JSON
    }

Message and span objects may use the REST API's camelCase keys (``childSpans``) or the
proto field names (``child_spans``); both are read.

One turn becomes one trace. IDs are derived from the turn's identity and each span's position
in the tree, so converting the same turn twice gives the same IDs.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field

_TIMESTAMP = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[Tt ](\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?\s*([Zz]|[+-]\d{2}:?\d{2}| UTC)?$"
)
_DURATION = re.compile(r"^(-?)(\d+)(?:\.(\d{1,9}))?s$")
_CAMEL_BOUNDARY = re.compile(r"_([a-z0-9])")


@dataclass
class SpanRecord:
    """One span of the output trace, in plain values the sender can encode."""

    trace_id: str  # 32 hex characters
    span_id: str  # 16 hex characters
    parent_span_id: str | None
    name: str
    start_ns: int
    end_ns: int
    attributes: dict = field(default_factory=dict)
    status: str = "UNSET"  # UNSET, OK or ERROR
    status_message: str | None = None
    path: str = "0"  # position in the source span tree, such as "0.2.1"
    events: list = field(default_factory=list)  # {"name", "time_ns", "attributes"}
    # When GECX started the span, if start_ns was moved (see shift_records); else None.
    original_start_ns: int | None = None

    @property
    def source_start_ns(self) -> int:
        return self.start_ns if self.original_start_ns is None else self.original_start_ns


@dataclass(frozen=True)
class Options:
    """What to add to a trace beyond what GECX recorded.

    The defaults are what makes a thread read as a conversation in LangSmith. Each one puts
    something in the trace that GECX did not record as such, so each can be turned off.
    None of them changes a trace or span ID.
    """

    # Give model runs the turn's earlier messages as input and the message they produced as
    # output. Off: model runs carry the model, tokens and timing only, and the two options
    # below have no effect.
    rebuild_messages: bool = True
    # Add a finish reason ("tool_calls" or "stop") to a model run's output. GECX records
    # none; LangSmith's run view needs one to show the output as a chat message.
    infer_finish_reason: bool = True
    # Show the reply of a guardrail that fired as the output of that guardrail's run, as a
    # model run. Off: the run keeps its own type and verdict and the reply is on the root only.
    guardrail_reply_as_model_run: bool = True
    # Mark the turn's root run as failed when any step in it failed. Off: the root run is an
    # error only when GECX recorded an error on the turn itself.
    fail_turn_on_step_error: bool = False


DEFAULTS = Options()


def trace_id_for(project: str, location: str, app: str, conversation: str, turn_index: int) -> str:
    """Trace ID of a turn: the first 16 bytes of a SHA-256 over its identity."""
    key = "\x00".join([project, location, app, conversation, str(int(turn_index))])
    return _nonzero(hashlib.sha256(key.encode("utf-8")).digest()[:16]).hex()


def span_id_for(trace_id: str, path: str) -> str:
    """Span ID: the first 8 bytes of a SHA-256 over the trace ID and the span's index path."""
    digest = hashlib.sha256(bytes.fromhex(trace_id) + b"\x00" + path.encode("ascii")).digest()
    return _nonzero(digest[:8]).hex()


def _nonzero(value: bytes) -> bytes:
    # OpenTelemetry treats an all-zero ID as invalid.
    return value if any(value) else value[:-1] + b"\x01"


def get(obj: dict | None, name: str, default=None):
    """Read a proto field from JSON written with either snake_case or camelCase keys."""
    if not isinstance(obj, dict):
        return default
    if name in obj:
        return obj[name]
    camel = _CAMEL_BOUNDARY.sub(lambda m: m.group(1).upper(), name)
    return obj.get(camel, default)


def parse_timestamp_ns(value) -> int | None:
    """Nanoseconds since the epoch for an RFC 3339 timestamp, keeping all nine fraction digits."""
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        aware = value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
        whole = aware.replace(microsecond=0)
        return int(whole.timestamp()) * 10**9 + aware.microsecond * 1000
    if isinstance(value, dict):  # {"seconds": ..., "nanos": ...}
        return int(value.get("seconds") or 0) * 10**9 + int(value.get("nanos") or 0)
    match = _TIMESTAMP.match(str(value).strip())
    if not match:
        raise ValueError(f"not an RFC 3339 timestamp: {value!r}")
    date, clock, fraction, zone = match.groups()
    zone = (zone or "Z").strip()
    offset = "+00:00" if zone in ("Z", "z", "UTC") else zone if ":" in zone else f"{zone[:3]}:{zone[3:]}"
    whole = dt.datetime.fromisoformat(f"{date}T{clock}{offset}")
    return int(whole.timestamp()) * 10**9 + int((fraction or "").ljust(9, "0") or 0)


def parse_duration_ns(value) -> int | None:
    """Nanoseconds for a protobuf Duration in JSON form, such as "1.250s"."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return int(round(value * 10**9))
    if isinstance(value, dict):
        return int(value.get("seconds") or 0) * 10**9 + int(value.get("nanos") or 0)
    match = _DURATION.match(str(value).strip())
    if not match:
        raise ValueError(f"not a protobuf duration: {value!r}")
    sign, seconds, fraction = match.groups()
    total = int(seconds) * 10**9 + int((fraction or "").ljust(9, "0") or 0)
    return -total if sign else total


def span_bounds(span: dict, fallback_start: int | None = None) -> tuple[int, int]:
    """Start and end of a source span in nanoseconds.

    A missing end is taken from the duration. A span with no times at all takes its parent's
    start and has no length, so it still appears in the trace.
    """
    start = parse_timestamp_ns(get(span, "start_time"))
    end = parse_timestamp_ns(get(span, "end_time"))
    duration = parse_duration_ns(get(span, "duration"))
    if start is None and end is not None and duration is not None:
        start = end - duration
    if start is None:
        start = fallback_start if fallback_start is not None else (end if end is not None else 0)
    if end is None:
        end = start + (duration or 0)
    return start, max(end, start)


def walk_spans(root: dict | None):
    """Yield (path, parent_path, span) for every span of a turn, parents before children."""
    if not root:
        return
    stack = [("0", None, root)]
    while stack:
        path, parent, span = stack.pop()
        yield path, parent, span
        children = get(span, "child_spans") or []
        for index in range(len(children) - 1, -1, -1):
            stack.append((f"{path}.{index}", path, children[index]))


def turn_trace_id(turn: dict) -> str:
    return trace_id_for(turn["project"], turn["location"], turn["app"], turn["conversation"], turn["turn_index"])


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------

SOURCE = "google-gecx"
METADATA = "langsmith.metadata."
RUN_TYPES = {"LLM": "llm", "Tool": "tool"}
GEN_AI_SYSTEM = "gcp.gen_ai"
TRANSFER_TOOL_TYPE = "TransferToAgentTool"
# LangSmith's Trajectory view builds a thread's conversation from model runs only. It needs
# the turn's top run marked as the agent, each model run to say which message format it
# uses, input messages on the model run, and its output in that format's envelope.
MESSAGE_FORMAT = "completions"
AGENT_TYPE, MESSAGE_FORMAT_KEY = METADATA + "ls_agent_type", METADATA + "ls_message_format"
# Message times have millisecond precision, so one may read slightly earlier than the
# start of the model call that produced it.
TEXT_BEFORE_LLM_START_NS = 2_000_000

_NOT_KEY_CHARS = re.compile(r"[^a-z0-9]+")
_CAMEL_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def normalize_key(key: str) -> str:
    """"time to first chunk (ms)" and "guardrailType" as time_to_first_chunk_ms and guardrail_type."""
    return _NOT_KEY_CHARS.sub("_", _CAMEL_HUMP.sub("_", str(key)).lower()).strip("_")


def run_type_for(span_name: str, attributes: dict | None = None) -> str:
    """llm for model calls, tool for tool calls, chain for everything else.

    A guardrail that asks a model (LLM policy, prompt security) records that model and its
    token counts, so it is an llm run too and its usage is counted.
    """
    if span_name == "Guardrail" and attributes and attributes.get("model") and (
        attributes.get("input_token_count") is not None or attributes.get("output_token_count") is not None
    ):
        return "llm"
    return RUN_TYPES.get(span_name, "chain")


def resource_id(name) -> str | None:
    """Last segment of a resource name such as projects/p/locations/us/apps/a/agents/x."""
    if not name:
        return None
    return str(name).rstrip("/").rsplit("/", 1)[-1]


def attribute_value(value):
    """A value OpenTelemetry accepts as a span attribute; structures become JSON text."""
    if isinstance(value, int) and not isinstance(value, bool) and not -(2**63) <= value < 2**63:
        return str(value)  # OTLP integers are 64-bit; a larger one would be dropped
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return value
    return to_json(value)


def to_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _chunks(message: dict) -> list[dict]:
    return [c for c in (get(message, "chunks") or []) if isinstance(c, dict)]


def _is_user(message: dict) -> bool:
    return str(get(message, "role") or "").lower() == "user"


def _tool_call(call: dict) -> dict:
    name = get(call, "display_name") or resource_id(get(call, "tool")) or resource_id(
        get(get(call, "toolset_tool"), "tool_id") or get(get(call, "toolset_tool"), "toolset")
    )
    return {
        "id": get(call, "id") or "",
        "type": "function",
        "function": {"name": name or "tool", "arguments": to_json(get(call, "args") or {})},
    }


def _transfer_call(transfer: dict, call_id: str | None) -> dict:
    target = get(transfer, "display_name") or resource_id(get(transfer, "target_agent")) or ""
    return {
        "id": call_id or "",
        "type": "function",
        "function": {"name": "transfer_to_agent", "arguments": to_json({"agent_name": target})},
    }


def _media_note(kind: str, value: dict) -> str:
    return f"[{kind}: {get(value, 'mime_type') or 'unknown type'}]"


def chat_messages(messages: list[dict], transfer_ids: list[str] | None = None) -> list[dict]:
    """The turn's messages in chat format (role, content, tool_calls, tool_call_id).

    Each returned message also carries ``_index`` (its source message) and ``_time_ns``.
    Variable snapshots (default_variables, updated_variables) are not conversation content
    and are left out; see ``variables_of``.
    """
    transfer_ids = list(transfer_ids or [])
    result = []
    for index, message in enumerate(messages or []):
        role = get(message, "role") or ""
        time_ns = parse_timestamp_ns(get(message, "event_time"))
        texts, calls, responses = [], [], []
        for chunk in _chunks(message):
            if get(chunk, "text") is not None:
                texts.append(str(get(chunk, "text")))
            elif get(chunk, "transcript") is not None:
                texts.append(str(get(chunk, "transcript")))
            elif get(chunk, "payload") is not None:
                texts.append(to_json(get(chunk, "payload")))
            elif get(chunk, "image") is not None:
                texts.append(_media_note("image", get(chunk, "image")))
            elif get(chunk, "blob") is not None:
                texts.append(_media_note("blob", get(chunk, "blob")))
            elif get(chunk, "tool_call") is not None:
                calls.append(_tool_call(get(chunk, "tool_call")))
            elif get(chunk, "agent_transfer") is not None:
                calls.append(_transfer_call(get(chunk, "agent_transfer"), transfer_ids.pop(0) if transfer_ids else None))
            elif get(chunk, "tool_response") is not None:
                responses.append(get(chunk, "tool_response"))
        extra = {"_index": index, "_time_ns": time_ns, "_from_user": _is_user(message)}
        if _is_user(message):
            if texts:
                result.append({"role": "user", "content": "\n".join(texts), **extra})
        elif texts or calls:
            assistant = {"role": "assistant", "content": "\n".join(texts), **extra}
            if role:
                assistant["name"] = role
            if calls:
                assistant["tool_calls"] = calls
            result.append(assistant)
        for response in responses:
            name = get(response, "display_name") or resource_id(get(response, "tool"))
            tool_message = {
                "role": "tool",
                "tool_call_id": get(response, "id") or "",
                "content": to_json(get(response, "response") or {}),
                **extra,
            }
            if name:
                tool_message["name"] = name
            result.append(tool_message)
    return result


def _public(message: dict) -> dict:
    return {k: v for k, v in message.items() if not k.startswith("_")}


def variables_of(messages: list[dict]) -> tuple[dict, dict]:
    """(default variables, updated variables) recorded in a turn's messages, later values winning."""
    defaults, updated = {}, {}
    for message in messages or []:
        for chunk in _chunks(message):
            if isinstance(get(chunk, "default_variables"), dict):
                defaults.update(get(chunk, "default_variables"))
            if isinstance(get(chunk, "updated_variables"), dict):
                updated.update(get(chunk, "updated_variables"))
    return defaults, updated


def tool_messages_by_id(messages: list[dict]) -> dict[str, dict]:
    """Tool call args and responses from the turn's messages, keyed by tool call ID."""
    found: dict[str, dict] = {}
    for message in messages or []:
        for chunk in _chunks(message):
            call, response = get(chunk, "tool_call"), get(chunk, "tool_response")
            if isinstance(call, dict) and get(call, "id"):
                found.setdefault(get(call, "id"), {})["args"] = get(call, "args") or {}
            if isinstance(response, dict) and get(response, "id"):
                found.setdefault(get(response, "id"), {})["response"] = get(response, "response")
    return found


def tool_error(attributes: dict, response) -> str | None:
    """The error text of a failed tool span.

    GECX puts an ``error`` attribute on the span and answers ``{"status": "error", "error": ...}``.
    A response that merely has an ``error`` field next to other results is the tool's own
    reply to the model, not a failed call.
    """
    error = attributes.get("error")
    if not error and isinstance(response, dict) and response.get("error"):
        if response.get("status") == "error" or set(response) <= {"error", "status"}:
            error = response["error"]
    return _error_text(error)


def _error_text(error) -> str | None:
    if not error:
        return None
    return error if isinstance(error, str) else to_json(error)


def _set_error(record: SpanRecord, error: str) -> None:
    first_line, _, rest = error.partition("\n")
    record.status, record.status_message = "ERROR", first_line
    event = {"exception.type": "GecxError", "exception.message": first_line}
    if rest.strip():
        event["exception.stacktrace"] = rest
    record.events.append({"name": "exception", "time_ns": record.end_ns, "attributes": event})


def _common_metadata(turn: dict) -> dict:
    meta = turn.get("conversation_meta") or {}
    values = {
        "source": SOURCE,
        "session_id": turn["conversation"],
        "gecx_project": turn["project"],
        "gecx_location": turn["location"],
        "gecx_app": turn["app"],
        "gecx_conversation": turn["conversation"],
        "gecx_turn_index": int(turn["turn_index"]),
        "gecx_conversation_source": get(meta, "source"),
        "gecx_app_version": resource_id(get(meta, "app_version")),
        "gecx_deployment": resource_id(get(meta, "deployment")),
        "gecx_language_code": get(meta, "language_code"),
        "gecx_entry_agent": resource_id(get(meta, "entry_agent")),
    }
    return {METADATA + key: value for key, value in values.items() if value not in (None, "")}


def root_name(turn: dict, spans: list[tuple[str, str | None, dict]]) -> str:
    """Name of the root run: the conversation's entry agent, by display name when known."""
    entry = resource_id(get(turn.get("conversation_meta") or {}, "entry_agent"))
    if entry:
        return (turn.get("agent_names") or {}).get(entry) or entry
    for _, _, span in spans:
        agent = (get(span, "attributes") or {}).get("agent")
        if agent:
            return str(agent)
    for message in turn.get("messages") or []:
        if not _is_user(message) and get(message, "role"):
            return str(get(message, "role"))
    return "gecx"


def _synthetic_root(turn: dict) -> dict | None:
    """A root span for a turn that has messages but no recorded span, timed by its messages."""
    times = [t for t in (parse_timestamp_ns(get(m, "event_time")) for m in turn.get("messages") or []) if t is not None]
    if not times:
        return None
    return {"name": "root", "start_ns": min(times), "end_ns": max(times), "attributes": {}, "synthetic": True}


def _llm_outputs(spans, records, messages, chat) -> dict[str, list[dict]]:
    """Which messages each LLM span produced, keyed by span path.

    GECX records no content on LLM spans. A tool call is credited to the LLM span that
    comes before its Tool span among the same parent's children; a hand-off the same way
    through its transfer Tool span. Text is credited to the most recent LLM span of the same
    agent, provided no other model or tool call started between that span ending and the
    text being logged, and no guardrail fired on that model call. Anything that does not
    fit is left on the root run only.
    """
    by_parent: dict[str | None, list[str]] = {}
    for path, parent, _ in spans:
        by_parent.setdefault(parent, []).append(path)
    span_at = {path: span for path, _, span in spans}

    def agent_of(path):
        return (get(span_at[path], "attributes") or {}).get("agent")

    owner_of_call: dict[str, str] = {}
    tool_span_ids: set[str] = set()
    transfer_owner_at: dict[str, str | None] = {}
    for siblings in by_parent.values():
        last_llm = None
        for path in siblings:
            span = span_at[path]
            attributes = _normalized(get(span, "attributes"))
            if get(span, "name") == "LLM":
                last_llm = path
            elif get(span, "name") == "Tool":
                owner = last_llm if last_llm and agent_of(last_llm) in (None, agent_of(path)) else None
                if attributes.get("tool_call_id"):
                    tool_span_ids.add(str(attributes["tool_call_id"]))
                if attributes.get("tool_call_id") and owner:
                    owner_of_call[str(attributes["tool_call_id"])] = owner
                if attributes.get("type") == TRANSFER_TOOL_TYPE:
                    transfer_owner_at[path] = owner
    # Same order as the transfer call IDs handed to chat_messages: the tree's pre-order.
    transfer_owners = [transfer_owner_at[path] for path, _, _ in spans if path in transfer_owner_at]
    # Later model or tool steps, which produce their own content.
    starts = sorted(records[path].start_ns for path, _, span in spans if get(span, "name") in ("LLM", "Tool"))
    # Guardrails that fired replace the answer of any model call they were judging.
    fired = [
        (records[path].start_ns, records[path].end_ns) for path, _, span in spans
        if get(span, "name") == "Guardrail" and _normalized(get(span, "attributes")).get("triggered")
    ]
    llm_paths = [path for path, _, span in spans if get(span, "name") == "LLM"]

    outputs: dict[str, list[dict]] = {}
    transfer_index = 0
    for message in chat:
        if message["role"] != "assistant":
            continue
        source = messages[message["_index"]]
        owners = set()
        for chunk in _chunks(source):
            call = get(chunk, "tool_call")
            if isinstance(call, dict):
                call_id = str(get(call, "id"))
                if call_id in tool_span_ids:
                    owners.add(owner_of_call.get(call_id))
                else:
                    # No Tool span ran for this call (a before-tool callback stopped it, say),
                    # so place it like text: by the model call that had just finished.
                    owners.add(_text_owner(message, llm_paths, records, agent_of, starts, fired))
            elif get(chunk, "agent_transfer") is not None:
                owners.add(transfer_owners[transfer_index] if transfer_index < len(transfer_owners) else None)
                transfer_index += 1
        if not message.get("tool_calls"):
            owners.add(_text_owner(message, llm_paths, records, agent_of, starts, fired))
        if len(owners) == 1 and None not in owners:
            outputs.setdefault(owners.pop(), []).append(message)
    return outputs


def _transfer_ids(spans) -> list[str]:
    """Call IDs of the turn's hand-offs, in order. Messages record a hand-off without one."""
    return [
        str(_normalized(get(span, "attributes")).get("tool_call_id") or "")
        for _, _, span in spans
        if get(span, "name") == "Tool" and _normalized(get(span, "attributes")).get("type") == TRANSFER_TOOL_TYPE
    ]


def _completion(messages: list[dict], model: str | None = None, finish_reason: bool = True) -> dict:
    """One model response as a Chat Completions object. Messages are merged: a response is one message.

    LangSmith's Trajectory view reads ``choices``. Its run view shows the output as a chat
    message only when ``object`` and ``finish_reason`` are there too. GECX records no finish
    reason, so it is inferred: ``tool_calls`` for a response that calls tools, else ``stop``.
    """
    merged = _public(messages[0])
    if len(messages) > 1:
        merged["content"] = "\n".join(m["content"] for m in messages if m.get("content"))
        calls = [call for m in messages for call in m.get("tool_calls") or []]
        if calls:
            merged["tool_calls"] = calls
    choice = {"index": 0, "message": merged}
    if finish_reason:
        choice["finish_reason"] = "tool_calls" if merged.get("tool_calls") else "stop"
    completion = {"object": "chat.completion", "choices": [choice]}
    if model:
        completion["model"] = model
    return completion


def _llm_inputs(record: SpanRecord, produced: list[dict] | None, chat: list[dict], earlier: list[dict]) -> list[dict]:
    """The turn's messages that came before a model call.

    GECX does not record what it sent to the model. These are the messages of the same turn
    logged before the model answered, not the prompt: no instructions, and no earlier turn
    except the one this turn continues (``earlier``, see ``link_turns``).
    """
    if produced:
        first = next(i for i, message in enumerate(chat) if message is produced[0])
        return earlier + [_public(m) for m in chat[:first]]
    return earlier + [
        _public(m) for m in chat
        if m["_from_user"] or (m["_time_ns"] is not None and m["_time_ns"] <= record.start_ns)
    ]


def _guardrail_reply(spans, records, chat, llm_outputs) -> tuple[str | None, list[dict]]:
    """(path of the guardrail that answered the turn, the reply it gave).

    When a guardrail fires GECX answers with the guardrail's configured reply, which no model
    call produced. It is credited to the first guardrail that fired.
    """
    fired = [
        path for path, _, span in spans
        if get(span, "name") == "Guardrail" and _normalized(get(span, "attributes")).get("triggered")
    ]
    if not fired:
        return None, []
    path = min(fired, key=lambda p: records[p].start_ns)
    credited = {id(m) for messages in llm_outputs.values() for m in messages}
    reply = [
        m for m in chat
        if m["role"] == "assistant" and id(m) not in credited and not m.get("tool_calls")
        # Message times are whole milliseconds, span times are not.
        and m["_time_ns"] is not None and m["_time_ns"] >= records[path].start_ns - TEXT_BEFORE_LLM_START_NS
    ]
    return (path, reply) if reply else (None, [])


def _text_owner(message, llm_paths, records, agent_of, starts, fired=()) -> str | None:
    time_ns = message["_time_ns"]
    if time_ns is None:
        return None
    best = None
    for path in llm_paths:
        if agent_of(path) not in (None, message.get("name")):
            continue
        # With text streaming the reply is logged while its model call is still running,
        # so the model call only has to have started.
        if records[path].start_ns - TEXT_BEFORE_LLM_START_NS <= time_ns and (
            best is None or records[path].start_ns > records[best].start_ns
        ):
            best = path
    if best is None:
        return None
    end = records[best].end_ns
    # Another model or tool step between the model finishing and the text being logged means
    # the text may not be this model call's.
    if any(end < start < time_ns for start in starts):
        return None
    # A guardrail that fired while or after this model call ran replaced its answer: GECX
    # runs such guardrails alongside the model and discards the model's reply.
    if any(guard_start <= time_ns and records[best].start_ns <= guard_end for guard_start, guard_end in fired):
        return None
    return best


def _normalized(attributes) -> dict:
    return {normalize_key(k): v for k, v in (attributes or {}).items()} if isinstance(attributes, dict) else {}


def _metadata_from(attributes: dict, consumed: set[str], taken: dict) -> dict:
    """Source span attributes not mapped elsewhere, kept as gecx_* metadata.

    An attribute whose name is already used by the adapter's own metadata (``app``,
    ``conversation``, ...) is kept as gecx_attr_<name> rather than replacing it.
    """
    result = {}
    for key, value in attributes.items():
        if not key or key in consumed or value is None:
            continue
        name = f"{METADATA}gecx_{key}"
        result[f"{METADATA}gecx_attr_{key}" if name in taken else name] = attribute_value(value)
    return result


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _apply_llm(record: SpanRecord, attributes: dict, outputs: list[dict] | None, chat: list[dict],
               earlier: list[dict], options: Options = DEFAULTS) -> set[str]:
    model = attributes.get("model")
    record.name = str(model) if model else record.name
    consumed = _apply_usage(record, attributes)
    if options.rebuild_messages:
        _apply_messages(record, _llm_inputs(record, outputs, chat, earlier), outputs, options)
    return consumed


def _apply_messages(record: SpanRecord, inputs: list[dict], outputs: list[dict] | None,
                    options: Options = DEFAULTS) -> None:
    """Put reconstructed messages on a model run, in the shape the Trajectory view reads."""
    record.attributes[MESSAGE_FORMAT_KEY] = MESSAGE_FORMAT
    if inputs:
        record.attributes["input.value"] = to_json({"messages": inputs})
        record.attributes[METADATA + "gecx_input_from_messages"] = True
    if outputs:
        record.attributes["output.value"] = to_json(_completion(
            outputs, record.attributes.get("gen_ai.request.model"), options.infer_finish_reason
        ))
        record.attributes[METADATA + "gecx_output_from_messages"] = True


def _apply_usage(record: SpanRecord, attributes: dict) -> set[str]:
    """Model and token counts of a span that called a model."""
    model = attributes.get("model")
    record.attributes["gen_ai.operation.name"] = "chat"
    record.attributes["gen_ai.system"] = GEN_AI_SYSTEM
    if model:
        record.attributes["gen_ai.request.model"] = str(model)
    tokens_in, tokens_out = _int(attributes.get("input_token_count")), _int(attributes.get("output_token_count"))
    thought = _int(attributes.get("thought_token_count"))
    if tokens_in is not None:
        record.attributes["gen_ai.usage.input_tokens"] = tokens_in
    if tokens_out is not None:
        record.attributes["gen_ai.usage.output_tokens"] = tokens_out
    if tokens_in is not None or tokens_out is not None:
        record.attributes["gen_ai.usage.total_tokens"] = (tokens_in or 0) + (tokens_out or 0)
    if thought is not None:
        record.attributes["gen_ai.usage.reasoning.output_tokens"] = thought
    return {"model", "input_token_count", "output_token_count", "thought_token_count"}


def _apply_tool(record: SpanRecord, attributes: dict, from_messages: dict[str, dict]) -> set[str]:
    name = attributes.get("name") or resource_id(attributes.get("tool"))
    call_id = attributes.get("tool_call_id")
    fallback = from_messages.get(str(call_id), {}) if call_id else {}
    args = attributes["args"] if "args" in attributes else fallback.get("args")
    response = attributes["response"] if "response" in attributes else fallback.get("response")
    if name:
        record.name = str(name)
        record.attributes["gen_ai.tool.name"] = str(name)
    if call_id:
        record.attributes["gen_ai.tool.call.id"] = str(call_id)
    if args is not None:
        record.attributes["input.value"] = to_json(args)
    if response is not None:
        record.attributes["output.value"] = to_json(response)
    error = tool_error(attributes, response)
    if error:
        _set_error(record, error)
    if attributes.get("request_uri"):
        # The query string repeats the arguments and, for APIs keyed that way, carries the key.
        record.attributes[METADATA + "gecx_request_uri"] = str(attributes["request_uri"]).split("?", 1)[0]
    return {"name", "tool", "args", "response", "error", "request_uri"}


def _apply_callback(record: SpanRecord, attributes: dict) -> set[str]:
    stage = attributes.get("stage")
    record.name = f"Callback: {stage}" if stage else record.name
    record.attributes[AGENT_TYPE] = "middleware"
    return set()


def _apply_guardrail(record: SpanRecord, attributes: dict, reply: list[dict] | None = None,
                     chat: list[dict] | None = None, earlier: list[dict] | None = None,
                     options: Options = DEFAULTS) -> set[str]:
    name = attributes.get("name") or attributes.get("guardrail_type") or attributes.get("type")
    record.name = f"Guardrail: {name}" if name else record.name
    consumed = set()
    if record.attributes["langsmith.span.kind"] == "llm":
        consumed |= _apply_usage(record, attributes)
    if reply:
        # This guardrail answered the user in place of the agent. The Trajectory view only
        # shows a reply that a model run produced, so the run is a model run even for a
        # guardrail that uses no model. Why it fired stays in gecx_triggered, gecx_reason
        # and gecx_trigger_content.
        record.attributes["langsmith.span.kind"] = "llm"
        sent = (earlier or []) + [_public(m) for m in chat or [] if m["_from_user"]]
        _apply_messages(record, sent, reply, options)
        return consumed
    # A check alongside the conversation, not part of it.
    record.attributes[AGENT_TYPE] = "middleware"
    if attributes.get("trigger_content") is not None:
        record.attributes["input.value"] = to_json({"content": attributes["trigger_content"]})
    outcome = {k: attributes[k] for k in ("triggered", "reason") if attributes.get(k) is not None}
    if outcome:
        record.attributes["output.value"] = to_json(outcome)
    return consumed | {"trigger_content"}


def iso_time(ns: int) -> str:
    moment = dt.datetime.fromtimestamp(ns // 10**9, tz=dt.timezone.utc).replace(microsecond=(ns % 10**9) // 1000)
    return moment.isoformat().replace("+00:00", "Z")


def shift_records(records: list[SpanRecord], shift_ns: int) -> list[SpanRecord]:
    """Move a trace by ``shift_ns``, keeping its durations, and record each span's GECX start.

    For replaying turns older than LangSmith's ingest window. IDs are unaffected.
    """
    if not shift_ns:
        return records
    for record in records:
        if record.original_start_ns is None:
            record.original_start_ns = record.start_ns
            record.attributes[METADATA + "gecx_start_time"] = iso_time(record.start_ns)
        record.start_ns += shift_ns
        record.end_ns += shift_ns
        for event in record.events:
            event["time_ns"] += shift_ns
    return records


def convert_turn(turn: dict, options: Options | None = None) -> list[SpanRecord]:
    """Convert one turn into the spans of one trace, root first.

    Returns an empty list for a turn with nothing to show (no span and no timed message).
    """
    options = options or DEFAULTS
    messages = turn.get("messages") or []
    trace_id = turn_trace_id(turn)
    common = _common_metadata(turn)
    spans = list(walk_spans(turn.get("root_span")))
    synthetic = None
    if not spans:
        synthetic = _synthetic_root(turn)
        if synthetic is None:
            return []
        spans = [("0", None, synthetic)]

    message_bounds = _synthetic_root(turn)
    records: dict[str, SpanRecord] = {}
    for path, parent, span in spans:
        if synthetic is not None:
            start, end = synthetic["start_ns"], synthetic["end_ns"]
        elif parent is None and get(span, "start_time") in (None, "") and get(span, "end_time") in (None, ""):
            if message_bounds is None:
                return []  # nothing in the turn says when it happened
            start, end = message_bounds["start_ns"], message_bounds["end_ns"]
        else:
            start, end = span_bounds(span, records[parent].start_ns if parent else None)
        source_name = str(get(span, "name") or "span")
        records[path] = SpanRecord(
            trace_id=trace_id,
            span_id=span_id_for(trace_id, path),
            parent_span_id=records[parent].span_id if parent else None,
            name=source_name,
            start_ns=start,
            end_ns=end,
            attributes={
                "langsmith.span.kind": run_type_for(source_name, _normalized(get(span, "attributes"))) if parent else "chain",
                "langsmith.span.tags": "gecx",
                **common,
                METADATA + "gecx_span_name": source_name,
                METADATA + "gecx_span_path": path,
            },
            path=path,
        )

    chat = chat_messages(messages, _transfer_ids(spans))
    llm_outputs = _llm_outputs(spans, records, messages, chat)
    replying_guardrail, guardrail_reply = None, []
    if options.rebuild_messages and options.guardrail_reply_as_model_run:
        replying_guardrail, guardrail_reply = _guardrail_reply(spans, records, chat, llm_outputs)
    earlier = list(turn.get("earlier_messages") or [])
    from_messages = tool_messages_by_id(messages)

    for path, parent, span in spans:
        record = records[path]
        attributes = _normalized(get(span, "attributes"))
        consumed = {"agent"}
        if attributes.get("agent"):
            record.attributes[METADATA + "gecx_agent"] = str(attributes["agent"])
        if parent is None:
            _apply_root(record, turn, spans, messages, chat, synthetic is not None)
        elif get(span, "name") == "LLM":
            consumed |= _apply_llm(record, attributes, llm_outputs.get(path), chat, earlier, options)
        elif get(span, "name") == "Tool":
            consumed |= _apply_tool(record, attributes, from_messages)
        elif get(span, "name") == "Callback":
            consumed |= _apply_callback(record, attributes)
        elif get(span, "name") == "Guardrail":
            consumed |= _apply_guardrail(
                record, attributes, guardrail_reply if path == replying_guardrail else None, chat, earlier,
                options,
            )
        if record.status != "ERROR" and record.attributes["langsmith.span.kind"] != "tool" and attributes.get("error"):
            _set_error(record, _error_text(attributes["error"]))
            consumed.add("error")
        if record.status != "ERROR" and attributes.get("fallback_reason"):
            # The step failed and GECX carried on with a fallback: a callback that raised, or
            # a model that asked for a function that does not exist.
            reason = _error_text(attributes["fallback_reason"])
            if attributes.get("unexpected_function_call"):
                reason = f"{reason}: {attributes['unexpected_function_call']}"
            _set_error(record, reason)
        record.attributes.update(_metadata_from(attributes, consumed, record.attributes))
    result = [records[path] for path, _, _ in spans]
    if options.fail_turn_on_step_error and result[0].status != "ERROR":
        failed = [r for r in result[1:] if r.status == "ERROR"]
        if failed:
            more = f" (and {len(failed) - 1} more)" if len(failed) > 1 else ""
            _set_error(result[0], f"{failed[0].name}: {failed[0].status_message}{more}")
            result[0].attributes[METADATA + "gecx_failed_steps"] = len(failed)
    return result


def _apply_root(record: SpanRecord, turn: dict, spans, messages, chat, synthetic: bool) -> None:
    record.name = root_name(turn, [] if synthetic else spans)
    record.attributes[AGENT_TYPE] = "root"
    # What the client sent this turn (text, or its answer to a client-side tool call) is the input.
    sent = [_public(m) for m in chat if m["_from_user"]]
    produced = [_public(m) for m in chat if not m["_from_user"]]
    record.attributes["input.value"] = to_json({"messages": sent})
    record.attributes["output.value"] = to_json({"messages": produced})
    if sent and not produced and len(spans) == 1 and not synthetic:
        # GECX stores a turn that failed outright (the client got an error) like this,
        # with nothing that says it failed.
        record.attributes[METADATA + "gecx_no_response"] = True
    defaults, updated = variables_of(messages)
    if defaults:
        record.attributes[METADATA + "gecx_default_variables"] = to_json(defaults)
    if updated:
        record.attributes[METADATA + "gecx_updated_variables"] = to_json(updated)
    if synthetic:
        record.attributes[METADATA + "gecx_missing_root_span"] = True


# ---------------------------------------------------------------------------
# Turn shape helpers shared by the readers
# ---------------------------------------------------------------------------

_CONVERSATION_NAME = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/apps/(?P<app>[^/]+)"
    r"/(?:conversations|sessions)/(?P<conversation>[^/]+)$"
)
CONVERSATION_META_FIELDS = (
    "start_time", "end_time", "turn_count", "source", "input_types", "entry_agent",
    "deployment", "app_version", "language_code",
)


def parse_conversation_name(name: str) -> dict:
    """project, location, app and conversation from a conversation (or session) resource name."""
    match = _CONVERSATION_NAME.match(name or "")
    if not match:
        raise ValueError(f"not a conversation resource name: {name!r}")
    return match.groupdict()


def link_turns(turns: list[dict]) -> list[dict]:
    """Give a turn that answers a client-side tool call the messages of the turn that made it.

    A client-side tool call ends a turn and the client's answer starts the next one. Taken
    alone, that next turn answers a call nobody made, and LangSmith's Trajectory view, which
    needs a user message in a model run's input, does not show its reply. Such a turn gets
    ``earlier_messages``: the chat messages of the turn right before it, plus that turn's own
    if it was a continuation too. ``turns`` are one conversation's turns, changed in place.
    """
    previous = None
    for turn in sorted(turns, key=lambda t: int(t["turn_index"])):
        turn.pop("earlier_messages", None)
        answered = {
            str(get(get(chunk, "tool_response"), "id"))
            for message in turn.get("messages") or [] if _is_user(message)
            for chunk in _chunks(message) if isinstance(get(chunk, "tool_response"), dict)
        }
        if answered and previous is not None and int(previous["turn_index"]) == int(turn["turn_index"]) - 1:
            asked = {
                str(get(get(chunk, "tool_call"), "id"))
                for message in previous.get("messages") or [] if not _is_user(message)
                for chunk in _chunks(message) if isinstance(get(chunk, "tool_call"), dict)
            }
            if answered & asked:
                spans = list(walk_spans(previous.get("root_span")))
                turn["earlier_messages"] = list(previous.get("earlier_messages") or []) + [
                    _public(m) for m in chat_messages(previous.get("messages") or [], _transfer_ids(spans))
                ]
        previous = turn
    return turns


def turns_of_conversation(conversation: dict, agent_names: dict | None = None) -> list[dict]:
    """Split a Conversation (GetConversation JSON) into turns in the converter's shape."""
    identity = parse_conversation_name(get(conversation, "name"))
    meta = {f: get(conversation, f) for f in CONVERSATION_META_FIELDS if get(conversation, f) is not None}
    return link_turns([
        {
            **identity,
            "turn_index": index,
            "conversation_meta": meta,
            "agent_names": agent_names or {},
            "messages": get(turn, "messages") or [],
            "root_span": get(turn, "root_span"),
        }
        for index, turn in enumerate(get(conversation, "turns") or [], start=1)
    ])


def turn_of_session_output(session: str, output: dict, agent_names: dict | None = None) -> dict:
    """A turn from one RunSession output that carries diagnostic_info (the last output of a turn)."""
    info = get(output, "diagnostic_info") or {}
    return {
        **parse_conversation_name(session),
        "turn_index": int(get(output, "turn_index") or 1),
        "conversation_meta": {},
        "agent_names": agent_names or {},
        "messages": get(info, "messages") or [],
        "root_span": get(info, "root_span"),
    }


def name_entry_agents(turns: list[dict], fallback: str | None = None) -> list[dict]:
    """Set the entry agent on turns that do not say which agent their conversation started at.

    BigQuery rows carry no conversation fields. The agent that acts first in a conversation's
    first turn is its entry agent. A conversation GECX keeps for an agent used as a tool
    (``agent-tool-...``) has that agent acting first in every turn. Otherwise ``fallback``,
    normally the app's root agent, is used: right unless the conversation was started at
    another agent and its first turn is not among ``turns``. ``turns`` are one conversation's
    turns, changed in place.
    """
    def first_agent(turn):
        for _, _, span in walk_spans(turn.get("root_span")):
            agent = (get(span, "attributes") or {}).get("agent")
            if agent:
                return str(agent)
        return None

    opening = next((t for t in turns if int(t["turn_index"]) == 1), None)
    started_by = first_agent(opening) if opening else None
    for turn in turns:
        meta = turn.setdefault("conversation_meta", {})
        if get(meta, "entry_agent"):
            continue
        agent = started_by or (first_agent(turn) if str(turn.get("conversation", "")).startswith("agent-tool-") else None)
        if agent:
            # Spans name an agent by display name; keep the ID where the app's agents are known.
            ids = {display: agent_id for agent_id, display in (turn.get("agent_names") or {}).items()}
            meta["entry_agent"] = ids.get(agent, agent)
        elif fallback:
            meta["entry_agent"] = fallback
    return turns


def _whole_numbers(value):
    """BigQuery's JSON columns give every number as a float (933.0); the API gives 933."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _whole_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_whole_numbers(v) for v in value]
    return value


def _json_column(value):
    if value is None or value == "":
        return None
    return _whole_numbers(json.loads(value) if isinstance(value, (str, bytes)) else value)


def _bigquery_span(span: dict) -> dict:
    return {
        "name": get(span, "name"),
        "startTime": get(span, "start_time"),
        "endTime": get(span, "end_time"),
        "attributes": _json_column(get(span, "attributes")) or {},
        "childSpans": _json_column(get(span, "child_spans")) or [],
    }


def turn_of_bigquery_row(row: dict, agent_names: dict | None = None, entry_agent: str | None = None,
                         location: str | None = None, app: str | None = None) -> dict:
    """A turn from one row of the GECX BigQuery export table (one row per turn).

    Rows have no conversation-level fields. ``entry_agent`` (an agent resource name or ID,
    normally the app's root agent) names the root run the way the API path does.
    ``location`` and ``app`` stand in for a row where those columns are empty, so the trace
    ID stays the one the API path derives.
    """
    meta = {"app_version": row.get("app_version_id"), "deployment": row.get("deployment_id"), "entry_agent": entry_agent}
    roots = [_bigquery_span(s) for s in row.get("root_spans") or []]
    if len(roots) > 1:  # not seen in practice; keep every span under one root
        starts = [t for t in (parse_timestamp_ns(r["startTime"]) for r in roots) if t is not None]
        ends = [t for t in (parse_timestamp_ns(r["endTime"]) for r in roots) if t is not None]
        root = {"name": "root", "startTime": {"seconds": 0, "nanos": min(starts)} if starts else None,
                "endTime": {"seconds": 0, "nanos": max(ends)} if ends else None,
                "attributes": {"merged root spans": len(roots)}, "childSpans": roots}
    else:
        root = roots[0] if roots else None
    return {
        "project": row["project_id"],
        "location": row.get("location") or location or "",
        "app": row.get("app_id") or app or "",
        "conversation": row["conversation_id"],
        "turn_index": int(row["turn_index"]),
        "conversation_meta": {k: v for k, v in meta.items() if v},
        "agent_names": agent_names or {},
        "messages": [
            {"role": m.get("role"), "eventTime": m.get("event_time"), "chunks": _json_column(m.get("chunks")) or []}
            for m in row.get("messages") or []
        ],
        "root_span": root,
    }
