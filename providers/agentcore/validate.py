"""Compare AgentCore traces with what the migration wrote to LangSmith.

    python -m providers.agentcore.validate --runtime <runtime-endpoint-prefix> [--limit N] [--project-id ID]

Reads the same recent traces the migration reads, then checks every span against its
LangSmith run: presence, parent, name, run type, error status, start time, thread,
captured content, and the trace's token total. Run it right after the migration, before
new traffic arrives, so both pick the same most recent traces.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import requests

from config import (
    AGENTCORE_LOOKBACK_HOURS,
    LS_AGENT_ENVIRONMENT,
    LS_AGENT_ID,
    LS_API_KEY,
    LS_BASE,
    LS_WORKSPACE_ID,
    NUM_TRACES_TO_REPLAY,
)
from providers.agentcore.data.traces import (
    BOTOCORE_BEDROCK_SCOPE,
    INGEST_WINDOW,
    LLM_OPERATIONS,
    duplicate_llm_spans,
    payload_events_by_span,
)
from utils.agentcore import (
    agentcore_list_runtimes,
    fetch_payload_logs,
    find_recent_trace_ids,
    retrieve_traces,
    to_otel_trace_id,
)

RUN_FIELDS = [
    "ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "PARENT_RUN_IDS", "THREAD_ID",
    "IS_ROOT", "INPUTS_PREVIEW", "OUTPUTS_PREVIEW", "METADATA",
]


def _headers() -> dict:
    headers = {"x-api-key": LS_API_KEY, "Content-Type": "application/json"}
    if LS_WORKSPACE_ID:
        headers["X-Tenant-Id"] = LS_WORKSPACE_ID
    return headers


def resolve_project_id(project_name: str | None) -> str:
    """Find the tracing project behind the agent environment or project the migration wrote to."""
    base = LS_BASE.rstrip("/")
    if LS_AGENT_ID:
        resp = requests.get(f"{base}/api/v1/agents/{LS_AGENT_ID}", headers=_headers(), timeout=30)
        resp.raise_for_status()
        for env in resp.json().get("environments", []):
            if env["environment"].lower() == LS_AGENT_ENVIRONMENT.lower():
                return env["tracer_session_id"]
        raise SystemExit(f"Agent {LS_AGENT_ID} has no {LS_AGENT_ENVIRONMENT} environment")
    resp = requests.get(f"{base}/api/v1/sessions", params={"name": project_name}, headers=_headers(), timeout=30)
    resp.raise_for_status()
    sessions = resp.json()
    if not sessions:
        raise SystemExit(f"No LangSmith project named {project_name}")
    return sessions[0]["id"]


def query_runs(body: dict) -> list[dict]:
    url = f"{LS_BASE.rstrip('/')}/api/v2/runs/query"
    runs, cursor = [], None
    while True:
        page = dict(body, **({"cursor": cursor} if cursor else {}))
        resp = requests.post(url, headers=_headers(), json=page, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        runs.extend(data["items"])
        cursor = data.get("next_cursor")
        if not cursor or not data["items"]:
            return runs


def _parse_time(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _usage(span: dict) -> int:
    """Tokens of one Bedrock request, as ADOT's botocore instrumentation records it."""
    attributes = span.get("attributes") or {}
    return int(attributes.get("gen_ai.usage.input_tokens") or 0) + int(attributes.get("gen_ai.usage.output_tokens") or 0)


def expected_run_type(span: dict, duplicates: set[str]) -> str:
    """The LangSmith run type a span should become: model calls, tool calls, everything else a chain."""
    if span["spanId"] in duplicates:
        return "chain"
    attributes = span.get("attributes") or {}
    if attributes.get("gen_ai.operation.name") in LLM_OPERATIONS:
        return "llm"
    if attributes.get("gen_ai.operation.name") == "execute_tool" or attributes.get("traceloop.span.kind") == "tool":
        return "tool"
    return "chain"


def _has_content(span: dict, payload_events: list[dict]) -> bool:
    attributes = span.get("attributes") or {}
    return bool(
        payload_events
        or any(e.get("name", "").startswith("gen_ai.") for e in span.get("events") or [])
        or attributes.get("gen_ai.input.messages")
        or attributes.get("gen_ai.prompt")
    )


def compare_trace(trace: dict, runs: list[dict], root_tokens: int | None, payloads: dict) -> list[str]:
    """Return the differences between one source trace and its LangSmith runs."""
    problems = []
    spans = {s["spanId"]: s for s in trace["spans"]}
    by_span = {(r.get("metadata") or {}).get("OTEL_SPAN_ID"): r for r in runs}
    span_of_run = {r["id"]: span_id for span_id, r in by_span.items()}
    duplicates = duplicate_llm_spans(trace["spans"])
    missing = sorted(set(spans) - set(by_span))
    if missing:
        problems.append(f"{len(missing)} of {len(spans)} span(s) have no run: {', '.join(missing)}")
    extra = len(runs) - (len(spans) - len(missing))
    if extra:
        problems.append(f"{extra} run(s) do not match a source span")
    for span_id, span in spans.items():
        run = by_span.get(span_id)
        if run is None:
            continue
        label = f"span {span_id} ({span.get('name')})"
        parent = span.get("parentSpanId") if span.get("parentSpanId") in spans else None
        parents = run.get("parent_run_ids") or []
        run_parent = span_of_run.get(parents[-1]) if parents else None
        if run_parent != parent:
            problems.append(f"{label}: parent {run_parent} in LangSmith, {parent} in AgentCore")
        name = span.get("name", "")
        if run["name"] not in (name, name.split(".")[0], name.split(" ")[-1]):
            problems.append(f"{label}: named {run['name']!r} in LangSmith")
        kind = expected_run_type(span, duplicates)
        if run.get("run_type") != kind:
            problems.append(f"{label}: {run.get('run_type')} run in LangSmith, expected {kind}")
        source_error = str((span.get("status") or {}).get("code", "")).upper().endswith("ERROR")
        if source_error != (run.get("status") == "error"):
            problems.append(f"{label}: status {run.get('status')} in LangSmith, {span.get('status')} in AgentCore")
        source_start = dt.datetime.fromtimestamp(int(span["startTimeUnixNano"]) / 1e9, tz=dt.timezone.utc)
        recorded = (run.get("metadata") or {}).get("agentcore_start_time")
        if recorded:
            if abs((_parse_time(recorded) - source_start).total_seconds()) > 0.001:
                problems.append(f"{label}: agentcore_start_time {recorded} does not match the source")
        elif abs((_parse_time(run["start_time"]) - source_start).total_seconds()) > 0.001:
            problems.append(f"{label}: starts {run['start_time']} in LangSmith, {source_start.isoformat()} in AgentCore")
        events = payloads.get((to_otel_trace_id(span["traceId"]), span_id), [])
        if _has_content(span, events) and not (run.get("inputs_preview") or run.get("outputs_preview")):
            problems.append(f"{label}: AgentCore captured content but the LangSmith run has none")
    session = next((s["attributes"]["session.id"] for s in spans.values() if (s.get("attributes") or {}).get("session.id")), None)
    roots = [r for r in runs if r.get("is_root")]
    if session and roots and roots[0].get("thread_id") != session:
        problems.append(f"root thread {roots[0].get('thread_id')}, AgentCore session {session}")
    model_calls = [s for s in spans.values() if (s.get("scope") or {}).get("name") == BOTOCORE_BEDROCK_SCOPE]
    expected_tokens = sum(_usage(s) for s in model_calls)
    if expected_tokens and root_tokens != expected_tokens:
        problems.append(f"trace tokens {root_tokens} in LangSmith, {expected_tokens} in AgentCore")
    return problems


def validate_runtime(runtime: dict, project_id: str, limit: int) -> bool:
    now = dt.datetime.now(dt.timezone.utc)
    end = int(now.timestamp())
    start = end - AGENTCORE_LOOKBACK_HOURS * 3600
    trace_ids = find_recent_trace_ids(runtime["log_group"], start, end, limit)
    traces = [t for t in retrieve_traces(trace_ids, start, end) if t["spans"]]
    for trace in traces:
        trace["id"] = to_otel_trace_id(trace["id"] or trace["spans"][0]["traceId"])
    payloads = payload_events_by_span(fetch_payload_logs(runtime["log_group"], [t["id"] for t in traces], start, end))
    window_start = (now - INGEST_WINDOW - dt.timedelta(hours=1)).isoformat()
    runs = query_runs({"project_ids": [project_id], "min_start_time": window_start, "page_size": 100, "selects": RUN_FIELDS})
    roots = query_runs({
        "project_ids": [project_id], "min_start_time": window_start, "is_root": True,
        "include_subtree_usage": True, "page_size": 100, "selects": ["ID", "TOTAL_TOKENS", "METADATA"],
    })
    runs_by_trace: dict[str, list[dict]] = {}
    for run in runs:
        runs_by_trace.setdefault((run.get("metadata") or {}).get("OTEL_TRACE_ID", ""), []).append(run)
    tokens_by_trace = {(r.get("metadata") or {}).get("OTEL_TRACE_ID", ""): r.get("total_tokens") for r in roots}

    print(f"\n-  {runtime['name']}: {len(traces)} trace(s), {sum(len(t['spans']) for t in traces)} span(s)")
    passed = len(traces) == len(trace_ids)
    if not passed:
        print(f"   ! X-Ray returned {len(traces)} of {len(trace_ids)} trace(s)")
    for trace in traces:
        problems = compare_trace(trace, runs_by_trace.get(trace["id"], []), tokens_by_trace.get(trace["id"]), payloads)
        print(f"   {'+' if not problems else '!'} {trace['id']}: {len(trace['spans'])} span(s)")
        for problem in problems:
            print(f"       - {problem}")
        passed = passed and not problems
    return passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", action="append", help="runtime endpoint name prefix; repeat for more")
    parser.add_argument("--limit", type=int, default=int(NUM_TRACES_TO_REPLAY or 0) or 10)
    parser.add_argument("--project-id", help="LangSmith tracing project ID (default: from LANGSMITH_AGENT_ID)")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for ingestion first")
    args = parser.parse_args(argv)
    runtimes = [r for r in agentcore_list_runtimes() if not args.runtime or any(r["name"].startswith(p) for p in args.runtime)]
    if not runtimes:
        print("No matching AgentCore runtime endpoints.")
        return 1
    if args.wait:
        time.sleep(args.wait)
    results = []
    for runtime in runtimes:
        project_id = args.project_id or resolve_project_id(f"agentcore-{runtime['name']}")
        results.append(validate_runtime(runtime, project_id, args.limit))
    print("\n+  All traces match." if all(results) else "\n!  Differences found.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
