"""Compare GECX turns with the traces the export wrote to LangSmith.

    python -m providers.gecx.validate --project <gcp-project> --app <app-id>
        [--location us] [--langsmith-project NAME] [--conversation ID ...]
        [--since RFC3339] [--until RFC3339] [--manifest manifest.jsonl] [--wait SECONDS]

Reads the same conversations the export reads, converts them again, and checks every span
against its LangSmith run: that the run exists, its parent, name, run type, error status,
start and end time, inputs and outputs, token counts, and that all turns of a conversation
share one thread. Runs that match no source span are reported too, so a second export that
created duplicates would show up. With ``--manifest`` (written by e2e/seed_traffic.py) it
also checks that every turn the client sent was recorded by GECX and exported.

Exits with status 1 on any difference, or when there is nothing to compare.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter

import requests

from providers.gecx import config
from providers.gecx.convert import METADATA, SpanRecord, convert_turn, resource_id
from providers.gecx.main import default_project_name, prepared_records, source_window
from providers.gecx.readers.conversations_api import ConversationsApi, time_filter

TIME_TOLERANCE_NS = 1_000_000  # LangSmith stores microseconds


def _headers() -> dict:
    headers = {"x-api-key": config.LS_API_KEY, "Content-Type": "application/json"}
    if config.LS_WORKSPACE_ID:
        headers["X-Tenant-Id"] = config.LS_WORKSPACE_ID
    return headers


def resolve_project_id(project_name: str) -> str:
    """The tracing project behind the agent environment or project the export wrote to."""
    base = config.LS_BASE.rstrip("/")
    if config.LS_AGENT_ID:
        response = requests.get(f"{base}/api/v1/agents/{config.LS_AGENT_ID}", headers=_headers(), timeout=30)
        response.raise_for_status()
        for environment in response.json().get("environments", []):
            if environment["environment"].lower() == config.LS_AGENT_ENVIRONMENT.lower():
                return environment["tracer_session_id"]
        raise SystemExit(f"Agent {config.LS_AGENT_ID} has no {config.LS_AGENT_ENVIRONMENT} environment")
    response = requests.get(f"{base}/api/v1/sessions", params={"name": project_name}, headers=_headers(), timeout=30)
    response.raise_for_status()
    sessions = response.json()
    if not sessions:
        raise SystemExit(f"No LangSmith project named {project_name}")
    return sessions[0]["id"]


RUN_FIELDS = [
    "ID", "NAME", "RUN_TYPE", "STATUS", "ERROR", "START_TIME", "END_TIME", "INPUTS", "OUTPUTS", "PARENT_RUN_IDS",
    "THREAD_ID", "IS_ROOT", "METADATA", "TOTAL_TOKENS", "PROMPT_TOKENS", "COMPLETION_TOKENS", "TRACE_ID",
]


def query_runs(project_id: str, start_time: str, end_time: str | None = None) -> list[dict]:
    """Every run of a project that starts in the window, following cursors.

    Uses ``POST /api/v2/runs/query``. ``include_subtree_usage`` makes a root run's token
    counts the total of its trace, which is what the comparison expects.
    """
    url = f"{config.LS_BASE.rstrip('/')}/api/v2/runs/query"
    body: dict = {
        "project_ids": [project_id], "min_start_time": start_time, "page_size": 1000,
        "selects": RUN_FIELDS, "include_subtree_usage": True,
    }
    if end_time:
        body["max_start_time"] = end_time
    runs: list[dict] = []
    while True:
        for attempt in range(4):
            response = requests.post(url, headers=_headers(), json=body, timeout=120)
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                break
            time.sleep(2 ** attempt)
        response.raise_for_status()
        data = response.json()
        runs.extend(normalize_run(item) for item in data.get("items", []))
        cursor = data.get("next_cursor")
        if not cursor or not data.get("items"):
            return runs
        body["cursor"] = cursor


def normalize_run(item: dict) -> dict:
    """A queried run in the shape the comparison uses."""
    parents = item.get("parent_run_ids") or []
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "run_type": str(item.get("run_type") or "").lower(),
        "status": str(item.get("status") or "").lower(),
        "error": item.get("error"),
        "start_time": item.get("start_time"),
        "end_time": item.get("end_time"),
        "inputs": item.get("inputs"),
        "outputs": item.get("outputs"),
        "parent_run_id": parents[-1] if parents else None,
        "thread_id": item.get("thread_id"),
        "total_tokens": item.get("total_tokens"),
        "prompt_tokens": item.get("prompt_tokens"),
        "completion_tokens": item.get("completion_tokens"),
        "extra": {"metadata": item.get("metadata") or {}},
    }


def _metadata(run: dict) -> dict:
    return (run.get("extra") or {}).get("metadata") or {}


def _run_time_ns(value: str | None) -> int | None:
    if not value:
        return None
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return int(parsed.replace(microsecond=0).timestamp()) * 10**9 + parsed.microsecond * 1000


def _expected_json(record: SpanRecord, key: str):
    value = record.attributes.get(key)
    return json.loads(value) if value is not None else None


def _same_content(expected, actual, kind: str) -> bool:
    if expected is None:
        return True
    if not isinstance(actual, dict):
        return False
    if kind == "llm":  # LangSmith adds usage_metadata next to what was sent
        return isinstance(expected, dict) and all(actual.get(key) == value for key, value in expected.items())
    return actual == expected


def compare_turn(records: list[SpanRecord], runs: list[dict]) -> list[str]:
    """Differences between one converted turn and the LangSmith runs of its trace."""
    problems = []
    by_span = {_metadata(r).get("OTEL_SPAN_ID"): r for r in runs}
    span_of_run = {r["id"]: span_id for span_id, r in by_span.items()}
    missing = [r for r in records if r.span_id not in by_span]
    if missing:
        names = ", ".join(f"{r.path} {r.name}" for r in missing[:5])
        problems.append(f"{len(missing)} of {len(records)} span(s) have no run: {names}")
    extra = [r for r in runs if _metadata(r).get("OTEL_SPAN_ID") not in {x.span_id for x in records}]
    if extra:
        problems.append(f"{len(extra)} run(s) match no source span: {', '.join(r['name'] for r in extra[:5])}")
    if len(by_span) != len(runs):
        problems.append(f"{len(runs) - len(by_span)} duplicate run(s) for the same span")

    trace_tokens = expected_tokens_of(records)
    # A replayed trace (--replay-timestamps) was moved as a whole; its root run says from when.
    shift_ns, root = 0, next((r for r in records if r.parent_span_id is None), None)
    root_run = by_span.get(root.span_id) if root else None
    replayed_from = _metadata(root_run).get("gecx_start_time") if root_run else None
    if replayed_from:
        actual_root_ns = _run_time_ns(root_run.get("start_time"))
        if _run_time_ns(replayed_from) is None or abs(_run_time_ns(replayed_from) - root.start_ns) > TIME_TOLERANCE_NS:
            problems.append(f"root run: gecx_start_time {replayed_from} does not match the GECX start")
        elif actual_root_ns is not None:
            shift_ns = actual_root_ns - root.start_ns
    for record in records:
        run = by_span.get(record.span_id)
        attributes = record.attributes
        kind = attributes["langsmith.span.kind"]
        if run is None:
            continue
        label = f"span {record.path} ({record.name})"
        run_parent = span_of_run.get(run.get("parent_run_id")) if run.get("parent_run_id") else None
        if run_parent != record.parent_span_id:
            problems.append(f"{label}: parent {run_parent} in LangSmith, expected {record.parent_span_id}")
        if run.get("name") != record.name:
            problems.append(f"{label}: named {run.get('name')!r} in LangSmith")
        if run.get("run_type") != kind:
            problems.append(f"{label}: {run.get('run_type')} run in LangSmith, expected {kind}")
        if (record.status == "ERROR") != (run.get("status") == "error"):
            problems.append(f"{label}: status {run.get('status')} in LangSmith, {record.status} in GECX")
        if record.status == "ERROR" and record.status_message and record.status_message not in (run.get("error") or ""):
            problems.append(f"{label}: error text differs: {(run.get('error') or '')[:80]!r}")
        for field, expected_ns in (("start_time", record.start_ns + shift_ns), ("end_time", record.end_ns + shift_ns)):
            actual_ns = _run_time_ns(run.get(field))
            if actual_ns is None or abs(actual_ns - expected_ns) > TIME_TOLERANCE_NS:
                problems.append(f"{label}: {field} {run.get(field)} in LangSmith does not match the source")
        if not _same_content(_expected_json(record, "input.value"), run.get("inputs"), kind):
            problems.append(f"{label}: inputs differ")
        if not _same_content(_expected_json(record, "output.value"), run.get("outputs"), kind):
            problems.append(f"{label}: outputs differ")
        if kind == "llm":
            for attribute, field in (("gen_ai.usage.input_tokens", "prompt_tokens"),
                                     ("gen_ai.usage.output_tokens", "completion_tokens")):
                if attribute in attributes and run.get(field) != attributes[attribute]:
                    problems.append(f"{label}: {field} {run.get(field)} in LangSmith, expected {attributes[attribute]}")
        thread = attributes.get(METADATA + "session_id")
        if record.parent_span_id is None:
            if run.get("thread_id") != thread:
                problems.append(f"{label}: thread {run.get('thread_id')} in LangSmith, expected {thread}")
            if (run.get("total_tokens") or 0) != trace_tokens:
                problems.append(f"{label}: trace tokens {run.get('total_tokens')} in LangSmith, {trace_tokens} in GECX")
    return problems


def expected_tokens_of(records: list[SpanRecord]) -> int:
    return sum(r.attributes.get("gen_ai.usage.total_tokens", 0) for r in records
               if r.attributes["langsmith.span.kind"] == "llm")


def load_manifest(path: str | None) -> list[dict]:
    """Turns a client sent, from a JSONL file with session, turn and status fields."""
    if not path:
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_manifest(manifest: list[dict], turns_by_conversation: dict[str, list[dict]]) -> list[str]:
    problems = []
    for entry in manifest:
        if entry.get("status", 200) >= 300:
            continue
        turns = turns_by_conversation.get(entry["session"])
        if turns is None:
            problems.append(f"{entry['session']}: sent by the client but not read from GECX")
        elif entry["turn"] > len(turns):
            problems.append(f"{entry['session']} turn {entry['turn']}: sent by the client but GECX has {len(turns)} turn(s)")
    return problems


def validate(turns_by_conversation: dict[str, list[dict]], runs: list[dict], manifest: list[dict] | None = None) -> tuple[bool, dict]:
    """Compare converted turns with LangSmith runs; prints findings and returns (passed, summary)."""
    runs_by_trace: dict[str, list[dict]] = {}
    for run in runs:
        runs_by_trace.setdefault(_metadata(run).get("OTEL_TRACE_ID", ""), []).append(run)
    traces_by_thread: dict[str, set[str]] = {}
    for run in runs:
        if run.get("thread_id"):
            traces_by_thread.setdefault(run["thread_id"], set()).add(_metadata(run).get("OTEL_TRACE_ID", ""))
    passed, matched, checked_turns, spans = True, [], 0, 0
    for conversation, turns in sorted(turns_by_conversation.items()):
        problems, threads = [], set()
        for turn in turns:
            records = prepared_records(turn)
            if not records:
                continue
            checked_turns += 1
            spans += len(records)
            trace_runs = runs_by_trace.get(records[0].trace_id, [])
            matched.extend(trace_runs)
            if not trace_runs:
                problems.append(f"turn {turn['turn_index']}: no trace in LangSmith")
                continue
            threads.update(r.get("thread_id") for r in trace_runs if not r.get("parent_run_id"))
            problems.extend(f"turn {turn['turn_index']}: {p}" for p in compare_turn(records, trace_runs))
        if len(threads) > 1:
            problems.append(f"turns are spread over {len(threads)} threads: {sorted(map(str, threads))}")
        expected_traces = {convert_turn(turn)[0].trace_id for turn in turns if convert_turn(turn)}
        strays = traces_by_thread.get(conversation, set()) - expected_traces
        if strays:
            problems.append(f"{len(strays)} trace(s) in this thread match no GECX turn: {', '.join(sorted(strays)[:3])}")
        print(f"   {'+' if not problems else '!'} {conversation}: {len(turns)} turn(s)")
        for problem in problems:
            print(f"       - {problem}")
        passed = passed and not problems
    for problem in check_manifest(manifest or [], turns_by_conversation):
        print(f"   ! manifest: {problem}")
        passed = False
    kinds = Counter(r.get("run_type") for r in matched)
    summary = {
        "conversations": len(turns_by_conversation), "turns": checked_turns, "spans": spans, "runs": len(matched),
        "run_types": dict(kinds), "error_runs": sum(r.get("status") == "error" for r in matched),
        "threads": len({r.get("thread_id") for r in matched if not r.get("parent_run_id") and r.get("thread_id")}),
        "tokens": sum(r.get("total_tokens") or 0 for r in matched if not r.get("parent_run_id")),
    }
    if not checked_turns:
        print("   ! no GECX turns to compare")
        passed = False
    return passed, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=config.GECX_PROJECT)
    parser.add_argument("--location", default=config.GECX_LOCATION)
    parser.add_argument("--app", required=True)
    parser.add_argument("--conversation", action="append")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--langsmith-project")
    parser.add_argument("--manifest", help="JSONL written by e2e/seed_traffic.py")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for ingestion first")
    args = parser.parse_args(argv)
    if not args.project:
        parser.error("--project or GECX_PROJECT is required")
    if not config.LS_API_KEY:
        raise SystemExit("LANGSMITH_API_KEY is not set")
    if args.wait:
        time.sleep(args.wait)

    now = dt.datetime.now(dt.timezone.utc)
    api = ConversationsApi(args.project, args.location, config.GECX_API_ENDPOINT, config.GECX_QUOTA_PROJECT or args.project)
    manifest = load_manifest(args.manifest)
    start, end = source_window(now, args.since or config.GECX_START_TIME, args.until or config.GECX_END_TIME,
                               config.GECX_LOOKBACK_HOURS)
    if args.conversation:
        ids = list(args.conversation)
    elif manifest:
        ids = sorted({entry["session"] for entry in manifest})
    else:
        ids = [resource_id(c["name"]) for c in api.list_conversations(args.app, filter=time_filter(start, end))]
    turns_by_conversation = {}
    for conversation_id in ids:
        try:
            turns_by_conversation[conversation_id] = api.read_turns(args.app, conversation_id)
        except RuntimeError as error:
            print(f"   ! {conversation_id}: could not be read from GECX: {str(error)[:160]}")
            turns_by_conversation[conversation_id] = []

    starts = [r.start_ns for turns in turns_by_conversation.values() for t in turns for r in convert_turn(t)[:1]]
    project_name = args.langsmith_project or config.LS_PROJECT or default_project_name(args.app)
    project_id = resolve_project_id(project_name)
    first = dt.datetime.fromtimestamp(min(starts) / 1e9, tz=dt.timezone.utc) - dt.timedelta(minutes=1) if starts else now
    runs = query_runs(project_id, first.isoformat())

    print(f"\n-  {args.app}: {len(turns_by_conversation)} conversation(s) against LangSmith project '{project_name}'")
    passed, summary = validate(turns_by_conversation, runs, manifest)
    unreadable = [c for c, turns in turns_by_conversation.items() if not turns]
    kinds = ", ".join(f"{n} {k}" for k, n in sorted(summary["run_types"].items(), key=lambda kv: -kv[1]))
    print(
        f"   • GECX: {summary['turns']} turn(s), {summary['spans']} span(s). LangSmith: {summary['runs']} run(s) ({kinds}); "
        f"{summary['error_runs']} error run(s); {summary['threads']} thread(s); {summary['tokens']} token(s)"
    )
    passed = passed and not unreadable
    print("\n+  All turns match." if passed else "\n!  Differences found.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
