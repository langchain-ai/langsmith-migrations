"""AWS reads for the AgentCore provider: runtimes, trace IDs, full OTEL traces and payload logs."""
from __future__ import annotations

import json
import time

from config import AGENTCORE_RUNTIMES, AWS_REGION

RUNTIME_LOG_PREFIX = "/aws/bedrock-agentcore/runtimes/"
SHARED_SPANS_LOG_GROUP = "aws/spans"
PAYLOAD_LOG_STREAM = "otel-rt-logs"
RETRIEVAL_BATCH = 5
RETRIEVAL_TIMEOUT_SECONDS = 300
QUERY_TIMEOUT_SECONDS = 300


def _client(name: str):
    import boto3

    return boto3.client(name, region_name=AWS_REGION)


def agentcore_list_runtimes() -> list[dict]:
    """List AgentCore runtime endpoints from their log groups, filtered by AGENTCORE_RUNTIMES."""
    logs = _client("logs")
    runtimes = []
    for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=RUNTIME_LOG_PREFIX):
        for group in page["logGroups"]:
            name = group["logGroupName"][len(RUNTIME_LOG_PREFIX):]
            if AGENTCORE_RUNTIMES and not any(name.startswith(r) for r in AGENTCORE_RUNTIMES):
                continue
            runtimes.append({"name": name, "log_group": group["logGroupName"]})
    return runtimes


def _existing_log_groups(names: list[str]) -> list[str]:
    logs = _client("logs")
    found = []
    for name in names:
        groups = logs.describe_log_groups(logGroupNamePrefix=name).get("logGroups", [])
        if any(g["logGroupName"] == name for g in groups):
            found.append(name)
    return found


def run_insights_query(log_groups: list[str], query: str, start: int, end: int, limit: int) -> list[dict]:
    """Run a CloudWatch Logs Insights query (epoch seconds) and return rows as dicts."""
    logs = _client("logs")
    query_id = logs.start_query(
        logGroupNames=log_groups, startTime=start, endTime=end, queryString=query, limit=limit
    )["queryId"]
    deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
    while True:
        result = logs.get_query_results(queryId=query_id)
        if result["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            break
        if time.monotonic() > deadline:
            logs.stop_query(queryId=query_id)
            raise RuntimeError("Logs Insights query did not complete in time")
        time.sleep(1)
    if result["status"] != "Complete":
        raise RuntimeError(f"Logs Insights query {result['status'].lower()}")
    return [{f["field"]: f["value"] for f in row} for row in result["results"]]


def find_recent_trace_ids(log_group: str, start: int, end: int, limit: int) -> list[str]:
    """Return the most recent trace IDs whose spans belong to one runtime endpoint."""
    sources = _existing_log_groups([SHARED_SPANS_LOG_GROUP, log_group])
    query = (
        "fields traceId, startTimeUnixNano"
        " | filter ispresent(startTimeUnixNano)"
        f" | filter `resource.attributes.aws.log.group.names` = '{log_group}'"
        " | stats min(startTimeUnixNano) as started by traceId"
        " | sort started desc"
    )
    rows = run_insights_query(sources, query, start, end, limit)
    return [r["traceId"] for r in rows if r.get("traceId")][:limit]


def retrieve_traces(trace_ids: list[str], start: int, end: int) -> list[dict]:
    """Fetch complete traces as OTEL span documents through X-Ray trace retrieval."""
    xray = _client("xray")
    traces = []
    for i in range(0, len(trace_ids), RETRIEVAL_BATCH):
        batch = [to_xray_trace_id(t) for t in trace_ids[i:i + RETRIEVAL_BATCH]]
        token = xray.start_trace_retrieval(TraceIds=batch, StartTime=start, EndTime=end)["RetrievalToken"]
        next_token = None
        deadline = time.monotonic() + RETRIEVAL_TIMEOUT_SECONDS
        while True:
            kwargs = {"RetrievalToken": token, "TraceFormat": "OTEL"}
            if next_token:
                kwargs["NextToken"] = next_token
            page = xray.list_retrieved_traces(**kwargs)
            status = page.get("RetrievalStatus")
            if status in ("FAILED", "CANCELLED", "TIMEOUT"):
                raise RuntimeError(f"X-Ray trace retrieval {status.lower()}")
            if status != "COMPLETE":
                if time.monotonic() > deadline:
                    raise RuntimeError("X-Ray trace retrieval did not complete in time")
                time.sleep(2)
                continue
            for trace in page.get("Traces", []):
                spans = [json.loads(s["Document"]) for s in trace.get("Spans", [])]
                traces.append({"id": trace.get("Id"), "spans": spans})
            next_token = page.get("NextToken")
            if not next_token:
                break
    return traces


def fetch_payload_logs(log_group: str, trace_ids: list[str], start: int, end: int) -> list[dict]:
    """Return the GenAI payload log records ADOT moved off spans, for the given traces."""
    if not _existing_log_groups([log_group]):
        return []
    logs = _client("logs")
    wanted = {to_otel_trace_id(t) for t in trace_ids}
    records = []
    kwargs = {
        "logGroupName": log_group,
        "logStreamNames": [PAYLOAD_LOG_STREAM],
        "startTime": start * 1000,
        "endTime": end * 1000,
    }
    try:
        for page in logs.get_paginator("filter_log_events").paginate(**kwargs):
            for event in page["events"]:
                try:
                    record = json.loads(event["message"])
                except json.JSONDecodeError:
                    continue
                if to_otel_trace_id(record.get("traceId", "")) in wanted:
                    records.append(record)
    except logs.exceptions.ResourceNotFoundException:
        return []
    return records


def to_xray_trace_id(trace_id: str) -> str:
    """Convert a 32-hex OTEL trace ID to X-Ray's 1-xxxxxxxx-yyyy form."""
    if trace_id.startswith("1-"):
        return trace_id
    return f"1-{trace_id[:8]}-{trace_id[8:]}"


def to_otel_trace_id(trace_id: str) -> str:
    """Convert an X-Ray trace ID to the 32-hex OTEL form."""
    if trace_id.startswith("1-"):
        return trace_id[2:].replace("-", "")
    return trace_id
