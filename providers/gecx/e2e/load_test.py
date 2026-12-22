"""Load-test the export with copies of recorded conversations, then check nothing was lost.

    python providers/gecx/e2e/load_test.py --conversations 500 --workers 8 \\
        --langsmith-project lsgecx-load [--source FILE] [--check-after 180]

Copies each recorded conversation in ``--source`` (default: the scrubbed showcase fixture)
under new conversation IDs, moves every timestamp so the copies end just before now
(LangSmith only accepts traces from the last 24 hours), and exports the copies with the real
converter, sender and ``--workers``. GECX is not called; only LangSmith receives traffic.

Prints throughput and every HTTP status LangSmith answered, then waits ``--check-after``
seconds and checks that a run exists for every span that was sent. Exits with status 1 if
any send failed or any run is missing.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime as dt
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from providers.gecx import config  # noqa: E402
from providers.gecx.convert import parse_timestamp_ns, turns_of_conversation  # noqa: E402
from providers.gecx.main import export_batches  # noqa: E402
from providers.gecx.sender import (  # noqa: E402
    describe_destination, destination_headers, encode_request, post_otlp, runs_destination, send_trace,
    send_trace_runs,
)
from providers.gecx.validate import _headers, compare_turn, query_runs, resolve_project_id  # noqa: E402

DEFAULT_SOURCE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "gecx" / "showcase_conversations.json"
TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.(\d+))?Z$")


def format_ns(ns: int, digits: int) -> str:
    """RFC 3339 in UTC with ``digits`` fraction digits, as GECX wrote the original."""
    whole = dt.datetime.fromtimestamp(ns // 10**9, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    if not digits:
        return whole + "Z"
    return f"{whole}.{str(ns % 10**9).zfill(9)[:digits]}Z"


def timestamps(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from timestamps(item)
    elif isinstance(value, list):
        for item in value:
            yield from timestamps(item)
    elif isinstance(value, str) and TIMESTAMP.match(value):
        yield parse_timestamp_ns(value)


def shifted(value, delta_ns: int):
    """A copy of ``value`` with every RFC 3339 string moved by ``delta_ns``."""
    if isinstance(value, dict):
        return {key: shifted(item, delta_ns) for key, item in value.items()}
    if isinstance(value, list):
        return [shifted(item, delta_ns) for item in value]
    if isinstance(value, str):
        match = TIMESTAMP.match(value)
        if match:
            return format_ns(parse_timestamp_ns(value) + delta_ns, len(match.group(2) or ""))
    return value


def run_id(span_id: str) -> str:
    """The LangSmith run ID for an OTel span ID."""
    return str(uuid.UUID("0" * 16 + span_id))


class CountingSession(requests.Session):
    """Counts the HTTP status of every request, across threads."""

    def __init__(self, pool_size: int):
        super().__init__()
        adapter = HTTPAdapter(pool_connections=2, pool_maxsize=pool_size)
        self.mount("https://", adapter)
        self.statuses: collections.Counter = collections.Counter()
        self._lock = threading.Lock()

    def request(self, *args, **kwargs):
        try:
            response = super().request(*args, **kwargs)
        except requests.RequestException as error:
            with self._lock:
                self.statuses[type(error).__name__] += 1
            raise
        with self._lock:
            self.statuses[response.status_code] += 1
        return response


def stored_run_ids(project_id: str, since: str) -> set[str]:
    url = f"{config.LS_BASE.rstrip('/')}/api/v2/runs/query"
    body = {"project_ids": [project_id], "min_start_time": since, "page_size": 1000, "selects": ["ID"]}
    found: set[str] = set()
    while True:
        for attempt in range(5):
            response = requests.post(url, headers=_headers(), json=body, timeout=120)
            if response.status_code not in (429, 500, 502, 503, 504):
                break
            time.sleep(2 ** attempt)
        response.raise_for_status()
        data = response.json()
        found.update(item["id"] for item in data.get("items", []))
        if not data.get("next_cursor") or not data.get("items"):
            return found
        body["cursor"] = data["next_cursor"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conversations", type=int, required=True, help="how many copies to send")
    parser.add_argument("--workers", type=int, default=config.GECX_WORKERS)
    parser.add_argument("--langsmith-project", required=True)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="JSON of GetConversation responses: a list, or an object of them")
    parser.add_argument("--check-after", type=int, default=180, help="seconds to wait before counting runs")
    parser.add_argument("--compare", action="store_true",
                        help="also compare every stored run with its span, as the validator does (small runs only)")
    parser.add_argument("--project", default="load-test", help="GECX project ID used in the copies' trace IDs")
    parser.add_argument("--api", choices=["otel", "runs"], default=config.GECX_SEND_API,
                        help="LangSmith's OTLP endpoint, or its own run ingestion (/runs/multipart)")
    parser.add_argument("--split", choices=["root-first", "whole", "per-span"], default="root-first",
                        help="how a trace is split into requests: as the exporter does (root span, then the "
                             "rest in requests of --spans-per-request), the whole trace in one request, or "
                             "one request per span")
    parser.add_argument("--spans-per-request", type=int, default=config.GECX_SPANS_PER_REQUEST,
                        help="with --split root-first: most spans per request after the root (0: all)")
    args = parser.parse_args(argv)
    if not config.LS_API_KEY:
        raise SystemExit("LANGSMITH_API_KEY is not set")

    source = json.loads(Path(args.source).read_text())
    originals = list(source.values()) if isinstance(source, dict) else list(source)
    latest = max(ns for conversation in originals for ns in timestamps(conversation))
    earliest = min(ns for conversation in originals for ns in timestamps(conversation))
    now_ns = time.time_ns()
    delta_ns = now_ns - 120 * 10**9 - latest  # every copy ends two minutes ago
    since = format_ns(earliest + delta_ns - 60 * 10**9, 0)
    tag = uuid.uuid4().hex[:8]

    def copy_of(index: int) -> dict:
        original = originals[index % len(originals)]
        conversation = shifted(copy.deepcopy(original), delta_ns)
        parent, _, _ = conversation["name"].rpartition("/")
        conversation["name"] = f"{parent.replace('/demo-project/', f'/{args.project}/')}/load-{tag}-{index:06d}"
        return conversation

    batches = (
        (f"load-{tag}-{index:06d}", (lambda i=index: turns_of_conversation(copy_of(i))))
        for index in range(args.conversations)
    )
    session = CountingSession(args.workers)
    headers = destination_headers(config.LS_API_KEY, args.langsmith_project, None, None, config.LS_WORKSPACE_ID)
    sent: dict[str, tuple] = {}  # run ID -> (conversation, turn, run type, root?, spans in the trace)
    traces: dict[str, list] = {}  # trace ID -> records, kept only with --compare
    lock = threading.Lock()

    def post_each(groups):
        statuses = [post_otlp(encode_request(group), headers, config.LS_BASE, session=session) for group in groups]
        failed = [detail for status, detail in statuses if status == "failed"]
        return ("failed", failed[0]) if failed else ("sent", "")

    if args.api == "runs":
        runs_headers, destination = runs_destination(config.LS_API_KEY, args.langsmith_project, None, None,
                                                     config.LS_WORKSPACE_ID, config.LS_BASE)

    def send(records):
        if args.api == "runs":
            status, detail = send_trace_runs(records, runs_headers, destination, config.LS_BASE, session=session)
        elif args.split == "whole":
            status, detail = post_each([records])
        elif args.split == "per-span":
            roots = [r for r in records if r.parent_span_id is None]
            status, detail = post_each([[record] for record in roots + [r for r in records if r not in roots]])
        else:
            status, detail = send_trace(records, headers, config.LS_BASE, session=session,
                                        spans_per_request=args.spans_per_request)
        if status == "sent":
            with lock:
                if args.compare:
                    traces[records[0].trace_id] = records
                for record in records:
                    attributes = record.attributes
                    sent[run_id(record.span_id)] = (
                        attributes.get("langsmith.metadata.session_id"), attributes.get("langsmith.metadata.gecx_turn_index"),
                        attributes.get("langsmith.span.kind"), record.parent_span_id is None, len(records),
                    )
        return status, detail

    print(f"Sending {args.conversations} conversation copies ({tag}) with {args.workers} worker(s), "
          + ("runs API, one request per turn" if args.api == "runs" else
             f"OTLP, split {args.split}" + (f", {args.spans_per_request} spans per request"
                                            if args.split == "root-first" else "")))
    started = time.monotonic()
    totals = export_batches(batches, send, describe_destination(args.langsmith_project, None, None),
                            dt.datetime.now(dt.timezone.utc), workers=args.workers)
    seconds = time.monotonic() - started
    requests_made = sum(session.statuses.values())
    print(f"\n  {totals['sent']} turns, {totals['spans']} runs in {seconds:.1f}s: "
          f"{totals['sent'] / seconds:.1f} turns/s, {totals['spans'] / seconds:.0f} runs/s, "
          f"{requests_made / seconds:.1f} requests/s")
    print(f"  HTTP statuses: {dict(sorted(session.statuses.items(), key=str))}")
    print(f"  failed turns: {len(totals['failed'])}")

    print(f"\n  waiting {args.check_after}s for LangSmith to store the runs")
    time.sleep(args.check_after)
    project_id = resolve_project_id(args.langsmith_project)
    sent_ids = set(sent)
    missing: set[str] = set(sent_ids)
    for check in range(5):
        missing = sent_ids - stored_run_ids(project_id, since)
        print(f"  check {check + 1}: {len(sent_ids) - len(missing)} of {len(sent_ids)} runs stored")
        if not missing:
            break
        time.sleep(60)
    if missing:
        print(f"! {len(missing)} run(s) missing, e.g. {sorted(missing)[:5]}")
        details = [sent[run] for run in missing]
        print(f"  by run type: {dict(collections.Counter(kind for _, _, kind, _, _ in details))}")
        print(f"  roots among them: {sum(1 for d in details if d[3])}")
        print(f"  traces affected: {len({(c, t) for c, t, *_ in details})}; "
              f"spans in those traces: {sorted(d[4] for d in details)}")
        sizes = collections.Counter(size for *_, size in sent.values())
        print(f"  runs sent by trace size: {dict(sorted(sizes.items()))}")
    differences = []
    if args.compare and not missing:
        by_trace: dict[str, list] = {}
        for run in query_runs(project_id, since):
            by_trace.setdefault(run["extra"]["metadata"].get("OTEL_TRACE_ID"), []).append(run)
        for trace_id, records in traces.items():
            differences += compare_turn(records, by_trace.get(trace_id, []))
        print(f"  compared {len(traces)} traces run by run: {len(differences)} difference(s)")
        for difference in differences[:10]:
            print(f"    ! {difference}")
    ok = not missing and not totals["failed"] and not differences
    print("+ All runs stored." if ok else "! Load test failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
