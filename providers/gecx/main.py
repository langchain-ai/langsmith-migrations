"""Export GECX conversations to LangSmith: read turns, convert each to a trace, send.

    python -m providers.gecx.main --project <gcp-project> --app <app-id>
        [--location us] [--reader api|bigquery] [--bq-dataset DATASET] [--bq-project PROJECT]
        [--conversation ID ...] [--since RFC3339] [--until RFC3339] [--limit N]
        [--langsmith-project NAME] [--dry-run]
        [--loop] [--interval 60] [--state-file .gecx-export-state.json] [--workers 8]
        [--replay-timestamps]

Each turn is sent as its own trace, so a turn LangSmith already has (HTTP 409) is counted
as already exported without affecting the others. Running the same export again is safe.
``--workers`` conversations are read and sent at the same time; the turns of one
conversation are sent in order.

With ``--loop`` the export repeats every ``--interval`` seconds and keeps its position in the
state file: each pass re-reads a short overlap before the saved position, because both
sources deliver late (the conversation list lags by minutes, BigQuery rows by up to 15).
``--loop`` cannot be combined with ``--limit``, ``--conversation`` or ``--until``, which
would move the position past turns that were never read, and ``--dry-run`` leaves the state
file alone.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from providers.gecx import config
from providers.gecx.convert import (
    SpanRecord, convert_turn, link_turns, name_entry_agents, parse_timestamp_ns, resource_id, shift_records,
    turn_of_bigquery_row,
)
from providers.gecx.redact import redact_records
from providers.gecx.state import FileState, StateConflict, open_state
from providers.gecx.readers.conversations_api import ConversationsApi, time_filter
from providers.gecx.sender import (
    DestinationError,
    describe_destination,
    destination_headers,
    http_session,
    runs_destination,
    send_trace,
    send_trace_runs,
)

# LangSmith only accepts a trace whose start is within 24 hours of the time it is posted.
INGEST_WINDOW = dt.timedelta(hours=24)
INGEST_MARGIN = dt.timedelta(minutes=5)
# Where --replay-timestamps puts the end of the export window: this long before now.
REPLAY_GAP = dt.timedelta(minutes=1)
# Widest window --replay-timestamps can move into LangSmith's ingest window in one export.
REPLAY_MAX_WINDOW = INGEST_WINDOW - dt.timedelta(hours=1)
# How far before the saved position each loop pass looks again.
LOOP_OVERLAP = dt.timedelta(minutes=20)
COUNTERS = ("turns", "sent", "already", "empty", "too_old", "spans")


class UnreadableTurn(Exception):
    """A turn whose stored data cannot be parsed. Trying again would fail the same way."""


def default_project_name(app: str) -> str:
    return f"gecx-{app}"


def _rfc3339(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _moment(value: str) -> dt.datetime:
    return dt.datetime.fromtimestamp(parse_timestamp_ns(value) / 1e9, tz=dt.timezone.utc)


def source_window(now: dt.datetime, since: str | None, until: str | None, lookback_hours: int) -> tuple[str, str]:
    end = until or _rfc3339(now)
    if since:
        return since, end
    return _rfc3339(_moment(end) - dt.timedelta(hours=lookback_hours)), end


def prepared_records(turn: dict) -> list[SpanRecord]:
    """A turn's spans as they are sent: converted, then redacted as configured."""
    return redact_records(convert_turn(turn, config.CONVERT_OPTIONS), config.REDACTION)


def replay_shift_ns(turns: list[dict], now: dt.datetime, anchor_ns: int | None) -> int:
    """How far to move this conversation's turns for --replay-timestamps.

    ``anchor_ns`` (the end of the export window) is moved to REPLAY_GAP before now, so turns
    keep their spacing within and across conversations. Without a window (``--conversation``)
    the conversation's last turn is moved to end REPLAY_GAP before now. Never moves backwards.
    """
    if anchor_ns is None:
        for turn in reversed(turns):
            try:
                records = convert_turn(turn, config.CONVERT_OPTIONS)
            except Exception:
                continue
            if records:
                anchor_ns = max(record.end_ns for record in records)
                break
    if anchor_ns is None:
        return 0
    return max(0, int((now - REPLAY_GAP).timestamp() * 1e9) - anchor_ns)


def export_turns(turns: list[dict], send, now: dt.datetime | None = None, skip: set[str] | None = None,
                 stop: threading.Event | None = None, replay: bool = False, replay_anchor_ns: int | None = None) -> dict:
    """Convert and send turns one trace at a time, in order. ``send(records)`` returns (status, detail).

    ``skip`` holds trace IDs known to be exported already; those turns are not sent again.
    When ``stop`` is set (another conversation found the destination refusing the export),
    the remaining turns are counted as failed without being sent. With ``replay``, turns are
    moved forward in time (see ``replay_shift_ns``).
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    oldest_ns = int((now - INGEST_WINDOW + INGEST_MARGIN).timestamp() * 1e9)
    shift_ns = replay_shift_ns(turns, now, replay_anchor_ns) if replay else 0
    result = {key: 0 for key in COUNTERS} | {
        "turns": len(turns), "failed": [], "unconvertible": [], "exported": {}, "stopped": None,
    }
    labels = [f"{turn['conversation']} turn {turn['turn_index']}" for turn in turns]
    for position, (turn, label) in enumerate(zip(turns, labels)):
        try:
            records = shift_records(prepared_records(turn), shift_ns)
        except Exception as error:  # one malformed turn must not stop the export
            result["unconvertible"].append(label)
            print(f"        ! {label}: could not convert: {type(error).__name__}: {error}")
            continue
        if not records:
            result["empty"] += 1
            continue
        trace_id, start_ns = records[0].trace_id, records[0].source_start_ns
        if skip and trace_id in skip:
            result["already"] += 1
            result["exported"][trace_id] = start_ns
            continue
        if records[0].start_ns < oldest_ns:
            result["too_old"] += 1
            continue
        if stop is not None and stop.is_set():
            result["failed"].extend(labels[position:])
            return result
        try:
            status, detail = send(records)
        except DestinationError as error:
            # Auth or routing is wrong; no later turn would fare better.
            result["failed"].extend(labels[position:])
            result["stopped"] = str(error)
            return result
        except Exception as error:
            status, detail = "failed", f"{type(error).__name__}: {error}"
        if status == "sent":
            result["sent"] += 1
            result["spans"] += len(records)
            result["exported"][trace_id] = start_ns
        elif status == "conflict":
            result["already"] += 1
            result["exported"][trace_id] = start_ns
        else:
            result["failed"].append(label)
            print(f"        ! {label}: {detail}")
    return result


def api_turn_batches(api: ConversationsApi, app: str, *, conversations=None, since=None, until=None, limit=None,
                     now: dt.datetime, filter_field: str = "start_time"):
    """Yield (conversation ID, turns) read through the Conversations API."""
    if conversations:
        ids = list(conversations)
    else:
        settled_before = _rfc3339(now - dt.timedelta(seconds=config.GECX_SETTLE_SECONDS))
        ids, unsettled = [], 0
        for conversation in api.list_conversations(app, filter=time_filter(since, until, filter_field)):
            if (conversation.get("endTime") or "") > settled_before:
                unsettled += 1
                continue
            ids.append(resource_id(conversation["name"]))
            if limit and len(ids) >= limit:
                break
        what = "started" if filter_field == "start_time" else "active"
        print(f"        • found {len(ids)} conversation(s) {what} between {since} and {until}")
        if unsettled:
            print(f"        • {unsettled} conversation(s) ended in the last {config.GECX_SETTLE_SECONDS}s and were left for the next run")
    for conversation_id in ids:
        yield conversation_id, (lambda cid=conversation_id: api.read_turns(app, cid))


def bigquery_turn_batches(reader, app: str, *, conversations=None, since=None, until=None, limit=None,
                          agent_names=None, entry_agent=None):
    """Yield (conversation ID, turns) read from the BigQuery export table, in row order."""
    grouped: dict[str, list[dict]] = {}
    unreadable: list[UnreadableTurn] = []
    count = 0
    for row in reader.read_rows(app, since, until, conversations, limit):
        count += 1
        try:
            turn = turn_of_bigquery_row(row, agent_names, None, config.GECX_LOCATION, app)
        except Exception as error:  # one malformed row must not stop the others
            label = f"{row.get('conversation_id')} turn {row.get('turn_index')}"
            unreadable.append(UnreadableTurn(f"{label}: {type(error).__name__}: {error}"))
            continue
        grouped.setdefault(turn["conversation"], []).append(turn)
    print(f"        • found {count} turn row(s) from {len(grouped)} conversation(s) written between {since} and {until}")
    billed = getattr(reader, "last_bytes_billed", None)
    if billed is not None:
        print(f"        • the BigQuery query billed {billed / 1e9:.3f} GB")
    for conversation_id, turns in grouped.items():
        # Rows are one turn each; a turn that answers a client-side tool call needs the turn before.
        yield conversation_id, (lambda found=turns: link_turns(name_entry_agents(found, entry_agent)))
    for error in unreadable:
        yield str(error).split(":", 1)[0], _raiser(error)


def _raiser(error: Exception):
    def read():
        raise error

    return read


def make_sender(project_name: str, dry_run: bool):
    if dry_run:
        return lambda records: ("sent", "")
    if not config.LS_API_KEY:
        raise SystemExit("LANGSMITH_API_KEY is not set")
    if config.GECX_SEND_API == "runs":
        session = http_session(config.GECX_WORKERS)
        headers, destination = runs_destination(
            config.LS_API_KEY, project_name, config.LS_AGENT_ID, config.LS_AGENT_ENVIRONMENT, config.LS_WORKSPACE_ID,
            config.LS_BASE, session,
        )
        return lambda records: send_trace_runs(records, headers, destination, config.LS_BASE, session=session)
    headers = destination_headers(
        config.LS_API_KEY, project_name, config.LS_AGENT_ID, config.LS_AGENT_ENVIRONMENT, config.LS_WORKSPACE_ID
    )
    session = http_session(config.GECX_WORKERS)  # shared by the workers, so connections are reused
    return lambda records: send_trace(records, headers, config.LS_BASE, session=session,
                                      spans_per_request=config.GECX_SPANS_PER_REQUEST)


def export_batches(batches, send, destination: str, now: dt.datetime, skip: set[str] | None = None,
                   dry_run: bool = False, workers: int = 1, replay: bool = False,
                   replay_anchor_ns: int | None = None) -> dict:
    """Export (conversation ID, read turns) pairs and print totals.

    Up to ``workers`` conversations are read and sent at the same time; the turns of one
    conversation are always sent one after the other, in order. If the destination refuses
    the export (bad key, unknown project), no further turn is sent and every conversation
    not yet finished counts as failed.
    """
    totals = {key: 0 for key in COUNTERS} | {
        "conversations": 0, "failed": [], "unconvertible": [], "exported": {}, "destination": destination,
    }
    stop = threading.Event()
    stopped: list[str] = []

    def run(conversation_id, read):
        if stop.is_set():
            return conversation_id, ("failed", None)
        try:
            result = export_turns(read(), send, now, skip, stop, replay, replay_anchor_ns)
        except UnreadableTurn as error:
            print(f"        ! {error}")
            return conversation_id, ("unconvertible", str(error).split(":", 1)[0])
        except Exception as error:
            print(f"        ! {conversation_id}: {type(error).__name__}: {error}")
            return conversation_id, ("failed", None)
        if result["stopped"] and not stop.is_set():
            stop.set()
            stopped.append(result["stopped"])
            print(f"        ! {destination} refused the export, stopping: {result['stopped']}")
        return conversation_id, ("done", result)

    def merge(outcome):
        conversation_id, (kind, value) = outcome
        if kind == "failed":
            totals["failed"].append(conversation_id)
        elif kind == "unconvertible":
            totals["unconvertible"].append(value)
        else:
            totals["conversations"] += 1
            for key in COUNTERS:
                totals[key] += value[key]
            totals["failed"].extend(value["failed"])
            totals["unconvertible"].extend(value["unconvertible"])
            totals["exported"].update(value["exported"])

    workers = max(1, workers)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gecx") as pool:
        # Results are merged in the order the conversations were read, so totals and their
        # lists come out the same whatever the timing. Only a few conversations are queued per
        # worker, so a large pass is not held in memory all at once.
        pending: deque = deque()
        for conversation_id, read in batches:
            pending.append(pool.submit(run, conversation_id, read))
            if len(pending) >= workers * 4:
                merge(pending.popleft().result())
        while pending:
            merge(pending.popleft().result())
    if stopped:
        totals["stopped"] = stopped[0]
    verb = "would send" if dry_run else "sent"
    print(
        f"        + {verb} {totals['sent']} of {totals['turns']} turn(s) from {totals['conversations']} "
        f"conversation(s) as traces ({totals['spans']} spans) to {destination}"
    )
    if totals["already"]:
        print(f"        • {totals['already']} turn(s) were already exported and were not sent again")
    if totals["too_old"]:
        print(
            f"        ! {totals['too_old']} turn(s) started more than 24 hours ago and were not sent: "
            "LangSmith only accepts traces that start within 24 hours of now"
        )
    if totals["empty"]:
        print(f"        • {totals['empty']} turn(s) had no span and no timed message, so there was nothing to send")
    if totals["unconvertible"]:
        print(f"        ! {len(totals['unconvertible'])} turn(s) could not be parsed and were not sent")
    return totals


def export_app(api: ConversationsApi, app: str, *, conversations: list[str] | None = None,
               since: str | None = None, until: str | None = None, limit: int | None = None,
               project_name: str | None = None, dry_run: bool = False, now: dt.datetime | None = None,
               bigquery_reader=None, skip: set[str] | None = None, filter_field: str = "start_time",
               workers: int | None = None) -> dict:
    """Export one app once; returns totals."""
    now = now or dt.datetime.now(dt.timezone.utc)
    project_name = project_name or config.LS_PROJECT or default_project_name(app)
    destination = describe_destination(project_name, config.LS_AGENT_ID, config.LS_AGENT_ENVIRONMENT)
    start, end = (since, until) if conversations else source_window(now, since, until, config.GECX_LOOKBACK_HOURS)
    if bigquery_reader is not None:
        agent_names, entry_agent = app_identity(api, app)
        batches = bigquery_turn_batches(
            bigquery_reader, app, conversations=conversations, since=start, until=end, limit=limit,
            agent_names=agent_names, entry_agent=entry_agent,
        )
    else:
        batches = api_turn_batches(api, app, conversations=conversations, since=start, until=end, limit=limit,
                                   now=now, filter_field=filter_field)
    workers = workers or config.GECX_WORKERS
    replay = config.GECX_REPLAY_TIMESTAMPS
    anchor_ns = parse_timestamp_ns(end) if replay and end else None
    if replay:
        if anchor_ns is None:
            print("        • --replay-timestamps: each conversation is moved to end a minute ago")
        else:
            hours = replay_shift_ns([], now, anchor_ns) / 3.6e12
            print(f"        • --replay-timestamps: turns are moved {hours:.1f} hour(s) later; "
                  "each run keeps its GECX start in gecx_start_time metadata")
    return export_batches(batches, make_sender(project_name, dry_run), destination, now, skip, dry_run, workers,
                          replay, anchor_ns)


def app_identity(api: ConversationsApi, app: str) -> tuple[dict, str | None]:
    """Agent display names and the root agent of an app, for the BigQuery path (rows carry neither)."""
    try:
        root_agent = api.get_app(app).get("rootAgent")
        return api.agent_names(app), root_agent
    except Exception as error:
        print(f"        • could not read the app's agents ({str(error)[:120]}); root runs are named after the turn's first agent")
        return {}, None


def load_state(path: str) -> dict:
    return FileState(path).load()


def save_state(path: str, state: dict) -> None:
    FileState(path).save(state)


def state_key(app: str, project_name: str | None) -> str:
    """One position per source app and destination, so changing either starts a fresh position."""
    project_name = project_name or config.LS_PROJECT or default_project_name(app)
    destination = describe_destination(project_name, config.LS_AGENT_ID, config.LS_AGENT_ENVIRONMENT)
    return f"{config.GECX_PROJECT}/{config.GECX_LOCATION}/{app} -> {destination}"


def loop_pass(api: ConversationsApi, app: str, state: dict, now: dt.datetime, *, since: str | None = None,
              project_name: str | None = None, dry_run: bool = False, bigquery_reader=None,
              workers: int | None = None) -> dict:
    """One loop iteration for one app: export from the saved position (minus the overlap) to now.

    The position moves forward only when nothing failed, so a failed pass is retried. A turn
    whose stored data cannot be parsed would fail forever, so it is recorded in the state
    file under ``unconvertible`` instead of holding the position back. A dry run reads the
    state but never changes it.
    """
    key = state_key(app, project_name)
    saved = state["apps"].get(key) or {"position": None, "exported": {}, "unconvertible": {}}
    if saved["position"]:
        start = _rfc3339(_moment(saved["position"]) - LOOP_OVERLAP)
    else:
        start = since or source_window(now, None, None, config.GECX_LOOKBACK_HOURS)[0]
    totals = export_app(api, app, since=start, until=_rfc3339(now), now=now, skip=set(saved["exported"]),
                        filter_field="end_time", project_name=project_name, dry_run=dry_run,
                        bigquery_reader=bigquery_reader, workers=workers)
    if dry_run:
        return totals
    if not totals["failed"]:
        saved["position"] = _rfc3339(now - dt.timedelta(seconds=config.GECX_SETTLE_SECONDS))
    keep_after = int((now - LOOP_OVERLAP * 3).timestamp() * 1e9)
    saved["exported"] = {
        trace: start_ns for trace, start_ns in {**saved["exported"], **totals["exported"]}.items()
        if start_ns >= keep_after
    }
    unconvertible = {**saved.get("unconvertible", {}), **{label: _rfc3339(now) for label in totals["unconvertible"]}}
    saved["unconvertible"] = dict(list(unconvertible.items())[-200:])
    state["apps"][key] = saved
    return totals


def migrate_gecx(apps: list[str], *, bigquery_dataset: str | None = None, bigquery_project: str | None = None,
                 loop: bool = False, interval: int = 60, state_file: str = ".gecx-export-state.json",
                 max_passes: int | None = None, clock=None, **options) -> bool:
    """Export each app, once or in a loop; False if anything failed in any pass."""
    clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
    workers = options.get("workers") or config.GECX_WORKERS
    api = ConversationsApi(config.GECX_PROJECT, config.GECX_LOCATION, config.GECX_API_ENDPOINT, config.GECX_QUOTA_PROJECT,
                           pool_size=workers)
    if bigquery_dataset:
        from providers.gecx.readers.bigquery import BigQueryReader

        options["bigquery_reader"] = BigQueryReader(bigquery_project or config.GECX_PROJECT, bigquery_dataset,
                                                    config.GECX_QUOTA_PROJECT)
    passes = 0
    failed: list[str] = []
    store = open_state(state_file) if loop else None
    while True:
        state = store.load() if loop else None
        for app in apps:
            print(f"\n-  App: {app}")
            try:
                if loop:
                    totals = loop_pass(
                        api, app, state, clock(), since=options.get("since"), project_name=options.get("project_name"),
                        dry_run=bool(options.get("dry_run")), bigquery_reader=options.get("bigquery_reader"),
                        workers=workers,
                    )
                else:
                    totals = export_app(api, app, now=clock(), **options)
            except Exception as error:
                print(f"        ! {type(error).__name__}: {error}")
                failed.append(app)
                continue
            if (totals["failed"] or totals["unconvertible"]) and app not in failed:
                failed.append(app)
        if loop and not options.get("dry_run"):
            try:
                store.save(state)
            except StateConflict as error:
                # The other export's position stands; turns this pass sent are refused as
                # duplicates if they are read again.
                print(f"        • position not saved: {error}")
        passes += 1
        if not loop or (max_passes and passes >= max_passes):
            break
        time.sleep(interval)
    if failed:
        print(f"\n!  Export finished with failures in: {', '.join(failed)}")
        return False
    print("\n+  Export complete.")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=config.GECX_PROJECT, help="Google Cloud project ID (or GECX_PROJECT)")
    parser.add_argument("--location", default=config.GECX_LOCATION)
    parser.add_argument("--app", action="append", help="app ID; repeat for more (or GECX_APPS)")
    parser.add_argument("--reader", choices=["api", "bigquery"], default="api")
    parser.add_argument("--bq-dataset", help="dataset of the BigQuery export (with --reader bigquery)")
    parser.add_argument("--bq-project", help="project of that dataset (default: --project)")
    parser.add_argument("--conversation", action="append", help="export only these conversation IDs")
    parser.add_argument("--since", help="start of the window, RFC 3339 (default: 24 hours back)")
    parser.add_argument("--until", help="end of the window, RFC 3339 (default: now)")
    parser.add_argument("--limit", type=int, help="at most this many conversations (API) or turns (BigQuery) per app")
    parser.add_argument("--langsmith-project", help="LangSmith tracing project (default: gecx-<app>)")
    parser.add_argument("--dry-run", action="store_true", help="read and convert, but send nothing")
    parser.add_argument("--loop", action="store_true", help="keep exporting, saving the position in --state-file")
    parser.add_argument("--interval", type=int, default=60, help="seconds between loop passes")
    parser.add_argument("--state-file", default=os.getenv("GECX_STATE", ".gecx-export-state.json"),
                        help="where --loop keeps its position: a file, or gs://<bucket>/<object> for a "
                             "scheduled job (or GECX_STATE)")
    parser.add_argument("--max-passes", type=int, help="stop the loop after this many passes")
    parser.add_argument("--workers", type=int, default=config.GECX_WORKERS,
                        help="conversations read and sent at the same time (or GECX_WORKERS; default 8)")
    parser.add_argument("--replay-timestamps", action="store_true", default=config.GECX_REPLAY_TIMESTAMPS,
                        help="move turns older than LangSmith's 24-hour window to just before now, keeping "
                             "their spacing; the GECX start stays in gecx_start_time metadata "
                             "(or GECX_REPLAY_TIMESTAMPS)")
    args = parser.parse_args(argv)
    if not args.project:
        parser.error("--project or GECX_PROJECT is required")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.reader == "bigquery" and not args.bq_dataset:
        parser.error("--reader bigquery needs --bq-dataset")
    if args.loop and (args.limit or args.conversation or args.until or config.GECX_END_TIME):
        parser.error("--loop cannot be combined with --limit, --conversation or --until (GECX_END_TIME): "
                     "the saved position would move past turns that were never read")
    if args.replay_timestamps:
        if args.loop:
            parser.error("--replay-timestamps is for a one-off export of history, not --loop")
        since, until = args.since or config.GECX_START_TIME, args.until or config.GECX_END_TIME
        if not args.conversation:
            if not since:
                parser.error("--replay-timestamps needs --since (and --until), the window of history to replay")
            end = _moment(until) if until else dt.datetime.now(dt.timezone.utc)
            if end - _moment(since) > REPLAY_MAX_WINDOW:
                parser.error(f"--replay-timestamps moves at most {REPLAY_MAX_WINDOW} of history per export, so it "
                             "fits LangSmith's 24-hour window; export a longer history one day at a time")
    config.GECX_REPLAY_TIMESTAMPS = args.replay_timestamps
    config.GECX_PROJECT, config.GECX_LOCATION = args.project, args.location
    config.GECX_WORKERS = args.workers
    config.GECX_QUOTA_PROJECT = config.GECX_QUOTA_PROJECT or args.project
    apps = args.app or config.GECX_APPS
    if not apps:
        parser.error("--app or GECX_APPS is required")
    ok = migrate_gecx(
        apps, conversations=args.conversation, since=args.since or config.GECX_START_TIME,
        until=args.until or config.GECX_END_TIME, limit=args.limit, project_name=args.langsmith_project,
        dry_run=args.dry_run, bigquery_dataset=args.bq_dataset if args.reader == "bigquery" else None,
        bigquery_project=args.bq_project, loop=args.loop, interval=args.interval, state_file=args.state_file,
        max_passes=args.max_passes, workers=args.workers,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
