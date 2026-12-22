"""Regression tests for defects found in review. No credentials or network."""
import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.gecx import convert, main, sender, validate

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gecx"
CONVERSATION = json.loads((FIXTURES / "conversation_everything.json").read_text())
BIGQUERY_ROWS = json.loads((FIXTURES / "bigquery_rows.json").read_text())
NOW = dt.datetime(2026, 12, 18, 16, 30, tzinfo=dt.timezone.utc)
MD = "langsmith.metadata."


def turns():
    return convert.turns_of_conversation(CONVERSATION)


class FakeApi:
    def __init__(self, conversations):
        self.conversations = conversations

    def list_conversations(self, app, filter=None, sources=None, page_size=100):
        return iter([{k: v for k, v in c.items() if k != "turns"} for c in self.conversations])

    def read_turns(self, app, conversation):
        return convert.turns_of_conversation(next(c for c in self.conversations if c["name"].endswith("/" + conversation)))

    def get_app(self, app):
        return {}

    def agent_names(self, app):
        return {}


class FakeRows:
    def __init__(self, rows):
        self.rows = rows

    def read_rows(self, app, since=None, until=None, conversations=None, limit=None):
        return iter(self.rows)


def quiet():
    return mock.patch("builtins.print")


class LoopStateTests(unittest.TestCase):
    def test_dry_run_loop_leaves_the_state_untouched(self):
        state = {"version": 1, "apps": {}}
        with quiet():
            totals = main.loop_pass(FakeApi([CONVERSATION]), "app", state, NOW, dry_run=True)
        self.assertEqual(totals["sent"], 3)
        self.assertEqual(state, {"version": 1, "apps": {}})

    def test_dry_run_loop_writes_no_state_file(self):
        with tempfile.TemporaryDirectory() as directory, quiet(), \
                mock.patch.object(main, "ConversationsApi", lambda *a, **k: FakeApi([CONVERSATION])):
            path = f"{directory}/state.json"
            main.migrate_gecx(["app"], loop=True, max_passes=1, state_file=path, dry_run=True)
            self.assertFalse(Path(path).exists())

    def test_state_is_separate_per_destination(self):
        state = {"version": 1, "apps": {}}
        sent = []
        send = lambda project, dry: (lambda records: (sent.append(project) or ("sent", "")))  # noqa: E731
        with quiet(), mock.patch.object(main, "make_sender", send):
            main.loop_pass(FakeApi([CONVERSATION]), "app", state, NOW, project_name="one")
            main.loop_pass(FakeApi([CONVERSATION]), "app", state, NOW, project_name="two")
        self.assertEqual((sent.count("one"), sent.count("two")), (3, 3))
        self.assertEqual(len(state["apps"]), 2)

    def test_loop_rejects_flags_that_would_skip_data(self):
        for extra in (["--limit", "1"], ["--conversation", "c"], ["--until", "2026-12-18T00:00:00Z"]):
            # migrate_gecx is replaced so a missing check can never start a real loop from a test.
            with mock.patch.object(main, "migrate_gecx", side_effect=AssertionError("loop started")), \
                    self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                main.main(["--project", "p", "--app", "a", "--loop", *extra])

    def test_first_loop_pass_uses_the_normal_lookback(self):
        api = FakeApi([])
        api.list_conversations = mock.Mock(return_value=iter([]))
        with quiet():
            main.loop_pass(api, "app", {"version": 1, "apps": {}}, NOW)
        self.assertIn('end_time >= "2026-12-17T16:30:00Z"', api.list_conversations.call_args.kwargs["filter"])

    def test_a_turn_that_can_never_convert_does_not_pin_the_position(self):
        broken = json.loads(json.dumps(CONVERSATION))
        broken["turns"][1]["rootSpan"]["startTime"] = "not a time"
        state = {"version": 1, "apps": {}}
        with quiet(), mock.patch.object(main, "make_sender", lambda p, d: (lambda r: ("sent", ""))):
            totals = main.loop_pass(FakeApi([broken]), "app", state, NOW)
        entry = next(iter(state["apps"].values()))
        self.assertEqual((totals["sent"], len(totals["unconvertible"]), totals["failed"]), (2, 1, []))
        self.assertEqual(entry["position"], "2026-12-18T16:28:00Z")
        self.assertIn("lsgecx-everything-eef22392 turn 2", entry["unconvertible"])

    def test_failures_in_any_pass_fail_the_run(self):
        outcomes = iter(["failed", "failed", "failed", "sent", "sent", "sent"])
        sent = []

        def send(records):
            outcome = next(outcomes)
            sent.append(outcome)
            return outcome, "boom"

        with tempfile.TemporaryDirectory() as directory, quiet(), mock.patch("time.sleep"), \
                mock.patch.object(main, "ConversationsApi", lambda *a, **k: FakeApi([CONVERSATION])), \
                mock.patch.object(main, "make_sender", lambda p, d: send):
            ok = main.migrate_gecx(["app"], loop=True, max_passes=2, state_file=f"{directory}/s.json", clock=lambda: NOW)
        self.assertEqual(sent, ["failed"] * 3 + ["sent"] * 3)  # the second pass did succeed
        self.assertFalse(ok)


class ExportRobustnessTests(unittest.TestCase):
    def test_an_exception_while_sending_fails_only_that_turn(self):
        calls = []

        def send(records):
            calls.append(records)
            if len(calls) == 2:
                raise ValueError("cannot encode")
            return "sent", ""

        with quiet():
            result = main.export_turns(turns(), send, NOW)
        self.assertEqual((result["sent"], len(result["failed"]), len(calls)), (2, 1, 3))

    def test_a_refused_destination_keeps_counts_and_fails_the_rest(self):
        calls = []

        def send(records):
            calls.append(records)
            if len(calls) == 2:
                raise sender.DestinationError("HTTP 401")
            return "sent", ""

        api = FakeApi([CONVERSATION, dict(CONVERSATION, name=CONVERSATION["name"] + "-b")])
        with quiet(), mock.patch.object(main, "make_sender", lambda p, d: send):
            totals = main.export_app(api, "app", now=NOW, workers=1)
        self.assertEqual((totals["sent"], totals["turns"], len(calls)), (1, 3, 2))
        # The rest of the first conversation, and the second conversation, which was never sent.
        self.assertEqual(len(totals["failed"]), 3)
        self.assertTrue(totals["failed"][-1].endswith("-b"))
        self.assertEqual(len(totals["exported"]), 1)

    def test_one_bad_bigquery_row_does_not_stop_the_others(self):
        rows = json.loads(json.dumps(BIGQUERY_ROWS))
        rows[1]["messages"][0]["chunks"] = "{not json"
        from providers.gecx.readers.bigquery import BigQueryReader

        reader = BigQueryReader("p", "d", client=object())
        reader.read_rows = FakeRows(rows).read_rows
        with quiet(), mock.patch.object(main, "make_sender", lambda p, d: (lambda r: ("sent", ""))):
            totals = main.export_app(FakeApi([]), "app", bigquery_reader=reader, now=NOW)
        self.assertEqual((totals["sent"], len(totals["unconvertible"])), (2, 1))
        self.assertIn("turn 2", totals["unconvertible"][0])

    def test_agent_names_are_optional_for_the_api_reader(self):
        from providers.gecx.readers.conversations_api import ConversationsApi

        class Session:
            def get(self, url, **kwargs):
                ok = url.endswith("/conversations/c")
                return mock.Mock(status_code=200 if ok else 403, json=lambda: CONVERSATION, text="PERMISSION_DENIED")

        api = ConversationsApi("p", session=Session())
        with quiet():
            self.assertEqual(len(api.read_turns("app", "c")), 3)
        self.assertEqual(api.agent_names("app"), {})


class ConverterFixTests(unittest.TestCase):
    def span(self, name, start, end, attributes=None, children=None):
        stamp = "2026-01-01T00:00:{:06.3f}Z".format
        return {"name": name, "startTime": stamp(start), "endTime": stamp(end),
                "attributes": attributes or {}, "childSpans": children or []}

    def turn(self, root, messages=None):
        return {"project": "p", "location": "us", "app": "a", "conversation": "c", "turn_index": 1,
                "messages": messages or [], "root_span": root}

    def test_bigquery_row_without_location_or_app_uses_the_readers_values(self):
        row = dict(BIGQUERY_ROWS[0], location=None, app_id=None)
        filled = convert.turn_of_bigquery_row(row, location="us", app="lsgecx-order-support")
        self.assertEqual(convert.turn_trace_id(filled), convert.turn_trace_id(convert.turn_of_bigquery_row(BIGQUERY_ROWS[0])))

    def test_a_tool_that_returns_an_error_field_among_results_is_not_a_failed_run(self):
        handled = {"success": False, "error": "no table at that time", "agent_action": "offer another slot"}
        tree = self.span("root", 0, 5, children=[self.span("Tool", 1, 2, {"name": "t", "response": handled})])
        self.assertEqual(convert.convert_turn(self.turn(tree))[1].status, "UNSET")
        failed = {"status": "error", "error": "boom"}
        tree = self.span("root", 0, 5, children=[self.span("Tool", 1, 2, {"name": "t", "response": failed})])
        self.assertEqual(convert.convert_turn(self.turn(tree))[1].status, "ERROR")

    def test_an_error_attribute_on_any_span_is_an_error(self):
        tree = self.span("root", 0, 5, children=[self.span("LLM", 1, 2, {"model": "m", "error": "quota exceeded"})])
        llm = convert.convert_turn(self.turn(tree))[1]
        self.assertEqual((llm.status, llm.status_message), ("ERROR", "quota exceeded"))

    def test_span_attributes_cannot_overwrite_identity_metadata(self):
        tree = self.span("root", 0, 5, children=[self.span("Custom", 1, 2, {"app": "other", "conversation": "x", "agent": "a"})])
        custom = convert.convert_turn(self.turn(tree))[1]
        self.assertEqual((custom.attributes[MD + "gecx_app"], custom.attributes[MD + "gecx_conversation"]), ("a", "c"))
        self.assertEqual(custom.attributes[MD + "gecx_attr_app"], "other")
        self.assertEqual(custom.attributes[MD + "gecx_agent"], "a")

    def test_hand_off_is_credited_correctly_in_a_nested_tree(self):
        transfer = {"type": "TransferToAgentTool", "name": "transfer_to_agent"}
        tree = self.span("root", 0, 9, children=[
            self.span("Agent", 0, 8, {"agent": "a"}, [
                self.span("Agent", 1, 4, {"agent": "inner"}, [
                    self.span("LLM", 1, 2, {"agent": "inner", "model": "m"}),
                    self.span("Tool", 2.1, 2.1, dict(transfer, **{"tool call id": "inner-id", "agent": "inner"})),
                ]),
                self.span("LLM", 5, 6, {"agent": "a", "model": "m"}),
                self.span("Tool", 6.1, 6.1, dict(transfer, **{"tool call id": "outer-id", "agent": "a"})),
            ]),
        ])
        msg = lambda role, at, target: {  # noqa: E731
            "role": role, "eventTime": "2026-01-01T00:00:{:06.3f}Z".format(at),
            "chunks": [{"agentTransfer": {"displayName": target}}]}
        records = {r.path: r for r in convert.convert_turn(self.turn(tree, [msg("inner", 2.05, "x"), msg("a", 6.05, "y")]))}
        inner = json.loads(records["0.0.0.0"].attributes["output.value"])["choices"][0]["message"]["tool_calls"][0]
        outer = json.loads(records["0.0.1"].attributes["output.value"])["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual((inner["id"], json.loads(inner["function"]["arguments"])), ("inner-id", {"agent_name": "x"}))
        self.assertEqual((outer["id"], json.loads(outer["function"]["arguments"])), ("outer-id", {"agent_name": "y"}))

    def test_root_span_without_times_is_timed_by_messages_or_skipped(self):
        root = {"name": "root", "attributes": {}, "childSpans": []}
        self.assertEqual(convert.convert_turn(self.turn(root)), [])
        messages = [{"role": "user", "eventTime": "2026-01-01T00:00:01Z", "chunks": [{"text": "hi"}]},
                    {"role": "a", "eventTime": "2026-01-01T00:00:03Z", "chunks": [{"text": "yo"}]}]
        record = convert.convert_turn(self.turn(root, messages))[0]
        self.assertEqual(record.end_ns - record.start_ns, 2_000_000_000)
        self.assertGreater(record.start_ns, 10**18)

    def test_integers_too_large_for_opentelemetry_are_kept_as_text(self):
        self.assertEqual(convert.attribute_value(2**70), str(2**70))
        self.assertEqual(convert.attribute_value(2**62), 2**62)
        self.assertIs(convert.attribute_value(True), True)


class ValidatorFixTests(unittest.TestCase):
    def runs_for(self, records, trace_id=None):
        from tests.test_gecx_validate import stored_runs

        runs = stored_runs(records)
        if trace_id:
            for run in runs:
                run["extra"]["metadata"]["OTEL_TRACE_ID"] = trace_id
                run["id"] = "copy-" + run["id"]
                run["parent_run_id"] = run["parent_run_id"] and "copy-" + run["parent_run_id"]
        return runs

    def test_extra_traces_in_a_checked_thread_fail(self):
        good = [run for turn in turns() for run in self.runs_for(convert.convert_turn(turn))]
        duplicate = self.runs_for(convert.convert_turn(turns()[0]), trace_id="f" * 32)
        with mock.patch("builtins.print") as printed:
            passed, _ = validate.validate({"lsgecx-everything-eef22392": turns()}, good + duplicate)
        self.assertFalse(passed)
        self.assertTrue(any("match no GECX turn" in str(call) for call in printed.call_args_list))

    def test_traces_of_other_threads_are_ignored(self):
        good = [run for turn in turns() for run in self.runs_for(convert.convert_turn(turn))]
        other = self.runs_for(convert.convert_turn(turns()[0]), trace_id="e" * 32)
        for run in other:
            run["thread_id"] = run["thread_id"] and "another-conversation"
        with mock.patch("builtins.print"):
            passed, _ = validate.validate({"lsgecx-everything-eef22392": turns()}, good + other)
        self.assertTrue(passed)


def copies(count):
    return [dict(CONVERSATION, name=f"{CONVERSATION['name']}-{index}") for index in range(count)]


class ConcurrencyTests(unittest.TestCase):
    def export(self, conversations, send, workers):
        with quiet(), mock.patch.object(main, "make_sender", lambda p, d: send):
            return main.export_app(FakeApi(conversations), "app", now=NOW, workers=workers)

    def test_parallel_export_sends_the_same_traces_as_serial(self):
        import threading
        import time as clock

        lock, active, most, sent = threading.Lock(), [0], [0], []

        def send(records):
            with lock:
                active[0] += 1
                most[0] = max(most[0], active[0])
            clock.sleep(0.005)
            with lock:
                active[0] -= 1
                sent.append((records[0].attributes[MD + "session_id"], records[0].attributes[MD + "gecx_turn_index"]))
            return "sent", ""

        conversations = copies(24)
        serial = self.export(conversations, lambda records: ("sent", ""), workers=1)
        parallel = self.export(conversations, send, workers=8)
        for key in ("turns", "sent", "spans", "conversations"):
            self.assertEqual(parallel[key], serial[key], key)
        self.assertEqual(parallel["exported"], serial["exported"])
        self.assertEqual(parallel["failed"], [])
        self.assertGreater(most[0], 1)  # really ran at the same time
        for thread in {thread for thread, _ in sent}:
            order = [turn for t, turn in sent if t == thread]
            self.assertEqual(order, sorted(order), "a conversation's turns must be sent in order")

    def test_a_refused_destination_stops_every_worker(self):
        calls = []

        def send(records):
            calls.append(records)
            raise sender.DestinationError("HTTP 401: bad key")

        totals = self.export(copies(40), send, workers=4)
        self.assertEqual(totals["stopped"], "HTTP 401: bad key")
        self.assertEqual(totals["sent"], 0)
        self.assertLessEqual(len(calls), 4)  # at most one send per worker before all of them stop
        self.assertTrue(totals["failed"])
        self.assertEqual(totals["exported"], {})

    def test_one_failing_conversation_does_not_stop_the_others(self):
        def send(records):
            if records[0].attributes[MD + "session_id"].endswith("-3"):
                return "failed", "HTTP 500"
            return "sent", ""

        totals = self.export(copies(10), send, workers=4)
        self.assertEqual(totals["sent"], 27)
        self.assertEqual(len(totals["failed"]), 3)
        self.assertTrue(all("-3 turn" in label for label in totals["failed"]))


if __name__ == "__main__":
    unittest.main()
