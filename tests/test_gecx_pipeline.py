"""Tests for the GECX sender, Conversations API reader and export loop. No credentials or network."""
import datetime as dt
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from providers.gecx import convert, main, sender
from providers.gecx.readers.conversations_api import ConversationsApi, time_filter

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gecx"
CONVERSATION = json.loads((FIXTURES / "conversation_everything.json").read_text())
NOW = dt.datetime(2026, 12, 18, 16, 30, tzinfo=dt.timezone.utc)  # half an hour after the fixture


def turns():
    return convert.turns_of_conversation(CONVERSATION)


def attributes_of(span):
    def value(v):
        kind = v.WhichOneof("value")
        if kind == "array_value":
            return [value(x) for x in v.array_value.values]
        return getattr(v, kind)

    return {kv.key: value(kv.value) for kv in span.attributes}


class Response:
    def __init__(self, status_code=200, payload=None, content=b"", headers=None, text=""):
        self.status_code, self._payload, self.content = status_code, payload, content
        self.headers, self.text = headers or {}, text

    def json(self):
        return self._payload


class FakeSession:
    """Answers each request with the next queued response and records the call."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def _next(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def get(self, url, **kwargs):
        return self._next(url, **kwargs)

    def post(self, url, **kwargs):
        return self._next(url, **kwargs)


class EncodingTests(unittest.TestCase):
    def decode(self, records):
        request = ExportTraceServiceRequest()
        request.ParseFromString(sender.encode_request(records))
        return [s for rs in request.resource_spans for ss in rs.scope_spans for s in ss.spans]

    def test_ids_times_and_parents_survive_encoding(self):
        records = convert.convert_turn(turns()[1])
        spans = self.decode(records)
        self.assertEqual(len(spans), len(records))
        by_id = {s.span_id.hex(): s for s in spans}
        for record in records:
            span = by_id[record.span_id]
            self.assertEqual(span.trace_id.hex(), record.trace_id)
            self.assertEqual(span.parent_span_id.hex(), record.parent_span_id or "")
            self.assertEqual((span.start_time_unix_nano, span.end_time_unix_nano), (record.start_ns, record.end_ns))
            self.assertEqual(span.name, record.name)

    def test_attributes_and_error_status(self):
        records = convert.convert_turn(turns()[1])
        spans = {s.name: s for s in self.decode(records)}
        failed = spans["check_refund_eligibility"]
        self.assertEqual(failed.status.code, 2)  # STATUS_CODE_ERROR
        self.assertIn("refund service unavailable", failed.status.message)
        self.assertEqual(failed.events[0].name, "exception")
        self.assertEqual(failed.events[0].time_unix_nano, failed.end_time_unix_nano)
        self.assertEqual(spans["transfer_to_agent"].status.code, 0)
        attrs = attributes_of(failed)
        self.assertEqual(attrs["langsmith.span.kind"], "tool")
        self.assertEqual(attrs["langsmith.metadata.session_id"], "lsgecx-everything-eef22392")
        self.assertEqual(attrs["langsmith.metadata.gecx_turn_index"], 2)
        root = attributes_of(spans["order_support_agent"])
        self.assertEqual(root["langsmith.metadata.gecx_input_types"], ["text"])

    def test_encoding_is_deterministic(self):
        records = convert.convert_turn(turns()[0])
        self.assertEqual(sender.encode_request(records), sender.encode_request(convert.convert_turn(turns()[0])))


class HeaderTests(unittest.TestCase):
    def test_project_route(self):
        headers = sender.destination_headers("key", project="p")
        self.assertEqual(headers["Langsmith-Project"], "p")
        self.assertNotIn("Langsmith-Agent-Id", headers)
        self.assertNotIn("X-Tenant-Id", headers)

    def test_agent_route_never_mixes_with_project(self):
        headers = sender.destination_headers("key", project="p", agent_id="a", agent_environment="staging", workspace_id="w")
        self.assertEqual((headers["Langsmith-Agent-Id"], headers["Langsmith-Agent-Environment"]), ("a", "staging"))
        self.assertNotIn("Langsmith-Project", headers)
        self.assertEqual(headers["X-Tenant-Id"], "w")

    def test_a_destination_is_required(self):
        with self.assertRaises(ValueError):
            sender.destination_headers("key")


class PostTests(unittest.TestCase):
    def post(self, *responses):
        session = FakeSession(responses)
        with mock.patch("time.sleep"):
            return sender.post_otlp(b"body", {"x-api-key": "k"}, "https://ls.example", session=session), session

    def test_success_and_url(self):
        result, session = self.post(Response(200))
        self.assertEqual(result, ("sent", ""))
        self.assertEqual(session.calls[0][0], "https://ls.example/otel/v1/traces")

    def test_conflict_means_already_exported(self):
        result, session = self.post(Response(409, text="exists"))
        self.assertEqual(result[0], "conflict")
        self.assertEqual(len(session.calls), 1)

    def test_too_old_is_reported_with_langsmiths_message(self):
        body = ExportTraceServiceResponse()
        body.partial_success.error_message = "start_time for post must be within ±24 hours of current time"
        response = Response(422, content=body.SerializeToString(), headers={"Content-Type": "application/x-protobuf"})
        result, session = self.post(response)
        self.assertEqual(result[0], "failed")
        self.assertIn("within ±24 hours", result[1])
        self.assertEqual(len(session.calls), 1)

    def test_auth_and_routing_errors_stop_the_export(self):
        for status in (400, 401, 403, 404):
            with self.assertRaises(sender.DestinationError):
                self.post(Response(status, text="no"))

    def test_server_errors_are_retried(self):
        result, session = self.post(Response(503, text="busy"), Response(429, text="slow"), Response(200))
        self.assertEqual(result, ("sent", ""))
        self.assertEqual(len(session.calls), 3)

    def test_gives_up_after_retries(self):
        result, session = self.post(*[Response(500, text="down")] * 6)
        self.assertEqual(result[0], "failed")
        self.assertEqual(len(session.calls), 6)

    def test_retry_after_is_followed(self):
        session = FakeSession([Response(429, text="slow", headers={"Retry-After": "7"}), Response(200)])
        with mock.patch("time.sleep") as sleep:
            result = sender.post_otlp(b"body", {"x-api-key": "k"}, "https://ls.example", session=session)
        self.assertEqual(result, ("sent", ""))
        sleep.assert_called_once_with(7.0)

    def test_backoff_is_capped_and_spread(self):
        waits = [sender.backoff_seconds(attempt) for attempt in range(12) for _ in range(20)]
        self.assertLessEqual(max(waits), sender.MAX_BACKOFF_SECONDS * 1.5)
        self.assertGreater(len({round(w, 3) for w in waits[:20]}), 1)  # jittered, not all the same
        self.assertEqual(sender.backoff_seconds(0, Response(429, headers={"Retry-After": "9999"})),
                         sender.MAX_BACKOFF_SECONDS)

    def test_rejected_spans_in_a_200_are_a_failure(self):
        body = ExportTraceServiceResponse()
        body.partial_success.rejected_spans = 2
        body.partial_success.error_message = "bad"
        result, _ = self.post(Response(200, content=body.SerializeToString()))
        self.assertEqual(result, ("failed", "2 span(s) rejected: bad"))


class SendTraceTests(unittest.TestCase):
    def send(self, *responses, records=None):
        session = FakeSession(responses)
        records = convert.convert_turn(turns()[0]) if records is None else records
        with mock.patch("time.sleep"):
            return sender.send_trace(records, {"x-api-key": "k"}, "https://ls.example", session=session), session, records

    def spans_in(self, call):
        request = ExportTraceServiceRequest()
        request.ParseFromString(call[1]["data"])
        return [s for rs in request.resource_spans for ss in rs.scope_spans for s in ss.spans]

    def test_root_span_goes_first_on_its_own(self):
        result, session, records = self.send(Response(200), Response(200))
        self.assertEqual(result, ("sent", ""))
        first, second = (self.spans_in(call) for call in session.calls)
        self.assertEqual([s.span_id.hex() for s in first], [records[0].span_id])
        self.assertEqual([s.span_id.hex() for s in second], [r.span_id for r in records[1:]])
        self.assertTrue(all(s.parent_span_id.hex() == records[0].span_id for s in second))

    def test_a_failed_root_stops_there(self):
        result, session, _ = self.send(Response(422, text="too old"))
        self.assertEqual(result[0], "failed")
        self.assertEqual(len(session.calls), 1)

    def test_failed_children_fail_the_turn(self):
        result, _, _ = self.send(Response(200), Response(422, text="no"))
        self.assertEqual(result[0], "failed")
        self.assertIn("other spans failed", result[1])

    def test_already_exported_turn_is_a_conflict(self):
        result, session, _ = self.send(Response(409, text="exists"), Response(409, text="exists"))
        self.assertEqual(result[0], "conflict")
        self.assertEqual(len(session.calls), 2)

    def test_a_turn_cut_off_after_its_root_is_completed(self):
        result, session, _ = self.send(Response(409, text="exists"), Response(200))
        self.assertEqual(result, ("sent", ""))
        self.assertEqual(len(session.calls), 2)

    def test_spans_after_the_root_go_in_groups(self):
        records = convert.convert_turn(turns()[0])
        session = FakeSession([Response(200)] * 20)
        with mock.patch("time.sleep"):
            result = sender.send_trace(records, {"x-api-key": "k"}, "https://ls.example", session=session,
                                       spans_per_request=2)
        self.assertEqual(result, ("sent", ""))
        sizes = [len(self.spans_in(call)) for call in session.calls]
        others = len(records) - 1
        self.assertEqual(sizes, [1] + [2] * (others // 2) + ([1] if others % 2 else []))
        sent = [s.span_id.hex() for call in session.calls for s in self.spans_in(call)]
        self.assertEqual(sorted(sent), sorted(r.span_id for r in records))

    def test_a_trace_already_sent_in_groups_is_a_conflict_only_if_every_group_was(self):
        records = convert.convert_turn(turns()[0])
        for responses, expected in (([Response(409)] * 20, "conflict"),
                                    ([Response(409), Response(409), Response(200)] + [Response(409)] * 20, "sent")):
            session = FakeSession(responses)
            with mock.patch("time.sleep"):
                result = sender.send_trace(records, {}, "https://ls.example", session=session, spans_per_request=1)
            self.assertEqual(result[0], expected)
            self.assertEqual(len(session.calls), len(records))

    def test_a_trace_of_one_span_is_one_request(self):
        result, session, _ = self.send(Response(200), records=convert.convert_turn(turns()[0])[:1])
        self.assertEqual(result, ("sent", ""))
        self.assertEqual(len(session.calls), 1)

    def test_auth_errors_still_stop_the_export(self):
        with self.assertRaises(sender.DestinationError):
            self.send(Response(401, text="no"))


class ReaderTests(unittest.TestCase):
    def api(self, *responses):
        session = FakeSession(responses)
        return ConversationsApi("demo-project", "us", session=session), session

    def test_list_follows_pages_and_passes_filter(self):
        api, session = self.api(
            Response(200, {"conversations": [{"name": "c1"}], "nextPageToken": "t"}),
            Response(200, {"conversations": [{"name": "c2"}]}),
        )
        listed = list(api.list_conversations("app", filter='start_time >= "x"', sources=["LIVE"]))
        self.assertEqual([c["name"] for c in listed], ["c1", "c2"])
        url, kwargs = session.calls[0]
        self.assertEqual(url, "https://ces.googleapis.com/v1/projects/demo-project/locations/us/apps/app/conversations")
        self.assertEqual(kwargs["params"]["filter"], 'start_time >= "x"')
        self.assertEqual(kwargs["params"]["sources"], ["LIVE"])
        self.assertEqual(kwargs["headers"], {"x-goog-user-project": "demo-project"})
        self.assertEqual(session.calls[1][1]["params"]["pageToken"], "t")

    def test_empty_list(self):
        api, _ = self.api(Response(200, {}))
        self.assertEqual(list(api.list_conversations("app")), [])

    def test_read_turns_adds_agent_display_names_once(self):
        agents = {"agents": [{"name": "projects/1/locations/us/apps/a/agents/order_support_agent", "displayName": "Order support"}]}
        api, session = self.api(Response(200, CONVERSATION), Response(200, agents), Response(200, CONVERSATION))
        first = api.read_turns("lsgecx-order-support", "lsgecx-everything-eef22392")
        api.read_turns("lsgecx-order-support", "lsgecx-everything-eef22392")
        self.assertEqual(len(first), 3)
        self.assertEqual(convert.convert_turn(first[0])[0].name, "Order support")
        self.assertEqual(len(session.calls), 3)

    def test_transient_errors_are_retried_and_others_raise(self):
        api, session = self.api(Response(503, text="busy"), Response(200, {"name": "x"}))
        with mock.patch("time.sleep"):
            self.assertEqual(api.get_conversation("app", "c"), {"name": "x"})
        api, _ = self.api(Response(403, text="PERMISSION_DENIED"))
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            api.get_conversation("app", "c")

    def test_time_filter(self):
        self.assertEqual(time_filter("a", "b"), 'start_time >= "a" AND start_time < "b"')
        self.assertEqual(time_filter(None, "b", field="update_time"), 'update_time < "b"')
        self.assertIsNone(time_filter())


class FakeApi:
    def __init__(self, conversations):
        self.conversations = conversations
        self.filters = []

    def list_conversations(self, app, filter=None, sources=None, page_size=100):
        self.filters.append(filter)
        return iter([{k: v for k, v in c.items() if k != "turns"} for c in self.conversations])

    def read_turns(self, app, conversation):
        match = next(c for c in self.conversations if c["name"].endswith("/" + conversation))
        return convert.turns_of_conversation(match)


class ExportTests(unittest.TestCase):
    def test_export_turns_counts_each_outcome(self):
        sent = []

        def send(records):
            sent.append(records)
            return [("sent", ""), ("conflict", "exists"), ("failed", "boom")][len(sent) - 1]

        with mock.patch("builtins.print"):
            result = main.export_turns(turns(), send, NOW)
        self.assertEqual((result["turns"], result["sent"], result["already"]), (3, 1, 1))
        self.assertEqual(result["failed"], ["lsgecx-everything-eef22392 turn 3"])
        self.assertEqual(result["spans"], 6)

    def test_empty_and_old_turns_are_not_sent(self):
        empty = dict(turns()[0], messages=[], root_span=None)
        calls = []
        result = main.export_turns([empty] + turns(), lambda r: calls.append(r) or ("sent", ""),
                                   NOW + dt.timedelta(hours=30))
        self.assertEqual((result["empty"], result["too_old"], result["sent"]), (1, 3, 0))
        self.assertEqual(calls, [])

    def test_a_turn_that_cannot_be_converted_does_not_stop_the_rest(self):
        broken = dict(turns()[0], root_span={"name": "root", "startTime": "not a time"})
        with mock.patch("builtins.print"):
            result = main.export_turns([broken, turns()[1]], lambda r: ("sent", ""), NOW)
        self.assertEqual((result["unconvertible"], result["failed"], result["sent"]),
                         (["lsgecx-everything-eef22392 turn 1"], [], 1))

    def test_export_app_dry_run_skips_unsettled_conversations(self):
        recent = dict(CONVERSATION, name=CONVERSATION["name"] + "-recent", endTime="2026-12-18T16:29:30Z")
        api = FakeApi([CONVERSATION, recent])
        with mock.patch("builtins.print") as printed:
            totals = main.export_app(api, "lsgecx-order-support", dry_run=True, now=NOW)
        self.assertEqual((totals["conversations"], totals["turns"], totals["sent"], totals["spans"]), (1, 3, 3, 15))
        self.assertEqual(api.filters, ['start_time >= "2026-12-17T16:30:00Z" AND start_time < "2026-12-18T16:30:00Z"'])
        self.assertTrue(any("left for the next run" in str(call) for call in printed.call_args_list))

    def test_export_app_with_explicit_conversations_and_limit(self):
        other = dict(CONVERSATION, name=CONVERSATION["name"] + "-b")
        api = FakeApi([CONVERSATION, other])
        with mock.patch("builtins.print"):
            by_id = main.export_app(api, "app", conversations=["lsgecx-everything-eef22392-b"], dry_run=True, now=NOW)
            limited = main.export_app(api, "app", limit=1, dry_run=True, now=NOW)
        self.assertEqual((by_id["conversations"], limited["conversations"]), (1, 1))
        self.assertEqual(len(api.filters), 1)

    def test_source_window(self):
        self.assertEqual(main.source_window(NOW, None, None, 24), ("2026-12-17T16:30:00Z", "2026-12-18T16:30:00Z"))
        self.assertEqual(main.source_window(NOW, "2026-12-01T00:00:00Z", None, 24)[0], "2026-12-01T00:00:00Z")
        self.assertEqual(main.source_window(NOW, None, "2026-12-10T00:00:00Z", 2), ("2026-12-09T22:00:00Z", "2026-12-10T00:00:00Z"))


BIGQUERY_ROWS = json.loads((FIXTURES / "bigquery_rows.json").read_text())
SAME_CONVERSATION = json.loads((FIXTURES / "conversation_in_bigquery.json").read_text())
ROOT_AGENT = "projects/demo-project/locations/us/apps/lsgecx-order-support/agents/order_support_agent"


class BigQueryRowTests(unittest.TestCase):
    """Rows and the API response below are the same real conversation read both ways."""

    def test_rows_convert_to_the_same_traces_as_the_api(self):
        api_turns = convert.turns_of_conversation(SAME_CONVERSATION)
        self.assertEqual(len(BIGQUERY_ROWS), len(api_turns))
        for row, api_turn in zip(BIGQUERY_ROWS, api_turns):
            from_rows = convert.convert_turn(convert.turn_of_bigquery_row(row, entry_agent=ROOT_AGENT))
            from_api = convert.convert_turn(api_turn)
            key = lambda records: [  # noqa: E731
                (r.trace_id, r.span_id, r.parent_span_id, r.name, r.start_ns, r.end_ns, r.status) for r in records
            ]
            self.assertEqual(key(from_rows), key(from_api))
            only_in_api = {"langsmith.metadata.gecx_conversation_source", "langsmith.metadata.gecx_language_code"}
            for a, b in zip(from_rows, from_api):
                self.assertEqual(a.attributes, {k: v for k, v in b.attributes.items() if k not in only_in_api})

    def test_whole_number_floats_become_integers(self):
        turn = convert.turn_of_bigquery_row(BIGQUERY_ROWS[0])
        llm = turn["root_span"]["childSpans"][1]
        self.assertIsInstance(llm["attributes"]["input token count"], int)
        self.assertEqual(convert._whole_numbers({"a": [1.0, 2.5, "3.0", True]}), {"a": [1, 2.5, "3.0", True]})

    def test_json_columns_may_arrive_as_text_and_times_as_datetimes(self):
        row = json.loads(json.dumps(BIGQUERY_ROWS[1]))
        expected = convert.convert_turn(convert.turn_of_bigquery_row(row))
        for message in row["messages"]:
            message["chunks"] = json.dumps(message["chunks"])
            message["event_time"] = dt.datetime.fromisoformat(message["event_time"])
        span = row["root_spans"][0]
        span.update(attributes=json.dumps(span["attributes"]), child_spans=json.dumps(span["child_spans"]),
                    start_time=dt.datetime.fromisoformat(span["start_time"]), end_time=dt.datetime.fromisoformat(span["end_time"]))
        actual = convert.convert_turn(convert.turn_of_bigquery_row(row))
        self.assertEqual([(r.span_id, r.start_ns, r.end_ns, r.attributes) for r in actual],
                         [(r.span_id, r.start_ns, r.end_ns, r.attributes) for r in expected])

    def test_without_an_entry_agent_the_root_is_named_after_the_first_agent(self):
        third = convert.convert_turn(convert.turn_of_bigquery_row(BIGQUERY_ROWS[2]))
        self.assertEqual(third[0].name, "refund_agent")
        named = convert.convert_turn(convert.turn_of_bigquery_row(BIGQUERY_ROWS[2], entry_agent=ROOT_AGENT))
        self.assertEqual(named[0].name, "order_support_agent")
        self.assertEqual(third[0].span_id, named[0].span_id)

    def test_row_without_spans(self):
        row = dict(BIGQUERY_ROWS[0], root_spans=[], messages=[])
        self.assertEqual(convert.convert_turn(convert.turn_of_bigquery_row(row)), [])

    def test_query_text(self):
        from providers.gecx.readers.bigquery import build_query

        query = build_query("p.d.app-1", since=True, until=True, conversations=False, limit=50)
        self.assertIn("FROM `p.d.app-1`", query)
        self.assertIn("WHERE create_time >= @since AND create_time < @until", query)
        self.assertIn("PARTITION BY project_id, conversation_id, turn_index ORDER BY create_time DESC", query)
        self.assertTrue(query.endswith("LIMIT 50"))
        self.assertNotIn("WHERE", build_query("p.d.a", False, False, False, None))
        self.assertIn("conversation_id IN UNNEST(@conversations)", build_query("p.d.a", False, False, True, None))


class FakeBigQueryReader:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def read_rows(self, app, since=None, until=None, conversations=None, limit=None):
        self.calls.append((since, until))
        return iter(self.rows)


class BigQueryLinkTests(unittest.TestCase):
    def test_rows_of_a_conversation_are_linked(self):
        def row(turn_index, role, chunk):
            return {
                "project_id": "demo-project", "location": "us", "app_id": "demo-app", "conversation_id": "c",
                "turn_index": turn_index,
                "messages": [{"role": role, "event_time": f"2026-01-01T00:00:0{turn_index}Z", "chunks": json.dumps([chunk])}],
                "root_spans": [],
            }
        rows = [
            row(2, "user", {"toolResponse": {"id": "call-1", "displayName": "show", "response": {"ok": True}}}),
            row(1, "agent", {"toolCall": {"id": "call-1", "displayName": "show", "args": {"n": 1}}}),
        ]
        batches = list(main.bigquery_turn_batches(FakeBigQueryReader(rows), "demo-app"))
        self.assertEqual([conversation for conversation, _ in batches], ["c"])
        turns = {t["turn_index"]: t for t in batches[0][1]()}
        self.assertNotIn("earlier_messages", turns[1])
        self.assertEqual(turns[2]["earlier_messages"][0]["tool_calls"][0]["id"], "call-1")


class EntryAgentTests(unittest.TestCase):
    """BigQuery rows do not say which agent a conversation started at."""

    def turn(self, conversation, index, agent, names=None):
        tree = {"name": "root", "startTime": "2026-01-01T00:00:00Z", "endTime": "2026-01-01T00:00:01Z", "childSpans": [
            {"name": "LLM", "startTime": "2026-01-01T00:00:00Z", "endTime": "2026-01-01T00:00:01Z",
             "attributes": {"agent": agent, "model": "m"}}]}
        return {"project": "demo-project", "location": "us", "app": "demo-app", "conversation": conversation,
                "turn_index": index, "conversation_meta": {}, "agent_names": names or {}, "messages": [], "root_span": tree}

    def root_names(self, turns, fallback="projects/p/locations/us/apps/a/agents/main"):
        named = convert.name_entry_agents(turns, fallback)
        return [convert.convert_turn(t)[0].name for t in named]

    def test_first_turn_names_the_whole_conversation(self):
        # The second turn starts with another agent after a hand-off; the conversation still began at "billing".
        turns = [self.turn("c", 2, "refunds"), self.turn("c", 1, "billing")]
        self.assertEqual(self.root_names(turns), ["billing", "billing"])

    def test_without_the_first_turn_the_apps_root_agent_is_used(self):
        self.assertEqual(self.root_names([self.turn("c", 4, "refunds")]), ["main"])

    def test_agent_tool_conversation_is_named_after_its_agent(self):
        self.assertEqual(self.root_names([self.turn("agent-tool-123", 3, "policy")]), ["policy"])

    def test_entry_agent_is_stored_by_id_when_the_apps_agents_are_known(self):
        names = {"agent-7": "Billing desk"}
        turn = convert.name_entry_agents([self.turn("c", 1, "Billing desk", names)], None)[0]
        self.assertEqual(turn["conversation_meta"]["entry_agent"], "agent-7")
        root = convert.convert_turn(turn)[0]
        self.assertEqual((root.name, root.attributes["langsmith.metadata.gecx_entry_agent"]), ("Billing desk", "agent-7"))

    def test_an_entry_agent_already_known_is_kept(self):
        turn = self.turn("c", 1, "refunds")
        turn["conversation_meta"]["entry_agent"] = "projects/p/locations/us/apps/a/agents/billing"
        self.assertEqual(self.root_names([turn]), ["billing"])

    def test_bigquery_batches_name_the_entry_agent(self):
        def row(conversation, turn_index, agent):
            return {
                "project_id": "demo-project", "location": "us", "app_id": "demo-app", "conversation_id": conversation,
                "turn_index": turn_index, "messages": [],
                "root_spans": [{"name": "root", "start_time": "2026-01-01T00:00:00Z", "end_time": "2026-01-01T00:00:01Z",
                                "attributes": "{}", "child_spans": json.dumps([{
                                    "name": "LLM", "startTime": "2026-01-01T00:00:00Z", "endTime": "2026-01-01T00:00:01Z",
                                    "attributes": {"agent": agent, "model": "m"}}])}],
            }
        rows = [row("c", 1, "billing"), row("c", 2, "refunds"), row("agent-tool-9", 2, "policy"), row("d", 3, "refunds")]
        with mock.patch("builtins.print"):
            batches = dict(main.bigquery_turn_batches(
                FakeBigQueryReader(rows), "demo-app", entry_agent="projects/p/locations/us/apps/a/agents/main"))
        names = {conversation: [convert.convert_turn(t)[0].name for t in read()] for conversation, read in batches.items()}
        self.assertEqual(names, {"c": ["billing", "billing"], "agent-tool-9": ["policy"], "d": ["main"]})


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.now = dt.datetime(2026, 12, 18, 16, 30, tzinfo=dt.timezone.utc)
        self.sent = []

    def patched(self, status="sent"):
        def fake_sender(project_name, dry_run):
            return lambda records: (self.sent.append(records[0].trace_id) or (status, "boom" if status == "failed" else ""))

        return mock.patch.object(main, "make_sender", fake_sender), mock.patch("builtins.print")

    def test_bigquery_export_uses_the_apps_root_agent(self):
        api = mock.Mock()
        api.get_app.return_value = {"rootAgent": ROOT_AGENT}
        api.agent_names.return_value = {"order_support_agent": "Order support"}
        sender_patch, print_patch = self.patched()
        with sender_patch, print_patch:
            totals = main.export_app(api, "app", bigquery_reader=FakeBigQueryReader(BIGQUERY_ROWS), now=self.now)
        self.assertEqual((totals["conversations"], totals["turns"], totals["sent"]), (1, 3, 3))

    def test_bigquery_export_still_works_when_the_app_cannot_be_read(self):
        api = mock.Mock()
        api.get_app.side_effect = RuntimeError("HTTP 403")
        sender_patch, print_patch = self.patched()
        with sender_patch, print_patch:
            totals = main.export_app(api, "app", bigquery_reader=FakeBigQueryReader(BIGQUERY_ROWS), now=self.now)
        self.assertEqual((totals["sent"], totals["failed"]), (3, []))

    def test_loop_pass_moves_the_position_and_does_not_resend(self):
        api = FakeApi([CONVERSATION])
        state = {"version": 1, "apps": {}}
        sender_patch, print_patch = self.patched()
        with sender_patch, print_patch:
            first = main.loop_pass(api, "app", state, self.now)
            second = main.loop_pass(api, "app", state, self.now + dt.timedelta(minutes=1))
        self.assertEqual((first["sent"], second["sent"], second["already"]), (3, 0, 3))
        self.assertEqual(len(self.sent), 3)
        saved = state["apps"][main.state_key("app", None)]
        self.assertEqual(saved["position"], "2026-12-18T16:29:00Z")
        self.assertEqual(len(saved["exported"]), 3)
        # First pass uses the normal lookback; later passes start 20 minutes before the saved position.
        self.assertEqual(api.filters[0], 'end_time >= "2026-12-17T16:30:00Z" AND end_time < "2026-12-18T16:30:00Z"')
        self.assertEqual(api.filters[1], 'end_time >= "2026-12-18T16:08:00Z" AND end_time < "2026-12-18T16:31:00Z"')

    def test_loop_pass_keeps_the_position_when_something_failed(self):
        api = FakeApi([CONVERSATION])
        key = main.state_key("app", None)
        state = {"version": 1, "apps": {key: {"position": "2026-12-18T16:00:00Z", "exported": {}}}}
        sender_patch, print_patch = self.patched("failed")
        with sender_patch, print_patch:
            totals = main.loop_pass(api, "app", state, self.now)
        self.assertEqual(len(totals["failed"]), 3)
        self.assertEqual(state["apps"][key]["position"], "2026-12-18T16:00:00Z")
        self.assertEqual(api.filters, ['end_time >= "2026-12-18T15:40:00Z" AND end_time < "2026-12-18T16:30:00Z"'])

    def test_remembered_ids_are_dropped_once_outside_the_overlap(self):
        api = FakeApi([CONVERSATION])
        state = {"version": 1, "apps": {}}
        sender_patch, print_patch = self.patched()
        with sender_patch, print_patch:
            main.loop_pass(api, "app", state, self.now)
            api.conversations = []
            main.loop_pass(api, "app", state, self.now + dt.timedelta(hours=3))
        self.assertEqual(state["apps"][main.state_key("app", None)]["exported"], {})

    def test_state_file_round_trip(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/state.json"
            self.assertEqual(main.load_state(path), {"version": 1, "apps": {}})
            main.save_state(path, {"version": 1, "apps": {"a": {"position": "x", "exported": {"t": 1}}}})
            self.assertEqual(main.load_state(path)["apps"]["a"]["exported"], {"t": 1})

    def test_skip_set_avoids_sending(self):
        calls = []
        skip = {convert.turn_trace_id(turns()[0])}
        result = main.export_turns(turns(), lambda r: calls.append(r) or ("sent", ""), NOW, skip)
        self.assertEqual((result["sent"], result["already"], len(calls)), (2, 1, 2))
        self.assertEqual(len(result["exported"]), 3)



class SettingsTests(unittest.TestCase):
    def test_flags_read_true_false_and_reject_anything_else(self):
        from providers.gecx import config

        for value, expected in (("true", True), ("1", True), ("On", True), ("false", False), ("0", False), ("no", False)):
            with mock.patch.dict("os.environ", {"GECX_TEST_FLAG": value}):
                self.assertIs(config._flag("GECX_TEST_FLAG", not expected), expected)
        with mock.patch.dict("os.environ", {}, clear=False):
            self.assertIs(config._flag("GECX_TEST_FLAG_UNSET", True), True)
        with mock.patch.dict("os.environ", {"GECX_TEST_FLAG": "maybe"}), self.assertRaises(SystemExit):
            config._flag("GECX_TEST_FLAG", True)

    def test_export_converts_with_the_configured_options(self):
        from providers.gecx import config

        sent = []
        strict = convert.Options(rebuild_messages=False)
        with mock.patch.object(config, "CONVERT_OPTIONS", strict), mock.patch("builtins.print"):
            main.export_turns(turns()[:1], lambda records: sent.append(records) or ("sent", ""), NOW)
        self.assertEqual(sent[0], convert.convert_turn(turns()[0], strict))
        self.assertNotEqual(sent[0], convert.convert_turn(turns()[0]))

class RunsApiTests(unittest.TestCase):
    """Sending the same spans as LangSmith runs through /runs/multipart."""

    def records(self):
        return convert.convert_turn(turns()[0])

    def test_runs_keep_the_otlp_run_ids_and_hierarchy(self):
        records = self.records()
        runs = sender.runs_of_trace(records, {"session_name": "proj"})
        root = runs[0]
        self.assertEqual(root["id"], sender.run_id_of(records[0].span_id))
        self.assertEqual(root["id"], "00000000-0000-0000-" + records[0].span_id[:4] + "-" + records[0].span_id[4:])
        self.assertNotIn("parent_run_id", root)
        by_id = {run["id"]: run for run in runs}
        for run in runs:
            self.assertEqual(run["trace_id"], root["id"])
            self.assertEqual(run["session_name"], "proj")
            self.assertTrue(run["dotted_order"].endswith(run["id"]))
            if "parent_run_id" in run:
                parent = by_id[run["parent_run_id"]]
                self.assertTrue(run["dotted_order"].startswith(parent["dotted_order"] + "."))
                self.assertLess(runs.index(parent), runs.index(run))

    def test_attributes_become_run_fields(self):
        records = self.records()
        runs = {run["extra"]["metadata"]["OTEL_SPAN_ID"]: run for run in sender.runs_of_trace(records, {})}
        for record in records:
            run, attributes = runs[record.span_id], record.attributes
            self.assertEqual(run["name"], record.name)
            self.assertEqual(run["run_type"], attributes["langsmith.span.kind"])
            self.assertEqual(run["extra"]["metadata"]["session_id"], attributes["langsmith.metadata.session_id"])
            self.assertEqual(run["tags"], ["gecx"])
            if "input.value" in attributes:
                self.assertEqual(run["inputs"], json.loads(attributes["input.value"]))
            if "gen_ai.usage.input_tokens" in attributes:
                usage = run["extra"]["metadata"]["usage_metadata"]
                self.assertEqual(usage["input_tokens"], attributes["gen_ai.usage.input_tokens"])
                self.assertEqual(run["extra"]["metadata"]["ls_model_name"], attributes["gen_ai.request.model"])
            self.assertEqual(run.get("status") == "error", record.status == "ERROR")

    def test_body_has_one_part_per_run_and_field(self):
        runs = sender.runs_of_trace(self.records(), {"session_name": "p"})
        body, content_type = sender.encode_multipart(runs)
        boundary = content_type.split("boundary=")[1]
        parts = body.split(f"--{boundary}".encode())[1:-1]
        names = [part.split(b'name="')[1].split(b'"')[0].decode() for part in parts]
        self.assertEqual(sum(1 for name in names if name.count(".") == 1), len(runs))  # post.<uuid>
        for part in parts:
            self.assertIn(b"Content-Type: application/json", part)
            header, data = part.split(b"\r\n\r\n", 1)
            length = int(header.split(b"Content-Length: ")[1].split(b"\r\n")[0])
            self.assertEqual(len(data) - 2, length)  # minus the closing CRLF
            json.loads(data[:length])
        self.assertNotIn("inputs", json.loads(parts[0].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]))

    def post(self, *responses):
        session = FakeSession(responses)
        with mock.patch("time.sleep"):
            result = sender.send_trace_runs(self.records(), {"x-api-key": "k"}, {"session_name": "p"},
                                            "https://ls.example", session=session)
        return result, session

    def test_statuses(self):
        result, session = self.post(Response(202))
        self.assertEqual(result, ("sent", ""))
        self.assertEqual(session.calls[0][0], "https://ls.example/runs/multipart")
        self.assertTrue(session.calls[0][1]["headers"]["Content-Type"].startswith("multipart/form-data; boundary="))
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(self.post(Response(409, text="dup"))[0][0], "conflict")
        self.assertEqual(self.post(Response(422, text="bad"))[0][0], "failed")
        result, session = self.post(Response(429, text="slow"), Response(503, text="busy"), Response(202))
        self.assertEqual((result[0], len(session.calls)), ("sent", 3))
        with self.assertRaises(sender.DestinationError):
            self.post(Response(403, text="no"))

    def test_agent_destination_is_looked_up_once(self):
        session = FakeSession([Response(200, payload={"environments": [
            {"environment": "staging", "tracer_session_id": "s1"}, {"environment": "production", "tracer_session_id": "s2"}]})])
        headers, destination = sender.runs_destination("k", None, "agent-1", "production", "ws", "https://ls.example", session)
        self.assertEqual(destination, {"session_id": "s2"})
        self.assertEqual(headers, {"x-api-key": "k", "X-Tenant-Id": "ws"})
        self.assertEqual(sender.runs_destination("k", "proj")[1], {"session_name": "proj"})

    def test_exporter_uses_the_runs_api_when_asked(self):
        from providers.gecx import config, main

        with mock.patch.object(config, "GECX_SEND_API", "runs"), mock.patch.object(config, "LS_API_KEY", "k"), \
                mock.patch.object(main, "send_trace_runs", return_value=("sent", "")) as runs, \
                mock.patch.object(main, "send_trace") as otlp:
            main.make_sender("proj", dry_run=False)(self.records())
        runs.assert_called_once()
        otlp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
