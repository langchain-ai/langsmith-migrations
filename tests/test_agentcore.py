"""AgentCore migration: span rebuilding, payload joins, ingest window, delivery and orchestration.

No credentials or network: AWS and LangSmith calls are patched. The fixture mirrors the
span and log shapes AgentCore writes for a Strands agent, with synthetic content.
"""

import datetime as dt
import json
import unittest
from unittest import mock

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from providers.agentcore.data import traces
from utils import agentcore

TRACE = "0af7651916cd43dd8448eb211c80319c"
NOW = dt.datetime(2026, 12, 14, 20, 0, tzinfo=dt.timezone.utc)
T0 = int((NOW - dt.timedelta(minutes=30)).timestamp() * 1e9)
RESOURCE = {"attributes": {"service.name": "order_agent.DEFAULT", "cloud.platform": "aws_bedrock_agentcore"}}


def _span(span_id, parent, name, scope, attributes=None, offset_ms=0, events=None, status=None, kind="INTERNAL", duration_ms=100):
    span = {
        "resource": RESOURCE,
        "scope": {"name": scope},
        "traceId": TRACE,
        "spanId": span_id,
        "name": name,
        "kind": kind,
        "startTimeUnixNano": T0 + offset_ms * 10**6,
        "endTimeUnixNano": T0 + (offset_ms + duration_ms) * 10**6,
        "status": status or {"code": "OK"},
        "attributes": {"session.id": "session-1", **(attributes or {})},
    }
    if parent:
        span["parentSpanId"] = parent
    if events:
        span["events"] = events
    return span


def strands_trace():
    usage = {"gen_ai.usage.input_tokens": 700, "gen_ai.usage.output_tokens": 50}
    return {
        "id": TRACE,
        "spans": [
            _span("00000000000000a1", "ffffffffffffffff", "POST /invocations", "opentelemetry.instrumentation.starlette", kind="SERVER"),
            _span("00000000000000a2", "00000000000000a1", "invoke_agent Strands Agents", traces.STRANDS_SCOPE,
                  {"gen_ai.operation.name": "invoke_agent", **usage}, 1),
            _span("00000000000000a3", "00000000000000a2", "chat", traces.STRANDS_SCOPE,
                  {"gen_ai.operation.name": "chat", **usage}, 2, events=[
                      {"name": "gen_ai.user.message", "timeUnixNano": T0, "attributes": {"content": '[{"text": "Where is order A1?"}]'}},
                      {"name": "gen_ai.choice", "timeUnixNano": T0, "attributes": {"message": '[{"text": "Shipped."}]', "finish_reason": "end_turn"}},
                  ]),
            _span("00000000000000a4", "00000000000000a3", "chat model-x", "opentelemetry.instrumentation.botocore.bedrock-runtime",
                  {"gen_ai.operation.name": "chat", "gen_ai.response.finish_reasons": ["end_turn"], **usage}, 3, kind="CLIENT", duration_ms=90),
            _span("00000000000000a5", "00000000000000a2", "execute_tool lookup_order", traces.STRANDS_SCOPE,
                  {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup_order"}, 4,
                  status={"code": "ERROR", "message": "Order A9 not found"}),
        ],
    }


PAYLOAD_LOGS = [
    {"traceId": TRACE, "spanId": "00000000000000a4", "eventName": "gen_ai.user.message", "timeUnixNano": 0,
     "observedTimeUnixNano": T0 + 5, "body": {"content": [{"text": "Where is order A1?"}]}},
    {"traceId": TRACE, "spanId": "00000000000000a4", "eventName": "gen_ai.choice", "timeUnixNano": T0 + 6,
     "body": {"finish_reason": "end_turn", "index": 0, "message": {"role": "assistant", "content": [{"text": "Shipped."}]}}},
    {"traceId": TRACE, "spanId": "00000000000000a2", "body": "Creating Strands MetricsClient"},
]


def _by_name(spans):
    return {s.name: s for s in spans}


class PayloadEventsTest(unittest.TestCase):
    def test_genai_log_records_become_span_events_with_roles(self):
        events = traces.payload_events_by_span(PAYLOAD_LOGS)
        self.assertEqual(list(events), [(TRACE, "00000000000000a4")])
        user, choice = events[(TRACE, "00000000000000a4")]
        self.assertEqual(user["name"], "gen_ai.user.message")
        self.assertEqual(user["attributes"]["role"], "user")
        self.assertEqual(json.loads(user["attributes"]["content"]), [{"text": "Where is order A1?"}])
        self.assertEqual(user["timeUnixNano"], T0 + 5)
        self.assertEqual(choice["attributes"]["finish_reason"], "end_turn")
        self.assertEqual(json.loads(choice["attributes"]["message"])["role"], "assistant")


class ReadableSpansTest(unittest.TestCase):
    def setUp(self):
        payloads = traces.payload_events_by_span(PAYLOAD_LOGS)
        self.spans = _by_name(traces.to_readable_spans(strands_trace(), payloads))

    def test_parent_outside_the_trace_makes_the_span_a_root(self):
        self.assertIsNone(self.spans["POST /invocations"].parent)
        self.assertEqual(self.spans["chat"].parent.span_id, 0xA2)

    def test_ids_and_session_are_kept(self):
        root = self.spans["POST /invocations"]
        self.assertEqual(root.context.trace_id, int(TRACE, 16))
        self.assertEqual(root.attributes["langsmith.metadata.session_id"], "session-1")
        self.assertEqual(root.attributes["langsmith.metadata.source"], "aws-bedrock-agentcore")

    def test_strands_spans_get_langsmith_run_types_and_messages(self):
        self.assertEqual(self.spans["invoke_agent Strands Agents"].attributes["langsmith.span.kind"], "chain")
        self.assertEqual(self.spans["execute_tool lookup_order"].attributes["langsmith.span.kind"], "tool")
        chat = self.spans["chat"]
        self.assertEqual(chat.attributes["langsmith.span.kind"], "llm")
        self.assertIn("Where is order A1?", chat.attributes["gen_ai.prompt"])

    def test_provider_call_inside_a_chat_span_is_not_counted_twice(self):
        call = self.spans["chat model-x"]
        self.assertEqual(call.attributes["langsmith.span.kind"], "chain")
        self.assertTrue(call.attributes["langsmith.metadata.agentcore_duplicate_llm_call"])
        self.assertEqual([e.name for e in call.events], ["gen_ai.user.message", "gen_ai.choice"])

    def test_provider_call_beside_a_framework_chat_span_is_not_counted_twice(self):
        trace = strands_trace()
        for span in trace["spans"]:
            span["scope"]["name"] = span["scope"]["name"].replace(traces.STRANDS_SCOPE, "opentelemetry.instrumentation.langchain")
            if span["spanId"] == "00000000000000a4":
                span["parentSpanId"] = "00000000000000a2"
        self.assertEqual(traces.duplicate_llm_spans(trace["spans"]), {"00000000000000a4"})

    def test_provider_calls_alone_stay_llm_runs(self):
        trace = strands_trace()
        trace["spans"] = [s for s in trace["spans"] if s["spanId"] in ("00000000000000a1", "00000000000000a4")]
        trace["spans"][1]["parentSpanId"] = "00000000000000a1"
        self.assertEqual(traces.duplicate_llm_spans(trace["spans"]), set())

    def test_credentials_and_caller_addresses_are_dropped(self):
        trace = strands_trace()
        trace["spans"][0]["attributes"].update({
            "aws.auth.account.access_key": "AKIAEXAMPLE", "net.peer.ip": "203.0.113.7", "http.route": "/invocations",
        })
        root = _by_name(traces.to_readable_spans(trace, {}))["POST /invocations"]
        self.assertNotIn("aws.auth.account.access_key", root.attributes)
        self.assertNotIn("net.peer.ip", root.attributes)
        self.assertEqual(root.attributes["http.route"], "/invocations")
        self.assertIn("gen_ai.usage.input_tokens", _by_name(traces.to_readable_spans(strands_trace(), {}))["chat model-x"].attributes)

    def test_error_status_and_list_attributes_survive(self):
        tool = self.spans["execute_tool lookup_order"]
        self.assertEqual(tool.status.status_code.name, "ERROR")
        self.assertEqual(tool.status.description, "Order A9 not found")
        self.assertEqual(tuple(self.spans["chat model-x"].attributes["gen_ai.response.finish_reasons"]), ("end_turn",))

    def test_encoded_request_round_trips(self):
        request = ExportTraceServiceRequest()
        request.ParseFromString(traces.encode_request(list(self.spans.values())))
        decoded = [s for rs in request.resource_spans for ss in rs.scope_spans for s in ss.spans]
        self.assertEqual(len(decoded), 5)
        self.assertEqual({s.trace_id.hex() for s in decoded}, {TRACE})
        root = next(s for s in decoded if s.name == "POST /invocations")
        self.assertEqual(root.parent_span_id, b"")
        self.assertEqual(root.start_time_unix_nano, T0)


class IngestWindowTest(unittest.TestCase):
    def test_recent_traces_keep_their_times(self):
        self.assertEqual(traces.plan_time_shifts([strands_trace()], NOW), {TRACE: 0})

    def test_old_traces_move_into_the_window_in_order(self):
        old = strands_trace()
        older = json.loads(json.dumps(strands_trace()))
        older["id"] = "1" * 32
        for trace, days in ((old, 2), (older, 3)):
            for span in trace["spans"]:
                span["startTimeUnixNano"] -= days * 86400 * 10**9
                span["endTimeUnixNano"] -= days * 86400 * 10**9
        shifts = traces.plan_time_shifts([old, older], NOW)
        now_ns = int(NOW.timestamp() * 1e9)
        new_old_start = traces._trace_bounds(old["spans"])[0] + shifts[TRACE]
        new_older_start = traces._trace_bounds(older["spans"])[0] + shifts["1" * 32]
        self.assertLess(new_older_start, new_old_start)
        self.assertLessEqual(traces._trace_bounds(old["spans"])[1] + shifts[TRACE], now_ns)
        self.assertGreater(new_older_start, now_ns - 3600 * 10**9)

    def test_shifted_spans_record_their_source_start(self):
        spans = _by_name(traces.to_readable_spans(strands_trace(), {}, shift=10**9))
        root = spans["POST /invocations"]
        self.assertEqual(root.start_time, T0 + 10**9)
        self.assertEqual(
            root.attributes["langsmith.metadata.agentcore_start_time"],
            dt.datetime.fromtimestamp(T0 / 1e9, tz=dt.timezone.utc).isoformat(),
        )


def _response(status, content=b"", content_type="application/x-protobuf"):
    resp = mock.Mock(status_code=status, content=content, text=content.decode(errors="ignore"))
    resp.headers = {"Content-Type": content_type}
    return resp


class PostOtlpTest(unittest.TestCase):
    def post(self, *responses):
        with mock.patch.object(traces.requests, "post", side_effect=list(responses)) as post, \
                mock.patch.object(traces.time, "sleep"):
            result = traces.post_otlp(b"body", {"x-api-key": "k"})
        return result, post

    def test_success(self):
        (status, _), post = self.post(_response(200))
        self.assertEqual(status, "imported")
        self.assertTrue(post.call_args.args[0].endswith("/otel/v1/traces"))

    def test_partially_rejected_spans_fail_the_trace(self):
        body = ExportTraceServiceResponse()
        body.partial_success.rejected_spans = 2
        body.partial_success.error_message = "bad span"
        (status, detail), _ = self.post(_response(200, body.SerializeToString()))
        self.assertEqual(status, "failed")
        self.assertIn("bad span", detail)

    def test_already_imported_runs_are_duplicates(self):
        (status, _), _ = self.post(_response(409, b"Run create payload already received", "text/plain"))
        self.assertEqual(status, "conflict")

    def test_auth_and_routing_errors_stop_the_import(self):
        with self.assertRaises(traces.DestinationError):
            self.post(_response(403, b"Register the agent in LangSmith", "text/plain"))

    def test_server_errors_are_retried(self):
        (status, _), post = self.post(_response(503, b"", "text/plain"), _response(200))
        self.assertEqual(status, "imported")
        self.assertEqual(post.call_count, 2)


class DestinationTest(unittest.TestCase):
    def test_agent_environment_headers_replace_the_project(self):
        with mock.patch.object(traces, "LS_AGENT_ID", "order-agent"), \
                mock.patch.object(traces, "LS_AGENT_ENVIRONMENT", "production"):
            headers = traces.destination_headers("ignored")
        self.assertEqual(headers["Langsmith-Agent-Id"], "order-agent")
        self.assertEqual(headers["Langsmith-Agent-Environment"], "production")
        self.assertNotIn("Langsmith-Project", headers)

    def test_project_headers_without_an_agent(self):
        with mock.patch.object(traces, "LS_AGENT_ID", None):
            headers = traces.destination_headers("agentcore-order")
        self.assertEqual(headers["Langsmith-Project"], "agentcore-order")


class MigrateTracesTest(unittest.TestCase):
    RUNTIME = {"name": "order_agent-abc-DEFAULT", "log_group": "/aws/bedrock-agentcore/runtimes/order_agent-abc-DEFAULT"}

    def run_migration(self, statuses, found=None):
        found = found if found is not None else [TRACE, "2" * 32]
        with mock.patch.object(traces, "NUM_TRACES_TO_REPLAY", 5), \
                mock.patch.object(traces, "LS_AGENT_ID", None), \
                mock.patch.object(traces, "find_recent_trace_ids", return_value=found) as find, \
                mock.patch.object(traces, "retrieve_traces", return_value=[{"id": "1-0af76519-16cd43dd8448eb211c80319c", "spans": strands_trace()["spans"]}]), \
                mock.patch.object(traces, "fetch_payload_logs", return_value=PAYLOAD_LOGS), \
                mock.patch.object(traces, "post_otlp", side_effect=statuses) as post, \
                mock.patch("builtins.print"):
            result = traces.migrate_traces(self.RUNTIME, now=NOW)
        return result, find, post

    def test_reports_imported_and_missing_traces(self):
        result, find, post = self.run_migration([("imported", "")])
        self.assertEqual(find.call_args.args[3], 5)
        self.assertEqual(result["imported"], 1)
        self.assertEqual(result["failed"], ["2" * 32])
        self.assertEqual(post.call_args.args[1]["Langsmith-Project"], "agentcore-order_agent-abc-DEFAULT")

    def test_rerun_counts_duplicates_without_failing(self):
        result, _, _ = self.run_migration([("conflict", "HTTP 409")], found=[TRACE])
        self.assertEqual((result["imported"], result["duplicates"], result["failed"]), (0, 1, []))

    def test_destination_error_stops_remaining_traces(self):
        result, _, post = self.run_migration(traces.DestinationError("HTTP 403"), found=[TRACE])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(result["failed"], [TRACE])

    def test_limit_is_capped(self):
        with mock.patch.object(traces, "NUM_TRACES_TO_REPLAY", 10**6), \
                mock.patch.object(traces, "find_recent_trace_ids", return_value=[]) as find, \
                mock.patch("builtins.print"):
            traces.migrate_traces(self.RUNTIME, now=NOW)
        self.assertEqual(find.call_args.args[3], traces.MAX_TRACES_PER_RUNTIME)

    def test_any_failed_runtime_fails_the_migration(self):
        from providers.agentcore import main
        results = [{"failed": []}, {"failed": [TRACE]}]
        with mock.patch.object(main, "migrate_traces", side_effect=results), mock.patch("builtins.print"):
            self.assertFalse(main.migrate_agentcore([self.RUNTIME, self.RUNTIME]))
        with mock.patch.object(main, "migrate_traces", side_effect=RuntimeError("boom")), mock.patch("builtins.print"):
            self.assertFalse(main.migrate_agentcore([self.RUNTIME]))
        with mock.patch.object(main, "migrate_traces", return_value={"failed": []}), mock.patch("builtins.print"):
            self.assertTrue(main.migrate_agentcore([self.RUNTIME]))

    def test_zero_limit_replays_nothing(self):
        with mock.patch.object(traces, "NUM_TRACES_TO_REPLAY", 0), \
                mock.patch.object(traces, "find_recent_trace_ids") as find, \
                mock.patch("builtins.print"):
            result = traces.migrate_traces(self.RUNTIME, now=NOW)
        find.assert_not_called()
        self.assertEqual(result["imported"], 0)


class AwsReadsTest(unittest.TestCase):
    def test_trace_id_formats_round_trip(self):
        xray = agentcore.to_xray_trace_id(TRACE)
        self.assertEqual(xray, "1-0af76519-16cd43dd8448eb211c80319c")
        self.assertEqual(agentcore.to_otel_trace_id(xray), TRACE)
        self.assertEqual(agentcore.to_xray_trace_id(xray), xray)

    def test_retrieval_is_batched_and_paginated(self):
        xray = mock.Mock()
        xray.start_trace_retrieval.side_effect = lambda **kw: {"RetrievalToken": f"tok{len(kw['TraceIds'])}"}
        doc = json.dumps({"traceId": TRACE, "spanId": "a1"})
        xray.list_retrieved_traces.side_effect = [
            {"RetrievalStatus": "RUNNING"},
            {"RetrievalStatus": "COMPLETE", "Traces": [{"Id": "t1", "Spans": [{"Document": doc}]}], "NextToken": "n"},
            {"RetrievalStatus": "COMPLETE", "Traces": [{"Id": "t2", "Spans": []}]},
            {"RetrievalStatus": "COMPLETE", "Traces": [{"Id": "t3", "Spans": [{"Document": doc}]}]},
        ]
        ids = [f"{i:032x}" for i in range(7)]
        with mock.patch.object(agentcore, "_client", return_value=xray), mock.patch.object(agentcore.time, "sleep"):
            result = agentcore.retrieve_traces(ids, 0, 1)
        batches = [c.kwargs["TraceIds"] for c in xray.start_trace_retrieval.call_args_list]
        self.assertEqual([len(b) for b in batches], [5, 2])
        self.assertTrue(all(t.startswith("1-") for t in batches[0]))
        self.assertEqual([t["id"] for t in result], ["t1", "t2", "t3"])
        self.assertEqual(result[0]["spans"][0]["spanId"], "a1")


if __name__ == "__main__":
    unittest.main()


class CompareTraceTest(unittest.TestCase):
    def runs(self):
        from providers.agentcore import validate
        trace = strands_trace()
        duplicates = traces.duplicate_llm_spans(trace["spans"])
        ids = {s["spanId"]: f"run-{s['spanId']}" for s in trace["spans"]}
        runs = []
        for span in trace["spans"]:
            parent = span.get("parentSpanId")
            runs.append({
                "id": ids[span["spanId"]],
                "name": span["name"].split(" ")[-1] if span["name"].startswith(("execute_tool", "invoke_agent")) else span["name"],
                "run_type": validate.expected_run_type(span, duplicates),
                "status": "error" if span["status"]["code"] == "ERROR" else "success",
                "start_time": dt.datetime.fromtimestamp(span["startTimeUnixNano"] / 1e9, tz=dt.timezone.utc).isoformat(),
                "parent_run_ids": [ids[parent]] if parent in ids else [],
                "is_root": parent not in ids,
                "thread_id": "session-1",
                "inputs_preview": "x",
                "metadata": {"OTEL_SPAN_ID": span["spanId"], "OTEL_TRACE_ID": TRACE},
            })
        return trace, runs

    def test_matching_trace_passes(self):
        from providers.agentcore import validate
        trace, runs = self.runs()
        self.assertEqual(validate.compare_trace(trace, runs, 750, {}), [])

    def test_wrong_kind_missing_span_and_tokens_are_reported(self):
        from providers.agentcore import validate
        trace, runs = self.runs()
        next(r for r in runs if r["name"] == "chat model-x")["run_type"] = "llm"
        runs = [r for r in runs if r["name"] != "lookup_order"]
        problems = validate.compare_trace(trace, runs, 1500, {})
        self.assertTrue(any("llm run in LangSmith, expected chain" in p for p in problems))
        self.assertTrue(any("have no run: 00000000000000a5" in p for p in problems))
        self.assertTrue(any("trace tokens 1500" in p for p in problems))
        self.assertTrue(any("trace tokens None" in p for p in validate.compare_trace(trace, runs, None, {})))


class SourceWindowTest(unittest.TestCase):
    def window(self, start=None, end=None, hours=24):
        with mock.patch.multiple(traces, AGENTCORE_START_TIME=start, AGENTCORE_END_TIME=end, AGENTCORE_LOOKBACK_HOURS=hours):
            return traces.source_window(NOW)

    def test_lookback_ends_now(self):
        start, end, _ = self.window(hours=6)
        self.assertEqual((start, end), (int(NOW.timestamp()) - 6 * 3600, int(NOW.timestamp())))

    def test_fixed_window(self):
        start, end, _ = self.window("2026-12-13T08:00:00Z", "2026-12-13T09:30:00+00:00")
        self.assertEqual(end - start, 5400)
        self.assertEqual(start, int(dt.datetime(2026, 12, 13, 8, tzinfo=dt.timezone.utc).timestamp()))

    def test_end_time_with_lookback(self):
        start, end, _ = self.window(end="2026-12-13T09:00:00", hours=2)
        self.assertEqual(end - start, 7200)

    def test_empty_window_is_rejected(self):
        with self.assertRaises(ValueError):
            self.window("2026-12-13T10:00:00Z", "2026-12-13T09:00:00Z")
