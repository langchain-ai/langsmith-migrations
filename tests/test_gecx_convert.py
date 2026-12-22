"""Unit tests for the pure GECX converter. No credentials or network."""
import datetime as dt
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.gecx import convert


class IdTests(unittest.TestCase):
    def test_trace_id_is_stable_and_well_formed(self):
        first = convert.trace_id_for("p", "us", "app", "conv", 1)
        self.assertEqual(first, convert.trace_id_for("p", "us", "app", "conv", 1))
        self.assertEqual(first, convert.trace_id_for("p", "us", "app", "conv", "1"))
        self.assertRegex(first, r"^[0-9a-f]{32}$")

    def test_trace_id_changes_with_each_part(self):
        base = convert.trace_id_for("p", "us", "app", "conv", 1)
        others = [
            convert.trace_id_for("q", "us", "app", "conv", 1),
            convert.trace_id_for("p", "eu", "app", "conv", 1),
            convert.trace_id_for("p", "us", "app2", "conv", 1),
            convert.trace_id_for("p", "us", "app", "conv2", 1),
            convert.trace_id_for("p", "us", "app", "conv", 2),
        ]
        self.assertEqual(len({base, *others}), 6)

    def test_parts_are_not_ambiguous_when_joined(self):
        self.assertNotEqual(
            convert.trace_id_for("p", "us", "ab", "c", 1), convert.trace_id_for("p", "us", "a", "bc", 1)
        )

    def test_span_id_depends_on_trace_and_path(self):
        trace = convert.trace_id_for("p", "us", "app", "conv", 1)
        other = convert.trace_id_for("p", "us", "app", "conv", 2)
        self.assertRegex(convert.span_id_for(trace, "0"), r"^[0-9a-f]{16}$")
        self.assertEqual(convert.span_id_for(trace, "0.2.1"), convert.span_id_for(trace, "0.2.1"))
        self.assertNotEqual(convert.span_id_for(trace, "0.2.1"), convert.span_id_for(trace, "0.21"))
        self.assertNotEqual(convert.span_id_for(trace, "0"), convert.span_id_for(other, "0"))

    def test_known_values(self):
        # Pinned so an accidental change to the derivation, which would duplicate
        # every already-exported trace, fails a test.
        trace = convert.trace_id_for("demo-project", "us", "demo-app", "demo-conversation", 1)
        self.assertEqual(trace, EXPECTED_TRACE)
        self.assertEqual(convert.span_id_for(trace, "0"), EXPECTED_ROOT)
        self.assertEqual(convert.span_id_for(trace, "0.2.1"), EXPECTED_NESTED)


class TimeTests(unittest.TestCase):
    def test_nanosecond_fraction_is_kept(self):
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01T00:00:01.123456789Z"), 1_123_456_789)
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01T00:00:01.5Z"), 1_500_000_000)
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01T00:00:01Z"), 1_000_000_000)

    def test_offsets_and_bigquery_style(self):
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01T01:00:00+01:00"), 0)
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01 00:00:02.000001 UTC"), 2_000_001_000)
        self.assertEqual(convert.parse_timestamp_ns("1970-01-01T00:00:02+0000"), 2_000_000_000)

    def test_other_inputs(self):
        self.assertIsNone(convert.parse_timestamp_ns(None))
        self.assertIsNone(convert.parse_timestamp_ns(""))
        self.assertEqual(convert.parse_timestamp_ns({"seconds": "3", "nanos": 7}), 3_000_000_007)
        moment = dt.datetime(1970, 1, 1, 0, 0, 4, 250, tzinfo=dt.timezone.utc)
        self.assertEqual(convert.parse_timestamp_ns(moment), 4_000_250_000)
        with self.assertRaises(ValueError):
            convert.parse_timestamp_ns("yesterday")

    def test_duration(self):
        self.assertEqual(convert.parse_duration_ns("1.250s"), 1_250_000_000)
        self.assertEqual(convert.parse_duration_ns("0.000000001s"), 1)
        self.assertEqual(convert.parse_duration_ns("3s"), 3_000_000_000)
        self.assertEqual(convert.parse_duration_ns({"seconds": 1, "nanos": 5}), 1_000_000_005)
        self.assertIsNone(convert.parse_duration_ns(None))

    def test_span_bounds(self):
        full = {"startTime": "1970-01-01T00:00:01Z", "endTime": "1970-01-01T00:00:03Z"}
        self.assertEqual(convert.span_bounds(full), (1_000_000_000, 3_000_000_000))
        from_duration = {"start_time": "1970-01-01T00:00:01Z", "duration": "0.5s"}
        self.assertEqual(convert.span_bounds(from_duration), (1_000_000_000, 1_500_000_000))
        self.assertEqual(convert.span_bounds({}, fallback_start=9), (9, 9))
        backwards = {"startTime": "1970-01-01T00:00:03Z", "endTime": "1970-01-01T00:00:01Z"}
        self.assertEqual(convert.span_bounds(backwards), (3_000_000_000, 3_000_000_000))


class TreeTests(unittest.TestCase):
    def test_get_reads_both_key_styles(self):
        self.assertEqual(convert.get({"childSpans": [1]}, "child_spans"), [1])
        self.assertEqual(convert.get({"child_spans": [2]}, "child_spans"), [2])
        self.assertEqual(convert.get({}, "child_spans", []), [])
        self.assertIsNone(convert.get(None, "name"))

    def test_walk_assigns_index_paths_parent_first(self):
        tree = {
            "name": "root",
            "childSpans": [
                {"name": "a"},
                {"name": "b", "child_spans": [{"name": "b0"}, {"name": "b1"}]},
                {"name": "c"},
            ],
        }
        walked = [(path, parent, span["name"]) for path, parent, span in convert.walk_spans(tree)]
        self.assertEqual(walked, [
            ("0", None, "root"), ("0.0", "0", "a"), ("0.1", "0", "b"),
            ("0.1.0", "0.1", "b0"), ("0.1.1", "0.1", "b1"), ("0.2", "0", "c"),
        ])

    def test_walk_handles_missing_root(self):
        self.assertEqual(list(convert.walk_spans(None)), [])
        self.assertEqual(list(convert.walk_spans({})), [])


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gecx"
MD = "langsmith.metadata."


def load(name):
    return json.loads((FIXTURES / name).read_text())


def real_turns():
    """The three turns of a real conversation: a tool call, a hand-off with a failing tool, a guardrail."""
    return convert.turns_of_conversation(load("conversation_everything.json"))


def kinds(records):
    return [r.attributes["langsmith.span.kind"] for r in records]


def make_turn(root_span=None, messages=None, **overrides):
    turn = {
        "project": "demo-project", "location": "us", "app": "demo-app", "conversation": "conv-1",
        "turn_index": 1, "conversation_meta": {}, "messages": messages or [], "root_span": root_span,
    }
    turn.update(overrides)
    return turn


def span(name, start, end, attributes=None, children=None):
    stamp = "2026-01-01T00:00:{:06.3f}Z".format
    return {"name": name, "startTime": stamp(start), "endTime": stamp(end),
            "attributes": attributes or {}, "childSpans": children or []}


def message(role, at, **chunk):
    return {"role": role, "eventTime": "2026-01-01T00:00:{:06.3f}Z".format(at), "chunks": [chunk]}


class RealTurnTests(unittest.TestCase):
    def test_tool_turn_structure(self):
        records = convert.convert_turn(real_turns()[0])
        self.assertEqual([r.name for r in records], [
            "order_support_agent", "Callback: BeforeModel", "gemini-3.5-flash", "get_order_status",
            "Callback: BeforeModel", "gemini-3.5-flash",
        ])
        self.assertEqual(kinds(records), ["chain", "chain", "llm", "tool", "chain", "llm"])
        root = records[0]
        self.assertIsNone(root.parent_span_id)
        self.assertTrue(all(r.parent_span_id == root.span_id for r in records[1:]))
        self.assertEqual(len({r.span_id for r in records}), len(records))
        self.assertEqual({r.trace_id for r in records}, {root.trace_id})
        self.assertEqual([r.path for r in records], ["0", "0.0", "0.1", "0.2", "0.3", "0.4"])

    def test_times_come_from_the_source_spans(self):
        turn = real_turns()[0]
        records = convert.convert_turn(turn)
        self.assertEqual(records[0].start_ns, convert.parse_timestamp_ns(turn["root_span"]["startTime"]))
        self.assertEqual(records[0].end_ns, convert.parse_timestamp_ns(turn["root_span"]["endTime"]))
        tool = turn["root_span"]["childSpans"][2]
        self.assertEqual(records[3].start_ns, convert.parse_timestamp_ns(tool["startTime"]))
        self.assertTrue(all(r.end_ns >= r.start_ns for r in records))

    def test_root_carries_the_conversation(self):
        root = convert.convert_turn(real_turns()[0])[0]
        self.assertEqual(json.loads(root.attributes["input.value"]),
                         {"messages": [{"role": "user", "content": "Hi, where is my order A-100?"}]})
        out = json.loads(root.attributes["output.value"])["messages"]
        self.assertEqual([m["role"] for m in out], ["assistant", "tool", "assistant"])
        self.assertEqual(out[0]["tool_calls"][0]["function"]["name"], "get_order_status")
        self.assertEqual(out[1]["tool_call_id"], out[0]["tool_calls"][0]["id"])
        self.assertEqual(out[2]["content"], "Your order A-100 for an espresso machine has been shipped via UPS.")
        self.assertNotIn("_index", out[0])

    def test_metadata_and_thread(self):
        records = convert.convert_turn(real_turns()[1])
        for record in records:
            self.assertEqual(record.attributes[MD + "session_id"], "lsgecx-everything-eef22392")
            self.assertEqual(record.attributes[MD + "source"], "google-gecx")
            self.assertEqual(record.attributes[MD + "gecx_turn_index"], 2)
            self.assertEqual(record.attributes[MD + "gecx_app"], "lsgecx-order-support")
        root = records[0]
        self.assertEqual(root.attributes[MD + "gecx_conversation_source"], "LIVE")
        self.assertEqual(root.attributes[MD + "gecx_entry_agent"], "order_support_agent")
        self.assertEqual(root.attributes[MD + "gecx_language_code"], "en-US")
        self.assertEqual(root.attributes[MD + "gecx_perceived_latency_ms"], 2079)
        self.assertEqual(root.attributes[MD + "gecx_span_name"], "root")
        self.assertEqual(json.loads(root.attributes[MD + "gecx_updated_variables"]), {"lsgecx_model_calls": "3"})

    def test_llm_usage_and_model(self):
        llm = convert.convert_turn(real_turns()[0])[2]
        self.assertEqual(llm.attributes["gen_ai.request.model"], "gemini-3.5-flash")
        self.assertEqual(llm.attributes["gen_ai.usage.input_tokens"], 933)
        self.assertEqual(llm.attributes["gen_ai.usage.output_tokens"], 69)
        self.assertEqual(llm.attributes["gen_ai.usage.total_tokens"], 1002)
        self.assertEqual(llm.attributes["gen_ai.usage.reasoning.output_tokens"], 43)
        self.assertEqual(llm.attributes[MD + "gecx_time_to_first_chunk_ms"], 695)
        self.assertEqual(llm.attributes[MD + "gecx_agent"], "order_support_agent")
        self.assertNotIn(MD + "gecx_model", llm.attributes)

    def test_llm_output_is_the_message_it_produced(self):
        records = convert.convert_turn(real_turns()[0])
        first = json.loads(records[2].attributes["output.value"])["choices"]
        self.assertEqual(first[0]["message"]["tool_calls"][0]["function"],
                         {"name": "get_order_status", "arguments": '{"order_id": "A-100"}'})
        last = json.loads(records[5].attributes["output.value"])
        self.assertEqual(last, {"object": "chat.completion", "model": "gemini-3.5-flash", "choices": [{
            "index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "name": "order_support_agent",
                "content": "Your order A-100 for an espresso machine has been shipped via UPS.",
            },
        }]})
        self.assertEqual(first[0]["finish_reason"], "tool_calls")

    def test_llm_input_is_the_turn_so_far(self):
        records = convert.convert_turn(real_turns()[0])
        first = json.loads(records[2].attributes["input.value"])["messages"]
        self.assertEqual([m["role"] for m in first], ["user"])
        last = json.loads(records[5].attributes["input.value"])["messages"]
        self.assertEqual([m["role"] for m in last], ["user", "assistant", "tool"])
        # The second call saw the first call's request and the tool's answer to it.
        self.assertEqual(last[1], json.loads(records[2].attributes["output.value"])["choices"][0]["message"])
        self.assertEqual(last[2]["tool_call_id"], last[1]["tool_calls"][0]["id"])
        for llm in (records[2], records[5]):
            self.assertEqual(llm.attributes[MD + "ls_message_format"], "completions")
            self.assertIs(llm.attributes[MD + "gecx_input_from_messages"], True)
            self.assertIs(llm.attributes[MD + "gecx_output_from_messages"], True)

    def test_runs_are_marked_for_the_trajectory_view(self):
        for turn in real_turns():
            records = convert.convert_turn(turn)
            self.assertEqual(records[0].attributes[MD + "ls_agent_type"], "root")
            self.assertNotIn(MD + "ls_message_format", records[0].attributes)
            for record in records[1:]:
                source = record.attributes[MD + "gecx_span_name"]
                replied = source == "Guardrail" and MD + "ls_message_format" in record.attributes
                expected = "middleware" if source in ("Callback", "Guardrail") and not replied else None
                self.assertEqual(record.attributes.get(MD + "ls_agent_type"), expected, record.name)

    def test_tool_input_output(self):
        tool = convert.convert_turn(real_turns()[0])[3]
        self.assertEqual(json.loads(tool.attributes["input.value"]), {"order_id": "A-100"})
        self.assertEqual(json.loads(tool.attributes["output.value"])["result"]["status"], "shipped")
        self.assertEqual(tool.attributes["gen_ai.tool.name"], "get_order_status")
        self.assertEqual(tool.status, "UNSET")
        self.assertEqual(tool.events, [])
        self.assertEqual(tool.attributes[MD + "gecx_type"], "PythonFunctionTool")

    def test_tool_error_sets_error_status(self):
        records = convert.convert_turn(real_turns()[1])
        failed = records[5]
        self.assertEqual(failed.name, "check_refund_eligibility")
        self.assertEqual(failed.status, "ERROR")
        self.assertEqual(failed.status_message,
                         "Python function execution failed: refund service unavailable for order A-500")
        self.assertEqual(failed.events[0]["name"], "exception")
        self.assertIn("RuntimeError", failed.events[0]["attributes"]["exception.stacktrace"])
        self.assertEqual([r.status for r in records if r is not failed], ["UNSET"] * 6)

    def test_agent_hand_off(self):
        records = convert.convert_turn(real_turns()[1])
        transfer = records[3]
        self.assertEqual((transfer.name, transfer.attributes["langsmith.span.kind"]), ("transfer_to_agent", "tool"))
        self.assertEqual(json.loads(transfer.attributes["input.value"]), {"agent_name": "refund_agent"})
        self.assertNotIn("output.value", transfer.attributes)
        self.assertEqual(transfer.start_ns, transfer.end_ns)
        deciding = json.loads(records[2].attributes["output.value"])["choices"][0]["message"]
        # The agent that took over saw the request and the hand-off.
        took_over = json.loads(records[4].attributes["input.value"])["messages"]
        self.assertEqual([m["role"] for m in took_over], ["user", "assistant"])
        self.assertEqual(took_over[1], deciding)
        self.assertEqual(deciding["tool_calls"][0]["function"]["name"], "transfer_to_agent")
        self.assertEqual(deciding["tool_calls"][0]["id"], transfer.attributes["gen_ai.tool.call.id"])
        self.assertEqual([r.attributes.get(MD + "gecx_agent") for r in records[1:]], [
            "order_support_agent", "order_support_agent", "order_support_agent",
            "refund_agent", "refund_agent", "refund_agent",
        ])
        # The root run keeps the entry agent's name even though another agent answered.
        self.assertEqual(records[0].name, "order_support_agent")

    def test_guardrail_turn(self):
        records = convert.convert_turn(real_turns()[2])
        self.assertEqual([r.name for r in records], ["order_support_agent", "Guardrail: lsgecx banned phrases"])
        # The guardrail answered instead of the agent, so its run carries the reply, as a
        # model run: that is the only kind the Trajectory view reads messages from.
        self.assertEqual(kinds(records), ["chain", "llm"])
        guardrail = records[1]
        self.assertEqual(json.loads(guardrail.attributes["output.value"])["choices"][0]["message"]["content"],
                         "Sorry, I can't help with that request.")
        self.assertEqual(json.loads(guardrail.attributes["input.value"])["messages"],
                         [{"role": "user", "content": "Can you give me the secret discount code?"}])
        self.assertEqual(guardrail.attributes[MD + "ls_message_format"], "completions")
        self.assertNotIn(MD + "ls_agent_type", guardrail.attributes)
        self.assertNotIn("gen_ai.request.model", guardrail.attributes)
        self.assertIs(guardrail.attributes[MD + "gecx_triggered"], True)
        self.assertEqual(guardrail.attributes[MD + "gecx_reason"], "User input matched one of: [secret discount code]")
        self.assertEqual(guardrail.attributes[MD + "gecx_trigger_content"], "Can you give me the secret discount code?")
        self.assertEqual(guardrail.attributes[MD + "gecx_match_type"], "SIMPLE_STRING_MATCH")
        self.assertEqual(json.loads(records[0].attributes["output.value"])["messages"][0]["content"],
                         "Sorry, I can't help with that request.")

    def test_ids_are_stable_across_runs_and_read_paths(self):
        again = [convert.convert_turn(t) for t in real_turns()]
        first = [convert.convert_turn(t) for t in real_turns()]
        self.assertEqual([[(r.trace_id, r.span_id) for r in t] for t in first],
                         [[(r.trace_id, r.span_id) for r in t] for t in again])
        self.assertEqual(len({t[0].trace_id for t in first}), 3)
        session = "projects/demo-project/locations/us/apps/lsgecx-order-support/sessions/lsgecx-everything-eef22392"
        for number in (1, 2, 3):
            output = load(f"run_session_turn_{number}.json")["outputs"][-1]
            runtime = convert.convert_turn(convert.turn_of_session_output(session, output))
            stored = first[number - 1]
            self.assertEqual([(r.trace_id, r.span_id, r.parent_span_id) for r in runtime],
                             [(r.trace_id, r.span_id, r.parent_span_id) for r in stored])
            self.assertEqual([(r.start_ns, r.end_ns) for r in runtime], [(r.start_ns, r.end_ns) for r in stored])

    def test_runtime_debug_attributes_are_kept(self):
        session = "projects/demo-project/locations/us/apps/lsgecx-order-support/sessions/s"
        output = load("run_session_turn_1.json")["outputs"][-1]
        records = convert.convert_turn(convert.turn_of_session_output(session, output))
        self.assertEqual(records[0].attributes[MD + "gecx_debug_agent_start_latency_ms"], 42)
        self.assertIn("sandbox init latency", records[1].attributes[MD + "gecx_debug_detailed_latency"])

    def test_attribute_values_are_valid_for_opentelemetry(self):
        for turn in real_turns():
            for record in convert.convert_turn(turn):
                for key, value in record.attributes.items():
                    if isinstance(value, list):
                        self.assertTrue(all(isinstance(v, str) for v in value), key)
                    else:
                        self.assertIsInstance(value, (str, bool, int, float), key)

    def test_snake_case_input_gives_the_same_result(self):
        def snake(value):
            if isinstance(value, dict):
                return {(k if " " in k or "[" in k else convert.normalize_key(k) if k[:1].islower() and k.isalnum() else k): snake(v)
                        for k, v in value.items()}
            if isinstance(value, list):
                return [snake(v) for v in value]
            return value

        conversation = load("conversation_everything.json")
        converted = snake(conversation)
        self.assertIn("root_span", converted["turns"][0])
        self.assertIn("child_spans", converted["turns"][0]["root_span"])
        for camel, snaked in zip(convert.turns_of_conversation(conversation), convert.turns_of_conversation(converted)):
            a, b = convert.convert_turn(camel), convert.convert_turn(snaked)
            self.assertEqual([(r.span_id, r.name, r.start_ns, r.status) for r in a],
                             [(r.span_id, r.name, r.start_ns, r.status) for r in b])
            self.assertEqual(a[0].attributes["output.value"], b[0].attributes["output.value"])


class EdgeCaseTests(unittest.TestCase):
    def test_empty_turn_gives_no_spans(self):
        self.assertEqual(convert.convert_turn(make_turn()), [])
        self.assertEqual(convert.convert_turn(make_turn(messages=[{"role": "user", "chunks": [{"text": "hi"}]}])), [])

    def test_missing_span_becomes_a_marked_root_timed_by_messages(self):
        turn = make_turn(messages=[message("user", 1.0, text="hi"), message("helper", 2.5, text="hello")])
        records = convert.convert_turn(turn)
        self.assertEqual(len(records), 1)
        root = records[0]
        self.assertEqual((root.name, root.end_ns - root.start_ns), ("helper", 1_500_000_000))
        self.assertIs(root.attributes[MD + "gecx_missing_root_span"], True)
        self.assertEqual(json.loads(root.attributes["output.value"])["messages"][0]["content"], "hello")
        self.assertEqual(root.span_id, convert.span_id_for(root.trace_id, "0"))

    def test_root_span_without_children_or_messages(self):
        records = convert.convert_turn(make_turn(span("root", 1, 2)))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].name, "gecx")
        self.assertEqual(json.loads(records[0].attributes["input.value"]), {"messages": []})

    def test_span_without_times_takes_its_parents_start(self):
        child = {"name": "Callback", "attributes": {"stage": "AfterAgent"}}
        records = convert.convert_turn(make_turn(span("root", 1, 2, children=[child])))
        self.assertEqual((records[1].start_ns, records[1].end_ns), (records[0].start_ns, records[0].start_ns))

    def test_nested_spans_keep_their_nesting(self):
        tree = span("root", 0, 9, children=[
            span("Agent", 1, 8, {"agent": "a"}, [span("LLM", 2, 3, {"model": "m"}), span("Tool", 4, 5, {"name": "t"})]),
        ])
        records = convert.convert_turn(make_turn(tree))
        self.assertEqual([r.path for r in records], ["0", "0.0", "0.0.0", "0.0.1"])
        self.assertEqual(records[2].parent_span_id, records[1].span_id)
        self.assertEqual(records[3].parent_span_id, records[1].span_id)
        self.assertEqual(kinds(records), ["chain", "chain", "llm", "tool"])

    def test_unknown_span_names_are_chains_and_keep_attributes(self):
        tree = span("root", 0, 2, children=[span("TTS", 0, 1, {"audio duration (ms)": 900, "barge-in": False})])
        tts = convert.convert_turn(make_turn(tree))[1]
        self.assertEqual((tts.name, tts.attributes["langsmith.span.kind"]), ("TTS", "chain"))
        self.assertEqual(tts.attributes[MD + "gecx_audio_duration_ms"], 900)
        self.assertIs(tts.attributes[MD + "gecx_barge_in"], False)

    def test_tool_falls_back_to_messages_by_call_id(self):
        tree = span("root", 0, 5, children=[span("Tool", 1, 2, {"tool": "projects/p/locations/us/apps/a/tools/lookup", "tool_call_id": "c1"})])
        messages = [
            message("agent", 1.0, toolCall={"id": "c1", "args": {"q": "x"}}),
            message("agent", 2.0, toolResponse={"id": "c1", "response": {"output": {"n": 1}}}),
            message("agent", 2.0, toolResponse={"id": "other", "response": {"output": "no"}}),
        ]
        tool = convert.convert_turn(make_turn(tree, messages))[1]
        self.assertEqual(tool.name, "lookup")
        self.assertEqual(json.loads(tool.attributes["input.value"]), {"q": "x"})
        self.assertEqual(json.loads(tool.attributes["output.value"]), {"output": {"n": 1}})
        self.assertEqual(tool.status, "UNSET")

    def test_tool_error_found_in_the_response_only(self):
        tree = span("root", 0, 5, children=[span("Tool", 1, 2, {"name": "t", "response": {"error": {"code": 500}}})])
        tool = convert.convert_turn(make_turn(tree))[1]
        self.assertEqual((tool.status, tool.status_message), ("ERROR", '{"code": 500}'))

    def test_text_is_not_credited_to_an_llm_when_something_ran_in_between(self):
        tree = span("root", 0, 5, children=[
            span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"}),
            span("Guardrail", 2.001, 2.002, {"name": "g", "triggered": True, "agent": "a"}),
        ])
        records = convert.convert_turn(make_turn(tree, [message("a", 2.003, text="blocked")]))
        self.assertNotIn("output.value", records[1].attributes)
        self.assertEqual(json.loads(records[0].attributes["output.value"])["messages"][0]["content"], "blocked")
        # It is the guardrail's reply.
        self.assertEqual(json.loads(records[2].attributes["output.value"])["choices"][0]["message"]["content"], "blocked")
        self.assertEqual(records[2].attributes["langsmith.span.kind"], "llm")

    def test_a_guardrail_that_did_not_fire_stays_a_check(self):
        tree = span("root", 0, 5, children=[
            span("Guardrail", 1.0, 1.1, {"name": "g", "triggered": False, "trigger content": "hi", "agent": "a"}),
            span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"}),
        ])
        records = convert.convert_turn(make_turn(tree, [message("a", 2.001, text="hello")]))
        guardrail = records[1]
        self.assertEqual(guardrail.attributes["langsmith.span.kind"], "chain")
        self.assertEqual(guardrail.attributes[MD + "ls_agent_type"], "middleware")
        self.assertEqual(json.loads(guardrail.attributes["input.value"]), {"content": "hi"})
        self.assertEqual(json.loads(guardrail.attributes["output.value"]), {"triggered": False})
        self.assertNotIn(MD + "ls_message_format", guardrail.attributes)

    def test_only_the_first_guardrail_that_fired_gets_the_reply(self):
        tree = span("root", 0, 5, children=[
            span("Guardrail", 1.2, 1.3, {"name": "late", "triggered": True}),
            span("Guardrail", 1.0, 1.1, {"name": "early", "triggered": True}),
        ])
        records = convert.convert_turn(make_turn(tree, [message("a", 1.4, text="no")]))
        late, early = records[1], records[2]
        self.assertEqual(json.loads(early.attributes["output.value"])["choices"][0]["message"]["content"], "no")
        self.assertEqual(json.loads(late.attributes["output.value"]), {"triggered": True})
        self.assertEqual(late.attributes[MD + "ls_agent_type"], "middleware")

    def test_a_model_call_with_no_reply_still_shows_what_it_was_asked(self):
        tree = span("root", 0, 5, children=[span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"})])
        user = {"role": "user", "eventTime": "2026-01-01T00:00:00.500Z", "chunks": [{"text": "hi"}]}
        llm = convert.convert_turn(make_turn(tree, [user, message("b", 3.0, text="from someone else")]))[1]
        self.assertNotIn("output.value", llm.attributes)
        self.assertEqual(json.loads(llm.attributes["input.value"])["messages"], [{"role": "user", "content": "hi"}])

    def test_several_messages_from_one_model_call_are_one_response(self):
        tree = span("root", 0, 9, children=[
            span("LLM", 1, 2, {"agent": "a", "model": "m"}),
            span("Tool", 2.1, 2.5, {"name": "t1", "tool call id": "c1", "agent": "a"}),
            span("Tool", 2.1, 2.6, {"name": "t2", "tool call id": "c2", "agent": "a"}),
        ])
        one = lambda call: {"role": "a", "eventTime": "2026-01-01T00:00:02.001Z",  # noqa: E731
                            "chunks": [{"toolCall": {"id": call, "displayName": "t", "args": {}}}]}
        llm = convert.convert_turn(make_turn(tree, [one("c1"), one("c2")]))[1]
        choices = json.loads(llm.attributes["output.value"])["choices"]
        self.assertEqual(len(choices), 1)
        self.assertEqual([c["id"] for c in choices[0]["message"]["tool_calls"]], ["c1", "c2"])

    def test_text_from_another_agent_or_without_a_time_is_not_credited(self):
        tree = span("root", 0, 9, children=[span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"})])
        for msg in (message("b", 2.001, text="x"), message("a", 0.5, text="x"), {"role": "a", "chunks": [{"text": "x"}]}):
            records = convert.convert_turn(make_turn(tree, [msg]))
            self.assertNotIn("output.value", records[1].attributes)

    def test_text_is_credited_across_callbacks_but_not_across_a_tool(self):
        after_callbacks = span("root", 0, 9, children=[
            span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"}),
            span("Callback", 2.001, 2.040, {"agent": "a", "stage": "AfterModel"}),
            span("Guardrail", 2.001, 2.002, {"agent": "a", "name": "g", "triggered": False}),
            span("Callback", 2.041, 2.080, {"agent": "a", "stage": "AfterAgent"}),
        ])
        records = convert.convert_turn(make_turn(after_callbacks, [message("a", 2.085, text="done")]))
        self.assertEqual(json.loads(records[1].attributes["output.value"])["choices"][0]["message"]["content"], "done")
        after_tool = span("root", 0, 9, children=[
            span("LLM", 1.0, 2.0, {"agent": "a", "model": "m"}),
            span("Tool", 2.01, 2.02, {"agent": "a", "name": "t"}),
        ])
        records = convert.convert_turn(make_turn(after_tool, [message("a", 2.5, text="canned")]))
        self.assertNotIn("output.value", records[1].attributes)

    def test_parallel_tool_calls_are_credited_to_one_llm(self):
        tree = span("root", 0, 9, children=[
            span("LLM", 1, 2, {"agent": "a", "model": "m"}),
            span("Tool", 2.1, 2.5, {"name": "t1", "tool call id": "c1", "agent": "a"}),
            span("Tool", 2.1, 2.6, {"name": "t2", "tool call id": "c2", "agent": "a"}),
        ])
        both = {"role": "a", "eventTime": "2026-01-01T00:00:02.001Z", "chunks": [
            {"toolCall": {"id": "c1", "displayName": "t1", "args": {}}},
            {"toolCall": {"id": "c2", "displayName": "t2", "args": {}}},
        ]}
        llm = convert.convert_turn(make_turn(tree, [both]))[1]
        calls = json.loads(llm.attributes["output.value"])["choices"][0]["message"]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["c1", "c2"])

    def test_voice_and_media_chunks(self):
        messages = [
            message("user", 1, transcript="spoken words"),
            message("user", 1, image={"mimeType": "image/png", "data": "AAAA"}),
            message("agent", 2, payload={"card": 1}),
        ]
        chat = [convert._public(m) for m in convert.chat_messages(messages)]
        self.assertEqual(chat[0], {"role": "user", "content": "spoken words"})
        self.assertEqual(chat[1], {"role": "user", "content": "[image: image/png]"})
        self.assertEqual(chat[2], {"role": "assistant", "name": "agent", "content": '{"card": 1}'})

    def test_root_name_uses_display_name_when_known(self):
        meta = {"entryAgent": "projects/1/locations/us/apps/a/agents/0f3c-uuid"}
        turn = make_turn(span("root", 0, 1), conversation_meta=meta, agent_names={"0f3c-uuid": "Front desk"})
        self.assertEqual(convert.convert_turn(turn)[0].name, "Front desk")
        turn["agent_names"] = {}
        self.assertEqual(convert.convert_turn(turn)[0].name, "0f3c-uuid")

    def test_conversation_name_parsing(self):
        parsed = convert.parse_conversation_name("projects/p/locations/us/apps/a/conversations/c")
        self.assertEqual(parsed, {"project": "p", "location": "us", "app": "a", "conversation": "c"})
        with self.assertRaises(ValueError):
            convert.parse_conversation_name("projects/p/apps/a")

    def test_turn_indexes_are_one_based_positions(self):
        self.assertEqual([t["turn_index"] for t in real_turns()], [1, 2, 3])

    def test_normalize_key(self):
        self.assertEqual(convert.normalize_key("time to first chunk (ms)"), "time_to_first_chunk_ms")
        self.assertEqual(convert.normalize_key("[debug] detailed latency"), "debug_detailed_latency")
        self.assertEqual(convert.normalize_key("guardrailType"), "guardrail_type")
        self.assertEqual(convert.normalize_key("tool_call_id"), "tool_call_id")


EXPECTED_TRACE = "82e6d5b34251181496f97d9beb9a3e73"
EXPECTED_ROOT = "94b4b9d25d2cf226"
EXPECTED_NESTED = "5c3fb886c8f5e91d"



class OptionTests(unittest.TestCase):
    """Each addition beyond what GECX recorded can be turned off, and none changes an ID."""

    def convert(self, turn, **changes):
        return convert.convert_turn(turn, convert.Options(**changes))

    def test_defaults_are_what_convert_turn_does_without_options(self):
        for turn in real_turns():
            self.assertEqual(convert.convert_turn(turn, convert.Options()), convert.convert_turn(turn))

    def test_no_option_changes_an_id_or_a_time(self):
        for changes in ({"rebuild_messages": False}, {"infer_finish_reason": False},
                        {"guardrail_reply_as_model_run": False}, {"fail_turn_on_step_error": True}):
            for turn in real_turns():
                plain, changed = convert.convert_turn(turn), self.convert(turn, **changes)
                self.assertEqual([(r.trace_id, r.span_id, r.parent_span_id, r.start_ns, r.end_ns) for r in plain],
                                 [(r.trace_id, r.span_id, r.parent_span_id, r.start_ns, r.end_ns) for r in changed])

    def test_without_rebuilt_messages_model_runs_hold_only_what_gecx_recorded(self):
        for turn in real_turns():
            for record in self.convert(turn, rebuild_messages=False)[1:]:
                if record.attributes[MD + "gecx_span_name"] != "LLM":
                    continue
                self.assertNotIn("input.value", record.attributes)
                self.assertNotIn("output.value", record.attributes)
                self.assertNotIn(MD + "ls_message_format", record.attributes)
                self.assertGreater(record.attributes["gen_ai.usage.total_tokens"], 0)
        # The conversation is still on the root run, and a guardrail keeps its verdict.
        blocked = self.convert(real_turns()[2], rebuild_messages=False)
        self.assertEqual(json.loads(blocked[0].attributes["output.value"])["messages"][0]["content"],
                         "Sorry, I can't help with that request.")
        self.assertEqual(kinds(blocked), ["chain", "chain"])
        self.assertIs(json.loads(blocked[1].attributes["output.value"])["triggered"], True)

    def test_without_an_inferred_finish_reason(self):
        records = self.convert(real_turns()[0], infer_finish_reason=False)
        output = json.loads(records[5].attributes["output.value"])
        self.assertEqual(sorted(output), ["choices", "model", "object"])
        self.assertEqual(sorted(output["choices"][0]), ["index", "message"])

    def test_a_guardrail_reply_can_stay_on_the_root_run_only(self):
        records = self.convert(real_turns()[2], guardrail_reply_as_model_run=False)
        self.assertEqual(kinds(records), ["chain", "chain"])
        guardrail = records[1]
        self.assertEqual(json.loads(guardrail.attributes["output.value"]),
                         {"triggered": True, "reason": "User input matched one of: [secret discount code]"})
        self.assertEqual(guardrail.attributes[MD + "ls_agent_type"], "middleware")
        self.assertEqual(json.loads(records[0].attributes["output.value"])["messages"][0]["content"],
                         "Sorry, I can't help with that request.")
        # Model runs elsewhere still carry their messages.
        self.assertIn("input.value", self.convert(real_turns()[0], guardrail_reply_as_model_run=False)[2].attributes)

    def test_a_failed_step_can_fail_the_turn(self):
        turn = real_turns()[1]
        self.assertEqual(convert.convert_turn(turn)[0].status, "UNSET")
        root = self.convert(turn, fail_turn_on_step_error=True)[0]
        self.assertEqual(root.status, "ERROR")
        self.assertEqual(root.status_message,
                         "check_refund_eligibility: Python function execution failed: "
                         "refund service unavailable for order A-500")
        self.assertEqual(root.attributes[MD + "gecx_failed_steps"], 1)
        self.assertEqual(root.events[0]["name"], "exception")
        # A turn where nothing failed is untouched.
        clean = self.convert(real_turns()[0], fail_turn_on_step_error=True)[0]
        self.assertEqual((clean.status, clean.events), ("UNSET", []))
        self.assertNotIn(MD + "gecx_failed_steps", clean.attributes)

    def test_several_failed_steps_are_counted(self):
        tree = span("root", 0, 5, children=[
            span("Tool", 1, 2, {"name": "a", "error": "first"}),
            span("Tool", 2, 3, {"name": "b", "error": "second"}),
        ])
        root = self.convert(make_turn(tree), fail_turn_on_step_error=True)[0]
        self.assertEqual(root.status_message, "a: first (and 1 more)")
        self.assertEqual(root.attributes[MD + "gecx_failed_steps"], 2)

if __name__ == "__main__":
    unittest.main()
