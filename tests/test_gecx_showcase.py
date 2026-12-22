"""Tests on real conversations that exercise every record type the test app produces.

The fixture holds GetConversation responses recorded from the e2e test app: a client-side
tool, a failing callback, OpenAPI toolset calls, model-backed guardrails, a deployment,
text streaming, a tool timeout, an ended session, a session variable, an agent used as a
tool (with the conversation GECX keeps for it) and a request that failed outright.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.gecx import convert, sender, validate

SHOWCASE = json.loads((Path(__file__).resolve().parent / "fixtures" / "gecx" / "showcase_conversations.json").read_text())
MD = "langsmith.metadata."


def converted(key, turn=1):
    return convert.convert_turn(convert.turns_of_conversation(SHOWCASE[key])[turn - 1])


def by_source(records, source):
    return [r for r in records if r.attributes[MD + "gecx_span_name"] == source]


def kind(record):
    return record.attributes["langsmith.span.kind"]


def output(record):
    return json.loads(record.attributes["output.value"])


class ShowcaseTests(unittest.TestCase):
    def test_every_conversation_converts_and_encodes(self):
        for key, conversation in SHOWCASE.items():
            for turn in convert.turns_of_conversation(conversation):
                records = convert.convert_turn(turn)
                self.assertTrue(records, key)
                self.assertEqual(len({r.span_id for r in records}), len(records), key)
                self.assertTrue(sender.encode_request(records), key)

    def test_trees_are_flat(self):
        for key, conversation in SHOWCASE.items():
            for turn in convert.turns_of_conversation(conversation):
                self.assertLessEqual(max(r.path.count(".") for r in convert.convert_turn(turn)), 1, key)

    def test_model_backed_guardrails_are_llm_runs_with_usage(self):
        records = converted("guardrail_llm_policy")
        guardrails = by_source(records, "Guardrail")
        self.assertEqual({g.name for g in guardrails}, {"Guardrail: lsgecx prompt security", "Guardrail: lsgecx no competitors"})
        for guardrail in guardrails:
            self.assertEqual(kind(guardrail), "llm")
            self.assertEqual(guardrail.attributes["gen_ai.request.model"], "gemini-3.5-flash-lite")
            self.assertGreater(guardrail.attributes["gen_ai.usage.input_tokens"], 0)
            self.assertEqual(guardrail.attributes["gen_ai.usage.total_tokens"],
                             guardrail.attributes["gen_ai.usage.input_tokens"] + guardrail.attributes["gen_ai.usage.output_tokens"])
        fired = next(g for g in guardrails if "no competitors" in g.name)
        # It answered in place of the agent, so its run carries the reply.
        self.assertEqual(output(fired)["choices"][0]["message"]["content"], "I can only talk about our own products.")
        self.assertIn("BrewCo", json.loads(fired.attributes["input.value"])["messages"][0]["content"])
        self.assertIs(fired.attributes[MD + "gecx_triggered"], True)
        self.assertIn("BrewCo", fired.attributes[MD + "gecx_trigger_content"])
        self.assertNotIn(MD + "ls_agent_type", fired.attributes)
        self.assertEqual(fired.status, "UNSET")
        passed = next(g for g in guardrails if g is not fired)
        self.assertIs(output(passed)["triggered"], False)
        self.assertEqual(passed.attributes[MD + "ls_agent_type"], "middleware")
        # The agent's model call ran alongside the guardrail and its answer was discarded,
        # so the guardrail's canned reply must not appear as that call's output.
        agent_calls = by_source(records, "LLM")
        self.assertEqual(len(agent_calls), 1)
        self.assertNotIn("output.value", agent_calls[0].attributes)
        self.assertIn("BrewCo", json.loads(agent_calls[0].attributes["input.value"])["messages"][0]["content"])
        self.assertGreater(agent_calls[0].attributes["gen_ai.usage.output_tokens"], 0)
        self.assertEqual(output(records[0])["messages"][-1]["content"], "I can only talk about our own products.")

    def test_guardrail_tokens_count_towards_the_trace_total(self):
        records = converted("session_variable")
        llm_runs = [r for r in records if kind(r) == "llm"]
        self.assertGreater(len(llm_runs), len(by_source(records, "LLM")))
        self.assertEqual(validate.expected_tokens_of(records), sum(r.attributes["gen_ai.usage.total_tokens"] for r in llm_runs))

    def test_all_six_callback_stages(self):
        names = {r.name for r in by_source(converted("openapi_toolset"), "Callback")}
        self.assertEqual(names, {f"Callback: {stage}" for stage in (
            "BeforeAgent", "BeforeModel", "AfterModel", "BeforeTool", "AfterTool", "AfterAgent")})

    def test_failed_callback_is_an_error_and_the_call_it_blocked_is_still_credited(self):
        records = converted("callback_error")
        failed = [r for r in records if r.status == "ERROR"]
        self.assertEqual([r.name for r in failed], ["Callback: BeforeTool"])
        self.assertIn("BeforeTool callback execution failed", failed[0].status_message)
        self.assertEqual(failed[0].events[0]["name"], "exception")
        # No Tool span ran for the blocked call, yet the model call that asked for it shows it.
        asked = [r for r in by_source(records, "LLM")
                 if any(c["function"]["name"] == "check_refund_eligibility"
                        for choice in output(r)["choices"] for c in choice["message"].get("tool_calls", []))]
        self.assertEqual(len(asked), 1)
        self.assertNotIn("check_refund_eligibility", [r.name for r in by_source(records, "Tool")])

    def test_tool_timeout_is_an_error(self):
        tool = next(r for r in converted("tool_timeout") if r.name == "check_stock")
        self.assertEqual(tool.status, "ERROR")
        self.assertIn("timed out", tool.status_message)

    def test_openapi_toolset_calls(self):
        records = converted("openapi_toolset")
        tools = {r.name: r for r in by_source(records, "Tool")}
        self.assertEqual(set(tools), {"lsgecx_places_search_city", "lsgecx_weather_get_forecast"})
        search = tools["lsgecx_places_search_city"]
        self.assertEqual(search.attributes[MD + "gecx_type"], "OpenApiTool")
        self.assertEqual(json.loads(search.attributes["input.value"]), {"name": "Denver"})
        self.assertEqual(output(search)["results"][0]["name"], "Denver")
        # The recorded URL has its query string removed: it can carry an API key.
        self.assertEqual(search.attributes[MD + "gecx_request_uri"], "https://geocoding-api.open-meteo.com/v1/search")
        self.assertFalse(any("?" in str(v) for k, v in search.attributes.items() if "uri" in k))
        calls = [c["function"]["name"] for m in output(records[0])["messages"] for c in m.get("tool_calls", [])]
        self.assertEqual(calls, ["lsgecx_places_search_city", "lsgecx_weather_get_forecast"])

    def test_client_side_tool_spans_two_turns(self):
        asked = converted("client_tool", 1)
        card = next(r for r in asked if r.name == "show_order_card")
        self.assertEqual((kind(card), card.attributes[MD + "gecx_type"]), ("tool", "ClientFunctionTool"))
        self.assertNotIn("output.value", card.attributes)
        self.assertEqual(output(asked[0])["messages"][-1]["tool_calls"][0]["function"]["name"], "show_order_card")
        answered = converted("client_tool", 2)
        sent = json.loads(answered[0].attributes["input.value"])["messages"]
        self.assertEqual([(m["role"], m["tool_call_id"]) for m in sent], [("tool", card.attributes["gen_ai.tool.call.id"])])
        self.assertEqual(json.loads(sent[0]["content"]), {"displayed": True})
        self.assertEqual(output(answered[0])["messages"][-1]["role"], "assistant")
        self.assertNotEqual(asked[0].trace_id, answered[0].trace_id)

    def test_the_turn_that_answers_a_client_tool_call_continues_the_turn_before(self):
        asked, answered = converted("client_tool", 1), converted("client_tool", 2)
        model = by_source(answered, "LLM")[-1]
        seen = json.loads(model.attributes["input.value"])["messages"]
        # The exchange started in the turn before: its user message, each model response
        # and tool result, ending with the call this turn answers.
        self.assertEqual([m["role"] for m in seen], ["user", "assistant", "tool", "assistant", "tool"])
        self.assertEqual(seen[0], json.loads(asked[0].attributes["input.value"])["messages"][0])
        said = [choice["message"] for r in by_source(asked, "LLM") for choice in output(r)["choices"]]
        self.assertEqual([seen[1], seen[3]], said)
        self.assertEqual(seen[3]["tool_calls"][0]["function"]["name"], "show_order_card")
        self.assertEqual(seen[4]["tool_call_id"], seen[3]["tool_calls"][0]["id"])
        # The root run's input stays what the client sent in this turn.
        self.assertEqual([m["role"] for m in json.loads(answered[0].attributes["input.value"])["messages"]], ["tool"])

    def test_turns_are_only_linked_to_the_turn_right_before(self):
        turns = convert.turns_of_conversation(SHOWCASE["client_tool"])
        self.assertEqual(["earlier_messages" in t for t in turns], [False, True])
        apart = [dict(turns[0]), dict(turns[1], turn_index=3)]
        self.assertEqual(["earlier_messages" in t for t in convert.link_turns(apart)], [False, False])
        alone = convert.link_turns([dict(turns[1])])
        self.assertNotIn("earlier_messages", alone[0])
        model = by_source(convert.convert_turn(alone[0]), "LLM")[-1]
        self.assertEqual([m["role"] for m in json.loads(model.attributes["input.value"])["messages"]], ["tool"])
        # Linking changes what a model run shows, never which run it is.
        self.assertEqual([r.span_id for r in convert.convert_turn(alone[0])],
                         [r.span_id for r in convert.convert_turn(turns[1])])

    def test_ordinary_turns_are_not_linked(self):
        for key in ("end_session", "via_deployment", "openapi_toolset"):
            self.assertFalse(any("earlier_messages" in t for t in convert.turns_of_conversation(SHOWCASE[key])), key)

    def test_agent_used_as_a_tool_links_to_its_own_conversation(self):
        parent = converted("agent_tool_parent")
        tool = next(r for r in parent if r.name == "ask_policy_agent")
        self.assertEqual(tool.attributes[MD + "gecx_type"], "AgentTool")
        child_conversation = SHOWCASE["agent_tool_child"]
        child_id = child_conversation["name"].rsplit("/", 1)[-1]
        self.assertEqual(tool.attributes[MD + "gecx_agent_tool_session_id"], child_id)
        child = converted("agent_tool_child")
        self.assertEqual(child[0].name, "policy_agent")
        self.assertEqual(child[0].attributes[MD + "session_id"], child_id)
        self.assertEqual(child[0].attributes[MD + "gecx_conversation_source"], "AGENT_TOOL")
        self.assertEqual(output(tool)["response"], output(child[0])["messages"][-1]["content"])

    def test_deployment_and_version(self):
        root = converted("via_deployment")[0]
        self.assertEqual(root.attributes[MD + "gecx_deployment"], "lsgecx-api")
        self.assertTrue(root.attributes[MD + "gecx_app_version"].startswith("lsgecx-v"))
        self.assertEqual(root.attributes[MD + "gecx_deployment_id"], "lsgecx-api")

    def test_streamed_text_is_credited_to_its_model_call(self):
        records = converted("streaming")
        final = by_source(records, "LLM")[-1]
        reply = output(final)["choices"][0]["message"]["content"]
        self.assertIn("shipping", reply.lower())
        self.assertEqual(reply, output(records[0])["messages"][-1]["content"])

    def test_end_session_and_session_variable(self):
        ended = converted("end_session", 2)
        tool = next(r for r in ended if r.name == "end_session")
        self.assertEqual(tool.attributes[MD + "gecx_type"], "EndSessionTool")
        self.assertIn("reason", json.loads(tool.attributes["input.value"]))
        root = converted("session_variable")[0]
        self.assertEqual(json.loads(root.attributes[MD + "gecx_updated_variables"])["customer_tier"], "gold")
        self.assertEqual(json.loads(root.attributes["input.value"])["messages"],
                         [{"role": "user", "content": "Hi, can you check order A-200?"}])

    def test_a_request_that_failed_outright_is_marked(self):
        records = converted("failed_request")
        self.assertEqual(len(records), 1)
        self.assertIs(records[0].attributes[MD + "gecx_no_response"], True)
        self.assertEqual(output(records[0]), {"messages": []})
        self.assertNotIn(MD + "gecx_no_response", converted("client_tool", 1)[0].attributes)

    def test_fallback_reason_on_a_model_call_is_an_error(self):
        tree = {"name": "root", "startTime": "2026-01-01T00:00:00Z", "endTime": "2026-01-01T00:00:02Z", "childSpans": [{
            "name": "LLM", "startTime": "2026-01-01T00:00:00Z", "endTime": "2026-01-01T00:00:01Z",
            "attributes": {"model": "m", "fallback reason": "unexpected_function_call", "unexpected function call": "search_city"},
        }]}
        turn = {"project": "p", "location": "us", "app": "a", "conversation": "c", "turn_index": 1, "messages": [], "root_span": tree}
        llm = convert.convert_turn(turn)[1]
        self.assertEqual((llm.status, llm.status_message), ("ERROR", "unexpected_function_call: search_city"))


if __name__ == "__main__":
    unittest.main()
