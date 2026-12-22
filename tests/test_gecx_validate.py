"""Tests for the GECX validator's comparison logic. No credentials or network."""
import copy
import datetime as dt
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.gecx import convert, validate

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gecx"
CONVERSATION = json.loads((FIXTURES / "conversation_everything.json").read_text())


def turns():
    return convert.turns_of_conversation(CONVERSATION)


def stored_runs(records):
    """Runs as LangSmith stores them for a converted turn (shape taken from a real export)."""
    def stamp(ns):
        moment = dt.datetime.fromtimestamp(ns // 10**9, tz=dt.timezone.utc)
        return moment.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns % 10**9 // 1000:06d}"

    run_id = lambda span_id: f"00000000-0000-0000-{span_id[:4]}-{span_id[4:]}"  # noqa: E731
    total = validate.expected_tokens_of(records)
    runs = []
    for record in records:
        attributes = record.attributes
        kind = attributes["langsmith.span.kind"]
        outputs = json.loads(attributes["output.value"]) if "output.value" in attributes else None
        if kind == "llm" and outputs is not None:
            outputs["usage_metadata"] = {"total_tokens": attributes.get("gen_ai.usage.total_tokens")}
        root = record.parent_span_id is None
        runs.append({
            "id": run_id(record.span_id),
            "parent_run_id": None if root else run_id(record.parent_span_id),
            "name": record.name,
            "run_type": kind,
            "status": "error" if record.status == "ERROR" else "success",
            "error": f"{record.status_message}\n\nStacktrace:\n..." if record.status == "ERROR" else None,
            "start_time": stamp(record.start_ns),
            "end_time": stamp(record.end_ns),
            "inputs": json.loads(attributes["input.value"]) if "input.value" in attributes else None,
            "outputs": outputs,
            "thread_id": attributes["langsmith.metadata.session_id"] if root else None,
            "prompt_tokens": attributes.get("gen_ai.usage.input_tokens", 0),
            "completion_tokens": attributes.get("gen_ai.usage.output_tokens", 0),
            "total_tokens": total if root else attributes.get("gen_ai.usage.total_tokens", 0),
            "extra": {"metadata": {"OTEL_TRACE_ID": record.trace_id, "OTEL_SPAN_ID": record.span_id}},
        })
    return runs


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.records = convert.convert_turn(turns()[1])  # hand-off and a failing tool
        self.runs = stored_runs(self.records)

    def run_named(self, name):
        return next(r for r in self.runs if r["name"] == name)

    def problems(self):
        return validate.compare_turn(self.records, self.runs)

    def test_a_faithful_export_has_no_differences(self):
        for turn in turns():
            records = convert.convert_turn(turn)
            self.assertEqual(validate.compare_turn(records, stored_runs(records)), [])

    def test_missing_run(self):
        self.runs.remove(self.run_named("transfer_to_agent"))
        self.assertTrue(any("1 of 7 span(s) have no run" in p for p in self.problems()))

    def test_extra_and_duplicate_runs(self):
        stray = copy.deepcopy(self.runs[1])
        stray["extra"]["metadata"]["OTEL_SPAN_ID"] = "ffffffffffffffff"
        stray["id"] = "stray"
        self.runs.append(stray)
        self.assertTrue(any("match no source span" in p for p in self.problems()))
        self.runs[-1] = dict(copy.deepcopy(self.runs[1]), id="dup")
        self.assertTrue(any("duplicate run" in p for p in self.problems()))

    def test_wrong_parent_type_name_and_status(self):
        tool = self.run_named("check_refund_eligibility")
        tool.update(parent_run_id=self.runs[1]["id"], run_type="chain", name="Tool", status="success")
        found = " | ".join(self.problems())
        for fragment in ("parent", "chain run in LangSmith, expected tool", "named 'Tool'", "status success"):
            self.assertIn(fragment, found)

    def test_wrong_times(self):
        self.runs[2]["start_time"] = self.runs[2]["start_time"][:-6] + "999999"
        self.runs[3]["end_time"] = None
        found = " | ".join(self.problems())
        self.assertIn("start_time", found)
        self.assertIn("end_time", found)

    def test_wrong_content(self):
        self.run_named("check_refund_eligibility")["inputs"] = {"order_id": "A-999"}
        self.run_named("transfer_to_agent")["outputs"] = None  # none expected, so not a difference
        self.runs[0]["outputs"] = {"messages": []}
        found = self.problems()
        self.assertEqual(sum("inputs differ" in p for p in found), 1)
        self.assertEqual(sum("outputs differ" in p for p in found), 1)

    def test_llm_output_ignores_added_usage_but_not_changed_messages(self):
        llm = next(r for r in self.runs if r["run_type"] == "llm")
        self.assertEqual(self.problems(), [])
        llm["outputs"]["choices"] = []
        self.assertTrue(any("outputs differ" in p for p in self.problems()))

    def test_wrong_tokens_and_thread(self):
        llm = next(r for r in self.runs if r["run_type"] == "llm")
        llm["prompt_tokens"] += 1
        self.runs[0]["total_tokens"] -= 5
        self.runs[0]["thread_id"] = "another-thread"
        found = " | ".join(self.problems())
        for fragment in ("prompt_tokens", "trace tokens", "thread another-thread"):
            self.assertIn(fragment, found)

    def test_error_text(self):
        self.run_named("check_refund_eligibility")["error"] = "something else"
        self.assertTrue(any("error text differs" in p for p in self.problems()))


class ValidateTests(unittest.TestCase):
    def all_runs(self):
        return [run for turn in turns() for run in stored_runs(convert.convert_turn(turn))]

    def validate(self, turns_by_conversation, runs, manifest=None):
        with mock.patch("builtins.print") as printed:
            passed, summary = validate.validate(turns_by_conversation, runs, manifest)
        return passed, summary, " | ".join(str(call.args[0]) for call in printed.call_args_list)

    def test_matching_conversation_passes_with_summary(self):
        passed, summary, _ = self.validate({"c": turns()}, self.all_runs())
        self.assertTrue(passed)
        self.assertEqual((summary["turns"], summary["spans"], summary["runs"], summary["threads"]), (3, 15, 15, 1))
        self.assertEqual(summary["run_types"], {"chain": 6, "llm": 6, "tool": 3})
        self.assertEqual(summary["error_runs"], 1)

    def test_turn_without_a_trace_fails(self):
        runs = [r for r in self.all_runs() if r["extra"]["metadata"]["OTEL_TRACE_ID"] != convert.turn_trace_id(turns()[2])]
        passed, _, output = self.validate({"c": turns()}, runs)
        self.assertFalse(passed)
        self.assertIn("turn 3: no trace in LangSmith", output)

    def test_turns_in_different_threads_fail(self):
        runs = self.all_runs()
        root = next(r for r in runs if not r["parent_run_id"])
        root["thread_id"] = "elsewhere"
        passed, _, output = self.validate({"c": turns()}, runs)
        self.assertFalse(passed)
        self.assertIn("spread over 2 threads", output)

    def test_nothing_to_compare_fails(self):
        self.assertFalse(self.validate({}, [])[0])
        self.assertFalse(self.validate({"c": []}, [])[0])

    def test_manifest_catches_turns_gecx_never_recorded(self):
        manifest = [
            {"session": "c", "turn": 3, "status": 200},
            {"session": "c", "turn": 4, "status": 200},
            {"session": "gone", "turn": 1, "status": 200},
            {"session": "rejected", "turn": 1, "status": 500},
        ]
        passed, _, output = self.validate({"c": turns()}, self.all_runs(), manifest)
        self.assertFalse(passed)
        self.assertIn("c turn 4: sent by the client but GECX has 3 turn(s)", output)
        self.assertIn("gone: sent by the client but not read from GECX", output)
        self.assertNotIn("rejected", output)

    def test_queried_runs_are_normalised(self):
        item = {
            "id": "child", "name": "get_order_status", "run_type": "TOOL", "status": "ERROR", "error": "boom",
            "start_time": "2026-12-18T15:58:03.712169Z", "end_time": "2026-12-18T15:58:03.740452Z",
            "inputs": {"order_id": "A-100"}, "outputs": None, "parent_run_ids": ["root", "middle"],
            "thread_id": "c", "is_root": False, "total_tokens": None,
            "metadata": {"OTEL_SPAN_ID": "ea437b22574e1e33", "OTEL_TRACE_ID": "t"},
        }
        run = validate.normalize_run(item)
        self.assertEqual((run["run_type"], run["status"], run["parent_run_id"]), ("tool", "error", "middle"))
        self.assertEqual(validate._metadata(run)["OTEL_SPAN_ID"], "ea437b22574e1e33")
        self.assertIsNone(validate.normalize_run(dict(item, parent_run_ids=[]))["parent_run_id"])

    def test_run_time_parsing(self):
        self.assertEqual(validate._run_time_ns("1970-01-01T00:00:01.000002"), 1_000_002_000)
        self.assertEqual(validate._run_time_ns("1970-01-01T00:00:01Z"), 1_000_000_000)
        self.assertIsNone(validate._run_time_ns(None))


if __name__ == "__main__":
    unittest.main()
