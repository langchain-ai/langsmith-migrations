"""Tests for run IDs, redaction, timestamp replay and the job's state store. No credentials or network."""
import datetime as dt
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.gecx import config, convert, main, redact, sender, state, validate
from tests.test_gecx_validate import stored_runs

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "gecx"
CONVERSATION = json.loads((FIXTURES / "conversation_everything.json").read_text())
NOW = dt.datetime(2026, 12, 18, 16, 30, tzinfo=dt.timezone.utc)  # half an hour after the fixture
PATTERNS = redact.load_patterns(str(Path(__file__).resolve().parents[1] / "providers" / "gecx" / "redact.example.json"))


def turns():
    return convert.turns_of_conversation(CONVERSATION)


def records_of(index=1):
    return convert.convert_turn(turns()[index])


class RunIdTests(unittest.TestCase):
    def test_ids_are_uuid7_stamped_with_the_span_start(self):
        for record in records_of():
            run_id = uuid.UUID(sender.run_id_of(record))
            self.assertEqual(run_id.version, 7)
            self.assertEqual(run_id.variant, uuid.RFC_4122)
            self.assertEqual(run_id.int >> 80, record.start_ns // 1_000_000)

    def test_ids_are_stable_unique_and_full_width(self):
        first = [sender.run_id_of(r) for turn in turns() for r in convert.convert_turn(turn)]
        again = [sender.run_id_of(r) for turn in turns() for r in convert.convert_turn(turn)]
        self.assertEqual(first, again)
        self.assertEqual(len(set(first)), len(first))
        self.assertTrue(all(not value.startswith("00000000-0000-0000") for value in first))

    def test_moving_a_trace_keeps_its_ids(self):
        records = records_of()
        before = [sender.run_id_of(r) for r in records]
        convert.shift_records(records, 3 * 86_400 * 10**9)
        self.assertEqual([sender.run_id_of(r) for r in records], before)
        runs = sender.runs_of_trace(records, {})
        self.assertEqual({run["id"] for run in runs}, set(before))
        self.assertTrue(all(run["dotted_order"].endswith(run["id"]) for run in runs))


class RedactionTests(unittest.TestCase):
    def redacted(self, records, **settings):
        return redact.redact_records(records, redact.Redaction(**settings))

    def test_nothing_changes_by_default(self):
        self.assertEqual([r.attributes for r in self.redacted(records_of())],
                         [r.attributes for r in records_of()])

    def test_hide_inputs_and_outputs(self):
        records = self.redacted(records_of(), hide_inputs=True)
        self.assertFalse(any("input.value" in r.attributes for r in records))
        self.assertTrue(any("output.value" in r.attributes for r in records))
        records = self.redacted(records_of(), hide_outputs=True)
        self.assertFalse(any("output.value" in r.attributes for r in records))

    def test_patterns_mask_content_and_keep_json_and_ids(self):
        records = records_of(0)
        root = records[0]
        message = json.loads(root.attributes["input.value"])
        message["messages"][0]["content"] = "I'm jo.doe@example.com, card 4111 1111 1111 1111"
        root.attributes["input.value"] = convert.to_json(message)
        root.attributes[convert.METADATA + "gecx_updated_variables"] = convert.to_json({"email": "jo@example.com"})
        root.status, root.status_message = "ERROR", "lookup failed for jo@example.com"
        session = root.attributes[convert.METADATA + "session_id"]
        self.redacted(records, patterns=PATTERNS)
        text = json.loads(root.attributes["input.value"])["messages"][0]["content"]
        self.assertEqual(text, "I'm <email>, card <card-number>")
        self.assertEqual(json.loads(root.attributes[convert.METADATA + "gecx_updated_variables"]), {"email": "<email>"})
        self.assertEqual(root.status_message, "lookup failed for <email>")
        self.assertEqual(root.attributes[convert.METADATA + "session_id"], session)
        self.assertEqual([r.span_id for r in records], [r.span_id for r in records_of(0)])

    def test_bad_pattern_file_is_refused(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump([{"pattern": "("}], handle)
        with self.assertRaises(Exception):
            redact.load_patterns(handle.name)

    def test_export_sends_and_validator_expects_redacted_records(self):
        sent = []
        with mock.patch.object(config, "REDACTION", redact.Redaction(hide_inputs=True)):
            main.export_turns(turns()[:1], lambda records: sent.append(records) or ("sent", ""), NOW)
            expected = main.prepared_records(turns()[0])
        self.assertFalse(any("input.value" in r.attributes for r in sent[0]))
        self.assertEqual(validate.compare_turn(expected, stored_runs(sent[0])), [])


class ReplayTests(unittest.TestCase):
    LATER = NOW + dt.timedelta(days=5)

    def test_shift_keeps_durations_and_records_the_gecx_start(self):
        records, original = records_of(), records_of()
        convert.shift_records(records, 10**12)
        for moved, source in zip(records, original):
            self.assertEqual(moved.start_ns - source.start_ns, 10**12)
            self.assertEqual(moved.end_ns - moved.start_ns, source.end_ns - source.start_ns)
            self.assertEqual(moved.source_start_ns, source.start_ns)
            self.assertEqual(moved.attributes[convert.METADATA + "gecx_start_time"], convert.iso_time(source.start_ns))

    def test_old_turns_are_skipped_without_replay_and_sent_with_it(self):
        sent = []
        send = lambda records: sent.append(records) or ("sent", "")  # noqa: E731
        result = main.export_turns(turns(), send, self.LATER)
        self.assertEqual((result["too_old"], result["sent"]), (3, 0))
        result = main.export_turns(turns(), send, self.LATER, replay=True)
        self.assertEqual((result["too_old"], result["sent"]), (0, 3))
        last_end = max(r.end_ns for r in sent[-1])
        self.assertEqual(last_end, int((self.LATER - main.REPLAY_GAP).timestamp() * 1e9))
        gaps = [b[0].start_ns - a[0].start_ns for a, b in zip(sent, sent[1:])]
        source = [convert.convert_turn(t)[0].start_ns for t in turns()]
        self.assertEqual(gaps, [b - a for a, b in zip(source, source[1:])])
        # The exported position is kept in GECX time, like an export without replay.
        self.assertEqual(sorted(result["exported"].values()), sorted(source))

    def test_a_window_end_anchors_every_conversation_alike(self):
        anchor = convert.parse_timestamp_ns("2026-12-18T17:00:00Z")
        shift = main.replay_shift_ns(turns(), self.LATER, anchor)
        self.assertEqual(shift, int((self.LATER - main.REPLAY_GAP).timestamp() * 1e9) - anchor)
        self.assertEqual(main.replay_shift_ns(turns(), NOW, convert.parse_timestamp_ns("2026-12-18T16:29:30Z")), 0)

    def test_validator_accepts_a_replayed_trace_and_checks_its_origin(self):
        records = records_of()
        moved = convert.shift_records(records_of(), 5 * 86_400 * 10**9)
        runs = stored_runs(moved)
        runs[0]["extra"]["metadata"]["gecx_start_time"] = moved[0].attributes[convert.METADATA + "gecx_start_time"]
        self.assertEqual(validate.compare_turn(records, runs), [])
        runs[0]["extra"]["metadata"]["gecx_start_time"] = "2020-01-01T00:00:00Z"
        self.assertTrue(any("gecx_start_time" in p for p in validate.compare_turn(records, runs)))
        del runs[0]["extra"]["metadata"]["gecx_start_time"]
        self.assertTrue(any("start_time" in p for p in validate.compare_turn(records, runs)))

    def test_cli_limits(self):
        base = ["--project", "p", "--app", "a", "--replay-timestamps"]
        for extra, message in (([], "needs --since"),
                               (["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-02T12:00:00Z"], "at most"),
                               (["--since", "2026-12-01T00:00:00Z", "--loop"], "not --loop")):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit), \
                    mock.patch.object(main.argparse.ArgumentParser, "error", side_effect=SystemExit) as error:
                main.main(base + extra)
            self.assertIn(message, error.call_args[0][0])
        with mock.patch.object(main, "migrate_gecx", return_value=True):
            self.assertEqual(main.main(base + ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-01T20:00:00Z"]), 0)
        self.assertTrue(config.GECX_REPLAY_TIMESTAMPS)
        config.GECX_REPLAY_TIMESTAMPS = False


class Response:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code, self.payload, self.headers, self.text = status_code, payload, headers or {}, ""

    def json(self):
        return self.payload


class FakeStorage:
    """Cloud Storage's JSON API for one object, with generation preconditions."""

    def __init__(self):
        self.body, self.generation, self.calls = None, 0, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(("get", url, params))
        if self.body is None:
            return Response(404)
        return Response(200, json.loads(self.body), {"x-goog-generation": str(self.generation)})

    def post(self, url, params=None, data=None, headers=None, timeout=None):
        self.calls.append(("post", url, params))
        if str(self.generation) != params["ifGenerationMatch"]:
            return Response(412)
        self.body, self.generation = data, self.generation + 1
        return Response(200, {"generation": str(self.generation)})


class StateTests(unittest.TestCase):
    def test_gcs_state_round_trip(self):
        storage = FakeStorage()
        store = state.open_state("gs://bucket/gecx/state.json", session=storage)
        self.assertEqual(store.load(), {"version": 1, "apps": {}})
        store.save({"version": 1, "apps": {"a": {"position": "x"}}})
        self.assertEqual(storage.calls[1][2]["ifGenerationMatch"], "0")
        self.assertIn("/b/bucket/o/gecx%2Fstate.json", storage.calls[0][1])
        self.assertEqual(state.open_state("gs://bucket/gecx/state.json", session=storage).load()["apps"]["a"],
                         {"position": "x"})

    def test_an_overlapping_run_does_not_overwrite_the_position(self):
        storage = FakeStorage()
        first = state.open_state("gs://b/s.json", session=storage)
        second = state.open_state("gs://b/s.json", session=storage)
        first.load(), second.load()
        first.save({"version": 1, "apps": {"a": {"position": "new"}}})
        with self.assertRaises(state.StateConflict):
            second.save({"version": 1, "apps": {"a": {"position": "old"}}})
        self.assertEqual(json.loads(storage.body)["apps"]["a"]["position"], "new")

    def test_bad_location(self):
        with self.assertRaises(SystemExit):
            state.open_state("gs://bucket-only")

    def test_file_state(self):
        with tempfile.TemporaryDirectory() as folder:
            store = state.open_state(f"{folder}/s.json")
            self.assertEqual(store.load(), {"version": 1, "apps": {}})
            store.save({"version": 1, "apps": {"a": {}}})
            self.assertEqual(state.open_state(f"{folder}/s.json").load()["apps"], {"a": {}})

    def test_loop_reports_a_conflict_and_carries_on(self):
        class Conflicting:
            def load(self):
                return {"version": 1, "apps": {}}

            def save(self, value):
                raise state.StateConflict("gs://b/s.json was changed by another export")

        totals = {key: 0 for key in main.COUNTERS} | {"failed": [], "unconvertible": [], "exported": {}}
        with mock.patch.object(main, "open_state", return_value=Conflicting()), \
                mock.patch.object(main, "loop_pass", return_value=totals), \
                mock.patch.object(main, "ConversationsApi"), mock.patch("builtins.print") as printed:
            self.assertTrue(main.migrate_gecx(["a"], loop=True, max_passes=1, state_file="gs://b/s.json"))
        self.assertTrue(any("position not saved" in str(call) for call in printed.call_args_list))


if __name__ == "__main__":
    unittest.main()
