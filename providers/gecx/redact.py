"""Hide or mask what a converted trace says, before it is sent.

Follows the LangSmith SDK's own settings: ``LANGSMITH_HIDE_INPUTS`` and
``LANGSMITH_HIDE_OUTPUTS`` drop every run's inputs or outputs, and a list of regular
expressions masks matching text, as the SDK's ``create_anonymizer`` does. Masking applies to
inputs, outputs, error text and the metadata that carries conversation content (session
variables, guardrail findings, request paths). IDs and labels are left alone, so threads,
deduplication and the validator are unaffected.

Uses only the standard library and does no I/O.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from providers.gecx.convert import METADATA, SpanRecord, to_json

# Metadata that names or identifies things rather than repeating what was said.
STRUCTURAL_METADATA = frozenset({
    "session_id", "source", "gecx_agent", "gecx_agent_tool_session_id", "gecx_app", "gecx_app_version",
    "gecx_conversation", "gecx_conversation_source", "gecx_deployment", "gecx_deployment_id", "gecx_entry_agent",
    "gecx_input_types", "gecx_language_code", "gecx_location", "gecx_name", "gecx_project", "gecx_span_name",
    "gecx_span_path", "gecx_stage", "gecx_tool_call_id", "gecx_turn_index", "gecx_type", "gecx_version_id",
    "gecx_start_time",
})
EVENT_TEXT = ("exception.message", "exception.stacktrace")


@dataclass(frozen=True)
class Redaction:
    hide_inputs: bool = False
    hide_outputs: bool = False
    # (regular expression, replacement) pairs, applied in order to every masked string.
    patterns: tuple[tuple[str, str], ...] = ()

    def __bool__(self) -> bool:
        return self.hide_inputs or self.hide_outputs or bool(self.patterns)


NONE = Redaction()


def load_patterns(path: str | None) -> tuple[tuple[str, str], ...]:
    """Read ``[{"pattern": ..., "replace": ...}, ...]`` from a JSON file; checks each pattern."""
    if not path:
        return ()
    with open(path) as handle:
        entries = json.load(handle)
    patterns = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("pattern"), str):
            raise ValueError(f"{path}: entry {index} needs a \"pattern\" string")
        re.compile(entry["pattern"])
        patterns.append((entry["pattern"], str(entry.get("replace", "[REDACTED]"))))
    return tuple(patterns)


def _compiled(patterns: tuple[tuple[str, str], ...]) -> list[tuple[re.Pattern, str]]:
    return [(re.compile(pattern), replacement) for pattern, replacement in patterns]


def mask_text(text: str, compiled: list[tuple[re.Pattern, str]]) -> str:
    for pattern, replacement in compiled:
        text = pattern.sub(replacement, text)
    return text


def _mask_value(value, compiled):
    if isinstance(value, str):
        return mask_text(value, compiled)
    if isinstance(value, list):
        return [_mask_value(item, compiled) for item in value]
    if isinstance(value, dict):
        # Keys are field names chosen by the agent's author, not conversation content.
        return {key: _mask_value(item, compiled) for key, item in value.items()}
    return value


def _mask_json(text: str, compiled) -> str:
    """Mask the strings inside a JSON document without breaking its syntax."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return mask_text(text, compiled)
    return to_json(_mask_value(parsed, compiled))


def redact_records(records: list[SpanRecord], redaction: Redaction) -> list[SpanRecord]:
    """Apply ``redaction`` to the records in place and return them."""
    if not redaction:
        return records
    compiled = _compiled(redaction.patterns)
    for record in records:
        attributes = record.attributes
        for key, hide in (("input.value", redaction.hide_inputs), ("output.value", redaction.hide_outputs)):
            if key not in attributes:
                continue
            if hide:
                del attributes[key]
            elif compiled:
                attributes[key] = _mask_json(attributes[key], compiled)
        if not compiled:
            continue
        for key, value in list(attributes.items()):
            if key.startswith(METADATA) and key[len(METADATA):] not in STRUCTURAL_METADATA \
                    and not key[len(METADATA):].startswith("ls_") and isinstance(value, str):
                attributes[key] = _mask_json(value, compiled)
        if record.status_message:
            record.status_message = mask_text(record.status_message, compiled)
        for event in record.events:
            event_attributes = event.get("attributes") or {}
            for key in EVENT_TEXT:
                if isinstance(event_attributes.get(key), str):
                    event_attributes[key] = mask_text(event_attributes[key], compiled)
    return records
