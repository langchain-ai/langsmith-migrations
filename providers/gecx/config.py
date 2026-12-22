"""Settings for the GECX provider, read from the environment.

Google credentials come from Application Default Credentials (``gcloud auth
application-default login`` on a laptop, the attached service account on Google Cloud).
"""
from __future__ import annotations

import os

from providers.gecx.convert import Options
from providers.gecx.redact import Redaction, load_patterns


def _list(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"{name} must be true or false, not {value!r}")


# Source
GECX_PROJECT = os.getenv("GECX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
GECX_LOCATION = os.getenv("GECX_LOCATION", "us")
GECX_APPS = _list("GECX_APPS")  # app IDs, the default for --app
GECX_API_ENDPOINT = os.getenv("GECX_API_ENDPOINT", "https://ces.googleapis.com")
GECX_QUOTA_PROJECT = os.getenv("GECX_QUOTA_PROJECT") or GECX_PROJECT
GECX_LOOKBACK_HOURS = int(os.getenv("GECX_LOOKBACK_HOURS", "24"))
GECX_START_TIME = os.getenv("GECX_START_TIME")
GECX_END_TIME = os.getenv("GECX_END_TIME")
# Conversations that ended less than this long ago may still receive turns.
GECX_SETTLE_SECONDS = int(os.getenv("GECX_SETTLE_SECONDS", "120"))
# Conversations read and sent at the same time. A conversation's turns are always sent in order.
GECX_WORKERS = int(os.getenv("GECX_WORKERS", "8"))
# Most spans in one request after a trace's root span; 0 sends them all in one request.
GECX_SPANS_PER_REQUEST = int(os.getenv("GECX_SPANS_PER_REQUEST", "0"))
# How traces reach LangSmith: "runs" (its own run ingestion, /runs/multipart, one request
# per turn) or "otel" (its OTLP endpoint, /otel/v1/traces).
GECX_SEND_API = os.getenv("GECX_SEND_API", "runs").strip().lower()
if GECX_SEND_API not in ("runs", "otel"):
    raise SystemExit(f"GECX_SEND_API must be runs or otel, not {GECX_SEND_API!r}")

# Destination
LS_API_KEY = os.getenv("LANGSMITH_API_KEY")
LS_BASE = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LS_WORKSPACE_ID = os.getenv("LANGSMITH_WORKSPACE_ID")
LS_AGENT_ID = os.getenv("LANGSMITH_AGENT_ID")
LS_AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "production")
LS_PROJECT = os.getenv("GECX_LANGSMITH_PROJECT")  # default: gecx-<app>

# What to add beyond what GECX recorded; see convert.Options for what each one does.
CONVERT_OPTIONS = Options(
    rebuild_messages=_flag("GECX_REBUILD_MESSAGES", True),
    infer_finish_reason=_flag("GECX_INFER_FINISH_REASON", True),
    guardrail_reply_as_model_run=_flag("GECX_GUARDRAIL_REPLY_AS_MODEL_RUN", True),
    fail_turn_on_step_error=_flag("GECX_FAIL_TURN_ON_STEP_ERROR", False),
)

# What to hide before sending, with the LangSmith SDK's own setting names; see redact.py.
# GECX_REDACT_PATTERNS is a JSON file of {"pattern": <regex>, "replace": <text>} entries.
REDACTION = Redaction(
    hide_inputs=_flag("LANGSMITH_HIDE_INPUTS", False),
    hide_outputs=_flag("LANGSMITH_HIDE_OUTPUTS", False),
    patterns=load_patterns(os.getenv("GECX_REDACT_PATTERNS")),
)

# Move turns older than LangSmith's 24-hour window to just before now, keeping their order
# and durations, with each run's original start in gecx_start_time metadata (--replay-timestamps).
GECX_REPLAY_TIMESTAMPS = _flag("GECX_REPLAY_TIMESTAMPS", False)
