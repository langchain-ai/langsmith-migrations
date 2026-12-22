# Google GECX → LangSmith

Sends the traces Google's GECX (Gemini Enterprise for Customer Experience, also called
CX Agent Studio or CES) already records for each conversation to LangSmith.

GECX runs your agent for you, so you can't install the LangSmith SDK or add OpenTelemetry
instrumentation to it. It does keep a full record of every turn: the messages, plus a span
for each model call, tool call, callback and guardrail. This adapter reads that record and
writes it to LangSmith. Nothing changes in your GECX app.

Tested against a text-only GECX app in location `us` that has LLM agents with hand-offs,
Python tools, OpenAPI toolsets, a client-side tool, an agent used as a tool, all six agent
callback stages, four guardrail types, session variables, a deployment pinned to an app
version, and text streaming, sending through LangSmith's run ingestion endpoint
(`/runs/multipart`) and, as an option, its OpenTelemetry endpoint (`/otel/v1/traces`, with
`opentelemetry-sdk` 1.46). See [Not tested yet](#not-tested-yet).

## How it works

1. A reader loads turns from GECX, either through the Conversations API or from the
   BigQuery export table.
2. `convert.py` turns each turn into the spans of one trace. It uses only the Python
   standard library and does no I/O.
3. `sender.py` posts each trace to LangSmith. By default it turns every span into a run
   and sends the whole trace in one request to `/runs/multipart`. With
   `GECX_SEND_API=otel` it rebuilds them as OpenTelemetry SDK spans and posts OTLP
   protobuf to `/otel/v1/traces` instead, two requests per turn: the root span, then the
   others. Both give the same runs; the default loses none ([why](#limits)).

| GECX | LangSmith |
| --- | --- |
| Conversation | Thread (`session_id` metadata = the conversation ID) |
| Turn | Trace. The root run is named after the conversation's entry agent |
| Turn's user message / other messages | Root run input / output, as chat messages |
| `LLM` span | `llm` run named after the model, with token usage, the turn's messages so far as input and the message it produced as output |
| `Tool` span (Python, OpenAPI, client-side, agent-as-tool, end session) | `tool` run named after the tool, with its arguments and response; the kind is in `gecx_type` metadata |
| Agent hand-off (`Tool` span of type `TransferToAgentTool`) | `tool` run named `transfer_to_agent` |
| `Guardrail` span that called a model (LLM policy, prompt security) | `llm` run named `Guardrail: <name>`, with the guardrail's model and token usage and its verdict as output |
| Other `Guardrail` span (content filter) | `chain` run named `Guardrail: <name>` |
| The `Guardrail` span that fired and answered the user | `llm` run whose output is the reply the user got |
| `Callback` and any other span | `chain` run (`Callback: <stage>`) |
| Tool `error`, a callback that raised, a model call GECX had to fall back from (`fallback reason`) | Run error |
| App, turn index, agent, app version, deployment, source, language | `gecx_*` metadata |
| Any other span attribute | `gecx_<attribute name>` metadata |

Details worth knowing:

- **IDs are derived, not random.** The trace ID is a hash of the project, location, app,
  conversation ID and turn index. Each span ID is a hash of the trace ID and the span's
  position in the tree. The same turn always produces the same IDs from either reader, so
  LangSmith rejects a second copy (HTTP 409) instead of storing a duplicate. LangSmith
  assigns its own trace ID; the derived one is in `OTEL_TRACE_ID` metadata.
- **GECX's span tree is flat.** Every step is a direct child of the turn's root span, even
  after a hand-off. The agent that ran each step is in `gecx_agent` metadata.
- **GECX does not record prompts.** `LLM` spans carry the model, token counts and timing but
  no content. Each `llm` run's output is rebuilt from the turn's messages (marked
  `gecx_output_from_messages`): a tool call is credited to the model call just before that
  tool ran, and text to the model call that finished immediately before it was logged. A
  message that fits neither rule appears on the root run only. Its input (marked
  `gecx_input_from_messages`) is the messages of the same turn logged before it answered.
  That is not the prompt: the agent's instructions and the earlier turns are not in it.
- **Threads read as conversations in LangSmith's Trajectory view.** That view builds the
  conversation from model runs only and ignores the root run's input and output, so
  without input messages on the model runs it shows no user messages. Model runs are
  written in Chat Completions shape with `ls_message_format: completions`, the root run has
  `ls_agent_type: root`, and callbacks and guardrails have `ls_agent_type: middleware`.
- **Token usage.** `input token count` and `output token count` become input and output
  tokens, and `thought token count` the reasoning detail. In every span we recorded the
  thought count was within the output count, so output is treated as including it.
  Guardrails that call a model report their own usage, which is counted too: in the test
  app two such guardrails ran on every turn.
- **A guardrail that fires replaces the model's answer.** GECX runs model-backed guardrails
  alongside the agent's model call. When one fires, the agent's call still appears with its
  token usage but with no output. The reply the user got is the output of the guardrail's
  run, which is an `llm` run even for a guardrail that uses no model, because the
  Trajectory view shows only what a model run produced. Why it fired is in `gecx_triggered`,
  `gecx_reason` and `gecx_trigger_content` metadata.
- **Client-side tools take two turns.** The turn that calls the tool ends with the tool call;
  the client's answer starts the next turn and is that turn's input. The model run of that
  next turn is given the messages of the turn before as well, so the exchange reads as one:
  the Trajectory view does not show a reply whose model run saw no user message.
- **An agent used as a tool has its own conversation.** GECX runs it in a separate session
  (source `AGENT_TOOL`), which is exported as its own thread. The calling `tool` run carries
  that thread's ID in `gecx_agent_tool_session_id`.
- **A request that failed outright has no error in GECX.** When GECX rejects a turn (for
  example a guardrail callback that crashes), it still stores the turn, with the user's
  message and an empty span tree and nothing that says it failed. Such a turn is exported as
  a root run with no output and `gecx_no_response: true` metadata.
- **Request URLs lose their query string.** OpenAPI tool spans record the URL that was
  called. Only the scheme, host and path are kept, because the query can carry an API key
  and the arguments are on the run already.
- **Content is sent as recorded unless you redact it.** See [Redaction](#redaction). If
  the app uses GECX's own redaction settings, the export starts from what GECX stored.

## Setup

1. Give the identity that runs the export read access in the GECX project:
   `roles/ces.viewer` covers the Conversations API. For the BigQuery reader it also needs
   `roles/bigquery.jobUser` on the project and `roles/bigquery.dataViewer` on the dataset.
2. Authenticate. On a laptop:

   ```bash
   gcloud auth application-default login
   gcloud auth application-default set-quota-project <gcp-project>
   ```

   On Google Cloud the attached service account is used.
3. Install and configure:

   ```bash
   pip install -r requirements.txt   # from the repository root
   cp .env.example .env              # then fill in the LangSmith and GECX entries
   set -a; source .env; set +a
   ```

   | Variable | Meaning |
   | --- | --- |
   | `LANGSMITH_API_KEY` | LangSmith key with write access |
   | `LANGSMITH_WORKSPACE_ID` | Only if the key covers more than one workspace |
   | `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` | Send to a registered agent's environment instead of a tracing project. Some workspaces only accept traces for registered agents |
   | `GECX_LANGSMITH_PROJECT` | Tracing project name. Default `gecx-<app>` |
   | `GECX_PROJECT`, `GECX_LOCATION`, `GECX_APPS` | Defaults for `--project`, `--location`, `--app` |
   | `GECX_LOOKBACK_HOURS` | Window for a one-off run. Default 24 |
   | `GECX_SETTLE_SECONDS` | How long after a conversation's last turn before it is exported. Default 120 |
   | `GECX_WORKERS` | Conversations read and sent at the same time (`--workers`). Default 8. A conversation's turns are always sent in order |
   | `GECX_STATE` | Where `--loop` keeps its position (`--state-file`): a file, or `gs://<bucket>/<object>` for a scheduled job. Default `.gecx-export-state.json` |
   | `LANGSMITH_HIDE_INPUTS`, `LANGSMITH_HIDE_OUTPUTS` | `true` drops every run's inputs or outputs, as in the LangSmith SDK. See [Redaction](#redaction) |
   | `GECX_REDACT_PATTERNS` | JSON file of regular expressions to mask before sending. See [Redaction](#redaction) |
   | `GECX_REPLAY_TIMESTAMPS` | `true` is `--replay-timestamps`: send turns older than 24 hours, moved to just before now. See [Exporting history](#exporting-history) |
   | `GECX_SEND_API` | `runs` (default): LangSmith's run ingestion endpoint, one request per turn. `otel`: its OpenTelemetry endpoint, which drops a few runs; see "Limits" |
   | `GECX_SPANS_PER_REQUEST` | With `GECX_SEND_API=otel` only: most spans per request after a trace's root span, which always goes on its own. Default 0: all of them in one request, so two requests per turn. Smaller requests lose fewer runs but need more requests |

   Four more settings choose what the export adds beyond what GECX recorded. The defaults
   make a thread read as a conversation in LangSmith; turn one off if you would rather not
   have that addition in your traces. None of them changes a trace or run ID, but a turn
   already exported keeps the shape it was sent with. Use the same values for the validator.

   | Variable | Default | What it does | With the other value |
   | --- | --- | --- | --- |
   | `GECX_REBUILD_MESSAGES` | `true` | Gives each model run the turn's earlier messages as input and the message it produced as output. GECX records neither on the model call, so both are worked out from the turn's messages and the input is not the real prompt | Model runs show the model, tokens and timing only. The thread's Trajectory view shows nothing; the conversation is on the root runs. The next two settings have no effect |
   | `GECX_INFER_FINISH_REASON` | `true` | Adds a finish reason to each model output: `tool_calls` if it called a tool, otherwise `stop`. GECX records none, so `stop` can be wrong for an answer that was cut off | The run view shows a model output as a tree of fields, not as a chat message |
   | `GECX_GUARDRAIL_REPLY_AS_MODEL_RUN` | `true` | Makes the guardrail that blocked a turn an `llm` run whose output is the reply the user got, even when the guardrail uses no model | The guardrail keeps its own run type and its verdict as output. The reply is on the root run only, and the Trajectory view shows a blocked turn without its reply, or not at all |
   | `GECX_FAIL_TURN_ON_STEP_ERROR` | `false` | Leaves a turn successful when a tool or callback inside it failed and the agent still answered, which is how GECX records it | The root run is marked as an error, naming the first failed step, so failed turns stand out in lists and filters |

## Running it

```bash
# See what would be sent
python -m providers.gecx.main --project <gcp-project> --app <app-id> --dry-run

# Export the last 24 hours through the Conversations API
python -m providers.gecx.main --project <gcp-project> --app <app-id>

# Keep exporting, remembering the position between passes
python -m providers.gecx.main --project <gcp-project> --app <app-id> --loop --interval 60

# Read from the BigQuery export instead
python -m providers.gecx.main --project <gcp-project> --app <app-id> \
  --reader bigquery --bq-dataset <dataset>
```

The app ID is the last part of the app's resource name
(`projects/<project>/locations/<location>/apps/<app-id>`). Always give the project ID, not
the project number: it is part of every trace ID. The export prints how many turns were
sent, already present, too old, unparseable or failed, and exits with status 1 if any
failed or could not be parsed.

In loop mode the state file (`.gecx-export-state.json` by default) holds one position per
app and destination. The position moves forward only after a pass with no failed sends.
A turn whose stored data can't be parsed is listed there under `unconvertible` rather than
blocking the loop. `--loop` can't be combined with `--limit`, `--conversation` or `--until`,
and `--dry-run` never changes the state file.

### Exporting history

LangSmith only accepts traces that started in the last 24 hours. To export older turns,
add `--replay-timestamps` and a window of at most 23 hours:

```bash
python -m providers.gecx.main --project <gcp-project> --app <app-id> \
  --since 2026-12-01T00:00:00Z --until 2026-12-01T23:00:00Z --replay-timestamps
```

The whole window is moved so that its end is a minute before now. Turns keep their spacing
within and across conversations, and every run keeps its GECX start in `gecx_start_time`
metadata. Run IDs come from the GECX times, so replaying the same window again sends
nothing twice. Export a longer history one day per run; days exported in different runs
then overlap in LangSmith's time axis, so filter on `gecx_start_time` to tell them apart.
This is the same approach as the MLflow and AgentCore providers. Not for `--loop`.

### Running it as a scheduled job

`providers/gecx/Dockerfile` builds an image that runs one loop pass and exits, keeping its
position in `GECX_STATE`. Schedule it every few minutes (Cloud Run job with Cloud Scheduler,
or any cron). Nothing secret is in the image; give it the settings as environment variables
and the LangSmith key from a secret store.

```bash
docker build -f providers/gecx/Dockerfile -t gecx-export .   # from the repository root
gcloud run jobs deploy gecx-export --image <registry>/gecx-export --region <region> \
  --service-account <exporter-sa> --task-timeout 15m --max-retries 0 \
  --set-env-vars GECX_PROJECT=<gcp-project>,GECX_APPS=<app-id>,GECX_STATE=gs://<bucket>/gecx/state.json \
  --set-secrets LANGSMITH_API_KEY=<secret>:latest \
  --args=--reader,bigquery,--bq-dataset,<dataset>
gcloud scheduler jobs create http gecx-export-every-5m --location <region> --schedule "*/5 * * * *" \
  --uri "https://run.googleapis.com/v2/projects/<gcp-project>/locations/<region>/jobs/gecx-export:run" \
  --http-method POST --oauth-service-account-email <scheduler-sa>
```

The service account needs the read roles in [Setup](#setup) and
`roles/storage.objectUser` on the state bucket. If two runs overlap, the one that saves
second leaves the position alone: each save only succeeds if the object is unchanged since
the run read it. The next run carries on from there, and turns sent twice are refused as
duplicates. Keep the task timeout below the schedule interval anyway.

Tested here: the image, run twice locally with a state file, and the export run twice
with its state in a real Cloud Storage bucket, including a second writer being refused.
Not tested: an actual Cloud Run job and scheduler.

### Redaction

The same settings as the LangSmith SDK. `LANGSMITH_HIDE_INPUTS=true` and
`LANGSMITH_HIDE_OUTPUTS=true` drop every run's inputs or outputs. For selective masking,
point `GECX_REDACT_PATTERNS` at a JSON list of regular expressions and replacements:

```json
[
  {"pattern": "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}", "replace": "<email>"},
  {"pattern": "\\b(?:\\d[ -]?){12,18}\\d\\b", "replace": "<card-number>"}
]
```

[`redact.example.json`](redact.example.json) has these plus US phone numbers and social
security numbers; treat it as a starting point, not a guarantee. Patterns are applied to
every text value in inputs and outputs, to error messages, and to the metadata that repeats
conversation content (session variables, guardrail findings and reasons, request paths).
IDs, names and the thread are left alone. Masking happens before anything is sent, so the
unmasked text never reaches LangSmith. Set the same variables when you run the validator.
Hiding inputs or outputs also empties the thread's Trajectory view, which is built from
them.

### Choosing a reader

| | Conversations API | BigQuery export |
| --- | --- | --- |
| Setup in GECX | None. Conversation logging is on by default | Turn on BigQuery export in the app's logging settings. GECX creates the dataset and a table named after the app |
| Cost per turn read | One `GetConversation` call per conversation, since the list returns no turns | One query per pass |
| Delay | A conversation appeared in the list one to seven minutes after it ended | Rows appeared within a few minutes; Google documents up to 15 |
| Conversation fields (source, language) | Yes | No, so `gecx_conversation_source` and `gecx_language_code` metadata are absent |
| Entry agent (names the root run) | From the conversation | Worked out: the agent that acts first in the conversation's first turn. If that turn is not in the same pass, the app's root agent is used, which is wrong only for a conversation started at another agent |
| History | 365 days by default | From the moment export is turned on; the table's partitions expire after 30 days by default |

Use the API to try the adapter on an app without changing it. Use BigQuery for volume.
Apart from the two rows above, both readers produce the same trace for a turn, with the
same IDs, so a turn exported through one is recognised as already exported by the other.

## Checking the result

```bash
python -m providers.gecx.validate --project <gcp-project> --app <app-id> --wait 30
```

The validator reads the same conversations, converts them again and compares every span
with its LangSmith run: that it exists, its parent, name, run type, error status, start and
end time, inputs and outputs, token counts and thread. It also reports runs that match no
span, and traces in a checked conversation's thread that match no GECX turn, which is how a
duplicate would show up. It exits with status 1 on any difference. For a replayed export,
give it the same `--since` and `--until`: it compares times relative to each trace's
`gecx_start_time`. With redaction on, run it with the same settings.

## Limits

- **24-hour window.** LangSmith only accepts a trace that starts within 24 hours of the
  moment it is posted (HTTP 422 otherwise), on both endpoints. Older turns are counted as
  too old and skipped, unless you replay them with moved times
  ([Exporting history](#exporting-history)). Live data keeps its real times only if the
  export runs continuously.
- **Conversations in progress.** A turn is exported once and can't be corrected afterwards,
  because its IDs are fixed. With the API reader the export waits `GECX_SETTLE_SECONDS`
  after a conversation's last turn before reading it; later turns of the same conversation
  are picked up on a later pass. The wait doesn't apply to the BigQuery reader, where a row
  is written per finished turn, or to `--conversation`.
- **Turn numbering.** Through the API a turn's index is its position in the conversation;
  BigQuery records the index. They agreed for every turn we compared. If GECX ever returned
  a conversation with an earlier turn missing, later turns would get different IDs.
- **A rejected request stops the export.** HTTP 400, 401, 403 and 404 from LangSmith are
  treated as a wrong key or destination, so the export stops at that turn rather than
  failing every turn after it.
- **LangSmith's OpenTelemetry endpoint drops a few runs it has accepted.** This is why the
  default is the run ingestion endpoint. Through `/otel/v1/traces` a request returns HTTP
  200, yet some of its spans never become runs. Sending one again is refused as a duplicate
  (HTTP 409, "run create payload already received"), so the gap can be neither seen at
  send time nor repaired. Loss grew with the number of spans in a request and never hit a
  root span sent on its own. Measured with `e2e/load_test.py` and the validator, on traces
  of 1 to 20 runs:

  | Endpoint and request size | Requests per turn | Runs missing |
  | --- | --- | --- |
  | `/runs/multipart`, whole trace (default) | 1 | 0 of 73,338 |
  | OTel, whole trace in one request | 1 | 38 of 11,000 (0.35%); 31 of 2,795 in earlier exports |
  | OTel, root then the rest (`GECX_SEND_API=otel`) | 2 | 38 of 58,063 (0.07%) |
  | OTel, root then groups of 4 (`GECX_SPANS_PER_REQUEST=4`) | about 4 | 3 of 27,500 (0.01%), all from one request |
  | OTel, one span per request (`GECX_SPANS_PER_REQUEST=1`) | about 12 | 0 of 11,432 |

  The number of workers made no difference. The cause is on LangSmith's side and not
  known. The two endpoints stored the same runs field for field (`load_test.py --compare`,
  36 traces each). Run the validator after an export either way; it lists every span that
  has no run.
- **Run IDs.** Through `/runs/multipart` each run gets a UUID v7, as LangSmith
  recommends: the span's GECX start in milliseconds, then 74 bits hashed from the trace and
  span IDs. The OpenTelemetry endpoint makes a run ID from the 8-byte span ID alone; at
  around 20 million runs a day that makes a collision likely within a year, and LangSmith
  silently refuses the second run as a duplicate. The two endpoints therefore give the same
  turn different run IDs: keep to one endpoint per destination, or a turn sent through
  both appears twice.
- **Throughput.** Through `/runs/multipart` one process sent 214 turns a second with 32
  workers and 552 with 64 (about 6,700 runs a second), with no HTTP 429. LangSmith's
  documented limit there is 6,000 requests per 10 seconds per key, one request per turn.
  Through the OpenTelemetry endpoint it was 39 turns a second with 8 workers and 89 with
  32; with 64, LangSmith answered HTTP 429 at about 150 to 220 requests a second (its
  limit there is 2,000 per 10 seconds) and throughput fell to 70. Refused requests are
  retried with backoff, following `Retry-After` when LangSmith sends one. These were
  copies of recorded turns; reading from GECX at that rate was not tested. A million-plus
  conversations a day (about 200 turns a second on average) fits one process's send
  rate, but not reading the Conversations API one conversation at a time.
- **Loop mode re-reads the overlap.** Each pass reads the last 20 minutes again to catch
  late arrivals. Turns it already sent are skipped locally, but with the API reader each
  conversation in that overlap still costs one read.
- **BigQuery scans the whole day on every pass.** GECX partitions the table by day and
  doesn't cluster it, so a query for a few minutes of rows is billed for the full day's
  `messages` and `root_spans` columns so far. A turn row was about 4 KB in our test app; at
  millions of turns a day, a one-minute loop would scan tens of gigabytes each pass late
  in the day. The export prints the bytes billed per pass. Lengthen `--interval`, or ask
  whether the customer can cluster the table on `create_time` (not tried).
- **A turn can be exported to one destination only.** Run IDs come from the source, and
  LangSmith keeps them unique across projects, so sending a turn to a second project is
  refused (HTTP 409) and counted as already exported.
- **Hand-offs are not nested.** GECX records every step of a turn directly under the turn.
  An agent hand-off passes control to the next agent, which then answers, so its steps stay
  in the turn rather than under a sub-agent run; nesting them would hide the reply in the
  Trajectory view, which shows a sub-agent as one collapsed action.

## Not tested yet

Voice (`TTS` and `VAD` spans, audio), images and other attachments, nested span trees (every
tree GECX returned was flat), data-store, MCP, connector, Google Search and remote-agent
tools, code-callback and model-safety guardrails (the first could not be made to run, the
second never produced a span), a failed model call (GECX rejects an unknown model when the
agent is saved, so one could not be forced), remote Dialogflow agents, locations other
than `us`, a deployed Cloud Run job, and API quotas at volume. Spans the converter doesn't recognise become
`chain` runs with all their attributes kept as metadata.

## Test app

[`e2e/`](e2e/) creates a text-only order-support app built to produce every record type
listed above, and sends it scripted conversations. `--group basic` is ten short
conversations; `--group showcase` adds one per feature (client-side tool, OpenAPI calls,
agent-as-tool, parallel tool calls, a tool timeout, a failing callback, each guardrail, a
session variable, an ended session, a deployment, a different entry agent, streaming, an
event input and a 16-turn conversation). The OpenAPI toolsets call Open-Meteo's free public
weather API.

```bash
python providers/gecx/e2e/setup_app.py --project <gcp-project>
python providers/gecx/e2e/seed_traffic.py --project <gcp-project> --out raw/run1 --group all
python -m providers.gecx.main --project <gcp-project> --app lsgecx-order-support
python -m providers.gecx.validate --project <gcp-project> --app lsgecx-order-support \
  --manifest raw/run1/manifest.jsonl --wait 30
python providers/gecx/e2e/setup_app.py --project <gcp-project> --delete
```

Changes to the app take about a minute to reach new sessions, and the list of
conversations lags, so wait a few minutes between setup, sending traffic and exporting.

`e2e/load_test.py` measures throughput without GECX traffic. It sends copies of recorded
conversations under new IDs, with their times moved to just before now, through the real
converter and sender, then checks that LangSmith stored a run for every span:

```bash
python providers/gecx/e2e/load_test.py --conversations 1000 --workers 32 --langsmith-project <scratch-project>
```

`--api otel` sends through the OpenTelemetry endpoint instead, and `--compare` also checks
every stored run field by field against what was sent. `e2e/scrub.py` replaces the project ID and number in a saved response so it can
be used as a test fixture.

## Tests

```bash
python -m unittest discover -s tests -q
```

The suite needs no credentials or network. Its fixtures are turns recorded from the test
app above, with the project ID and number replaced.
