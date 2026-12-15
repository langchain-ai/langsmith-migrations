# Amazon Bedrock AgentCore → LangSmith

Moves recent traces from AgentCore Observability into LangSmith, then helps you send new
traces to LangSmith directly. Start with [runbook.ipynb](runbook.ipynb). This page covers what
is migrated, setup, limits and how to check the result.

Only traces are migrated. Prompts, datasets and evaluations aren't part of AgentCore
Observability. AgentCore Memory, Gateway, Identity and runtime configuration stay in AWS.

Tested with `langsmith` 0.16, `strands-agents` 1.69, `aws-opentelemetry-distro` 0.24 (ADOT),
`opentelemetry-instrumentation-langchain` 0.64 and `boto3` 1.44, against Strands and LangGraph
agents running on AgentCore Runtime in `us-west-2`.

## How it works

AgentCore Runtime instruments agents with the AWS Distro for OpenTelemetry (ADOT). Spans are
stored in CloudWatch Logs and indexed by X-Ray Transaction Search. Prompt and response
content is either on the spans or written separately as OTEL log records.

For each runtime endpoint the migration:

1. Finds the most recent `NUM_TRACES_TO_REPLAY` trace IDs in the last
   `AGENTCORE_LOOKBACK_HOURS`, or between `AGENTCORE_START_TIME` and `AGENTCORE_END_TIME`
   when set, with a CloudWatch Logs Insights query over the endpoint's log group (`/aws/bedrock-agentcore/runtimes/<runtime-id>-<endpoint>`) and `aws/spans`.
2. Fetches the complete traces from X-Ray (`StartTraceRetrieval` / `ListRetrievedTraces`,
   OTEL format), 5 trace IDs per request.
3. Reads the endpoint's `otel-rt-logs` stream and puts the GenAI prompt and response log
   records back on their spans as events, joined by trace and span ID.
4. Rebuilds the spans as OpenTelemetry SDK spans. Strands spans go through the LangSmith
   SDK's Strands exporter, so they match what live Strands tracing produces. The result is
   sent to LangSmith's OTLP endpoint (`/otel/v1/traces`) in protobuf.

| AgentCore | LangSmith |
| --- | --- |
| Runtime endpoint | Agent environment (`LANGSMITH_AGENT_ID` + `LANGSMITH_AGENT_ENVIRONMENT`), or a tracing project named `agentcore-<endpoint>` |
| Trace, span | Trace, run. Run IDs come from the span IDs. |
| `gen_ai.operation.name` `chat` / `execute_tool` / `invoke_agent` | `llm` / `tool` / `chain` run |
| Session (`session.id`) | Thread (`session_id` metadata) |
| Span status `ERROR` | Run error |
| GenAI log records (`gen_ai.user.message`, `gen_ai.choice`, ...) | Run inputs and outputs |
| Bedrock token usage | Run token usage |

Original trace and span IDs are kept in each run's `OTEL_TRACE_ID` and `OTEL_SPAN_ID`
metadata, and every run gets `source: aws-bedrock-agentcore`.

Details worth knowing:

- **Bedrock calls aren't counted twice.** ADOT records each Bedrock request as its own span,
  and Strands and LangChain also record it as a model span with the same token usage. The
  ADOT copy becomes a `chain` run marked `agentcore_duplicate_llm_call`, so tokens and cost
  are counted once. It keeps its own usage and content. If the framework didn't record the
  call, the ADOT span stays an `llm` run.
- **The AgentCore HTTP span stays.** Each trace keeps its `POST /invocations` root span. A
  span whose parent wasn't captured becomes a root.
- **Credentials and caller addresses are dropped.** `net.peer.ip`, `net.peer.port` and any
  attribute whose name contains `access_key`, `secret`, `password`, `authorization`,
  `cookie`, `session_token` or `api_key` (such as `aws.auth.account.access_key`) aren't sent.
  Everything else, including AWS resource identifiers and `aws.cost.*`, is kept as run
  metadata. Prompt and tool content is sent as captured; nothing in it is redacted.

## Setup

1. Turn on [AgentCore Observability](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)
   and CloudWatch Transaction Search. Without Transaction Search, X-Ray can't return traces.
2. Give the identity that runs the migration read access:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Action": ["logs:DescribeLogGroups"],
         "Resource": "*"
       },
       {
         "Effect": "Allow",
         "Action": ["logs:StartQuery", "logs:GetQueryResults", "logs:StopQuery", "logs:FilterLogEvents"],
         "Resource": [
           "arn:aws:logs:<region>:<account>:log-group:/aws/bedrock-agentcore/runtimes/*",
           "arn:aws:logs:<region>:<account>:log-group:aws/spans:*"
         ]
       },
       {
         "Effect": "Allow",
         "Action": ["xray:StartTraceRetrieval", "xray:ListRetrievedTraces"],
         "Resource": "*"
       }
     ]
   }
   ```

   `logs:GetQueryResults` and `logs:StopQuery` don't support resource-level permissions in
   every account. If the query fails with `AccessDenied`, allow them on `*`.
3. Install dependencies and configure `.env` from the repository root:

   ```bash
   pip install -r requirements.txt
   ```

   ```bash
   # AWS credentials come from the standard chain (profile, SSO, environment, role).
   AWS_REGION=us-west-2
   AGENTCORE_RUNTIMES=order_agent,support_agent   # endpoint name prefixes; empty means all
   AGENTCORE_LOOKBACK_HOURS=24
   # AGENTCORE_START_TIME=2026-12-01T00:00:00Z    # optional fixed window (ISO 8601, UTC if no offset);
   # AGENTCORE_END_TIME=2026-12-02T00:00:00Z      # without a start, the lookback counts back from the end
   NUM_TRACES_TO_REPLAY=10                        # per endpoint, at most 1,000

   LANGSMITH_API_KEY=...
   LANGSMITH_AGENT_ID=order-agent                 # optional, see below
   LANGSMITH_AGENT_ENVIRONMENT=staging
   ```

   With `LANGSMITH_AGENT_ID` set, traces go to that agent's environment. Some workspaces
   only accept traces for registered agents. Create the agent in the LangSmith UI first, or
   call `POST /api/v1/agents` with `{"id": "...", "name": "...", "source_type": "EXTERNAL"}`.
   Without it, each endpoint goes to its own `agentcore-<endpoint>` tracing project.
   Set `LANGSMITH_WORKSPACE_ID` if your API key covers more than one workspace.

## Running it

```bash
python -u migrate.py --provider agentcore
```

The script lists the matching runtime endpoints and asks before importing. It prints how
many traces were found, imported, already present and failed for each endpoint, and exits
with status 1 if any trace failed.

Then compare what was imported with what AgentCore recorded:

```bash
python -m providers.agentcore.validate --runtime order_agent --limit 10 --wait 30
```

The validator reads the same traces from AWS (same window and limit) and checks every span
against its LangSmith run: that the run exists, its parent, name, run type, error status,
start time, thread, whether it has content when AgentCore captured some, and the trace's
token total. Run it right after the migration, before new traffic arrives, or pin both to
the same `AGENTCORE_START_TIME`/`AGENTCORE_END_TIME`. If your client records the trace IDs
it sends (as the support test below does), pass them with `--manifest` to also catch
invocations AgentCore never recorded. It exits with status 1 on any difference, or when
there are no traces to compare.

## Limits

- **24-hour window.** LangSmith only accepts runs that start within the last 24 hours. If
  any selected trace is older than 23 hours, all traces in that batch are moved to end a
  minute before now, keeping their order and durations. Each run keeps its original start in
  `agentcore_start_time` metadata. Moved traces can't be told apart from new ones by time,
  so for history beyond a day keep AgentCore Observability read-only after cutover, or
  export CloudWatch Logs.
- **AgentCore retention.** Traces are only available for as long as your CloudWatch log
  groups and Transaction Search keep them.
- **Only captured content migrates.** Prompts and responses appear only if they were
  recorded, on the span or in `otel-rt-logs`. ADOT moves GenAI content from spans to log
  records by default (`AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true` keeps it on spans); both
  are read. Content that was never recorded or has expired can't be recovered. The
  validator flags a run without content only when AgentCore had some.
- **What your agent emits is what you get.** Without framework instrumentation, AgentCore
  only records the HTTP request and the Bedrock calls. For LangGraph, call
  `LangchainInstrumentor().instrument()` (from `opentelemetry-instrumentation-langchain`) to
  get node, model and tool spans. Strands emits its own spans.
  ADOT doesn't record the HTTP request body, so the root `POST /invocations` run has no
  inputs or outputs; the agent run under it does. A request that fails before the agent
  runs shows as an error run without a message unless the exception was recorded on the
  span. Memory calls appear as `Bedrock AgentCore.*` runs and Gateway tool calls as MCP
  client runs. Gateway and Lambda spans appear only if those services record spans in
  the same trace.
- **Re-running is safe, but a 409 isn't proof.** Run IDs come from span IDs, so running the
  migration again over the same traces returns HTTP 409 and those traces are reported as
  skipped rather than duplicated. A 409 means LangSmith already has runs with some of
  those IDs. It doesn't confirm they're complete; run the validator for that. Importing the
  same traces into another agent environment or project in the same workspace also returns
  409.
- **Trace IDs may change.** LangSmith can assign new trace IDs. Use `OTEL_TRACE_ID` metadata
  to find a source trace.
- **X-Ray batch size.** AWS documents up to 100 trace IDs per `StartTraceRetrieval`
  request, but we saw requests with more than 5 rejected, so the migration sends 5 at a time.

## Sending new traces to LangSmith

After the migration, point your agents at LangSmith. Change one environment first and
compare it with AgentCore Observability before switching the rest. See the runbook for full
examples.

| Framework | Change |
| --- | --- |
| Strands | `from langsmith.integrations.strands_agents import setup_langsmith_telemetry`, call it at startup, and set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` ([guide](https://docs.langchain.com/langsmith/trace-with-strands-agents)) |
| LangGraph / LangChain | `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` |
| Other OpenTelemetry | `OTLPSpanExporter(endpoint=".../otel/v1/traces", headers={"x-api-key": ..., "Langsmith-Agent-Id": ..., "Langsmith-Agent-Environment": ...})` |

On AgentCore Runtime, ADOT sends spans to CloudWatch. Once LangSmith is your tracing
backend, set `DISABLE_ADOT_OBSERVABILITY=true` on the runtime and remove
`opentelemetry-instrument` from the entry point so your own exporter is the only one. Check
the [AgentCore observability guide](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)
for what CloudWatch still receives. This cutover is separate from the migration and wasn't
part of the end-to-end test.

## End-to-end test

[`e2e/`](e2e/) deploys three small order-support agents to AgentCore Runtime with
CloudFormation and sends them scripted multi-turn sessions: Strands with ADOT defaults,
Strands with `AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true`, and LangGraph with LangChain
instrumentation. One session asks about an order that doesn't exist, to produce tool errors.

```bash
OWNER=<you> AWS_REGION=us-west-2 providers/agentcore/e2e/deploy.sh
python providers/agentcore/e2e/seed_traffic.py <runtime-arn> [<runtime-arn> ...]
AGENTCORE_RUNTIMES=lsmig_ NUM_TRACES_TO_REPLAY=10 python -u migrate.py --provider agentcore
python -m providers.agentcore.validate --runtime lsmig_ --wait 30
aws cloudformation delete-stack --stack-name lsmig-agentcore-e2e
```

The stack creates tagged IAM roles, three runtimes and an S3 bucket for the code bundles;
deleting the stack doesn't empty or remove the bucket.

### Support agents with Memory and Gateway

`deploy.sh support` deploys a larger scenario closer to a production support desk, with
synthetic customers and orders:

- **Strands:** a supervisor with customer, order, help-center and escalation tools, plus a
  refund specialist sub-agent called as a tool.
- **LangGraph:** a triage node that routes to orders, refunds and general specialist
  ReAct subgraphs.
- Both keep conversation history in AgentCore Memory (Strands session manager,
  `AgentCoreMemorySaver` checkpointer) and call carrier-tracking and inventory tools through
  an AgentCore Gateway backed by a Lambda that times out 15% of the time.

`seed_support.py` runs concurrent sessions of two to seven turns. The sessions cover
refunds (eligible, ineligible, duplicate, over the order total), tracking, stock checks,
policy questions, escalations, unknown IDs and turns without a customer ID, which the agents
reject. Like a production client, it retries HTTP 500s. It gives every invocation its own
W3C trace ID and writes them to a manifest, so the validator can check that every
invocation was recorded and migrated:

```bash
OWNER=<you> AWS_REGION=us-west-2 providers/agentcore/e2e/deploy.sh support
python providers/agentcore/e2e/support/seed_support.py <strands-arn> <langgraph-arn> \
  --sessions 40 --manifest invocations.jsonl
export AGENTCORE_RUNTIMES=lsmig_support_ NUM_TRACES_TO_REPLAY=1000 \
  AGENTCORE_START_TIME=<before seeding> AGENTCORE_END_TIME=<after seeding>
python -u migrate.py --provider agentcore
python -m providers.agentcore.validate --runtime lsmig_support_ --limit 1000 --manifest invocations.jsonl
aws cloudformation delete-stack --stack-name lsmig-agentcore-support
```

`LANGSMITH_AGENT_ENVIRONMENT` must be `local`, `development`, `staging` or `production`.
