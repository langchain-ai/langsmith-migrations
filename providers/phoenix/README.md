# Arize (Phoenix and AX) → LangSmith

Start with [runbook.ipynb](runbook.ipynb). It covers both Arize Phoenix (open source and Phoenix
Cloud) and Arize AX: moving data, updating tracing, evaluations and prompt calls, a copy-paste
prompt for coding agents, and a cutover checklist. This page holds the reference tables.

Checked against `arize` 8.69, `arize-otel`, `arize-phoenix-client` 3.8, `arize-phoenix-otel` 0.17,
`arize-phoenix-evals` 3.10, `langsmith` 0.16 and `openevals` 0.2.

## Moving data

| Resource | Phoenix | AX |
| --- | --- | --- |
| Prompts | `python -u migrate.py` (latest version only, see below) | Runbook 2.2: every version, labels become commit tags |
| Datasets | `python -u migrate.py` | Runbook 2.2: you choose the input and output columns |
| Traces | `python -u migrate.py` (recent sample) | Runbook 2.2: last 23 hours of one project |
| Experiments, annotations, evaluators, dashboards | Not migrated | Not migrated |

LangSmith only accepts runs that start within 24 hours of now. For full trace history, keep Arize
read-only after cutover, or export it (AX `spans.export_to_parquet`, Phoenix
`spans.get_spans_dataframe`).

### Phoenix: what the script migrates

- **Prompts**: the latest version of each prompt only. Version history and tags are not carried
  over. Messages are flattened to `role: content` lines and rebuilt, so blank lines and the
  continuation lines of a multi-line message are dropped. Mustache variables `{{var}}` become
  f-string `{var}`, so literal braces in a prompt (for example JSON) are read as variables. With
  `INCLUDE_MODEL_IN_PROMPTS=true`, OpenAI and Anthropic models and their parameters are attached.
  Check multi-line prompts after migrating, or push them by hand as in runbook section 5.
- **Datasets**: each example's `input` becomes the inputs and its `output` becomes
  `outputs.reference_output`; metadata is kept. A dataset that already exists in LangSmith is skipped.
- **Traces**: up to `NUM_TRACES_TO_REPLAY` traces (100 when unset or 0), read from the first 1,000
  spans of each Phoenix project. Traces that started more than 24 hours ago are rejected by
  LangSmith. Runs get new IDs and go to a tracing project named after the Phoenix project, not an
  agent environment.

## Concept mapping

| Arize (Phoenix / AX) | LangSmith |
| --- | --- |
| AX space, Phoenix instance | Workspace |
| Project | Agent + environment |
| Trace, span | Trace, run |
| `openinference.span.kind` | Run type (mapped automatically) |
| Session (`session.id`) | Thread (`session_id` or `thread_id` metadata on every run) |
| Span annotation, span evaluation | Feedback |
| Annotation config, annotation queue | Feedback configuration, annotation queue |
| Dataset, example, version | Dataset, example, version |
| Experiment | Experiment (`evaluate()`) |
| `phoenix.evals` classifier, AX template or code evaluator | openevals or custom evaluator; LLM-as-judge in the UI |
| AX online eval task | Online evaluator on an agent environment |
| Prompt, version | Prompt, commit |
| Phoenix version tag, AX label | Commit tag |

## Tracing

| Arize | LangSmith, Path A (keep OpenInference) | LangSmith, Path B (SDK) |
| --- | --- | --- |
| `phoenix.otel.register(...)`, `arize.otel.register(...)` | `TracerProvider` + `OTLPSpanExporter(endpoint=f"{LANGSMITH_ENDPOINT}/otel/v1/traces", headers={"x-api-key", "Langsmith-Agent-Id", "Langsmith-Agent-Environment"})` | `LANGSMITH_TRACING=true`, `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` |
| `auto_instrument=True` | `<Instrumentor>().instrument(tracer_provider=...)` for each one you use | `wrap_openai`, `wrap_anthropic`, native LangChain/LangGraph tracing |
| `tracer.start_as_current_span`, `@tracer.chain` / `.tool` / `.llm` | Unchanged | `@traceable(run_type=...)`, `ls.trace(...)` |
| `using_session(sid)` | `using_metadata({"session_id": sid})` | `ls.tracing_context(metadata={"session_id": sid})` |
| `using_user(uid)`, `using_metadata(...)` | `using_metadata({...})` | `tracing_context(metadata=...)`, `@traceable(metadata=...)` |
| `using_tags([...])` | Not mapped; use metadata or `langsmith.span.tags` | `tracing_context(tags=[...])` |

On Path A, LangSmith reads `input.value`, `output.value`, `openinference.span.kind`,
`llm.model_name`, `llm.system`, `llm.input_messages`, `llm.output_messages`, `llm.token_count.*`,
`llm.invocation_parameters`, `retrieval.documents.*`, `tool.name` and `metadata`. It does not read
`session.id`, `user.id` or `tag.tags`. Full list:
[OpenTelemetry attribute mapping](https://docs.langchain.com/langsmith/trace-with-opentelemetry#supported-opentelemetry-attribute-and-event-mapping).

The OTLP traces URL is `https://api.smith.langchain.com/otel/v1/traces` (US cloud),
`https://eu.api.smith.langchain.com/otel/v1/traces` (EU) or `https://<host>/api/v1/otel/v1/traces`
(self-hosted). With `OTEL_EXPORTER_OTLP_ENDPOINT`, give the base URL ending in `/otel`; the exporter
appends `/v1/traces`.

## Evaluations

| Arize | LangSmith |
| --- | --- |
| Phoenix `datasets.create_dataset(name, inputs, outputs)`, AX `datasets.create(name, space, examples)` | `client.create_dataset(name)` + `client.create_examples(dataset_id=..., examples=[{"inputs", "outputs"}])` |
| Phoenix `experiments.run_experiment(dataset, task, evaluators)`, AX `experiments.run(name, dataset, task, evaluators)` | `client.evaluate(target, data=name, evaluators=[...], experiment_prefix=...)` |
| Task argument `input` (Phoenix) / `dataset_row` (AX) | `inputs` |
| Evaluator arguments `output`, `expected` (Phoenix) / `output`, `dataset_row` (AX) | `outputs`, `reference_outputs` (also `inputs`, `run`, `example`) |
| `phoenix.evals.create_classifier(...)` | `openevals.llm.create_llm_as_judge(prompt=..., feedback_key=..., model="openai:<model>")` |
| Phoenix `spans.add_span_annotation(span_id, ...)`, AX `spans.update_annotations(df)` | `client.create_feedback(run_id=run.id, trace_id=run.trace_id, key=..., score=..., address=run.address)` |

## Prompts

| Arize | LangSmith |
| --- | --- |
| Phoenix `prompts.get(prompt_identifier="name")` | `client.pull_prompt("name")` |
| Phoenix `prompts.get(..., tag="production")`, AX `prompts.get(..., label="production")` | `client.pull_prompt("name:production")` |
| Phoenix `prompts.get(prompt_version_id=...)`, AX `prompts.get(..., version_id=...)` | `client.pull_prompt("name:<commit-hash>")` |
| Phoenix `prompt.format(variables={...})` | `prompt.invoke({...}).to_messages()`, then `convert_to_openai_messages(...)` for the OpenAI SDK |
| `create`, `create_version`, `tags.create`, `set_labels` | `client.push_prompt("name", object=prompt, commit_tags=[...])` |

- Arize prompts default to mustache (`{{var}}`). Keep mustache with
  `ChatPromptTemplate(..., template_format="mustache")` and write variables as `{{{var}}}`, because
  `{{var}}` HTML-escapes values. Or convert to f-string `{var}` and escape literal braces as `{{ }}`.
- `pull_prompt` caches prompts for about 5 minutes. Pass `skip_cache=True` where a moved tag must
  take effect immediately.
- Model settings come back with `pull_prompt(..., include_model=True)` when the prompt was pushed
  chained to a model.

## Migrating with a coding agent

Runbook section 6 has a phased prompt for Claude Code, Cursor, Codex and similar tools. It
inventories Arize usage read-only, waits for approval, migrates locally and never pushes without a go.
