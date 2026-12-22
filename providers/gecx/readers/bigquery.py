"""Read GECX turns from the BigQuery export table.

GECX writes one row per turn to ``<project>.<dataset>.<app-id>`` once
``LoggingSettings.bigquery_export_settings`` is enabled on the app (it creates the dataset
and table itself). The table is partitioned by day on ``create_time``. Rows carry the turn's
messages and span tree but nothing about the conversation as a whole, so the entry agent is
supplied by the caller.

Needs ``bigquery.jobs.create`` on the billing project and ``bigquery.tables.getData`` on the table.

Cost: GECX does not cluster the table, so a query scans the whole day's partition of the
columns it reads, however short its time window. Each loop pass therefore scans everything
exported so far that day (and the day before, while the overlap reaches back past midnight).
The export prints the bytes billed for each pass.
"""
from __future__ import annotations

from providers.gecx.convert import turn_of_bigquery_row

COLUMNS = (
    "project_id, location, app_id, app_version_id, deployment_id, conversation_id, turn_index, "
    "create_time, messages, root_spans"
)


def build_query(table: str, since: bool, until: bool, conversations: bool, limit: int | None) -> str:
    """Latest row per turn in a create_time window, oldest first."""
    where = []
    if since:
        where.append("create_time >= @since")
    if until:
        where.append("create_time < @until")
    if conversations:
        where.append("conversation_id IN UNNEST(@conversations)")
    query = f"SELECT {COLUMNS}\nFROM `{table}`"
    if where:
        query += "\nWHERE " + " AND ".join(where)
    query += (
        "\nQUALIFY ROW_NUMBER() OVER (PARTITION BY project_id, conversation_id, turn_index ORDER BY create_time DESC) = 1"
        "\nORDER BY create_time, conversation_id, turn_index"
    )
    if limit:
        query += f"\nLIMIT {int(limit)}"
    return query


class BigQueryReader:
    def __init__(self, project: str, dataset: str, billing_project: str | None = None, client=None):
        self.project, self.dataset = project, dataset
        self.billing_project = billing_project or project
        self._client = client
        self.last_bytes_billed: int | None = None  # of the last query, once its rows are read

    @property
    def client(self):
        if self._client is None:
            from google.cloud import bigquery

            self._client = bigquery.Client(project=self.billing_project)
        return self._client

    def table(self, app: str) -> str:
        return f"{self.project}.{self.dataset}.{app}"

    def read_rows(self, app: str, since=None, until=None, conversations: list[str] | None = None,
                  limit: int | None = None):
        """Yield export rows as dicts. ``since`` and ``until`` are datetimes or RFC 3339 strings."""
        from google.cloud import bigquery

        parameters = []
        if since:
            parameters.append(bigquery.ScalarQueryParameter("since", "TIMESTAMP", since))
        if until:
            parameters.append(bigquery.ScalarQueryParameter("until", "TIMESTAMP", until))
        if conversations:
            parameters.append(bigquery.ArrayQueryParameter("conversations", "STRING", list(conversations)))
        query = build_query(self.table(app), bool(since), bool(until), bool(conversations), limit)
        job = self.client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=parameters))
        for row in job.result():
            yield dict(row.items())
        self.last_bytes_billed = job.total_bytes_billed

    def read_turns(self, app: str, since=None, until=None, conversations: list[str] | None = None,
                   limit: int | None = None, agent_names: dict | None = None, entry_agent: str | None = None,
                   location: str | None = None):
        """Yield (turn, create_time) for each exported turn, oldest first. Raises on a malformed row;
        use ``read_rows`` and ``turn_of_bigquery_row`` to handle rows one at a time."""
        for row in self.read_rows(app, since, until, conversations, limit):
            yield turn_of_bigquery_row(row, agent_names, entry_agent, location, app), row.get("create_time")
