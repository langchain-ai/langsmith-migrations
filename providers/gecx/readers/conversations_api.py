"""Read GECX conversations through the Conversations API (ces.googleapis.com).

``ListConversations`` returns conversation metadata only, so each conversation costs one
``GetConversation`` call for its turns. The list is not immediate: a conversation appeared
in it a few minutes after it ended in our tests, while ``GetConversation`` by ID worked at
once.

Needs a role with ``ces.conversations.list`` and ``ces.conversations.get`` (and
``ces.agents.list`` to show agent display names).
"""
from __future__ import annotations

import random
import time

from providers.gecx.convert import get, resource_id, turns_of_conversation

SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
RETRY_STATUS = {429, 500, 502, 503, 504}


class ConversationsApi:
    def __init__(self, project: str, location: str = "us", endpoint: str = "https://ces.googleapis.com",
                 quota_project: str | None = None, session=None, pool_size: int = 10):
        self.project, self.location = project, location
        self.base = f"{endpoint.rstrip('/')}/v1"
        self.parent = f"projects/{project}/locations/{location}"
        self.quota_project = quota_project or project
        self._session = session
        self._pool_size = pool_size
        self._agent_names: dict[str, dict[str, str]] = {}

    @property
    def session(self):
        if self._session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            from requests.adapters import HTTPAdapter

            credentials, _ = google.auth.default(scopes=SCOPES)
            session = AuthorizedSession(credentials)
            # One connection per worker; mounted before any worker uses the session.
            session.mount("https://", HTTPAdapter(pool_connections=2, pool_maxsize=max(self._pool_size, 10)))
            self._session = session
        return self._session

    def _get(self, path: str, params: dict | None = None, max_retries: int = 5) -> dict:
        headers = {"x-goog-user-project": self.quota_project} if self.quota_project else {}
        for attempt in range(max_retries):
            response = self.session.get(f"{self.base}/{path}", params=params, headers=headers, timeout=60)
            if response.status_code in RETRY_STATUS and attempt < max_retries - 1:
                time.sleep(min(2 ** attempt, 30) * random.uniform(0.5, 1.5))
                continue
            if response.status_code >= 300:
                raise RuntimeError(f"GET {path}: HTTP {response.status_code}: {response.text[:500]}")
            return response.json()
        raise RuntimeError(f"GET {path}: no response")

    def _pages(self, path: str, field: str, params: dict | None = None):
        params = dict(params or {})
        while True:
            page = self._get(path, params)
            yield from page.get(field, [])
            token = page.get("nextPageToken")
            if not token:
                return
            params["pageToken"] = token

    def list_apps(self) -> list[dict]:
        return list(self._pages(f"{self.parent}/apps", "apps"))

    def get_app(self, app: str) -> dict:
        return self._get(f"{self.parent}/apps/{app}")

    def agent_names(self, app: str) -> dict[str, str]:
        """Agent ID to display name for one app, fetched once. Empty when agents cannot be listed;
        root runs are then named after the entry agent's ID."""
        if app not in self._agent_names:
            try:
                agents = list(self._pages(f"{self.parent}/apps/{app}/agents", "agents"))
            except RuntimeError as error:
                print(f"        • agent display names unavailable for {app}: {str(error)[:120]}")
                agents = []
            self._agent_names[app] = {
                resource_id(get(a, "name")): get(a, "display_name") or resource_id(get(a, "name")) for a in agents
            }
        return self._agent_names[app]

    def list_conversations(self, app: str, filter: str | None = None, sources: list[str] | None = None,
                           page_size: int = 100):
        """Yield conversation metadata (no turns). ``filter`` is AIP-160 over snake_case fields
        such as ``start_time``, ``end_time``, ``update_time`` and ``turn_count``."""
        params: dict = {"pageSize": page_size}
        if filter:
            params["filter"] = filter
        if sources:
            params["sources"] = sources
        yield from self._pages(f"{self.parent}/apps/{app}/conversations", "conversations", params)

    def get_conversation(self, app: str, conversation: str) -> dict:
        return self._get(f"{self.parent}/apps/{app}/conversations/{conversation}")

    def read_turns(self, app: str, conversation: str) -> list[dict]:
        """All turns of one conversation in the converter's shape."""
        return turns_of_conversation(self.get_conversation(app, conversation), self.agent_names(app))


def time_filter(start: str | None = None, end: str | None = None, field: str = "start_time") -> str | None:
    """An AIP-160 filter for conversations whose ``field`` is in [start, end), RFC 3339 strings."""
    parts = []
    if start:
        parts.append(f'{field} >= "{start}"')
    if end:
        parts.append(f'{field} < "{end}"')
    return " AND ".join(parts) or None
