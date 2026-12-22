"""Where loop mode keeps its position: a local file, or a Cloud Storage object (``gs://``).

A scheduled job (Cloud Run job, cron) has no disk that outlives a run, so it keeps the state
in Cloud Storage. Two runs can overlap if one runs long; each save is conditional on the
object not having changed since it was read, so the slower run's save is dropped instead of
moving the position back. Nothing is lost when that happens: the next run starts from the
saved position, and turns already exported are refused by LangSmith as duplicates.
"""
from __future__ import annotations

import json
import os
from urllib.parse import quote

EMPTY = {"version": 1, "apps": {}}
STORAGE_API = "https://storage.googleapis.com"


class StateConflict(Exception):
    """The state object changed after it was read; another export saved first."""


def _split(url: str) -> tuple[str, str]:
    bucket, _, name = url[len("gs://"):].partition("/")
    if not bucket or not name:
        raise SystemExit(f"state location {url!r} must look like gs://<bucket>/<object>")
    return bucket, name


class GcsState:
    """Read and conditionally write one JSON object in Cloud Storage."""

    def __init__(self, url: str, session=None):
        self.bucket, self.name = _split(url)
        self.session = session
        self.generation = "0"  # "0" means: create only if it does not exist yet

    def _session(self):
        if self.session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_write"])
            self.session = AuthorizedSession(credentials)
        return self.session

    def load(self) -> dict:
        url = f"{STORAGE_API}/storage/v1/b/{self.bucket}/o/{quote(self.name, safe='')}"
        response = self._session().get(url, params={"alt": "media"}, timeout=60)
        if response.status_code == 404:
            self.generation = "0"
            return json.loads(json.dumps(EMPTY))
        if response.status_code >= 300:
            raise RuntimeError(f"reading gs://{self.bucket}/{self.name}: HTTP {response.status_code}: {response.text[:200]}")
        self.generation = response.headers.get("x-goog-generation", "0")
        return response.json()

    def save(self, state: dict) -> None:
        url = f"{STORAGE_API}/upload/storage/v1/b/{self.bucket}/o"
        response = self._session().post(
            url, params={"uploadType": "media", "name": self.name, "ifGenerationMatch": self.generation},
            data=json.dumps(state, indent=1, sort_keys=True).encode("utf-8"),
            headers={"Content-Type": "application/json"}, timeout=60,
        )
        if response.status_code == 412:
            raise StateConflict(f"gs://{self.bucket}/{self.name} was changed by another export")
        if response.status_code >= 300:
            raise RuntimeError(f"writing gs://{self.bucket}/{self.name}: HTTP {response.status_code}: {response.text[:200]}")
        self.generation = str(response.json().get("generation", self.generation))


class FileState:
    def __init__(self, path: str):
        self.path = path

    def load(self) -> dict:
        if not os.path.exists(self.path):
            return json.loads(json.dumps(EMPTY))
        with open(self.path) as handle:
            return json.load(handle)

    def save(self, state: dict) -> None:
        temporary = f"{self.path}.tmp"
        with open(temporary, "w") as handle:
            json.dump(state, handle, indent=1, sort_keys=True)
        os.replace(temporary, self.path)


def open_state(location: str, session=None):
    return GcsState(location, session) if location.startswith("gs://") else FileState(location)
