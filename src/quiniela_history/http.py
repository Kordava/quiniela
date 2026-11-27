"""HTTP retrieval for historical pages and downloadable datasets."""

from __future__ import annotations

import time
from pathlib import Path

import requests


class HttpClient:
    """Fetch provider data with a timeout and a pause between requests."""

    def __init__(self, timeout: float = 30.0, pause_seconds: float = 0.5):
        """Configure the HTTP session, timeout and request pacing."""
        self.timeout = timeout
        self.pause_seconds = pause_seconds
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "quiniela-history-mvp/0.1 "
                    "(personal research; low request rate; contact local operator)"
                )
            }
        )

    def get_text(self, url: str) -> str:
        """Fetch a provider response as decoded text."""
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        time.sleep(self.pause_seconds)
        return response.text

    def get_bytes(self, url: str) -> bytes:
        """Fetch the raw bytes of a provider response."""
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        time.sleep(self.pause_seconds)
        return response.content

    def download(self, url: str, path: Path) -> Path:
        """Save a response to disk and create its parent directory as needed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.get_bytes(url))
        return path
