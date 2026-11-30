"""
Scraper utility functions: delays, session setup, and checkpoint management.
"""

import json
import os
import random
import time
from pathlib import Path

import requests


def get_random_delay(min_s: float = 2, max_s: float = 5) -> float:
    """Return a random delay in seconds between min_s and max_s."""
    return random.uniform(min_s, max_s)


def setup_session() -> requests.Session:
    """Create a requests.Session with default browser-like headers."""
    session = requests.Session()
    session.headers.update(
        {
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;"
                "q=0.9,image/avif,image/webp,*/*;q=0.8"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Cache-Control": "max-age=0",
        }
    )
    return session


def save_checkpoint(state: dict, path: str | Path) -> None:
    """Persist scraper state to a JSON checkpoint file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, default=str)
    tmp_path.replace(path)


def load_checkpoint(path: str | Path) -> dict | None:
    """Load scraper state from a JSON checkpoint file. Returns None if missing."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
