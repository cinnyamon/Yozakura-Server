"""Backend connection settings, persisted to backend/settings.json.

Defaults target llama.cpp's `llama-server` (OpenAI-compatible API).
LM Studio still works: just set base_url back to http://localhost:1234/v1.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

SETTINGS_FILE = Path(__file__).resolve().parent.parent / "settings.json"

_FIELDS = ("base_url", "api_key", "model")


@dataclass
class Settings:
    base_url: str = "http://localhost:8080/v1"  # llama-server default port
    api_key: str = ""                           # ignored by llama.cpp unless started with --api-key
    model: Optional[str] = None                # None = auto-detect whatever is loaded

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(SETTINGS_FILE.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            data = {}
        return cls(**{k: v for k, v in data.items() if k in _FIELDS})

    def save(self):
        SETTINGS_FILE.write_text(json.dumps(asdict(self), indent=2))
