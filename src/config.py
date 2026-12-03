"""Central configuration: paths, limits and secrets.

This is the only module that reads `.env`. Other scripts import the values
from here. Secrets are never printed or written anywhere.

Importing this module never fails when `.env` is missing, so offline scripts
work without keys. Call `require_setting(name)` where a value is needed.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PAPERS_DIR = DATA_DIR / "papers"
RESULTS_DIR = PROJECT_ROOT / "results"
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

# ---------------------------------------------------------------- limits
RANDOM_SEED = 20261203

# Endpoint request budget: about 1,000 in total, refuse after 900.
REQUEST_CAP = 900
MAX_PARALLEL_REQUESTS = 3
BACKOFF_SECONDS = (3, 6, 12, 24)
RETRY_STATUS_CODES = (429, 502)

# Judge settings.
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_WORKERS = 4
JUDGE_TIMEOUT_SECONDS = 180

# ---------------------------------------------------------------- secrets
SETTING_NAMES = (
    "RAG_API_BASE_URL",
    "RAG_API_KEY",
    "LEHMUS_API_BASE_URL",
    "LEHMUS_API_KEY",
    "JUDGE_MODEL_LARGE",
    "JUDGE_MODEL_SMALL",
    "EMBEDDING_MODEL",
)


class MissingSettingError(RuntimeError):
    """Raised when a required `.env` value is empty or absent."""


def get_setting(name: str) -> str:
    """Return a value from the environment, or an empty string."""
    if name not in SETTING_NAMES:
        raise KeyError(f"Unknown setting name: {name}")
    return os.environ.get(name, "").strip()


def require_setting(name: str) -> str:
    """Return a value from the environment, or raise without revealing anything."""
    value = get_setting(name)
    if not value:
        raise MissingSettingError(
            f"{name} is empty. Fill it in .env (see .env.example)."
        )
    return value


def describe_settings() -> dict:
    """Report which settings are filled, without showing any value."""
    return {name: bool(get_setting(name)) for name in SETTING_NAMES}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show which .env settings are filled (values are never shown)."
    )
    parser.parse_args()
    print(f".env file present: {ENV_FILE.exists()}")
    for name, is_filled in describe_settings().items():
        print(f"  {name:<22} {'filled' if is_filled else 'EMPTY'}")


if __name__ == "__main__":
    main()
