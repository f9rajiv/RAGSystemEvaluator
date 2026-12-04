"""Client for the LiteratureExplorer endpoint: cache, budget counter, backoff, timing, logging.

Every call to the endpoint goes through `EndpointClient.send`.

- Cache: each request is keyed by a SHA-256 hash of method, route, body,
  auth mode and repeat number. A stored definitive answer is returned
  without a network call.
- Budget: every network attempt writes exactly one line to data/raw/*.jsonl,
  so the request count is the number of lines there. Sending stops at the cap.
- Backoff: on HTTP 429 or 502 wait 3, 6, 12, 24 seconds, then give up and log.
- Logging: the route only, never the base URL or the Authorization header.
  Every line is scrubbed for the key and host before it is written.
- Offline by default: a cache miss without `live=True` raises NotCachedError.
"""

import argparse
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

import config

WRONG_KEY_FOR_TESTS = "invalid-key-for-error-handling-test"
AUTH_MODES = ("normal", "none", "wrong")
REQUEST_TIMEOUT_SECONDS = 120


class NotCachedError(RuntimeError):
    """The request is not in the cache and the client is offline."""


class BudgetExceededError(RuntimeError):
    """Sending would exceed the request cap."""


def make_request_id(method: str, route: str, payload, raw_body, auth_mode: str, repeat) -> str:
    key_parts = {
        "method": method,
        "route": route,
        "payload": payload,
        "raw_body": raw_body,
        "auth_mode": auth_mode,
        "repeat": repeat,
    }
    canonical = json.dumps(key_parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_definitive(record: dict) -> bool:
    """A record that answers the request for good: an HTTP status that is not retryable."""
    status = record.get("http_status")
    return status is not None and status not in config.RETRY_STATUS_CODES


class EndpointClient:
    def __init__(
        self,
        live: bool = False,
        raw_dir: Path = config.RAW_DIR,
        base_url: str = None,
        api_key: str = None,
        request_cap: int = config.REQUEST_CAP,
        backoff_seconds: tuple = config.BACKOFF_SECONDS,
    ):
        self.live = live
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.request_cap = request_cap
        self.backoff_seconds = backoff_seconds
        self._base_url = base_url
        self._api_key = api_key
        self._write_lock = threading.Lock()
        self._parallel_limit = threading.BoundedSemaphore(config.MAX_PARALLEL_REQUESTS)
        self._cache = {}
        # Last logged attempt with any HTTP status, used for requests sent with retry=False
        # (error probes): for those, a logged 4xx or 5xx is the result, never resent.
        self._last_answered_attempt = {}
        self._request_count = 0
        self._load_raw_logs()

    # ------------------------------------------------------------ state
    def _load_raw_logs(self) -> None:
        for log_path in sorted(self.raw_dir.glob("*.jsonl")):
            with open(log_path, encoding="utf-8") as log_file:
                for line in log_file:
                    if not line.strip():
                        continue
                    self._request_count += 1
                    record = json.loads(line)
                    if is_definitive(record):
                        self._cache[record["request_id"]] = record
                    if record.get("http_status") is not None:
                        self._last_answered_attempt[record["request_id"]] = record

    def _count_logged_requests(self) -> int:
        """Count lines on disk, so requests logged by another process are included."""
        line_count = 0
        for log_path in self.raw_dir.glob("*.jsonl"):
            with open(log_path, encoding="utf-8") as log_file:
                line_count += sum(1 for line in log_file if line.strip())
        return line_count

    @property
    def request_count(self) -> int:
        self._request_count = self._count_logged_requests()
        return self._request_count

    def _secret_strings(self) -> list:
        secrets = []
        base_url = self._base_url or config.get_setting("RAG_API_BASE_URL")
        api_key = self._api_key or config.get_setting("RAG_API_KEY")
        if base_url:
            secrets.append(base_url.rstrip("/"))
            host = urlparse(base_url).netloc
            if host:
                secrets.append(host)
        if api_key:
            secrets.append(api_key)
        return secrets

    def _scrub(self, text: str) -> str:
        for secret in self._secret_strings():
            text = text.replace(secret, "<redacted>")
        return text

    def _append_record(self, purpose: str, record: dict) -> None:
        line = self._scrub(json.dumps(record, ensure_ascii=False))
        log_path = self.raw_dir / f"{purpose}.jsonl"
        with self._write_lock:
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write(line + "\n")
            self._request_count += 1

    # ------------------------------------------------------------ sending
    def send(
        self,
        route: str,
        payload=None,
        purpose: str = "pilot",
        question_id: str = None,
        method: str = "POST",
        auth_mode: str = "normal",
        raw_body: str = None,
        repeat: int = None,
        retry: bool = True,
    ) -> dict:
        """Return the record for this request, from the cache or from the network.

        `payload` is sent as JSON. `raw_body` sends a literal string instead
        (for malformed-JSON probes). `repeat` makes an otherwise identical
        request a separate cache entry (for determinism runs).
        The returned dict has an extra key `from_cache`, not stored in the log.
        """
        if not route.startswith("/"):
            raise ValueError("route must start with '/', e.g. /v1/context")
        if auth_mode not in AUTH_MODES:
            raise ValueError(f"auth_mode must be one of {AUTH_MODES}")

        request_id = make_request_id(method, route, payload, raw_body, auth_mode, repeat)
        if request_id in self._cache:
            return {**self._cache[request_id], "from_cache": True}
        if not retry and request_id in self._last_answered_attempt:
            return {**self._last_answered_attempt[request_id], "from_cache": True}
        if not self.live:
            raise NotCachedError(f"Not cached ({purpose}, {question_id}, {route}). Rerun with --live to send.")

        base_url = (self._base_url or config.require_setting("RAG_API_BASE_URL")).rstrip("/")
        api_key = self._api_key or config.require_setting("RAG_API_KEY")
        headers = {"Content-Type": "application/json"}
        if auth_mode == "normal":
            headers["Authorization"] = f"Bearer {api_key}"
        elif auth_mode == "wrong":
            headers["Authorization"] = f"Bearer {WRONG_KEY_FOR_TESTS}"
        body_bytes = raw_body.encode("utf-8") if raw_body is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )

        waits = list(self.backoff_seconds) if retry else []
        attempt = 0
        while True:
            attempt += 1
            if self.request_count >= self.request_cap:
                raise BudgetExceededError(f"Request cap of {self.request_cap} reached; not sending.")
            record = self._send_once(method, base_url + route, headers, body_bytes)
            record = {
                "request_id": request_id,
                "purpose": purpose,
                "question_id": question_id,
                "route": route,
                "method": method,
                "auth_mode": auth_mode,
                "repeat": repeat,
                "payload": payload,
                "raw_body": raw_body,
                "attempt": attempt,
                **record,
            }
            self._append_record(purpose, record)
            if record["http_status"] is not None:
                self._last_answered_attempt[request_id] = json.loads(self._scrub(json.dumps(record, ensure_ascii=False)))
            if is_definitive(record):
                self._cache[request_id] = json.loads(self._scrub(json.dumps(record, ensure_ascii=False)))
                return {**self._cache[request_id], "from_cache": False}
            retryable = record["http_status"] in config.RETRY_STATUS_CODES
            if not (retryable and waits):
                return {**record, "from_cache": False}
            time.sleep(waits.pop(0))

    def _send_once(self, method: str, url: str, headers: dict, body_bytes) -> dict:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        started = time.perf_counter()
        with self._parallel_limit:
            try:
                response = requests.request(
                    method, url, headers=headers, data=body_bytes, timeout=REQUEST_TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                return {
                    "http_status": None,
                    "latency_seconds": round(time.perf_counter() - started, 3),
                    "timestamp_utc": timestamp,
                    "body": None,
                    "body_text": None,
                    "error": self._scrub(f"{type(error).__name__}: {error}")[:500],
                }
        latency = round(time.perf_counter() - started, 3)
        try:
            body, body_text = response.json(), None
        except ValueError:
            body, body_text = None, response.text
        return {
            "http_status": response.status_code,
            "latency_seconds": latency,
            "timestamp_utc": timestamp,
            "body": body,
            "body_text": body_text,
            "error": None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show the endpoint request count and cache size from data/raw/*.jsonl. Sends nothing."
    )
    parser.parse_args()
    client = EndpointClient(live=False)
    print(f"Requests logged: {client.request_count} of cap {client.request_cap}")
    print(f"Cached definitive answers: {len(client._cache)}")


if __name__ == "__main__":
    main()
