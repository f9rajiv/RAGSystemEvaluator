"""Lehmus smoke test: send one tiny request to each Lehmus model.

Checks that the VPN, key and model IDs work before any evaluation depends on
them. Sends 3 requests to Lehmus and 0 to the RAG endpoint.

The result (no URL, no key) is written to results/lehmus_smoke_test.json.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import openai

import config

CHAT_PROMPT = "Reply with the single word: ok"
EMBEDDING_TEXT = "Retrieval-augmented generation."


def scrub_secrets(text: str) -> str:
    """Remove the base URL and key from an error message before showing it."""
    for name in ("LEHMUS_API_BASE_URL", "LEHMUS_API_KEY"):
        secret_value = config.get_setting(name)
        if secret_value:
            text = text.replace(secret_value, f"<{name}>")
    return text


def describe_error(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)
    status_part = f" (HTTP {status_code})" if status_code else ""
    return scrub_secrets(f"{type(error).__name__}{status_part}: {error}")[:300]


def check_chat_model(client: openai.OpenAI, role: str, model_id: str) -> dict:
    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": CHAT_PROMPT}],
            temperature=config.JUDGE_TEMPERATURE,
            max_tokens=512,  # reasoning models spend tokens before answering
        )
    except Exception as error:  # report any failure, never retry
        return {
            "role": role,
            "model": model_id,
            "ok": False,
            "latency_seconds": round(time.perf_counter() - started, 2),
            "error": describe_error(error),
        }
    reply_text = (response.choices[0].message.content or "").strip()
    return {
        "role": role,
        "model": model_id,
        "ok": bool(reply_text),
        "latency_seconds": round(time.perf_counter() - started, 2),
        "reply": reply_text[:100],
        "finish_reason": response.choices[0].finish_reason,
    }


def check_embedding_model(client: openai.OpenAI, model_id: str) -> dict:
    started = time.perf_counter()
    try:
        response = client.embeddings.create(model=model_id, input=EMBEDDING_TEXT)
    except Exception as error:
        return {
            "role": "embedding",
            "model": model_id,
            "ok": False,
            "latency_seconds": round(time.perf_counter() - started, 2),
            "error": describe_error(error),
        }
    vector = response.data[0].embedding
    return {
        "role": "embedding",
        "model": model_id,
        "ok": len(vector) > 0,
        "latency_seconds": round(time.perf_counter() - started, 2),
        "embedding_dimensions": len(vector),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Send one tiny request to each Lehmus model (large judge, small judge, "
            "embedding). Needs the university VPN and a filled .env. "
            "Makes 0 requests to the RAG endpoint."
        )
    )
    parser.add_argument(
        "--output",
        default=str(config.RESULTS_DIR / "lehmus_smoke_test.json"),
        help="Where to write the result (default: results/lehmus_smoke_test.json)",
    )
    arguments = parser.parse_args()

    try:
        client = openai.OpenAI(
            base_url=config.require_setting("LEHMUS_API_BASE_URL"),
            api_key=config.require_setting("LEHMUS_API_KEY"),
            timeout=60,
            max_retries=0,
        )
        checks = [
            check_chat_model(client, "judge_large", config.require_setting("JUDGE_MODEL_LARGE")),
            check_chat_model(client, "judge_small", config.require_setting("JUDGE_MODEL_SMALL")),
            check_embedding_model(client, config.require_setting("EMBEDDING_MODEL")),
        ]
    except config.MissingSettingError as error:
        print(f"Setup problem: {error}")
        return 2

    for check in checks:
        status = "OK  " if check["ok"] else "FAIL"
        detail = check.get("reply") or check.get("embedding_dimensions") or check.get("error")
        print(f"{status} {check['role']:<12} {check['model']:<40} {check['latency_seconds']:>6}s  {detail}")

    network_error_markers = ("Connection", "Timeout")
    if any(
        marker in check.get("error", "")
        for check in checks
        for marker in network_error_markers
    ):
        print("Could not reach Lehmus. Is the university VPN on?")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "all_ok": all(check["ok"] for check in checks),
        "checks": checks,
    }
    with open(arguments.output, "w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
    print(f"Written to {arguments.output}")
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
