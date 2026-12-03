"""Pilot: a few requests to learn the response format of both endpoint routes.

Answers four questions before any parser is written:
- Does /v1/context return a document name or other metadata?
- How many chunks per query, and how long are they?
- Does the chat route return the chunks or sources it used?
- Does the same query return the same chunks twice?

The pilot question is used only here and must not enter the test set.
Results are logged to data/raw/pilot.jsonl. Offline by default.
"""

import argparse
import json

import api_client

PILOT_TITLE = "Attention Is All You Need"
PILOT_QUESTION = "What is retrieval-augmented generation and why is it used?"

PILOT_REQUESTS = [
    {"label": "context, exact title", "route": "/v1/context", "payload": {"query": PILOT_TITLE}, "repeat": None},
    {"label": "context, question", "route": "/v1/context", "payload": {"query": PILOT_QUESTION}, "repeat": None},
    {"label": "chat, question", "route": "/v1/chat/completions",
     "payload": {"messages": [{"role": "user", "content": PILOT_QUESTION}]}, "repeat": None},
    {"label": "context, question, repeat 1", "route": "/v1/context", "payload": {"query": PILOT_QUESTION}, "repeat": 1},
    {"label": "chat, question, repeat 1", "route": "/v1/chat/completions",
     "payload": {"messages": [{"role": "user", "content": PILOT_QUESTION}]}, "repeat": 1},
]


def describe_shape(value, depth: int = 0, max_depth: int = 4) -> str:
    """Short outline of a JSON value: keys, types, list lengths, string lengths."""
    indent = "  " * depth
    if isinstance(value, dict):
        if depth >= max_depth:
            return f"{indent}{{...{len(value)} keys}}"
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{indent}{key}:")
                lines.append(describe_shape(item, depth + 1, max_depth))
            else:
                lines.append(f"{indent}{key}: {describe_scalar(item)}")
        return "\n".join(lines)
    if isinstance(value, list):
        if not value:
            return f"{indent}[] (empty list)"
        return f"{indent}list of {len(value)}, first item:\n" + describe_shape(value[0], depth + 1, max_depth)
    return f"{indent}{describe_scalar(value)}"


def describe_scalar(value) -> str:
    if isinstance(value, str):
        preview = value[:60].replace("\n", " ")
        return f"str({len(value)} chars) {preview!r}"
    return f"{type(value).__name__} {value!r}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Send the {len(PILOT_REQUESTS)} pilot requests (both routes, one repeat each) "
            "and print the shape of each response. Offline by default: serves from data/raw/."
        )
    )
    parser.add_argument("--live", action="store_true", help="Send requests that are not cached yet")
    parser.add_argument("--show_body", action="store_true", help="Also print each full response body")
    arguments = parser.parse_args()

    client = api_client.EndpointClient(live=arguments.live)
    count_before = client.request_count
    print(f"Requests logged before: {count_before}")

    for pilot_request in PILOT_REQUESTS:
        try:
            record = client.send(
                pilot_request["route"],
                pilot_request["payload"],
                purpose="pilot",
                question_id="PILOT",
                repeat=pilot_request["repeat"],
            )
        except api_client.NotCachedError as error:
            print(f"\n== {pilot_request['label']}: {error}")
            continue
        source = "cache" if record["from_cache"] else "network"
        print(f"\n== {pilot_request['label']}: HTTP {record['http_status']}, "
              f"{record['latency_seconds']} s, attempt {record['attempt']}, from {source}")
        if record["body"] is not None:
            print(describe_shape(record["body"]))
            if arguments.show_body:
                print(json.dumps(record["body"], indent=2, ensure_ascii=False))
        else:
            print(f"non-JSON body: {str(record.get('body_text'))[:300]!r}  error: {record.get('error')}")

    print(f"\nRequests logged after: {client.request_count} (sent in this run: {client.request_count - count_before})")


if __name__ == "__main__":
    main()
