"""Collect endpoint responses for a test set: both routes, every question.

For each question, sends (through api_client) one request to /v1/context
with {"query": question} and one to /v1/chat/completions with the question as
a single user message. Every exchange is logged to data/raw/<run_name>.jsonl.

Offline by default: without --live, nothing is sent and the script reports
which question/route pairs are cached and which are missing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import api_client
import config

CONTEXT_ROUTE = "/v1/context"
CHAT_ROUTE = "/v1/chat/completions"


def load_test_set(path: Path) -> list:
    with open(path, encoding="utf-8") as test_set_file:
        return [json.loads(line) for line in test_set_file if line.strip()]


def requests_for(question: dict) -> list:
    """The two requests sent for one question, in sending order."""
    text = question["question"]
    return [
        (CONTEXT_ROUTE, {"query": text}),
        (CHAT_ROUTE, {"messages": [{"role": "user", "content": text}]}),
    ]


def outcome_of(record: dict) -> str:
    status = record.get("http_status")
    if status is None:
        return "network_error"
    return "ok" if 200 <= status < 300 else f"http_{status}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Send every test-set question to /v1/context and /v1/chat/completions (2 requests per "
            "question), logging to data/raw/<run_name>.jsonl. Offline by default: without --live it "
            "only reports what is cached."
        )
    )
    parser.add_argument("--test_set", default=str(config.DATA_DIR / "test_set.jsonl"),
                        help="JSONL test set in the project's format (default: data/test_set.jsonl)")
    parser.add_argument("--run_name", default="main_run",
                        help="Log name: responses go to data/raw/<run_name>.jsonl (default: main_run)")
    parser.add_argument("--live", action="store_true", help="Send requests that are not cached yet")
    parser.add_argument("--only", nargs="+", default=None, metavar="QUESTION_ID",
                        help="Only these question IDs, e.g. Q001 Q002")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions")
    parser.add_argument("--fresh", action="store_true",
                        help="Ask every question again even if it was asked in an earlier run (2 requests per "
                             "question with --live). The run name becomes part of the cache key, so repeating the "
                             "same run name is still free.")
    arguments = parser.parse_args()
    if arguments.fresh and arguments.run_name == "main_run":
        parser.error("--fresh needs its own --run_name, so the submitted main run is never mixed with fresh answers")

    questions = load_test_set(Path(arguments.test_set))
    if arguments.only:
        wanted = set(arguments.only)
        questions = [question for question in questions if question["question_id"] in wanted]
    if arguments.limit is not None:
        questions = questions[: arguments.limit]

    client = api_client.EndpointClient(live=arguments.live)
    count_before = client.request_count
    planned = len(questions) * 2
    print(f"{len(questions)} questions, {planned} question/route pairs. "
          f"Requests logged before: {count_before} of cap {client.request_cap}. Live: {arguments.live}")

    outcomes = Counter()
    not_ok = []
    missing = []
    for question in questions:
        for route, payload in requests_for(question):
            try:
                record = client.send(route, payload, purpose=arguments.run_name,
                                     question_id=question["question_id"],
                                     repeat=f"fresh:{arguments.run_name}" if arguments.fresh else None)
            except api_client.NotCachedError:
                missing.append((question["question_id"], route))
                continue
            except api_client.BudgetExceededError as error:
                print(f"Stopped: {error}")
                break
            outcome = outcome_of(record)
            outcomes[(route, outcome)] += 1
            source = "cache" if record["from_cache"] else "network"
            print(f"  {question['question_id']} {route:<22} {outcome:<14} {record['latency_seconds']:>7} s  "
                  f"attempt {record['attempt']}  {source}")
            if outcome != "ok":
                not_ok.append((question["question_id"], route, outcome))
        else:
            continue
        break

    count_after = client.request_count
    print(f"\nRequests logged after: {count_after} (sent in this run: {count_after - count_before})")
    for (route, outcome), number in sorted(outcomes.items()):
        print(f"  {route:<22} {outcome:<14} {number}")
    if missing:
        print(f"Not cached ({len(missing)} pairs); rerun with --live to send them.")
    if not_ok:
        print(f"Not OK ({len(not_ok)}): {not_ok}")


if __name__ == "__main__":
    main()
