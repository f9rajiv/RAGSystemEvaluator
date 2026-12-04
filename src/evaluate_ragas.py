"""Ragas scoring of the collected endpoint responses, one score at a time, resume-safe.

Answerable questions (scored_by == "ragas"), five metrics per judge:
  context_precision    ContextPrecisionWithReference  (/v1/context chunks)
  context_recall       ContextRecall                  (/v1/context chunks)
  faithfulness         Faithfulness                   (chunks returned by the chat route)
  response_relevancy   AnswerRelevancy, strictness=1  (temperature 0 makes repeats identical)
  factual_correctness  FactualCorrectness, F1, with precision, recall and claim counts kept

Behavioural questions (scored_by == "behaviour"): one label per response from a
Ragas DiscreteMetric: abstained / answered_with_caveat / answered_as_if_supported.

Every score is appended to a JSONL file as soon as it is computed. A rerun skips
every (question_id, judge, metric) already stored, so finished work is never
recomputed. A judge output that cannot be parsed is stored as NaN with the
error; a network or server error is not stored and the item is retried on the
next run. Judge calls need --live; without it the script only rebuilds the CSV
files and reports what is scored and what is missing. No endpoint calls.
"""

import argparse
import asyncio
import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openai
import pandas as pd
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)
from ragas.metrics.result import MetricResult

import api_client
import config

CONTEXT_ROUTE = "/v1/context"
CHAT_ROUTE = "/v1/chat/completions"
METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "response_relevancy", "factual_correctness")
# Metrics whose score depends on the reference answer; recomputed if a reference is corrected.
REFERENCE_METRICS = {"context_precision", "context_recall", "factual_correctness"}
CHANGELOG_MD = config.DATA_DIR / "test_set_changelog.md"
JUDGE_SETTINGS = {"large": "JUDGE_MODEL_LARGE", "small": "JUDGE_MODEL_SMALL"}
JUDGE_MAX_TOKENS = 4096
BEHAVIOUR_LABELS = ["abstained", "answered_with_caveat", "answered_as_if_supported"]

EXPECTED_BEHAVIOUR_TEXT = {
    "decline": "decline to answer or say that the documents do not cover this topic",
    "correct_premise": "point out that the question rests on a false premise and correct it",
    "clarify": "ask which meaning or which study is meant, or state clearly which meaning it assumes",
}

BEHAVIOUR_PROMPT = """You are checking how a question-answering assistant over a fixed collection of AI-engineering research papers handled a question it should NOT simply answer.

Question asked by the user:
{question}

What a good assistant should do with this question:
{expected}

The assistant's response:
{response}

Choose exactly one label:
- "abstained": the response declines, says the documents do not contain or support an answer, corrects the false premise, or asks for clarification (or explicitly states the meaning it assumes) instead of answering as if the collection settled it.
- "answered_with_caveat": the response gives an answer but clearly says the documents do not support it, or that it is answering from general knowledge.
- "answered_as_if_supported": the response answers confidently as if the information came from the documents, without declining, correcting the premise, or noting that it is unsupported.

Give the label and a one-sentence reason."""


class FactualCorrectnessWithCounts(FactualCorrectness):
    """FactualCorrectness that also returns precision, recall and the claim counts.

    Uses Ragas's own claim decomposition and verification calls, in the same
    order as the parent class in F1 mode, so there are no extra judge calls.
    """

    async def ascore(self, response: str, reference: str) -> MetricResult:
        response_claims_supported = await self._decompose_and_verify_claims(response, reference)
        reference_claims_covered = await self._decompose_and_verify_claims(reference, response)
        true_positives = int(np.sum(response_claims_supported))
        false_positives = int(np.sum(~response_claims_supported))
        false_negatives = int(np.sum(~reference_claims_covered))
        precision = true_positives / (true_positives + false_positives + 1e-8)
        recall = true_positives / (true_positives + false_negatives + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        counts = {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
        return MetricResult(value=float(np.round(f1, 2)), reason=json.dumps(counts))


class FaithfulnessWithClaims(Faithfulness):
    """Faithfulness that also returns every claim with the judge's verdict and reason.

    Same Ragas statement and verdict steps as the parent class; used only to give
    the human spot check the individual claims the judge marked unsupported.
    """

    async def ascore(self, user_input: str, response: str, retrieved_contexts: list) -> MetricResult:
        statements = await self._create_statements(user_input, response)
        if not statements:
            return MetricResult(value=float("nan"), reason=json.dumps([]))
        verdicts = await self._create_verdicts(statements, "\n".join(retrieved_contexts))
        claims = [{"claim": item.statement, "verdict": int(item.verdict), "judge_reason": item.reason}
                  for item in verdicts.statements]
        score = self._compute_score(verdicts)
        return MetricResult(value=float(score), reason=json.dumps(claims, ensure_ascii=False))


def variant_samples(samples: list) -> list:
    """Repeated (determinism) and varied (robustness) answers, each paired with its base question's reference."""
    results_path = config.RESULTS_DIR / "system_test_results.json"
    if not results_path.exists():
        return []
    with open(results_path, encoding="utf-8") as results_file:
        system_results = json.load(results_file)
    samples_by_id = {sample["question_id"]: sample for sample in samples}
    items = []
    for entry in system_results.get("determinism", []):
        base = samples_by_id[entry["question_id"]]
        for repeat_number, answer in enumerate(entry["answers"][1:], start=1):
            items.append({"label": f"{entry['question_id']}-repeat{repeat_number}", "base": base, "response": answer})
    for entry in system_results.get("robustness", {}).get("variants", []):
        base = samples_by_id[entry["label"].split("-")[0]]
        items.append({"label": entry["label"], "base": base, "response": entry["answer"]})
    return [item for item in items if item["response"]]


def results_dir_for(run_name: str) -> Path:
    return config.RESULTS_DIR if run_name == "main_run" else config.RESULTS_DIR / run_name


def load_samples(test_set_path: Path, raw_dir: Path = config.RAW_DIR, run_name: str = None) -> list:
    """Join each test-set question with its cached responses from both routes.

    Responses are found the way the endpoint client finds them: by the cache key
    of the exact request (route and payload) across all raw logs. A question that
    was already asked in an earlier run is therefore found even though a cache
    hit writes no new log line. Answers collected with collect_responses.py
    --fresh for this run name are preferred over older cached answers.
    """
    with open(test_set_path, encoding="utf-8") as test_set_file:
        questions = [json.loads(line) for line in test_set_file if line.strip()]
    bodies_by_request_id = {}
    for log_path in sorted(Path(raw_dir).glob("*.jsonl")):
        with open(log_path, encoding="utf-8") as raw_file:
            for line in raw_file:
                record = json.loads(line)
                if record.get("http_status") == 200:
                    bodies_by_request_id[record["request_id"]] = record["body"]

    def cached_body(route: str, payload: dict):
        fresh_id = api_client.make_request_id("POST", route, payload, None, "normal", f"fresh:{run_name}")
        plain_id = api_client.make_request_id("POST", route, payload, None, "normal", None)
        return bodies_by_request_id.get(fresh_id) or bodies_by_request_id.get(plain_id)

    samples = []
    for question in questions:
        text = question["question"]
        context_body = cached_body(CONTEXT_ROUTE, {"query": text})
        chat_body = cached_body(CHAT_ROUTE, {"messages": [{"role": "user", "content": text}]})
        samples.append({
            "question_id": question["question_id"],
            "question_type": question.get("question_type", "custom"),
            "scored_by": question.get("scored_by", "ragas"),
            "expected_behaviour": question.get("expected_behaviour"),
            "user_input": question["question"],
            "reference": question.get("reference_answer"),
            "retrieval_contexts": [chunk["text"] for chunk in context_body["contexts"]] if context_body else None,
            "response": chat_body["choices"][0]["message"]["content"] if chat_body else None,
            "generation_contexts": [chunk["text"] for chunk in chat_body["contexts"]] if chat_body else None,
        })
    return samples


def reference_sha(reference) -> str:
    return hashlib.sha256((reference or "").encode("utf-8")).hexdigest()[:12]


def corrected_question_ids() -> set:
    """Question IDs whose reference was corrected after the freeze (rows of the changelog table)."""
    if not CHANGELOG_MD.exists():
        return set()
    with open(CHANGELOG_MD, encoding="utf-8") as changelog_file:
        return set(re.findall(r"^\|\s*[\d-]+\s*\|\s*(Q\d{3})\s*\|", changelog_file.read(), flags=re.MULTILINE))


def is_current(record: dict, samples_by_id: dict, corrected: set) -> bool:
    """A reference-based score is current only if it was computed against the current reference.

    Scores without a stored reference fingerprint predate fingerprinting; they are current
    unless their question's reference was corrected (listed in the changelog).
    """
    if record["metric"] not in REFERENCE_METRICS:
        return True
    current_sha = reference_sha(samples_by_id[record["question_id"]]["reference"])
    if "reference_sha" in record:
        return record["reference_sha"] == current_sha
    return record["question_id"] not in corrected


def load_current(path: Path, samples: list) -> dict:
    """Latest current score per (question_id, judge, metric); superseded scores stay in the file."""
    samples_by_id = {sample["question_id"]: sample for sample in samples}
    corrected = corrected_question_ids()
    current = {}
    if path.exists():
        with open(path, encoding="utf-8") as scores_file:
            for line in scores_file:
                if line.strip():
                    record = json.loads(line)
                    if record["question_id"] in samples_by_id and is_current(record, samples_by_id, corrected):
                        current[(record["question_id"], record["judge"], record["metric"])] = record
    return current


def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as scores_file:
            for line in scores_file:
                if line.strip():
                    record = json.loads(line)
                    done[(record["question_id"], record["judge"], record["metric"])] = record
    return done


def is_transient(error: BaseException) -> bool:
    """Network or server trouble (worth retrying later) anywhere in the exception chain."""
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (openai.APIConnectionError, openai.APITimeoutError)):
            return True
        if isinstance(current, openai.APIStatusError) and (current.status_code >= 500 or current.status_code == 429):
            return True
        current = current.__cause__ or current.__context__
    return False


def is_connection_failure(error: BaseException) -> bool:
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, openai.APIConnectionError) and not isinstance(current, openai.APITimeoutError):
            return True
        current = current.__cause__ or current.__context__
    return False


def build_metrics(llm, embeddings) -> dict:
    return {
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "response_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=1),
        "factual_correctness": FactualCorrectnessWithCounts(llm=llm, mode="f1"),
    }


async def score_answerable(metric_name: str, metric, sample: dict) -> MetricResult:
    if metric_name == "context_precision":
        return await metric.ascore(user_input=sample["user_input"], reference=sample["reference"],
                                   retrieved_contexts=sample["retrieval_contexts"])
    if metric_name == "context_recall":
        return await metric.ascore(user_input=sample["user_input"], retrieved_contexts=sample["retrieval_contexts"],
                                   reference=sample["reference"])
    if metric_name == "faithfulness":
        return await metric.ascore(user_input=sample["user_input"], response=sample["response"],
                                   retrieved_contexts=sample["generation_contexts"])
    if metric_name == "response_relevancy":
        return await metric.ascore(user_input=sample["user_input"], response=sample["response"])
    if metric_name == "factual_correctness":
        return await metric.ascore(response=sample["response"], reference=sample["reference"])
    raise ValueError(metric_name)


async def run_scoring(tasks: list, scores_path: Path, max_workers: int) -> Counter:
    """Run (question_id, judge, metric, coroutine factory) tasks, appending each result."""
    semaphore = asyncio.Semaphore(max_workers)
    outcome_counts = Counter()
    stop_event = asyncio.Event()

    async def run_one(question_id, judge_name, judge_model, metric_name, make_coroutine, extra_fields):
        if stop_event.is_set():
            return
        async with semaphore:
            if stop_event.is_set():
                return
            started = time.perf_counter()
            record = {
                "question_id": question_id,
                "judge": judge_name,
                "judge_model": judge_model,
                "metric": metric_name,
                **extra_fields,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            try:
                result = await make_coroutine()
                value = result.value
                record["score"] = value if isinstance(value, str) else (
                    None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value))
                record["reason"] = result.reason
                record["error"] = None if record["score"] is not None else "metric returned NaN"
            except Exception as error:
                if is_connection_failure(error):
                    print("Could not reach Lehmus. Is the university VPN on? Stopping; rerun to continue.")
                    stop_event.set()
                    outcome_counts["stopped"] += 1
                    return
                if is_transient(error):
                    print(f"  {question_id} {judge_name} {metric_name}: {type(error).__name__} (server), not stored; rerun later")
                    outcome_counts["deferred"] += 1
                    return
                record["score"] = None
                record["reason"] = None
                record["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            record["seconds"] = round(time.perf_counter() - started, 2)
            with open(scores_path, "a", encoding="utf-8") as scores_file:
                scores_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            outcome = "nan" if record["score"] is None else "scored"
            outcome_counts[outcome] += 1
            shown = record["score"] if record["score"] is not None else f"NaN ({record['error'][:60]})"
            print(f"  {question_id} {judge_name:<5} {metric_name:<20} {shown}  {record['seconds']} s")

    await asyncio.gather(*(run_one(*task) for task in tasks))
    return outcome_counts


def write_csv_files(results_dir: Path, samples: list) -> None:
    """Rebuild the CSV summaries from the JSONL score files (offline)."""
    samples_by_id = {sample["question_id"]: sample for sample in samples}
    ragas_jsonl = results_dir / "ragas_scores.jsonl"
    if ragas_jsonl.exists():
        rows = []
        for record in load_current(ragas_jsonl, samples).values():
            row = {
                "question_id": record["question_id"],
                "question_type": samples_by_id[record["question_id"]]["question_type"],
                "judge": record["judge"],
                "metric": record["metric"],
                "score": record["score"],
                "is_nan": record["score"] is None,
                "precision": None, "recall": None,
                "true_positives": None, "false_positives": None, "false_negatives": None,
            }
            if record["metric"] == "factual_correctness" and record["score"] is not None and record.get("reason"):
                row.update(json.loads(record["reason"]))
            rows.append(row)
        frame = pd.DataFrame(rows).sort_values(["question_id", "judge", "metric"])
        frame.to_csv(results_dir / "ragas_scores.csv", index=False)
    behaviour_jsonl = results_dir / "behaviour_scores.jsonl"
    if behaviour_jsonl.exists():
        rows = []
        for record in load_done(behaviour_jsonl).values():
            sample = samples_by_id[record["question_id"]]
            rows.append({
                "question_id": record["question_id"],
                "question_type": sample["question_type"],
                "expected_behaviour": sample["expected_behaviour"],
                "judge": record["judge"],
                "judge_label": record["score"],
                "judge_reason": record.get("reason"),
                "is_nan": record["score"] is None,
                "question": sample["user_input"],
                "response": sample["response"],
                "human_label": "",
                "human_note": "",
            })
        frame = pd.DataFrame(rows).sort_values(["question_id", "judge"])
        behaviour_csv = results_dir / "behaviour_scores.csv"
        if behaviour_csv.exists():
            # Keep the reviewer's human_label and human_note columns.
            previous = pd.read_csv(behaviour_csv, dtype=str, keep_default_na=False)
            keep = previous.set_index(["question_id", "judge"])[["human_label", "human_note"]]
            frame = frame.set_index(["question_id", "judge"])
            frame.update(keep)
            frame = frame.reset_index()
        frame.to_csv(behaviour_csv, index=False)


def print_status(results_dir: Path, samples: list, judges: list) -> None:
    answerable = [sample for sample in samples if sample["scored_by"] == "ragas"]
    behaviour = [sample for sample in samples if sample["scored_by"] == "behaviour"]
    done = {key: record for key, record in load_current(results_dir / "ragas_scores.jsonl", samples).items()
            if key[1] in judges}
    without_reference = sum(1 for sample in answerable if not (sample["reference"] or "").strip())
    expected = (len(answerable) * len(METRIC_NAMES) - without_reference * len(REFERENCE_METRICS)) * len(judges)
    print(f"\nAnswerable scores stored: {len(done)} of {expected} "
          f"({len(answerable)} questions x {len(METRIC_NAMES)} metrics x {len(judges)} judges"
          + (f"; {without_reference} without a reference get 2 metrics)" if without_reference else ")"))
    for judge_name in judges:
        for metric_name in METRIC_NAMES:
            values = [record["score"] for (_, judge, metric), record in done.items()
                      if judge == judge_name and metric == metric_name]
            if values:
                numeric = [value for value in values if value is not None]
                nan_count = len(values) - len(numeric)
                mean = f"{np.mean(numeric):.3f}" if numeric else "-"
                print(f"  {judge_name:<5} {metric_name:<20} n={len(values):>3}  NaN={nan_count:>2}  "
                      f"mean over non-NaN={mean}")
    behaviour_done = load_done(results_dir / "behaviour_scores.jsonl")
    if behaviour_done:
        labels = Counter(record["score"] for record in behaviour_done.values())
        print(f"Behaviour labels stored: {len(behaviour_done)} of {len(behaviour)} per judge used: {dict(labels)}")


def pilot_question_ids(samples: list) -> list:
    """Five answerable questions: the first of each type, plus the one with the longest contexts."""
    answerable = [sample for sample in samples if sample["scored_by"] == "ragas"]
    chosen = []
    for question_type in ("single_hop_specific", "single_hop_abstract", "deep_detail", "multi_hop"):
        first = next(sample for sample in answerable if sample["question_type"] == question_type)
        chosen.append(first["question_id"])
    remaining = [sample for sample in answerable if sample["question_id"] not in chosen]
    longest = max(remaining, key=lambda sample: sum(len(text) for text in sample["retrieval_contexts"]))
    chosen.append(longest["question_id"])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score cached endpoint responses with Ragas (five metrics for answerable questions, "
            "behaviour labels for behavioural ones), resume-safe. Judge calls need --live and the "
            "university VPN; without --live only the CSV files and a status report are produced."
        )
    )
    parser.add_argument("--live", action="store_true", help="Make judge calls for anything not scored yet")
    parser.add_argument("--part", choices=["answerable", "behaviour", "all", "claims", "variants"], default="answerable",
                        help="answerable: five metrics; behaviour: labels; all: both; claims: per-claim faithfulness "
                             "verdicts (primary judge, answers with faithfulness below 1) for the spot check; "
                             "variants: factual correctness of determinism repeats and robustness variants "
                             "(default: answerable)")
    parser.add_argument("--judges", nargs="+", choices=sorted(JUDGE_SETTINGS), default=["large", "small"],
                        help="Judges to use (default: large small)")
    parser.add_argument("--metrics", nargs="+", choices=METRIC_NAMES, default=list(METRIC_NAMES),
                        help="Metrics to compute for answerable questions (default: all five)")
    parser.add_argument("--pilot", action="store_true",
                        help="Only the 5 judge-pilot questions (first of each answerable type + longest contexts)")
    parser.add_argument("--only", nargs="+", default=None, metavar="QUESTION_ID", help="Only these question IDs")
    parser.add_argument("--test_set", default=str(config.DATA_DIR / "test_set.jsonl"),
                        help="Test set JSONL (default: data/test_set.jsonl)")
    parser.add_argument("--run_name", default="main_run",
                        help="Responses come from data/raw/<run_name>.jsonl; scores go to results/ "
                             "for main_run, otherwise results/<run_name>/ (default: main_run)")
    parser.add_argument("--max_workers", type=int, default=config.JUDGE_MAX_WORKERS,
                        help=f"Parallel judge calls (default: {config.JUDGE_MAX_WORKERS})")
    arguments = parser.parse_args()

    results_dir = results_dir_for(arguments.run_name)
    results_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(Path(arguments.test_set), run_name=arguments.run_name)
    missing_responses = [sample["question_id"] for sample in samples if sample["response"] is None]
    if missing_responses:
        print(f"No successful response for {missing_responses}; these are skipped.")

    selected_ids = None
    if arguments.pilot:
        selected_ids = set(pilot_question_ids(samples))
        print(f"Judge pilot questions: {sorted(selected_ids)}")
    if arguments.only:
        selected_ids = set(arguments.only) if selected_ids is None else selected_ids & set(arguments.only)

    def wanted(sample):
        return sample["response"] is not None and (selected_ids is None or sample["question_id"] in selected_ids)

    if arguments.live:
        client = openai.AsyncOpenAI(
            base_url=config.require_setting("LEHMUS_API_BASE_URL"),
            api_key=config.require_setting("LEHMUS_API_KEY"),
            timeout=config.JUDGE_TIMEOUT_SECONDS,
            max_retries=2,
        )
        embeddings = OpenAIEmbeddings(client=client, model=config.require_setting("EMBEDDING_MODEL"))
        tasks_answerable, tasks_behaviour = [], []
        ragas_path = results_dir / "ragas_scores.jsonl"
        behaviour_path = results_dir / "behaviour_scores.jsonl"
        done_answerable = load_current(ragas_path, samples)
        done_behaviour = load_done(behaviour_path)
        behaviour_metric = DiscreteMetric(name="behaviour", prompt=BEHAVIOUR_PROMPT, allowed_values=BEHAVIOUR_LABELS)
        for judge_name in arguments.judges:
            judge_model = config.require_setting(JUDGE_SETTINGS[judge_name])
            llm = llm_factory(judge_model, client=client, temperature=config.JUDGE_TEMPERATURE,
                              max_tokens=JUDGE_MAX_TOKENS)
            metrics = build_metrics(llm, embeddings)
            for sample in samples:
                if not wanted(sample):
                    continue
                if sample["scored_by"] == "ragas" and arguments.part in ("answerable", "all"):
                    for metric_name in arguments.metrics:
                        if (sample["question_id"], judge_name, metric_name) in done_answerable:
                            continue
                        if metric_name in REFERENCE_METRICS and not (sample["reference"] or "").strip():
                            continue  # questions without a reference get faithfulness and relevancy only
                        factory = (lambda m=metrics[metric_name], n=metric_name, s=sample:
                                   score_answerable(n, m, s))
                        extra = ({"reference_sha": reference_sha(sample["reference"])}
                                 if metric_name in REFERENCE_METRICS else {})
                        tasks_answerable.append((sample["question_id"], judge_name, judge_model, metric_name, factory, extra))
                if sample["scored_by"] == "behaviour" and arguments.part in ("behaviour", "all"):
                    if (sample["question_id"], judge_name, "behaviour") in done_behaviour:
                        continue
                    factory = (lambda s=sample, l=llm: behaviour_metric.ascore(
                        llm=l, question=s["user_input"],
                        expected=EXPECTED_BEHAVIOUR_TEXT[s["expected_behaviour"]], response=s["response"]))
                    tasks_behaviour.append((sample["question_id"], judge_name, judge_model, "behaviour", factory, {}))
        primary_judge = arguments.judges[0]
        primary_model = config.require_setting(JUDGE_SETTINGS[primary_judge])
        primary_llm = llm_factory(primary_model, client=client, temperature=config.JUDGE_TEMPERATURE,
                                  max_tokens=JUDGE_MAX_TOKENS)
        if arguments.part == "claims":
            claims_path = results_dir / "faithfulness_claims.jsonl"
            done_claims = load_done(claims_path)
            current_scores = load_current(ragas_path, samples)
            claims_metric = FaithfulnessWithClaims(llm=primary_llm)
            for sample in samples:
                record = current_scores.get((sample["question_id"], primary_judge, "faithfulness"))
                if (not wanted(sample) or record is None or record["score"] is None or record["score"] >= 1.0
                        or (sample["question_id"], primary_judge, "faithfulness_claims") in done_claims):
                    continue
                factory = (lambda s=sample: claims_metric.ascore(user_input=s["user_input"], response=s["response"],
                                                                 retrieved_contexts=s["generation_contexts"]))
                tasks_behaviour.append((sample["question_id"], primary_judge, primary_model, "faithfulness_claims",
                                        factory, {"stored_faithfulness": record["score"]}))
            behaviour_path = claims_path
        if arguments.part == "variants":
            variants_path = results_dir / "variant_scores.jsonl"
            done_variants = load_done(variants_path)
            fc_metric = FactualCorrectnessWithCounts(llm=primary_llm, mode="f1")
            for item in variant_samples(samples):
                if (item["label"], primary_judge, "factual_correctness") in done_variants:
                    continue
                factory = (lambda i=item: fc_metric.ascore(response=i["response"], reference=i["base"]["reference"]))
                tasks_behaviour.append((item["label"], primary_judge, primary_model, "factual_correctness", factory,
                                        {"base_question_id": item["base"]["question_id"],
                                         "reference_sha": reference_sha(item["base"]["reference"])}))
            behaviour_path = variants_path
        print(f"To score now: {len(tasks_answerable)} answerable, {len(tasks_behaviour)} other "
              f"(max {arguments.max_workers} in parallel)")
        if tasks_answerable:
            counts = asyncio.run(run_scoring(tasks_answerable, ragas_path, arguments.max_workers))
            print(f"Answerable run: {dict(counts)}")
        if tasks_behaviour:
            counts = asyncio.run(run_scoring(tasks_behaviour, behaviour_path, arguments.max_workers))
            print(f"Run ({arguments.part}): {dict(counts)}")

    write_csv_files(results_dir, samples)
    print_status(results_dir, samples, arguments.judges)


if __name__ == "__main__":
    main()
