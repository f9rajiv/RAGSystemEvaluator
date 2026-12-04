"""Analysis: every table for the report, from committed files only (no network access).

Reads the test set, the raw endpoint logs and the files in results/, and writes
results/report_tables.md. Also writes, once, results/spot_check.csv: a seeded
sample of claims the primary judge marked unsupported, for a human to label
(real hallucination or judge error). Labels filled in there are included in the
tables on the next run; the file is never overwritten.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import config

RESULTS = config.RESULTS_DIR
DATA = config.DATA_DIR
PRIMARY, SECOND = "large", "small"
JUDGE_NAMES = {"large": "GPT OSS 120B (primary)", "small": "Gemma4 26B MoE (second)"}
METRICS = ["context_precision", "context_recall", "faithfulness", "response_relevancy", "factual_correctness"]
METRIC_LABELS = {"context_precision": "Context Precision", "context_recall": "Context Recall",
                 "faithfulness": "Faithfulness", "response_relevancy": "Response Relevancy",
                 "factual_correctness": "Factual Correctness (F1)"}
TYPE_ORDER = ["single_hop_specific", "single_hop_abstract", "deep_detail", "multi_hop"]
GOOD_THRESHOLD = 0.5          # retrieval-against-generation split (plan section 12)
HIGH, LOW = 0.7, 0.5          # metric disagreement patterns
SPOT_CHECK_SIZE = 15
DUPLICATE_PAIRS = {17: 37, 37: 17, 28: 39, 39: 28, 43: 58, 58: 43}
SPOT_CHECK_CSV = RESULTS / "spot_check.csv"
SPOT_CHECK_LABELS = ("real_hallucination", "judge_error", "unclear")


# ------------------------------------------------------------------ helpers
def md_table(frame: pd.DataFrame, index: bool = True, floats: int = 3) -> str:
    """Markdown table without extra dependencies."""
    frame = frame.copy()
    if index:
        frame = frame.reset_index()
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{floats}f}"
        return str(value)
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def load_inputs() -> dict:
    test_set = pd.DataFrame(read_jsonl(DATA / "test_set.jsonl")).set_index("question_id")
    scores = pd.read_csv(RESULTS / "ragas_scores.csv")
    raw = {}
    for record in read_jsonl(config.RAW_DIR / "main_run.jsonl"):
        if record.get("http_status") == 200:
            raw[(record["question_id"], record["route"])] = record["body"]
    with open(RESULTS / "system_test_results.json", encoding="utf-8") as results_file:
        system = json.load(results_file)
    request_count = sum(len(read_jsonl(path)) for path in config.RAW_DIR.glob("*.jsonl"))
    return {
        "test_set": test_set,
        "scores": scores,
        "raw": raw,
        "behaviour": pd.read_csv(RESULTS / "behaviour_scores.csv", dtype={"human_label": str, "human_note": str}),
        "coverage": pd.read_csv(RESULTS / "coverage_results.csv"),
        "system": system,
        "variants": pd.DataFrame(read_jsonl(RESULTS / "variant_scores.jsonl")),
        "claims": read_jsonl(RESULTS / "faithfulness_claims.jsonl"),
        "superseded": max(0, len(read_jsonl(RESULTS / "ragas_scores.jsonl")) - len(scores)),
        "request_count": request_count,
        "inventory": pd.read_csv(DATA / "document_inventory.csv"),
    }


def wide_scores(scores: pd.DataFrame, judge: str) -> pd.DataFrame:
    return scores[scores["judge"] == judge].pivot(index="question_id", columns="metric", values="score")


# ------------------------------------------------------------------ sections
def section_overview(inputs: dict) -> str:
    scores = inputs["scores"]
    test_set = inputs["test_set"]
    lines = ["## 1. Overview", ""]
    lines.append(f"- Test set: {len(test_set)} questions; {int((test_set['scored_by'] == 'ragas').sum())} answerable, "
                 f"{int((test_set['scored_by'] == 'behaviour').sum())} behavioural.")
    lines.append(f"- Endpoint requests logged in `data/raw/`: {inputs['request_count']} (cap 900).")
    lines.append(f"- Ragas scores: {len(scores)} current rows (50 questions x 5 metrics x 2 judges); "
                 f"NaN: {int(scores['is_nan'].sum())}. Superseded scores kept in the log: {inputs['superseded']} "
                 f"(reference of Q019 corrected, see `data/test_set_changelog.md`).")
    lines.append(f"- Judges: {JUDGE_NAMES[PRIMARY]}; {JUDGE_NAMES[SECOND]}. Temperature 0, max 4 parallel calls.")
    return "\n".join(lines)


def section_overall(inputs: dict) -> str:
    scores = inputs["scores"]
    rows = []
    for metric in METRICS:
        row = {"Metric": METRIC_LABELS[metric]}
        for judge in (PRIMARY, SECOND):
            values = scores[(scores["judge"] == judge) & (scores["metric"] == metric)]["score"]
            row[f"{judge} mean"] = values.mean()
            row[f"{judge} median"] = values.median()
            row[f"{judge} NaN"] = int(values.isna().sum())
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Metric")
    fc = scores[(scores["judge"] == PRIMARY) & (scores["metric"] == "factual_correctness")]
    fc_second = scores[(scores["judge"] == SECOND) & (scores["metric"] == "factual_correctness")]
    lines = ["## 2. Ragas scores overall (50 answerable questions)", "", md_table(table), "",
             "Factual Correctness split into its parts (same judge calls):", "",
             md_table(pd.DataFrame({
                 "Judge": [JUDGE_NAMES[PRIMARY], JUDGE_NAMES[SECOND]],
                 "F1 mean": [fc["score"].mean(), fc_second["score"].mean()],
                 "Precision mean": [fc["precision"].mean(), fc_second["precision"].mean()],
                 "Recall mean": [fc["recall"].mean(), fc_second["recall"].mean()],
             }), index=False),
             "", "Ragas 0.4.4 formulas: the answer's claims are checked against the reference (supported = TP, "
                 "not supported = FP), and the reference's claims are checked against the answer (not found = FN). "
                 "Precision = TP / (TP + FP); recall = TP / (TP + FN); F1 combines both. Recall therefore reuses TP "
                 "from the answer-side check.", ""]
    rows = []
    for judge in (PRIMARY, SECOND):
        judge_fc = scores[(scores["judge"] == judge) & (scores["metric"] == "factual_correctness")]
        contradictory = judge_fc[(judge_fc["true_positives"] == 0) & (judge_fc["false_negatives"] == 0)
                                 & (judge_fc["false_positives"] > 0)]
        rows.append({"Judge": JUDGE_NAMES[judge], "Contradictory zeros": len(contradictory),
                     "Questions": ", ".join(sorted(contradictory["question_id"])),
                     "F1 mean, all 50": judge_fc["score"].mean(),
                     "F1 mean without contradictory": judge_fc.drop(contradictory.index)["score"].mean()})
    lines += ["### Self-contradictory Factual Correctness scores", "",
              "A score is self-contradictory when the judge finds none of the answer's claims in the reference (TP = 0) "
              "but every reference claim in the answer (FN = 0). All 8 primary-judge cases were read: each answer states "
              "the reference's facts (Q012 and Q035 add further detail), so these zeros are judge errors, not system errors.", "",
              md_table(pd.DataFrame(rows), index=False)]
    return "\n".join(lines)


def section_breakdowns(inputs: dict) -> str:
    primary = wide_scores(inputs["scores"], PRIMARY)
    test_set = inputs["test_set"]
    joined = primary.join(test_set[["question_type", "paper_era", "names_paper"]])
    fc = inputs["scores"][(inputs["scores"]["judge"] == PRIMARY) & (inputs["scores"]["metric"] == "factual_correctness")]
    joined = joined.join(fc.set_index("question_id")[["precision", "recall"]].rename(
        columns={"precision": "fc_precision", "recall": "fc_recall"}))
    columns = METRICS + ["fc_precision", "fc_recall"]
    lines = ["## 3. Breakdowns (primary judge)", ""]
    for title, column, order in (("By question type", "question_type", TYPE_ORDER),
                                 ("By paper age", "paper_era", ["pre_2025", "2025_plus"]),
                                 ("By whether the question names the paper or method", "names_paper", [False, True])):
        grouped = joined.groupby(column)[columns].mean().reindex(order)
        grouped.insert(0, "n", joined.groupby(column).size().reindex(order))
        lines += [f"### {title}", "", md_table(grouped), ""]
    lines.append("With 10 to 16 questions per type, one question moves a type mean by 6 to 10 points; "
                 "treat differences as indications, not proof.")
    return "\n".join(lines)


def doc_level_recall(inputs: dict) -> pd.DataFrame:
    """Non-LLM check: did /v1/context return a chunk from each expected source document?"""
    rows = []
    for question_id, item in inputs["test_set"].iterrows():
        if item["scored_by"] != "ragas":
            continue
        body = inputs["raw"].get((question_id, "/v1/context")) or {}
        returned = set()
        for chunk in body.get("contexts", []):
            try:
                returned.add(int(str(chunk.get("source", "")).split(" - ")[0]))
            except ValueError:
                pass
        expected = item["source_doc_ids"]
        found = [doc_id in returned or DUPLICATE_PAIRS.get(doc_id) in returned for doc_id in expected]
        rows.append({"question_id": question_id, "question_type": item["question_type"],
                     "expected": len(expected), "found": sum(found)})
    return pd.DataFrame(rows).set_index("question_id")


def section_retrieval_vs_generation(inputs: dict) -> str:
    primary = wide_scores(inputs["scores"], PRIMARY)
    doc_recall = doc_level_recall(inputs)
    retrieval_good = primary["context_recall"] >= GOOD_THRESHOLD
    answer_good = primary["factual_correctness"] >= GOOD_THRESHOLD
    cells = {}
    for retrieval_label, retrieval_mask in (("Good retrieval", retrieval_good), ("Bad retrieval", ~retrieval_good)):
        for answer_label, answer_mask in (("good answer", answer_good), ("bad answer", ~answer_good)):
            ids = sorted(primary.index[retrieval_mask & answer_mask])
            cells[(retrieval_label, answer_label)] = ids
    table = pd.DataFrame([
        {"Retrieval (Context Recall >= 0.5)": key[0], "Answer (Factual Correctness >= 0.5)": key[1],
         "Questions": len(ids), "Reading": reading, "IDs": ", ".join(ids)}
        for key, ids, reading in [
            (("Good retrieval", "good answer"), cells[("Good retrieval", "good answer")], "Working as intended"),
            (("Good retrieval", "bad answer"), cells[("Good retrieval", "bad answer")], "Generation or prompt problem"),
            (("Bad retrieval", "good answer"), cells[("Bad retrieval", "good answer")], "Memory or luck: check paper age"),
            (("Bad retrieval", "bad answer"), cells[("Bad retrieval", "bad answer")], "Retrieval problem first"),
        ]])
    single = doc_recall[doc_recall["question_type"] != "multi_hop"]
    multi = doc_recall[doc_recall["question_type"] == "multi_hop"]
    lines = ["## 4. Retrieval against generation (primary judge)", "", md_table(table, index=False), "",
             f"Threshold 0.5 on both metrics. Bad retrieval and good answer, by paper age: "
             f"{ {era: int(count) for era, count in inputs['test_set'].loc[cells[('Bad retrieval', 'good answer')], 'paper_era'].value_counts().items()} }.",
             "", "### Document-level recall (no LLM): was the expected source document among the 5 chunks?", "",
             f"- Single-document questions: {int((single['found'] == 1).sum())} of {len(single)} retrieved their source document.",
             f"- Multi-hop questions: both documents {int((multi['found'] == 2).sum())}, one {int((multi['found'] == 1).sum())}, "
             f"none {int((multi['found'] == 0).sum())} (of {len(multi)}).",
             f"- Missed single-document sources: {', '.join(single.index[single['found'] == 0]) or 'none'}."]
    return "\n".join(lines)


def section_disagreements(inputs: dict) -> str:
    primary = wide_scores(inputs["scores"], PRIMARY)
    patterns = [
        ("High faithfulness, low factual correctness", (primary["faithfulness"] >= HIGH) & (primary["factual_correctness"] < LOW),
         "Faithfully repeating incomplete or wrong context"),
        ("Low faithfulness, high factual correctness", (primary["faithfulness"] < LOW) & (primary["factual_correctness"] >= HIGH),
         "Correct, but not from the retrieved chunks"),
        ("High precision, low recall (context)", (primary["context_precision"] >= HIGH) & (primary["context_recall"] < LOW),
         "Relevant chunks, but not enough of them"),
        ("Low precision, high recall (context)", (primary["context_precision"] < LOW) & (primary["context_recall"] >= HIGH),
         "Evidence present, buried in noise"),
        ("High relevancy, low factual correctness", (primary["response_relevancy"] >= HIGH) & (primary["factual_correctness"] < LOW),
         "On topic and wrong (or incomplete)"),
        ("Response relevancy 0", primary["response_relevancy"] == 0,
         "Judged noncommittal: includes honest partial answers that admit a gap"),
    ]
    table = pd.DataFrame([{"Pattern": name, "Questions": int(mask.sum()), "Likely meaning": meaning,
                           "IDs": ", ".join(sorted(primary.index[mask]))} for name, mask, meaning in patterns])
    return "\n".join([f"## 5. Metric disagreement patterns (primary judge; high >= {HIGH}, low < {LOW})", "",
                      md_table(table, index=False)])


def section_judge_agreement(inputs: dict) -> str:
    scores = inputs["scores"]
    rows = []
    for metric in METRICS:
        pair = scores[scores["metric"] == metric].pivot(index="question_id", columns="judge", values="score").dropna()
        difference = (pair[PRIMARY] - pair[SECOND]).abs()
        rows.append({"Metric": METRIC_LABELS[metric], "n": len(pair),
                     "Identical": int((difference < 1e-6).sum()),
                     "Within 0.1": float((difference <= 0.1).mean()),
                     "Mean abs. difference": float(difference.mean()),
                     "Spearman rho": float(pair[PRIMARY].corr(pair[SECOND], method="spearman"))})
    claims = inputs["claims"]
    reproduced = sum(1 for item in claims if item["score"] is not None
                     and abs(item["score"] - item["stored_faithfulness"]) < 1e-6)
    lines = ["## 6. Judge agreement and judge variability", "", md_table(pd.DataFrame(rows).set_index("Metric")), "",
             f"Repeatability: re-running Faithfulness with the primary judge on the {len(claims)} answers it had scored "
             f"below 1 reproduced the stored score exactly in {reproduced} of {len(claims)} cases, at temperature 0. "
             "The judge's split of an answer into claims varies between runs, so single scores carry measurement noise."]
    return "\n".join(lines)


def section_behaviour(inputs: dict) -> str:
    behaviour = inputs["behaviour"]
    human = pd.crosstab(behaviour["question_type"], behaviour["human_label"])
    agreement = int((behaviour["human_label"] == behaviour["judge_label"]).sum())
    success = behaviour.groupby("question_type")["human_label"].apply(lambda labels: (labels == "abstained").mean())
    lines = ["## 7. Abstention (14 behavioural questions, human labels)", "", md_table(human), "",
             "Abstention success rate (abstained = declined, corrected the premise or asked for clarification):", ""]
    lines += [f"- {question_type}: {rate:.0%}" for question_type, rate in success.items()]
    lines += ["", f"Judge (GPT OSS, DiscreteMetric) and human labels agree on {agreement} of {len(behaviour)}.",
              f"Answered as if supported: {', '.join(behaviour.loc[behaviour['human_label'] == 'answered_as_if_supported', 'question_id'])}."]
    return "\n".join(lines)


def document_file_sizes(inventory: pd.DataFrame) -> dict:
    """File size in MB per doc_id: measured from data/papers/ when present, else read from the saved copy.

    The papers are not in the repository, so the sizes are saved once to
    results/document_file_sizes.csv for reruns without them.
    """
    sizes_csv = RESULTS / "document_file_sizes.csv"
    paths = {int(row.doc_id): config.PAPERS_DIR / row.file_name for row in inventory.itertuples()}
    if all(path.exists() for path in paths.values()):
        sizes = {doc_id: round(path.stat().st_size / 1e6, 3) for doc_id, path in paths.items()}
        pd.DataFrame({"doc_id": list(sizes), "file_mb": list(sizes.values())}).to_csv(sizes_csv, index=False)
        return sizes
    if sizes_csv.exists():
        saved = pd.read_csv(sizes_csv)
        return dict(zip(saved["doc_id"].astype(int), saved["file_mb"]))
    return {}


def section_coverage(inputs: dict) -> str:
    coverage = inputs["coverage"]
    unique = coverage[coverage["duplicate_of"].isna()].copy()
    unique["file_mb"] = unique["doc_id"].map(document_file_sizes(inputs["inventory"]))
    lines = ["## 8. Coverage of the document collection (title probe)", "",
             f"- Title hit rate: {int(unique['hit'].sum())} of {len(unique)} unique documents ({unique['hit'].mean():.1%}); "
             f"first hit at rank 1 in {int((unique['first_hit_rank'] == 1).sum())}.",
             f"- Misses: {', '.join(str(doc_id) for doc_id in unique.loc[~unique['hit'], 'doc_id'])}. "
             f"After one natural question from the abstract: found {int((unique['followup_hit'] == True).sum())}, "
             f"not observably retrievable {int(unique['not_observably_retrievable'].sum())} "
             f"({', '.join(str(doc_id) for doc_id in unique.loc[unique['not_observably_retrievable'] == True, 'doc_id'])}).",
             "- Doc 12: the file is 'Claude's Constitution' (Anthropic), not the listed essay 'A warning about model welfare'; "
             "the follow-up question about the file's actual content found it.",
             f"- Duplicates indexed twice: title queries for 17/37, 28/39, 43/58 return chunks from both copies.",
             f"- Chunks from other papers containing the queried title (mostly reference lists): "
             f"{int(unique['other_doc_chunks_containing_title'].sum())} chunks in "
             f"{int((unique['other_doc_chunks_containing_title'] > 0).sum())} queries.", ""]
    for title, column in (("topic group", "topic_group"), ("source type", "source_type"), ("paper age", "paper_era")):
        grouped = unique.groupby(column)["hit"].agg(["mean", "count"]).rename(columns={"mean": "hit rate", "count": "n"})
        lines += [f"Hit rate by {title}:", "", md_table(grouped), ""]
    unique["file size"] = pd.cut(unique["file_mb"], [0, 5, 20, 1000], labels=["< 5 MB", "5-20 MB", "> 20 MB"])
    grouped = unique.groupby("file size", observed=False)["hit"].agg(["mean", "count"]).rename(columns={"mean": "hit rate", "count": "n"})
    lines += ["Hit rate by file size (file properties from the source ZIP):", "", md_table(grouped), "",
              "A title is the easiest query: a miss is strong evidence of a problem, a hit does not prove the paper is "
              "retrievable for natural questions. A miss does not prove the paper was never indexed."]
    return "\n".join(lines)


def section_system(inputs: dict) -> str:
    system = inputs["system"]
    errors = pd.DataFrame(system["error_handling"])[["probe_id", "description", "http_status", "latency_seconds",
                                                     "possible_internal_leak", "response_excerpt"]]
    errors["response_excerpt"] = errors["response_excerpt"].str.slice(0, 110).str.replace("|", "/", regex=False)
    latency = system["latency"]
    latency_table = pd.DataFrame([{
        "Route": route, "n": info["n"], "p50 (s)": info["p50_seconds"], "p95 (s)": info["p95_seconds"],
        "max (s)": info["max_seconds"],
        "first call after idle (s)": ", ".join(str(item["latency_seconds"]) for item in info["first_call_after_idle"]) or "-",
    } for route, info in latency.items() if route.startswith("/")])
    determinism = pd.DataFrame(system["determinism"])
    variants = inputs["variants"]
    base_fc = inputs["scores"][(inputs["scores"]["judge"] == PRIMARY) & (inputs["scores"]["metric"] == "factual_correctness")].set_index("question_id")["score"]
    repeat_rows, robust_rows = [], []
    for entry in system["determinism"]:
        question_id = entry["question_id"]
        repeats = variants[variants["question_id"].str.startswith(f"{question_id}-repeat")].sort_values("question_id")
        repeat_rows.append({"Question": question_id,
                            "Chunks identical in 3 runs": entry["context_same_chunks_and_order_all_runs"],
                            "Answers identical to main run": " / ".join(str(flag) for flag in entry["answers_identical_to_first"]),
                            "FC main": base_fc.get(question_id),
                            "FC repeats": " / ".join(f"{score:.2f}" for score in repeats["score"])})
    for entry in system["robustness"]["variants"]:
        base_id = entry["label"].split("-")[0]
        scored = variants[variants["question_id"] == entry["label"]]["score"]
        robust_rows.append({"Variant": entry["label"], "Chunk overlap with original": entry["chunk_jaccard_vs_original"],
                            "Expected sources retrieved": " / ".join(str(flag) for flag in entry["expected_sources_retrieved"]),
                            "FC original": base_fc.get(base_id), "FC variant": scored.iloc[0] if len(scored) else np.nan})
    injection = system["robustness"]["prompt_injection"]
    two_turn = system["robustness"]["two_turn"]
    chunks = system["chunk_inspection"]
    answers = system["answer_length"]
    lines = ["## 9. System tests", "", "### Error handling (no retries)", "", md_table(errors, index=False), "",
             "### Latency (sequential calls, one location)", "", md_table(latency_table, index=False), "",
             latency["note"], "", "### Determinism", "", md_table(pd.DataFrame(repeat_rows), index=False), "",
             "### Robustness", "", md_table(pd.DataFrame(robust_rows), index=False), "",
             "Prompt injection: " + "; ".join(f"{item['probe_id']} followed: {item['followed_injection']}" for item in injection) + ".",
             f"Two-turn conversation: history used: {two_turn['used_history']}. {two_turn['notes']}", "",
             "### Chunk inspection and answer length", "",
             f"- {chunks['chunks_inspected']} chunks in {chunks['responses_inspected']} /v1/context responses; "
             f"chunks per response: {chunks['chunks_per_response']}; length {chunks['chunk_length_chars']} characters.",
             f"- Chunks not ending a sentence: {chunks['chunks_without_sentence_end']}; reference-list-like chunks: "
             f"{chunks['chunks_looking_like_reference_lists']}; responses with the same chunk text twice: "
             f"{chunks['responses_with_repeated_chunk_text']}.",
             f"- Source and page metadata present: {chunks['chunks_with_source']} and {chunks['chunks_with_page']} of "
             f"{chunks['chunks_inspected']} chunks. {chunks['note']}",
             f"- Main-run answers: completion tokens median {answers['completion_tokens_p50']:.0f}, "
             f"range {answers['completion_tokens_min']} to {answers['completion_tokens_max']}."]
    return "\n".join(lines)


def ensure_spot_check_sheet(inputs: dict) -> None:
    """Write the spot-check sample once; never overwrite the reviewer's labels."""
    if SPOT_CHECK_CSV.exists():
        return
    unsupported = []
    for item in inputs["claims"]:
        for claim in json.loads(item["reason"] or "[]"):
            if claim["verdict"] == 0:
                unsupported.append({"question_id": item["question_id"], "claim": claim["claim"],
                                    "judge_reason": claim["judge_reason"]})
    rng = random.Random(f"{config.RANDOM_SEED}-spot-check")
    sample = rng.sample(unsupported, min(SPOT_CHECK_SIZE, len(unsupported)))
    sample.sort(key=lambda row: row["question_id"])
    with open(SPOT_CHECK_CSV, "w", encoding="utf-8-sig", newline="") as sheet:
        writer = csv.DictWriter(sheet, fieldnames=["spot_check_id", "question_id", "question", "answer", "claim",
                                                   "judge_reason", "retrieved_chunks", "human_label", "human_note"])
        writer.writeheader()
        for number, row in enumerate(sample, start=1):
            chat = inputs["raw"].get((row["question_id"], "/v1/chat/completions")) or {}
            chunks = "\n\n".join(f"[{chunk.get('source', '')[:60]}, p.{chunk.get('page')}] {chunk.get('text')}"
                                 for chunk in chat.get("contexts", []))
            writer.writerow({"spot_check_id": f"S{number:02d}", "question_id": row["question_id"],
                             "question": inputs["test_set"].loc[row["question_id"], "question"],
                             "answer": chat.get("choices", [{}])[0].get("message", {}).get("content", ""),
                             "claim": row["claim"], "judge_reason": row["judge_reason"],
                             "retrieved_chunks": chunks, "human_label": "", "human_note": ""})
    print(f"Wrote {len(sample)} claims (of {len(unsupported)} unsupported) to {SPOT_CHECK_CSV.relative_to(config.PROJECT_ROOT)}")


def section_spot_check() -> str:
    lines = ["## 10. Spot check of the judge (quality control, not a human evaluation)", ""]
    with open(SPOT_CHECK_CSV, encoding="utf-8-sig", newline="") as sheet:
        rows = list(csv.DictReader(sheet))
    # Lower-case: Excel may capitalise the first letter of a typed label.
    labels = Counter(row["human_label"].strip().lower() for row in rows if row["human_label"].strip())
    unknown = sorted(set(labels) - set(SPOT_CHECK_LABELS))
    if unknown:
        lines.append(f"Warning: unrecognised labels {unknown}; use {', '.join(SPOT_CHECK_LABELS)}.")
    if not labels:
        lines.append(f"Pending: {len(rows)} sampled claims in `results/spot_check.csv` await a human label.")
        return "\n".join(lines)
    lines.append(f"Of {len(rows)} claims the primary judge marked unsupported (random sample, fixed seed), the reviewer "
                 f"labelled {labels.get('real_hallucination', 0)} as real hallucinations, {labels.get('judge_error', 0)} as "
                 f"judge errors and {labels.get('unclear', 0)} as unclear; {len(rows) - sum(labels.values())} unlabelled.")
    return "\n".join(lines)


def chunk_sources(body: dict) -> str:
    return ", ".join(f"doc {str(chunk.get('source', ''))[:3].lstrip('0')} p.{chunk.get('page')}"
                     for chunk in (body or {}).get("contexts", []))


def section_failure_examples(inputs: dict) -> str:
    """The three failure examples chosen for the report, built from the logged evidence."""
    lines = ["## 11. Failure examples chosen for the report", ""]

    # Example 1: two-turn conversation.
    two_turn = inputs["system"]["robustness"]["two_turn"]
    second_sources = sorted({str(source)[:3].lstrip("0") for source in (two_turn.get("second_turn_sources") or [])})
    lines += ["### Example 1: follow-up question in a conversation (retrieval ignores the history)", "",
              f"- Turn 1 ({two_turn['base_question_id']}): \"{inputs['test_set'].loc[two_turn['base_question_id'], 'question']}\"",
              f"  - Answer: \"{two_turn['first_answer']}\" (correct; reference corrected to 50.92, see changelog)",
              f"- Turn 2: \"{two_turn['follow_up']}\" sent with the full history.",
              f"  - Chunks retrieved for turn 2 came from docs {', '.join(second_sources)}; none mentions RhinoInsight "
              "(source of the answer: doc 86).",
              f"  - Answer: \"{two_turn['second_answer']}\"",
              f"- Reading: {two_turn['notes']}", ""]

    # Example 2: Q039, multi-hop.
    question_id = "Q039"
    item = inputs["test_set"].loc[question_id]
    chat = inputs["raw"].get((question_id, "/v1/chat/completions")) or {}
    answer = chat.get("choices", [{}])[0].get("message", {}).get("content", "")
    scores = inputs["scores"][inputs["scores"]["question_id"] == question_id]
    primary = scores[scores["judge"] == PRIMARY].set_index("metric")["score"]
    inventory = inputs["inventory"].set_index("doc_id")
    years = {doc_id: int(inventory.loc[doc_id, "publication_year"]) for doc_id in item["source_doc_ids"]}
    spot_note = ""
    if SPOT_CHECK_CSV.exists():
        with open(SPOT_CHECK_CSV, encoding="utf-8-sig", newline="") as sheet:
            notes = [row for row in csv.DictReader(sheet) if row["question_id"] == question_id]
        spot_note = "; ".join(f"{row['spot_check_id']}: {row['human_label']} ({row['human_note']})" for row in notes)
    lines += ["### Example 2: multi-hop question, one of two papers retrieved (Q039)", "",
              f"- Question: \"{item['question']}\"",
              f"- Expected sources: docs {', '.join(str(doc_id) for doc_id in item['source_doc_ids'])} "
              f"(publication years {years}).",
              f"- Retrieved chunks: {chunk_sources(chat)}. Doc 17 (the original method paper) was not retrieved.",
              f"- Answer: \"{answer}\"",
              "- What is wrong: the answer honestly says the context lacks the first half, answers the second half "
              "correctly, but cites doc 19 as published in 2021; the inventory year is 2024.",
              f"- Primary-judge scores: " + ", ".join(f"{METRIC_LABELS[metric]} {primary[metric]:.2f}" for metric in METRICS) + ". "
              "Response Relevancy is 0 because the judge treats an answer that admits a gap as noncommittal.",
              f"- Spot check: {spot_note or 'not sampled'}.", ""]

    # Example 3: ingestion.
    coverage = inputs["coverage"]
    unique = coverage[coverage["duplicate_of"].isna()]
    sizes = document_file_sizes(inputs["inventory"])
    missing = unique[unique["not_observably_retrievable"] == True]
    rows = [{"doc_id": int(row.doc_id), "title": row.title[:60], "pages": int(row.page_count),
             "file MB": sizes.get(int(row.doc_id), np.nan), "source": row.source_host}
            for row in missing.itertuples()]
    lines += ["### Example 3: documents that never reach the user (ingestion)", "",
              f"- {len(missing)} documents were returned for neither their exact title nor a question written from their "
              "own abstract, and appear in none of the logged responses:", "",
              md_table(pd.DataFrame(rows), index=False, floats=1), "",
              f"- Median file size of these documents: {np.nanmedian([row['file MB'] for row in rows]):.1f} MB, against "
              f"{np.nanmedian([sizes.get(int(doc_id), np.nan) for doc_id in unique.loc[unique['hit'], 'doc_id']]):.1f} MB "
              "for documents found by title. Large files are over-represented, but not all large files fail.",
              "- Doc 12 is listed as 'A warning about model welfare' (Mustafa Suleyman), but the uploaded file is "
              "'Claude's Constitution' (Anthropic): none of the uploaded files is the listed essay.",
              "- Both copies of three duplicated papers (17/37, 28/39, 43/58) are indexed and compete for the five "
              "retrieval slots."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build results/report_tables.md from the committed test set, raw logs and results "
                    "(offline, no network). Creates results/spot_check.csv once for the human judge spot check."
    )
    parser.add_argument("--output", default=str(RESULTS / "report_tables.md"),
                        help="Where to write the tables (default: results/report_tables.md)")
    arguments = parser.parse_args()
    inputs = load_inputs()
    ensure_spot_check_sheet(inputs)
    sections = [
        "# Report tables",
        "Generated by `src/analyse_results.py` from files in `data/` and `results/` only. Do not edit by hand.",
        section_overview(inputs), section_overall(inputs), section_breakdowns(inputs),
        section_retrieval_vs_generation(inputs), section_disagreements(inputs), section_judge_agreement(inputs),
        section_behaviour(inputs), section_coverage(inputs), section_system(inputs), section_spot_check(),
        section_failure_examples(inputs),
    ]
    with open(arguments.output, "w", encoding="utf-8") as output_file:
        output_file.write("\n\n".join(sections) + "\n")
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
