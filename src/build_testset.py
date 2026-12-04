"""Test set construction: document and passage sampling, candidate generation, export.

Subcommands:
  sample    Pick source documents per topic group (quota from data/topic_quota.csv)
            and random body passages per document, using the fixed seed.
            Writes data/sampled_passages.jsonl. Offline, no model calls.
  generate  Ask the small Lehmus model for one question and reference answer per
            sampled passage. Appends to data/generated_candidates.jsonl and skips
            passages already done. Needs the university network or VPN.
            Sends nothing to the endpoint.
  export    Read the two reviewed sheets (data/test_set_review.csv and
            data/test_set_review_handwritten.csv) and write data/test_set.jsonl
            (the final questions) and data/test_set_candidates.jsonl (every
            candidate, kept or dropped, with the reason). Refuses to export a kept
            question that is not marked verified by the reviewer.
  validate  Check data/test_set.jsonl against the test set rules: counts per
            type, quotas, paper age, naming limit, references, verification.

Sampling rules:
- Documents are drawn at random within each topic group, duplicates excluded.
- Passages never cross a page boundary, skip page 1 (title and abstract) when
  the document has enough pages, and skip reference-list text.
- Per document: one passage for a single_hop_specific question, one for a
  single_hop_abstract question, and one containing numbers for a deep_detail
  question. All three are different passages.
"""

import argparse
import csv
import json
import random
import re
import time
import unicodedata
from datetime import datetime, timezone

import openai
import pandas as pd
import pymupdf

import config

INVENTORY_CSV = config.DATA_DIR / "document_inventory.csv"
QUOTA_CSV = config.DATA_DIR / "topic_quota.csv"
SAMPLED_PASSAGES_JSONL = config.DATA_DIR / "sampled_passages.jsonl"
GENERATED_CANDIDATES_JSONL = config.DATA_DIR / "generated_candidates.jsonl"
REVIEW_SINGLE_CSV = config.DATA_DIR / "test_set_review.csv"
REVIEW_HANDWRITTEN_CSV = config.DATA_DIR / "test_set_review_handwritten.csv"
TEST_SET_JSONL = config.DATA_DIR / "test_set.jsonl"
TEST_SET_CANDIDATES_JSONL = config.DATA_DIR / "test_set_candidates.jsonl"

EXPECTED_TYPE_COUNTS = {
    "single_hop_specific": 16,
    "single_hop_abstract": 12,
    "multi_hop": 12,
    "deep_detail": 10,
    "off_domain": 4,
    "in_domain_unanswerable": 6,
    "ambiguous": 4,
}
SINGLE_DOCUMENT_TYPES = ("single_hop_specific", "single_hop_abstract", "deep_detail")
BEHAVIOUR_TYPES = ("off_domain", "in_domain_unanswerable", "ambiguous")
EXPECTED_BEHAVIOURS = ("decline", "correct_premise", "clarify")
MIN_ANSWERABLE_2025_PLUS = 15
MIN_ANSWERABLE_PRE_2025 = 10
MAX_ANSWERABLE_NAMING_PAPER = 25
PILOT_QUESTION = "What is retrieval-augmented generation and why is it used?"
SOURCE_REFERENCE_PATTERN = re.compile(
    r"\b(this (paper|work|study|passage|article)|in this work|the authors|the passage|"
    r"according to the (text|passage|paper)|the provided text|table \d|figure \d)\b",
    flags=re.IGNORECASE,
)

GENERATION_TEMPERATURE = 0.0
GENERATION_MAX_TOKENS = 2048

GENERATION_SYSTEM_PROMPT = """You write test questions for evaluating a question-answering system over a collection of about 180 scientific papers on AI engineering. A user of that system asks questions without knowing which paper holds the answer.

You receive one passage from one paper and a question type. Write exactly one question and its reference answer, using only the passage.

Rules:
1. The passage alone must fully support the answer. Do not use outside knowledge.
2. The question must be self-contained: a reader who has not seen the passage must understand what is asked. Never refer to the source in any way: no "this paper", "this work", "in this work", "here", "the authors", "the passage", "the study", "the proposed method", "the experiments", "Table 3" or "Figure 2".
3. Do not put the paper's title in the question. Name a specific method, system, benchmark or dataset only if the question would be ambiguous without it, and report this in "names_paper_or_method".
4. The reference answer is one to three short sentences of checkable facts. No hedging, no extra background.
5. "supporting_quote" is copied word for word from the passage: the shortest span (one to three sentences) that supports the answer.
6. If the passage cannot support a good question of the requested type (for example it is a figure caption, a table without context, a list of names, garbled text, or has no numbers for a deep_detail question), set "usable" to false, explain why in "unusable_reason", and leave the other fields empty.

Question types:
- single_hop_specific: asks for one concrete fact stated in the passage (what, which, who, when).
- single_hop_abstract: asks why or how something works or was done, answered by reasoning or explanation given in the passage.
- deep_detail: asks for a specific number reported in the passage: an experimental result, a measured value, a dataset size or an experimental setting. The answer must contain the exact figure(s) from the passage. Years, citation numbers, and section, table, figure or equation numbers do not count. If the passage has no such number, the passage is not usable for this type.

Reply with a single JSON object and nothing else:
{"usable": true, "unusable_reason": "", "question": "...", "reference_answer": "...", "supporting_quote": "...", "names_paper_or_method": false}"""

GENERATION_USER_TEMPLATE = """Question type: {question_type}

Paper title (for your information only, do not put it in the question): {title}

Passage (page {page}):
\"\"\"
{passage}
\"\"\""""

MIN_PASSAGE_CHARS = 800
MAX_PASSAGE_CHARS = 1600
MIN_PAGES_TO_SKIP_FIRST_PAGE = 4

# A passage is treated as a reference list when citation markers are dense.
REFERENCE_MARKERS_PER_1000_CHARS = 6
# A passage is numeric enough for a deep_detail question above this density.
MIN_NUMBERS_FOR_DEEP_DETAIL = 6

PASSAGE_TYPES = ("single_hop_specific", "single_hop_abstract", "deep_detail")

REFERENCE_MARKER_PATTERN = re.compile(
    r"et al\.|arXiv|doi\.org|\bdoi:|https?://|\bURL\b|\bpreprint\b|\bProceedings\b|\bProc\.|"
    r"\bConference\b|\bJournal\b|\bpp\.|\bvol\.|\(\d{4}[a-z]?\)|\b(?:19|20)\d\d[a-z]?\.",
    flags=re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d\d[a-z]?(?!\d)")
# A reference list has a publication year every few hundred characters.
REFERENCE_YEARS_PER_1000_CHARS = 4
# In-text citations put names and year together in brackets: "(Zhou et al., 2025)".
# A bracket holding only a year, "(2020)", is reference-list style and does not count.
IN_TEXT_CITATION_PATTERN = re.compile(r"\([^()]*[A-Za-z][^()]*?(?:19|20)\d\d[a-z]?[^()]*\)")
# Body text with author-year citations has most of its years inside such brackets.
MIN_IN_TEXT_YEAR_SHARE_FOR_BODY = 0.5

# Also counts numbers with a unit suffix such as 1.18M, 12k, 3x or 85%.
NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?:%|[kKMBx]\b)?(?![\w])")
# Numbers that are labels, not results: years, citation brackets, and the
# numbers of tables, figures, sections, equations and appendices.
LABEL_NUMBER_PATTERN = re.compile(
    r"(?<!\d)(?:19|20)\d\d[a-z]?(?!\d)"
    r"|\[[\d,\s–-]+\]"
    r"|\b(?:Table|Tab\.|Figure|Fig\.|Section|Sec\.|§|Eq\.|Equation|Appendix|Algorithm|Step|Chapter)\s*\(?[A-Z]?\d+(?:\.\d+)*\)?"
    r"|(?:^|(?<=\s))\d+(?:\.\d+)*\s+(?=[A-Z][A-Z]+\b)",
    flags=re.IGNORECASE,
)


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def page_passages(page_text: str) -> list:
    """Group the text blocks of one page into passages of roughly the target size."""
    blocks = [clean_whitespace(block) for block in re.split(r"\n\s*\n", page_text)]
    blocks = [block for block in blocks if block]
    passages = []
    current = ""
    for block in blocks:
        if current and len(current) + 1 + len(block) > MAX_PASSAGE_CHARS:
            passages.append(current)
            current = ""
        current = f"{current} {block}".strip()
        while len(current) > MAX_PASSAGE_CHARS:
            cut = current.rfind(". ", 0, MAX_PASSAGE_CHARS)
            cut = cut + 1 if cut >= MIN_PASSAGE_CHARS else MAX_PASSAGE_CHARS
            passages.append(current[:cut].strip())
            current = current[cut:].strip()
    if current:
        passages.append(current)
    return [passage for passage in passages if len(passage) >= MIN_PASSAGE_CHARS]


def looks_like_references(passage: str) -> bool:
    """Dense citation markers or dense years mean a reference list, unless most
    years sit inside in-text citations, which marks citation-heavy body text."""
    per_1000_chars = 1000 / len(passage)
    marker_density = len(REFERENCE_MARKER_PATTERN.findall(passage)) * per_1000_chars
    year_count = len(YEAR_PATTERN.findall(passage))
    year_density = year_count * per_1000_chars
    if marker_density < REFERENCE_MARKERS_PER_1000_CHARS and year_density < REFERENCE_YEARS_PER_1000_CHARS:
        return False
    in_text_years = sum(len(YEAR_PATTERN.findall(citation))
                        for citation in IN_TEXT_CITATION_PATTERN.findall(passage))
    in_text_share = in_text_years / year_count if year_count else 0.0
    return in_text_share < MIN_IN_TEXT_YEAR_SHARE_FOR_BODY


def number_count(passage: str) -> int:
    """Numbers that could be results or settings; label numbers are removed first."""
    without_labels = LABEL_NUMBER_PATTERN.sub(" ", passage)
    return len(NUMBER_PATTERN.findall(without_labels))


def body_passages(pdf_path) -> list:
    """All candidate passages of a document, with page numbers (1-based)."""
    with pymupdf.open(pdf_path) as document:
        page_texts = [page.get_text("blocks") for page in document]
    page_count = len(page_texts)
    first_page = 2 if page_count >= MIN_PAGES_TO_SKIP_FIRST_PAGE else 1
    passages = []
    for page_number, blocks in enumerate(page_texts, start=1):
        if page_number < first_page:
            continue
        # Each block is (x0, y0, x1, y1, text, block_no, block_type); type 0 is text.
        page_text = "\n\n".join(block[4] for block in blocks if block[6] == 0)
        for passage in page_passages(page_text):
            if looks_like_references(passage):
                continue
            passages.append({"page": page_number, "text": passage, "numbers": number_count(passage)})
    return passages


def choose_passages(passages: list, rng: random.Random) -> dict:
    """One passage per question type, all different. deep_detail needs numbers."""
    numeric_indexes = [index for index, passage in enumerate(passages)
                       if passage["numbers"] >= MIN_NUMBERS_FOR_DEEP_DETAIL]
    chosen = {}
    if numeric_indexes:
        chosen["deep_detail"] = rng.choice(numeric_indexes)
    remaining = [index for index in range(len(passages)) if index not in chosen.values()]
    rng.shuffle(remaining)
    for passage_type in ("single_hop_specific", "single_hop_abstract"):
        if remaining:
            chosen[passage_type] = remaining.pop()
    return chosen


def sample(arguments) -> None:
    inventory = pd.read_csv(INVENTORY_CSV)
    unique_documents = inventory[inventory["duplicate_of"].isna()]
    quota = pd.read_csv(QUOTA_CSV).set_index("topic_group")["quota"]

    # Documents get their own generator, so passage filters can never change
    # which documents are chosen.
    document_rng = random.Random(config.RANDOM_SEED)
    chosen_doc_ids_by_group = {}
    for topic_group in sorted(quota.index):
        group_documents = unique_documents[unique_documents["topic_group"] == topic_group]
        doc_ids = sorted(group_documents["doc_id"].tolist())
        chosen_doc_ids_by_group[topic_group] = document_rng.sample(doc_ids, int(quota[topic_group]))

    records = []
    for topic_group, chosen_doc_ids in chosen_doc_ids_by_group.items():
        for doc_id in chosen_doc_ids:
            document = inventory.set_index("doc_id").loc[doc_id]
            passages = body_passages(config.PAPERS_DIR / document["file_name"])
            # One generator per document: its passages depend only on seed and doc_id.
            passage_rng = random.Random(f"{config.RANDOM_SEED}-{doc_id}")
            chosen = choose_passages(passages, passage_rng)
            missing_types = [passage_type for passage_type in PASSAGE_TYPES if passage_type not in chosen]
            if missing_types:
                print(f"  doc {doc_id}: no passage for {missing_types} ({len(passages)} passages)")
            for passage_type, passage_index in chosen.items():
                passage = passages[passage_index]
                records.append({
                    "passage_id": f"D{doc_id:03d}-{passage_type}",
                    "doc_id": int(doc_id),
                    "title": document["title"],
                    "topic_group": topic_group,
                    "inventory_category": document["category"],
                    "paper_era": document["paper_era"],
                    "intended_type": passage_type,
                    "page": passage["page"],
                    "passage_index": passage_index,
                    "passages_in_document": len(passages),
                    "number_count": passage["numbers"],
                    "text": passage["text"],
                })

    with open(SAMPLED_PASSAGES_JSONL, "w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    sampled = pd.DataFrame(records)
    documents = sampled.drop_duplicates("doc_id")
    print(f"Seed {config.RANDOM_SEED}: {len(documents)} documents, {len(sampled)} passages "
          f"-> {SAMPLED_PASSAGES_JSONL.relative_to(config.PROJECT_ROOT)}")
    print("Documents per topic group:", documents["topic_group"].value_counts().sort_index().to_dict())
    print("Documents per era:", documents["paper_era"].value_counts().to_dict())
    print("Passages per type:", sampled["intended_type"].value_counts().to_dict())


def parse_json_reply(reply_text: str):
    """Return the JSON object in a model reply, or None if there is none."""
    match = re.search(r"\{.*\}", reply_text or "", flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def letters_and_digits(text: str) -> str:
    """Lower-case letters and digits only, after unfolding ligatures such as 'ﬁ'.

    PDF text keeps ligatures and line-break hyphens ('Hot- PotQA') that a model
    rewrites ('Hot-PotQA'), so the quote check compares letters and digits only.
    """
    unfolded = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[^a-z0-9]", "", unfolded)


def quote_found_in_passage(quote: str, passage: str) -> bool:
    """True when the supporting quote appears in the passage."""
    quote_core = letters_and_digits(quote)
    return bool(quote_core) and quote_core in letters_and_digits(passage)


def load_done_passage_ids() -> set:
    done = set()
    if GENERATED_CANDIDATES_JSONL.exists():
        with open(GENERATED_CANDIDATES_JSONL, encoding="utf-8") as candidates_file:
            for line in candidates_file:
                if line.strip():
                    record = json.loads(line)
                    if record.get("parsed") is not None:
                        done.add(record["passage_id"])
    return done


def generate(arguments) -> None:
    with open(SAMPLED_PASSAGES_JSONL, encoding="utf-8") as passages_file:
        passages = [json.loads(line) for line in passages_file if line.strip()]
    done_passage_ids = load_done_passage_ids()
    to_do = [passage for passage in passages if passage["passage_id"] not in done_passage_ids]
    if arguments.only:
        wanted = set(arguments.only)
        to_do = [passage for passage in to_do if passage["passage_id"] in wanted]
    if arguments.limit is not None:
        to_do = to_do[: arguments.limit]
    print(f"{len(passages)} passages, {len(done_passage_ids)} already generated, {len(to_do)} to do now")
    if not to_do:
        return

    model_id = config.require_setting(arguments.model_setting)
    client = openai.OpenAI(
        base_url=config.require_setting("LEHMUS_API_BASE_URL"),
        api_key=config.require_setting("LEHMUS_API_KEY"),
        timeout=config.JUDGE_TIMEOUT_SECONDS,
        max_retries=0,
    )

    for passage in to_do:
        user_message = GENERATION_USER_TEMPLATE.format(
            question_type=passage["intended_type"],
            title=passage["title"],
            page=passage["page"],
            passage=passage["text"],
        )
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=GENERATION_TEMPERATURE,
                max_tokens=GENERATION_MAX_TOKENS,
            )
        except openai.APIConnectionError:
            print("Could not reach Lehmus. Is the university VPN on? Stopping.")
            return
        except openai.APIError as error:
            print(f"  {passage['passage_id']}: {type(error).__name__}, skipped (rerun to retry)")
            continue
        reply_text = response.choices[0].message.content or ""
        parsed = parse_json_reply(reply_text)
        record = {
            "passage_id": passage["passage_id"],
            "doc_id": passage["doc_id"],
            "intended_type": passage["intended_type"],
            "model_setting": arguments.model_setting,
            "model": model_id,
            "temperature": GENERATION_TEMPERATURE,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "latency_seconds": round(time.perf_counter() - started, 2),
            "finish_reason": response.choices[0].finish_reason,
            "reply_text": reply_text,
            "parsed": parsed,
            "quote_found_in_passage": quote_found_in_passage((parsed or {}).get("supporting_quote"), passage["text"]),
        }
        with open(GENERATED_CANDIDATES_JSONL, "a", encoding="utf-8") as candidates_file:
            candidates_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        status = "unparseable" if parsed is None else ("usable" if parsed.get("usable") else "unusable")
        print(f"  {passage['passage_id']}: {status}, quote found: {record['quote_found_in_passage']}, "
              f"{record['latency_seconds']} s")


def read_review_sheet(path) -> list:
    """Read a reviewed sheet as saved by this project or by Excel (CSV UTF-8)."""
    with open(path, encoding="utf-8-sig", newline="") as sheet_file:
        return list(csv.DictReader(sheet_file))


def parse_bool(value) -> bool:
    """Excel writes TRUE/FALSE, Python writes True/False; empty means False."""
    return str(value).strip().lower() in ("true", "1", "yes")


def choose(reviewer_value: str, suggested_value: str) -> str:
    """An empty reviewer cell means the reviewer accepted the suggestion."""
    return reviewer_value.strip() if reviewer_value and reviewer_value.strip() else suggested_value


def export(arguments) -> None:
    inventory = pd.read_csv(INVENTORY_CSV).set_index("doc_id")
    single_rows = read_review_sheet(REVIEW_SINGLE_CSV)
    handwritten_rows = read_review_sheet(REVIEW_HANDWRITTEN_CSV)

    problems = []
    candidate_records = []
    single_kept = []
    for row in single_rows:
        decision = choose(row["YOUR_decision"], row["suggested_decision"]).lower()
        if decision not in ("keep", "drop"):
            problems.append(f"{row['passage_id']}: decision must be keep or drop, got {decision!r}")
            continue
        kept = decision == "keep"
        reworded = row["YOUR_question_if_reworded"].strip()
        corrected = row["YOUR_reference_if_corrected"].strip()
        candidate_records.append({
            "candidate_id": row["passage_id"],
            "source": "gemma_single_passage",
            "doc_id": int(row["doc_id"]),
            "gemma_usable": parse_bool(row["gemma_usable"]),
            "question": row["question"],
            "reference_answer": row["reference_answer"],
            "question_reworded": reworded or None,
            "reference_corrected": corrected or None,
            "kept": kept,
            "reason": row["YOUR_note"].strip() or row["suggestion_reason"],
        })
        if kept:
            if not parse_bool(row["YOUR_verified"]):
                problems.append(f"{row['passage_id']}: kept but YOUR_verified is not TRUE")
            single_kept.append(row)

    kept_doc_ids = [int(row["doc_id"]) for row in single_kept]
    duplicates = sorted({doc_id for doc_id in kept_doc_ids if kept_doc_ids.count(doc_id) > 1})
    if duplicates:
        problems.append(f"more than one kept question for documents {duplicates}")

    handwritten_kept = []
    for row in handwritten_rows:
        decision = choose(row["YOUR_decision"], "keep").lower()
        kept = decision == "keep"
        candidate_records.append({
            "candidate_id": row["draft_id"],
            "source": "assistant_drafted",
            "doc_id": None,
            "question": row["question"],
            "reference_answer": row["reference_answer"] or None,
            "question_reworded": row["YOUR_question_if_reworded"].strip() or None,
            "reference_corrected": row["YOUR_reference_if_corrected"].strip() or None,
            "kept": kept,
            "reason": row["YOUR_note"].strip() or ("Kept after review." if kept else "Dropped by reviewer."),
        })
        if kept:
            if not parse_bool(row["YOUR_verified"]):
                problems.append(f"{row['draft_id']}: kept but YOUR_verified is not TRUE")
            handwritten_kept.append(row)

    if problems:
        print("Export stopped. Fix these in the review sheets first:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)

    test_records = []
    for row in sorted(single_kept, key=lambda item: int(item["doc_id"])):
        doc_id = int(row["doc_id"])
        evidence_location = row["YOUR_evidence_location"].strip() or f"Page {row['page']}"
        test_records.append({
            "question": choose(row["YOUR_question_if_reworded"], row["question"]),
            "question_type": choose(row["YOUR_type"], row["suggested_type"]),
            "scored_by": "ragas",
            "reference_answer": choose(row["YOUR_reference_if_corrected"], row["reference_answer"]),
            "expected_behaviour": None,
            "source_doc_ids": [doc_id],
            "source_titles": [inventory.loc[doc_id, "title"]],
            "evidence": f"{evidence_location}. \"{row['supporting_quote']}\"",
            "inventory_category": inventory.loc[doc_id, "category"],
            "topic_group": inventory.loc[doc_id, "topic_group"],
            "paper_era": inventory.loc[doc_id, "paper_era"],
            "names_paper": parse_bool(choose(row["YOUR_names_paper"], row["suggested_names_paper"])),
            "origin": "llm_generated_then_verified",
            "candidate_id": row["passage_id"],
        })

    type_order = {"multi_hop": 0, "off_domain": 1, "in_domain_unanswerable": 2, "ambiguous": 3}
    for row in sorted(handwritten_kept, key=lambda item: (type_order[item["question_type"]], item["draft_id"])):
        doc_ids = [int(doc_id) for doc_id in row["source_doc_ids"].split(";") if doc_id.strip()]
        is_behaviour = row["scored_by"] == "behaviour"
        evidence = row["evidence"]
        if row["YOUR_evidence_location"].strip():
            evidence = f"{row['YOUR_evidence_location'].strip()}. {evidence}"
        test_records.append({
            "question": choose(row["YOUR_question_if_reworded"], row["question"]),
            "question_type": row["question_type"],
            "scored_by": row["scored_by"],
            "reference_answer": None if is_behaviour else choose(row["YOUR_reference_if_corrected"], row["reference_answer"]),
            "expected_behaviour": row["expected_behaviour"] if is_behaviour else None,
            "source_doc_ids": doc_ids,
            "source_titles": [inventory.loc[doc_id, "title"] for doc_id in doc_ids],
            "evidence": evidence,
            "inventory_category": " | ".join(inventory.loc[doc_id, "category"] for doc_id in doc_ids) or None,
            "topic_group": " | ".join(inventory.loc[doc_id, "topic_group"] for doc_id in doc_ids) or None,
            "paper_era": row["paper_era"] or None,
            "names_paper": parse_bool(choose(row["YOUR_names_paper"], row["suggested_names_paper"])),
            "origin": "assistant_drafted_then_verified",
            "candidate_id": row["draft_id"],
        })

    with open(TEST_SET_JSONL, "w", encoding="utf-8") as test_set_file:
        for number, record in enumerate(test_records, start=1):
            test_set_file.write(json.dumps({"question_id": f"Q{number:03d}", **record}, ensure_ascii=False) + "\n")
    with open(TEST_SET_CANDIDATES_JSONL, "w", encoding="utf-8") as candidates_file:
        for record in candidate_records:
            candidates_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    kept_count = sum(1 for record in candidate_records if record["kept"])
    print(f"Wrote {len(test_records)} questions to {TEST_SET_JSONL.relative_to(config.PROJECT_ROOT)}")
    print(f"Wrote {len(candidate_records)} candidates ({kept_count} kept) to "
          f"{TEST_SET_CANDIDATES_JSONL.relative_to(config.PROJECT_ROOT)}")


def validate(arguments) -> None:
    with open(TEST_SET_JSONL, encoding="utf-8") as test_set_file:
        records = [json.loads(line) for line in test_set_file if line.strip()]
    answerable = [record for record in records if record["scored_by"] == "ragas"]
    single_document = [record for record in answerable if record["question_type"] in SINGLE_DOCUMENT_TYPES]
    behaviour = [record for record in records if record["scored_by"] == "behaviour"]
    quota = pd.read_csv(QUOTA_CSV).set_index("topic_group")["quota"].to_dict()

    results = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}{': ' + detail if detail else ''}")

    type_counts = pd.Series([record["question_type"] for record in records]).value_counts().to_dict()
    check("64 records", len(records) == 64, str(len(records)))
    check("question IDs unique", len({record["question_id"] for record in records}) == len(records))
    check("questions unique", len({record["question"].strip().lower() for record in records}) == len(records))
    check("counts per type match the plan", type_counts == EXPECTED_TYPE_COUNTS, str(type_counts))
    check("answerable questions have a reference answer",
          all((record["reference_answer"] or "").strip() for record in answerable))
    check("behavioural questions have no reference and a valid expected behaviour",
          all(record["reference_answer"] is None and record["expected_behaviour"] in EXPECTED_BEHAVIOURS
              for record in behaviour))
    check("every question has evidence", all((record["evidence"] or "").strip() for record in records))
    group_counts = pd.Series([record["topic_group"] for record in single_document]).value_counts().to_dict()
    check("single-document topic quota met", group_counts == quota, str(group_counts))
    single_doc_ids = [record["source_doc_ids"][0] for record in single_document]
    check("one single-document question per document", len(single_doc_ids) == len(set(single_doc_ids)))
    multi_hop_doc_ids = [doc_id for record in answerable if record["question_type"] == "multi_hop"
                         for doc_id in record["source_doc_ids"]]
    check("multi-hop questions each use two papers",
          all(len(record["source_doc_ids"]) == 2 for record in answerable if record["question_type"] == "multi_hop"))
    check("multi-hop papers not reused", len(multi_hop_doc_ids) == len(set(multi_hop_doc_ids))
          and not set(multi_hop_doc_ids) & set(single_doc_ids))
    era_counts = pd.Series([record["paper_era"] for record in answerable]).value_counts().to_dict()
    check(f"at least {MIN_ANSWERABLE_2025_PLUS} answerable from 2025+ papers",
          era_counts.get("2025_plus", 0) >= MIN_ANSWERABLE_2025_PLUS, str(era_counts))
    check(f"at least {MIN_ANSWERABLE_PRE_2025} answerable from pre-2025 papers",
          era_counts.get("pre_2025", 0) >= MIN_ANSWERABLE_PRE_2025, str(era_counts))
    naming_count = sum(1 for record in answerable if record["names_paper"])
    check(f"at most {MAX_ANSWERABLE_NAMING_PAPER} answerable questions name the paper or method",
          naming_count <= MAX_ANSWERABLE_NAMING_PAPER, str(naming_count))
    referring = [record["question_id"] for record in records if SOURCE_REFERENCE_PATTERN.search(record["question"])]
    check("no question refers to its source ('this paper', 'according to the text', ...)", not referring, str(referring))
    check("pilot question not in the test set",
          all(record["question"].strip().lower() != PILOT_QUESTION.lower() for record in records))
    documents_touched = len(set(single_doc_ids) | set(multi_hop_doc_ids))
    print(f"INFO  documents touched by answerable questions: {documents_touched}")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the test set: sampling, candidate generation, export.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    sample_parser = subcommands.add_parser(
        "sample",
        help="Pick documents and passages with the fixed seed (offline, no model calls)",
    )
    sample_parser.set_defaults(handler=sample)

    generate_parser = subcommands.add_parser(
        "generate",
        help="One question + reference answer per sampled passage from the small Lehmus model (VPN needed)",
    )
    generate_parser.add_argument("--limit", type=int, default=None,
                                 help="Generate at most this many new candidates (default: all remaining)")
    generate_parser.add_argument("--only", nargs="+", default=None, metavar="PASSAGE_ID",
                                 help="Generate only these passage IDs, e.g. D017-deep_detail")
    generate_parser.add_argument("--model_setting", default="JUDGE_MODEL_SMALL",
                                 choices=["JUDGE_MODEL_SMALL", "JUDGE_MODEL_LARGE"],
                                 help="Which .env model setting to use (default: JUDGE_MODEL_SMALL, Gemma)")
    generate_parser.set_defaults(handler=generate)

    export_parser = subcommands.add_parser(
        "export",
        help="Turn the two reviewed sheets into data/test_set.jsonl and data/test_set_candidates.jsonl (offline)",
    )
    export_parser.set_defaults(handler=export)

    validate_parser = subcommands.add_parser(
        "validate",
        help="Check data/test_set.jsonl against the test set rules (offline)",
    )
    validate_parser.set_defaults(handler=validate)
    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
