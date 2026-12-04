"""Review sheet for the hand-written questions (multi-hop and behavioural).

Reads data/multihop_drafts.jsonl and data/behaviour_drafts.json, checks that
every multi-hop evidence quote really occurs on its stated PDF page, and
writes data/test_set_review_handwritten.csv with empty YOUR_* columns for the
reviewer. Offline, no model calls.
"""

import argparse
import csv
import json
import re
import unicodedata

import pandas as pd
import pymupdf

import config

MULTIHOP_DRAFTS = config.DATA_DIR / "multihop_drafts.jsonl"
BEHAVIOUR_DRAFTS = config.DATA_DIR / "behaviour_drafts.json"
INVENTORY_CSV = config.DATA_DIR / "document_inventory.csv"
OUTPUT_CSV = config.DATA_DIR / "test_set_review_handwritten.csv"

COLUMNS = [
    "review_order", "draft_id", "question_type", "scored_by", "question", "reference_answer",
    "expected_behaviour", "source_doc_ids", "source_titles", "paper_era", "topic_groups",
    "suggested_names_paper", "evidence", "all_quotes_found_on_stated_page", "drafter_notes",
    "YOUR_decision", "YOUR_question_if_reworded", "YOUR_reference_if_corrected", "YOUR_names_paper",
    "YOUR_evidence_location", "YOUR_verified", "YOUR_note",
]


def letters_and_digits(text: str) -> str:
    unfolded = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[^a-z0-9]", "", unfolded)


def quote_on_page(pdf_path, page_number: int, quote: str) -> bool:
    with pymupdf.open(pdf_path) as document:
        if not 1 <= page_number <= len(document):
            return False
        page_text = document[page_number - 1].get_text()
    return letters_and_digits(quote) in letters_and_digits(page_text)


def era_for(doc_ids: list, inventory: pd.DataFrame) -> str:
    """pre_2025 only when every source paper is from before 2025."""
    if not doc_ids:
        return ""
    eras = {inventory.loc[doc_id, "paper_era"] for doc_id in doc_ids}
    return "pre_2025" if eras == {"pre_2025"} else "2025_plus"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write data/test_set_review_handwritten.csv from the multi-hop and behavioural drafts, "
                    "checking every multi-hop quote against its stated PDF page."
    )
    parser.parse_args()
    inventory = pd.read_csv(INVENTORY_CSV).set_index("doc_id")

    rows = []
    with open(MULTIHOP_DRAFTS, encoding="utf-8") as drafts_file:
        multihop_drafts = [json.loads(line) for line in drafts_file if line.strip()]
    for draft in sorted(multihop_drafts, key=lambda item: item["pair_id"]):
        evidence_lines = []
        all_found = True
        for item in draft["evidence"]:
            pdf_path = config.PAPERS_DIR / inventory.loc[item["doc_id"], "file_name"]
            found = quote_on_page(pdf_path, int(item["page"]), item["quote"])
            all_found = all_found and found
            section = f", {item['section']}" if item.get("section") else ""
            evidence_lines.append(
                f"[doc {item['doc_id']}, page {item['page']}{section}] {'' if found else '(NOT FOUND ON THIS PAGE) '}\"{item['quote']}\""
            )
        doc_ids = draft["source_doc_ids"]
        rows.append({
            "draft_id": draft["pair_id"],
            "question_type": "multi_hop",
            "scored_by": "ragas",
            "question": draft["question"],
            "reference_answer": draft["reference_answer"],
            "expected_behaviour": "",
            "source_doc_ids": ";".join(str(doc_id) for doc_id in doc_ids),
            "source_titles": " | ".join(inventory.loc[doc_id, "title"] for doc_id in doc_ids),
            "paper_era": era_for(doc_ids, inventory),
            "topic_groups": " | ".join(inventory.loc[doc_id, "topic_group"] for doc_id in doc_ids),
            "suggested_names_paper": draft["names_paper"],
            "evidence": "\n".join(evidence_lines),
            "all_quotes_found_on_stated_page": all_found,
            "drafter_notes": draft.get("notes", ""),
        })

    with open(BEHAVIOUR_DRAFTS, encoding="utf-8") as drafts_file:
        behaviour_drafts = json.load(drafts_file)
    for draft in behaviour_drafts:
        doc_ids = draft["source_doc_ids"]
        rows.append({
            "draft_id": draft["draft_id"],
            "question_type": draft["question_type"],
            "scored_by": "behaviour",
            "question": draft["question"],
            "reference_answer": "",
            "expected_behaviour": draft["expected_behaviour"],
            "source_doc_ids": ";".join(str(doc_id) for doc_id in doc_ids),
            "source_titles": " | ".join(inventory.loc[doc_id, "title"] for doc_id in doc_ids),
            "paper_era": era_for(doc_ids, inventory),
            "topic_groups": " | ".join(inventory.loc[doc_id, "topic_group"] for doc_id in doc_ids),
            "suggested_names_paper": draft["names_paper"],
            "evidence": draft["evidence"],
            "all_quotes_found_on_stated_page": "",
            "drafter_notes": draft.get("notes", ""),
        })

    for order, row in enumerate(rows, start=1):
        row["review_order"] = order
        for column in COLUMNS:
            row.setdefault(column, "")
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    multihop_rows = [row for row in rows if row["question_type"] == "multi_hop"]
    print(f"{len(multihop_rows)} multi-hop, {len(rows) - len(multihop_rows)} behavioural -> "
          f"{OUTPUT_CSV.relative_to(config.PROJECT_ROOT)}")
    print("multi-hop with a quote not found on its page:",
          [row["draft_id"] for row in multihop_rows if not row["all_quotes_found_on_stated_page"]])
    print("multi-hop naming paper or method:", sum(1 for row in multihop_rows if row["suggested_names_paper"] is True))
    print("multi-hop eras:", pd.Series([row["paper_era"] for row in multihop_rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
