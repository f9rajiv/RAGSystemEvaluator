"""Review sheet for filtering test set candidates.

Writes data/test_set_review.csv: every generated candidate (kept or dropped)
with a suggested decision, type and reason, plus empty YOUR_* columns for the
reviewer's decisions and verification. The suggestions below were drafted
from question quality and the type and topic quotas only, never from
endpoint output. Offline, no model calls.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import config

parser = argparse.ArgumentParser(
    description="Write data/test_set_review.csv (all candidates with suggested keep/drop) for review in Excel."
)
parser.parse_args()
project = config.PROJECT_ROOT
passages = {}
with open(project / "data/sampled_passages.jsonl", encoding="utf-8") as passages_file:
    for line in passages_file:
        record = json.loads(line)
        passages[record["passage_id"]] = record
inventory = {}
with open(project / "data/document_inventory.csv", encoding="utf-8") as inventory_file:
    for row in csv.DictReader(inventory_file):
        inventory[int(row["doc_id"])] = row

# Suggested keeps: passage_id -> (final type, names paper or method, reason / note for the reviewer)
KEEP = {
    "D001-single_hop_specific": ("single_hop_specific", False, "Clear, general fact. The deep_detail candidate (28.4 BLEU) was not suggested: the pilot showed a chunk quoting that exact figure."),
    "D008-single_hop_abstract": ("single_hop_abstract", False, "Self-contained how-question about agent memory."),
    "D015-single_hop_abstract": ("single_hop_abstract", False, "Good contrast question (symbolic vs neural agency). Moved to abstract to meet the type quota."),
    "D016-deep_detail": ("deep_detail", True, "Three exact figures; names Logic-of-Thought."),
    "D025-deep_detail": ("deep_detail", False, "Exact regression values. Consider adding context, e.g. 'in a study of students and a virtual teaching assistant'."),
    "D028-single_hop_specific": ("single_hop_abstract", True, "It is a how-question, so relabelled single_hop_abstract. Names HyDE."),
    "D030-deep_detail": ("deep_detail", False, "NEEDS REWORDING: 'the three produced datasets' is not self-contained. Say which study (number embeddings in language models)."),
    "D036-single_hop_abstract": ("single_hop_abstract", True, "Why-question with a short answer; names the model."),
    "D055-deep_detail": ("deep_detail", True, "Two models, two figures each, from a table. Check the table carefully."),
    "D056-single_hop_specific": ("single_hop_specific", False, "Clear and general."),
    "D057-single_hop_abstract": ("single_hop_abstract", True, "Why-question with figures; names Hermes."),
    "D062-single_hop_specific": ("single_hop_specific", True, "Names ChatDev, which is also doc 73 in the collection: a doc-73 chunk would also be a correct source."),
    "D063-single_hop_abstract": ("single_hop_abstract", True, "Good why-question; names two benchmarks."),
    "D064-single_hop_abstract": ("single_hop_abstract", True, "Good why/how question. Page 23, not the page-6 chunk seen in the pilot."),
    "D069-single_hop_abstract": ("single_hop_abstract", False, "How-question about a pipeline. Answer has several steps: check it is complete."),
    "D078-deep_detail": ("deep_detail", False, "NEEDS REWORDING: say which review, e.g. 'In a review of synthetic persona experiments in LLM research, ...'."),
    "D081-single_hop_specific": ("single_hop_specific", True, "Clear fact; names Deliberate Lab."),
    "D083-deep_detail": ("deep_detail", False, "Exact figure (10,000 resamples). Consider adding context (autonomous medical AI agent evaluation)."),
    "D086-deep_detail": ("deep_detail", True, "Only usable candidate for this document. Names RhinoInsight."),
    "D088-deep_detail": ("deep_detail", True, "Table-derived figures: check the row and column carefully."),
    "D093-single_hop_specific": ("single_hop_specific", False, "Interesting fact. Note: the NeurIPS experiment is widely known, so a model may know it from training."),
    "D095-single_hop_specific": ("single_hop_specific", False, "Only usable candidate. NEEDS REWORDING: say which study."),
    "D101-single_hop_specific": ("single_hop_specific", False, "Clear fact about a safety module."),
    "D104-single_hop_specific": ("single_hop_specific", False, "Quote was stitched with '...': check both parts in the PDF."),
    "D112-single_hop_specific": ("single_hop_specific", False, "Specific bug name; check it reads clearly without the paper."),
    "D116-single_hop_specific": ("single_hop_specific", False, "Clear enough; NPC context makes it findable."),
    "D117-single_hop_specific": ("single_hop_specific", False, "Only usable candidate. NEEDS REWORDING: remove 'according to the provided text'."),
    "D135-single_hop_abstract": ("single_hop_abstract", True, "Good why-question; names HLE."),
    "D138-single_hop_abstract": ("single_hop_abstract", False, "Good comparison question. Moved to abstract to meet the type quota."),
    "D146-single_hop_specific": ("single_hop_specific", False, "Clear definition question."),
    "D150-single_hop_specific": ("single_hop_specific", True, "Clear fact; names TDAD."),
    "D154-single_hop_specific": ("single_hop_specific", False, "NEEDS REWORDING: say which study or setting the 54% refers to."),
    "D162-single_hop_abstract": ("single_hop_abstract", False, "Good how-question."),
    "D165-single_hop_specific": ("deep_detail", True, "It asks for a figure (17.33%), so relabelled deep_detail. Names MELON."),
    "D166-single_hop_specific": ("single_hop_specific", False, "Weakest document: all three candidates are obscure. This is the clearest one."),
    "D170-single_hop_abstract": ("single_hop_abstract", False, "Clear why-question about RAG vulnerability."),
    "D180-single_hop_specific": ("deep_detail", True, "It asks for a count (300), so relabelled deep_detail. Names LatentMAS."),
    "D183-single_hop_specific": ("single_hop_specific", False, "NEEDS REWORDING: remove 'according to the text'."),
}

# Specific reasons for dropping a usable candidate; otherwise the reason is "another candidate kept".
DROP_REASONS = {
    "D001-deep_detail": "Pilot showed a chunk quoting this exact figure (28.4 BLEU); dropped to keep selection independent of system output.",
    "D001-single_hop_abstract": "Actually a specific fact (checkpoint averaging), not a how/why question.",
    "D016-single_hop_abstract": "Quote not found exactly in passage.",
    "D025-single_hop_specific": "Names 'JW', which a user would not know.",
    "D030-single_hop_specific": "The question gives away the answer (circular).",
    "D036-deep_detail": "Not self-contained ('the first replan').",
    "D055-single_hop_specific": "Trivial code detail (a function name).",
    "D055-single_hop_abstract": "Reference answer looks inaccurate ('eliminates the need for retrieval').",
    "D057-deep_detail": "A math exercise from an example, not content about AI engineering.",
    "D062-deep_detail": "Figure-derived numbers; quote not found exactly.",
    "D063-single_hop_specific": "Unclear table value (MMLU-Pro score of 31).",
    "D064-deep_detail": "Not self-contained (an example task description).",
    "D069-single_hop_specific": "Not self-contained ('an agent' in which setup?).",
    "D078-single_hop_specific": "Acknowledgements and funding, not content.",
    "D081-deep_detail": "Trivial (participant compensation).",
    "D081-single_hop_abstract": "Speculative future-work statement.",
    "D088-single_hop_abstract": "About a code snippet; quote not found exactly.",
    "D093-deep_detail": "Obscure list of scores from an appendix.",
    "D112-deep_detail": "Not self-contained ('Group B', 'Group C').",
    "D112-single_hop_abstract": "Not self-contained ('Group D', 'Group C').",
    "D116-single_hop_abstract": "Not self-contained ('the architecture described').",
    "D135-single_hop_specific": "Not self-contained ('the guidelines').",
    "D138-deep_detail": "A formula rather than a reported number.",
    "D146-deep_detail": "Eight values in one answer: too long for a short reference.",
    "D150-deep_detail": "Table of status codes; quote not found exactly.",
    "D154-deep_detail": "Not self-contained ('the Information axis').",
    "D166-deep_detail": "Not self-contained (W and P schedule).",
    "D166-single_hop_abstract": "Garbled formula from pseudocode; quote not found exactly.",
    "D170-single_hop_specific": "Not self-contained ('described in the metadata').",
    "D180-deep_detail": "Table-derived; quote not found exactly.",
}

COLUMNS = [
    "review_order", "doc_id", "title", "topic_group", "paper_era", "passage_id", "page",
    "gemma_usable", "suggested_decision", "suggested_type", "suggested_names_paper", "suggestion_reason",
    "question", "reference_answer", "supporting_quote", "quote_found_in_passage",
    "YOUR_decision", "YOUR_question_if_reworded", "YOUR_reference_if_corrected", "YOUR_type", "YOUR_names_paper",
    "YOUR_evidence_location", "YOUR_verified", "YOUR_note",
    "pdf_file", "passage_text", "intended_type", "gemma_names_flag", "gemma_unusable_reason",
]

kept_by_doc = {int(passage_id[1:4]): passage_id for passage_id in KEEP}
rows = []
with open(project / "data/generated_candidates.jsonl", encoding="utf-8") as candidates_file:
    for line in candidates_file:
        record = json.loads(line)
        parsed = record["parsed"] or {}
        passage = passages[record["passage_id"]]
        passage_id = record["passage_id"]
        usable = bool(parsed.get("usable"))
        if passage_id in KEEP:
            suggested_type, names_paper, reason = KEEP[passage_id]
            decision = "keep"
        else:
            suggested_type, names_paper = "", ""
            decision = "drop"
            if not usable:
                reason = "Gemma marked it unusable: " + parsed.get("unusable_reason", "")
            else:
                reason = DROP_REASONS.get(passage_id, "")
                other = kept_by_doc.get(record["doc_id"])
                reason = (reason + " " if reason else "") + f"One question per document; suggested keep for this document: {other}."
        rows.append({
            "doc_id": record["doc_id"],
            "title": passage["title"],
            "topic_group": passage["topic_group"],
            "paper_era": passage["paper_era"],
            "passage_id": passage_id,
            "page": passage["page"],
            "gemma_usable": usable,
            "suggested_decision": decision,
            "suggested_type": suggested_type,
            "suggested_names_paper": names_paper,
            "suggestion_reason": reason,
            "question": parsed.get("question", ""),
            "reference_answer": parsed.get("reference_answer", ""),
            "supporting_quote": parsed.get("supporting_quote", ""),
            "quote_found_in_passage": record["quote_found_in_passage"],
            "pdf_file": inventory[record["doc_id"]]["file_name"],
            "passage_text": passage["text"],
            "intended_type": record["intended_type"],
            "gemma_names_flag": parsed.get("names_paper_or_method", ""),
            "gemma_unusable_reason": parsed.get("unusable_reason", ""),
        })

assert len(KEEP) == 38 and len(kept_by_doc) == 38, "one keep per document"
rows.sort(key=lambda row: (row["doc_id"], row["suggested_decision"] != "keep", row["passage_id"]))
for order, row in enumerate(rows, start=1):
    row["review_order"] = order
    for column in COLUMNS:
        row.setdefault(column, "")

output_path = project / "data/test_set_review.csv"
# utf-8-sig adds a byte-order mark so Excel reads special characters correctly.
with open(output_path, "w", encoding="utf-8-sig", newline="") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

kept = [row for row in rows if row["suggested_decision"] == "keep"]

print(f"rows: {len(rows)}, suggested keeps: {len(kept)}")
print("keep types:", dict(Counter(row["suggested_type"] for row in kept)))
print("keep names_paper:", sum(1 for row in kept if row["suggested_names_paper"] is True))
print("keep eras:", dict(Counter(row["paper_era"] for row in kept)))
print("keep topic groups:", dict(sorted(Counter(row["topic_group"] for row in kept).items())))
print("keeps needing rewording:", [row["passage_id"] for row in kept if "NEEDS REWORDING" in row["suggestion_reason"]])
print("keeps with quote not found:", [row["passage_id"] for row in kept if not row["quote_found_in_passage"]])
print(f"written: {output_path}")
