"""Document inventory: one row per document, with source, age and file properties.

Reads the spreadsheet export (data/document_inventory_source.csv) and the
source PDFs (data/papers/), then writes:

- data/document_inventory.csv       one row per spreadsheet entry, unique doc_id
- data/publication_years_nonarxiv.csv  draft years for non-arXiv documents,
                                       to be checked by hand (never overwritten)
- data/topic_quota.csv              single-document question quota per topic group
- data/extraction_failures.csv      documents whose text could not be extracted
- data/papers_text/<doc_id>.txt     extracted text (not committed, copyrighted)

No network calls.
"""

import argparse
import csv
import math
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pymupdf

import config

SOURCE_CSV = config.DATA_DIR / "document_inventory_source.csv"
INVENTORY_CSV = config.DATA_DIR / "document_inventory.csv"
YEARS_CSV = config.DATA_DIR / "publication_years_nonarxiv.csv"
QUOTA_CSV = config.DATA_DIR / "topic_quota.csv"
FAILURES_CSV = config.DATA_DIR / "extraction_failures.csv"
TEXT_DIR = config.DATA_DIR / "papers_text"

SINGLE_DOCUMENT_QUESTIONS = 38
MINIMUM_PER_GROUP = 2
ERA_BOUNDARY_YEAR = 2025
LATEST_PLAUSIBLE_YEAR = 2026

# Below this many characters per page a PDF is probably a scanned image.
SCANNED_CHARS_PER_PAGE = 200
# A full paper is longer than this; less suggests an abstract page only.
SHORT_DOCUMENT_CHARS = 8000

TOPIC_GROUP_BY_CATEGORY = {
    "Fundamentals": "Fundamentals",
    "Prompt Engineering/Context Engineering": "Prompting and human-AI interaction",
    "(Design for) Human-AI Interaction": "Prompting and human-AI interaction",
    "Retrieval-Augmented Generation": "Retrieval-augmented generation",
    "Building Agents": "Building agents",
    "Self-improvement/Evolution": "Building agents",
    "AI Agent Frameworks": "Building agents",
    "Applications: Simulations": "Applications: simulations",
    "Applications: Science": "Applications: science",
    "Evaluating Agents": "Evaluating agents",
    "Challenges: Safety and Security": "Challenges",
    "Challenges: Other": "Challenges",
    "Emergent Abilities and World Models": "Emergent abilities, world models, ethics",
    "Ethics": "Emergent abilities, world models, ethics",
}
OTHER_APPLICATIONS_GROUP = "Applications: other"


def normalise_title(text: str) -> str:
    """Lower-case letters and digits only, for comparing titles with file names."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def topic_group_for(category: str) -> str:
    if category in TOPIC_GROUP_BY_CATEGORY:
        return TOPIC_GROUP_BY_CATEGORY[category]
    if category.startswith("Applications:"):
        return OTHER_APPLICATIONS_GROUP
    raise ValueError(f"Category without a topic group: {category}")


def source_host_for(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.")


def arxiv_id_for(url: str) -> str:
    match = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", url)
    return match.group(1) if match else ""


def year_from_arxiv_id(arxiv_id: str) -> int:
    """New-style arXiv IDs start with YYMM of first submission."""
    return 2000 + int(arxiv_id[:2])


def plausible_years(text: str) -> list:
    years = [int(found) for found in re.findall(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)", text)]
    return [year for year in years if year <= LATEST_PLAUSIBLE_YEAR]


def match_files_to_rows(inventory: pd.DataFrame) -> list:
    """File NNN belongs to spreadsheet row NNN (counted from 1); check the title too."""
    pdf_paths = sorted(config.PAPERS_DIR.glob("*.pdf"))
    files_by_number = {int(path.name[:3]): path for path in pdf_paths}
    matched_names = []
    for doc_id, title in zip(inventory["doc_id"], inventory["title"]):
        path = files_by_number.get(doc_id)
        if path is None:
            matched_names.append("")
            print(f"  no file for doc_id {doc_id}: {title}")
            continue
        file_title = path.stem[6:]  # after "NNN - "
        # File names drop punctuation and may be cut short, so compare as a prefix.
        if not normalise_title(title).startswith(normalise_title(file_title)):
            raise ValueError(f"doc_id {doc_id}: title does not match file {path.name}")
        matched_names.append(path.name)
    extra_numbers = set(files_by_number) - set(inventory["doc_id"])
    if extra_numbers:
        print(f"  files without a spreadsheet row: {sorted(extra_numbers)}")
    return matched_names


def extract_text(pdf_path: Path, text_path: Path) -> dict:
    """Extract all text, save it, and return the file properties."""
    with open(pdf_path, "rb") as pdf_file:
        starts_like_pdf = pdf_file.read(5) == b"%PDF-"
    properties = {
        "file_type": "pdf" if starts_like_pdf else "other",
        "page_count": 0,
        "text_chars": 0,
        "chars_per_page": 0,
        "first_page_text": "",
        "metadata_year": None,
        "extraction_status": "failed",
        "extraction_error": "",
    }
    try:
        with pymupdf.open(pdf_path) as document:
            page_texts = [page.get_text() for page in document]
            creation_date = (document.metadata or {}).get("creationDate", "")
    except Exception as error:
        properties["extraction_error"] = f"{type(error).__name__}: {error}"[:200]
        return properties

    full_text = "\n".join(page_texts)
    with open(text_path, "w", encoding="utf-8") as text_file:
        text_file.write(full_text)

    character_count = len(full_text.strip())
    properties["page_count"] = len(page_texts)
    properties["text_chars"] = character_count
    properties["chars_per_page"] = round(character_count / max(len(page_texts), 1))
    properties["first_page_text"] = page_texts[0] if page_texts else ""
    metadata_years = plausible_years(creation_date[:6])
    properties["metadata_year"] = metadata_years[0] if metadata_years else None

    if character_count == 0:
        properties["extraction_status"] = "no_text"
    elif properties["chars_per_page"] < SCANNED_CHARS_PER_PAGE:
        properties["extraction_status"] = "likely_scanned"
    elif character_count < SHORT_DOCUMENT_CHARS:
        properties["extraction_status"] = "short"
    else:
        properties["extraction_status"] = "ok"
    return properties


def draft_year(url: str, first_page_text: str, metadata_year) -> tuple:
    """Best guess for a non-arXiv year, with the evidence behind it."""
    url_years = plausible_years(url)
    page_years = plausible_years(first_page_text)
    evidence = f"url={url_years or '-'}; page1={sorted(set(page_years)) or '-'}; pdf_metadata={metadata_year or '-'}"
    if url_years:
        return url_years[0], evidence
    if page_years:
        return max(page_years), evidence
    return metadata_year, evidence


def load_or_create_year_drafts(inventory: pd.DataFrame, first_pages: dict, metadata_years: dict) -> pd.DataFrame:
    """Create the hand-check file once; afterwards only read it."""
    if YEARS_CSV.exists():
        print(f"  reading checked years from {YEARS_CSV.name} (not overwritten)")
        return pd.read_csv(YEARS_CSV)
    draft_rows = []
    for row in inventory[inventory["source_type"] == "other"].itertuples():
        year, evidence = draft_year(row.url, first_pages.get(row.doc_id, ""), metadata_years.get(row.doc_id))
        draft_rows.append({
            "doc_id": row.doc_id,
            "title": row.title,
            "url": row.url,
            "year": year,
            "evidence": evidence,
            "verified": False,
        })
    drafts = pd.DataFrame(draft_rows)
    drafts.to_csv(YEARS_CSV, index=False)
    print(f"  wrote {len(drafts)} draft years to {YEARS_CSV.name}, verified=False")
    return drafts


def compute_quota(group_sizes: pd.Series, total_questions: int, minimum: int) -> pd.DataFrame:
    """Proportional allocation with a floor, using the largest remainder method.

    Groups whose proportional share is below the floor get the floor; the
    rest of the questions are shared among the other groups in proportion.
    """
    fixed_groups = {}
    while True:
        open_groups = group_sizes.drop(list(fixed_groups))
        open_questions = total_questions - sum(fixed_groups.values())
        shares = open_groups / open_groups.sum() * open_questions
        newly_fixed = shares[shares < minimum].index
        if len(newly_fixed) == 0:
            break
        for group in newly_fixed:
            fixed_groups[group] = minimum

    floors = shares.apply(math.floor)
    leftover = open_questions - floors.sum()
    remainders = (shares - floors).sort_values(ascending=False)
    for group in remainders.index[:leftover]:
        floors[group] += 1

    quota = {**fixed_groups, **floors.to_dict()}
    table = pd.DataFrame({
        "topic_group": group_sizes.index,
        "unique_documents": group_sizes.values,
        "proportional_share": (group_sizes / group_sizes.sum() * total_questions).round(2).values,
        "quota": [quota[group] for group in group_sizes.index],
    })
    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build data/document_inventory.csv from the spreadsheet export and the "
            "PDFs in data/papers/, extract text, draft non-arXiv years for hand "
            "checking, and compute the topic-group question quota. No network calls."
        )
    )
    parser.add_argument(
        "--skip_extraction",
        action="store_true",
        help="Reuse file properties from an existing inventory instead of re-reading the PDFs",
    )
    arguments = parser.parse_args()

    # The export has a title row above the header row.
    source = pd.read_csv(SOURCE_CSV, skiprows=1)
    inventory = pd.DataFrame({
        "doc_id": range(1, len(source) + 1),
        "sheet_num": source["Num"].astype(int),
        "title": source["Title"].str.strip(),
        "url": source["URL"].str.strip(),
        "category": source["Category"].str.strip(),
    })
    inventory["topic_group"] = inventory["category"].map(topic_group_for)
    inventory["source_host"] = inventory["url"].map(source_host_for)
    inventory["arxiv_id"] = inventory["url"].map(arxiv_id_for)
    inventory["source_type"] = inventory["arxiv_id"].map(lambda arxiv_id: "arxiv" if arxiv_id else "other")

    # Repeated titles: point every later copy at the first one.
    first_doc_id_by_title = {}
    duplicate_of = []
    for doc_id, title in zip(inventory["doc_id"], inventory["title"]):
        key = normalise_title(title)
        duplicate_of.append(first_doc_id_by_title.get(key, ""))
        first_doc_id_by_title.setdefault(key, doc_id)
    inventory["duplicate_of"] = pd.array([doc_id or None for doc_id in duplicate_of], dtype="Int64")

    print("Matching files to spreadsheet rows")
    inventory["file_name"] = match_files_to_rows(inventory)

    print("Extracting text")
    TEXT_DIR.mkdir(exist_ok=True)
    property_rows = []
    first_pages = {}
    metadata_years = {}
    if arguments.skip_extraction and INVENTORY_CSV.exists():
        previous = pd.read_csv(INVENTORY_CSV).set_index("doc_id")
        property_columns = ["file_type", "page_count", "text_chars", "chars_per_page", "extraction_status", "extraction_error"]
        property_rows = previous.loc[inventory["doc_id"], property_columns].to_dict("records")
    else:
        for row in inventory.itertuples():
            if not row.file_name:
                property_rows.append({"extraction_status": "missing_file"})
                continue
            properties = extract_text(config.PAPERS_DIR / row.file_name, TEXT_DIR / f"{row.doc_id:03d}.txt")
            first_pages[row.doc_id] = properties.pop("first_page_text")
            metadata_years[row.doc_id] = properties.pop("metadata_year")
            property_rows.append(properties)
    inventory = pd.concat([inventory, pd.DataFrame(property_rows)], axis=1)

    print("Publication years")
    inventory["publication_year"] = inventory["arxiv_id"].map(lambda arxiv_id: year_from_arxiv_id(arxiv_id) if arxiv_id else None)
    inventory["year_source"] = inventory["arxiv_id"].map(lambda arxiv_id: "arxiv_id" if arxiv_id else "")
    inventory["year_verified"] = inventory["source_type"] == "arxiv"
    year_drafts = load_or_create_year_drafts(inventory, first_pages, metadata_years).set_index("doc_id")
    for doc_id, draft in year_drafts.iterrows():
        row_mask = inventory["doc_id"] == doc_id
        inventory.loc[row_mask, "publication_year"] = draft["year"]
        inventory.loc[row_mask, "year_source"] = "hand_checked" if draft["verified"] else "draft"
        inventory.loc[row_mask, "year_verified"] = bool(draft["verified"])
    inventory["publication_year"] = inventory["publication_year"].astype("Int64")
    inventory["paper_era"] = inventory["publication_year"].map(
        lambda year: "" if pd.isna(year) else ("2025_plus" if year >= ERA_BOUNDARY_YEAR else "pre_2025")
    )

    inventory.to_csv(INVENTORY_CSV, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Wrote {len(inventory)} rows to {INVENTORY_CSV.relative_to(config.PROJECT_ROOT)}")

    failures = inventory[~inventory["extraction_status"].isin(["ok"])]
    failures[["doc_id", "title", "file_name", "page_count", "text_chars", "chars_per_page", "extraction_status", "extraction_error"]].to_csv(FAILURES_CSV, index=False)
    print(f"Wrote {len(failures)} non-ok extractions to {FAILURES_CSV.relative_to(config.PROJECT_ROOT)}")

    unique_documents = inventory[inventory["duplicate_of"].isna()]
    group_sizes = unique_documents["topic_group"].value_counts().sort_index()
    quota = compute_quota(group_sizes, SINGLE_DOCUMENT_QUESTIONS, MINIMUM_PER_GROUP)
    quota.to_csv(QUOTA_CSV, index=False)
    print(f"Wrote quota for {len(quota)} topic groups ({quota['quota'].sum()} questions) to {QUOTA_CSV.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
