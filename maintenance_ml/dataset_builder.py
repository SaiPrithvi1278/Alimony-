from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .data import read_jsonl, validate_dataset_rows, write_csv, write_jsonl
from .extraction import (
    detect_law_basis,
    detect_maintenance_granted,
    detect_monthly_and_lump_sum_amounts,
    detect_order_stage,
    detect_recipient_type,
    extract_count_feature,
    extract_numeric_feature,
    extract_reasoning_excerpt,
    extract_year_feature,
    flag_from_keywords,
)
from .schema import MaintenanceCaseRow


def stable_case_id(document: Dict) -> str:
    explicit = document.get("case_id") or document.get("citation")
    if explicit:
        return str(explicit)
    digest = hashlib.sha1(
        (document.get("title", "") + "\n" + document.get("text", "")[:500]).encode("utf-8")
    ).hexdigest()
    return f"auto-{digest[:16]}"


def infer_court_level(court_name: Optional[str]) -> Optional[str]:
    if not court_name:
        return None
    lowered = court_name.lower()
    if "supreme court" in lowered:
        return "supreme_court"
    if "high court" in lowered:
        return "high_court"
    if any(term in lowered for term in ["family court", "district court", "sessions court", "civil judge"]):
        return "lower_court"
    return "other"


def infer_case_outcome_type(text: str) -> Optional[str]:
    lowered = text.lower()
    if any(term in lowered for term in ["enhanced", "increased", "modified upward"]):
        return "enhanced"
    if any(term in lowered for term in ["reduced", "modified downward"]):
        return "reduced"
    if any(term in lowered for term in ["set aside", "remanded"]):
        return "set_aside_or_remand"
    if "dismissed" in lowered:
        return "dismissed"
    if "granted" in lowered or "awarded" in lowered:
        return "granted"
    return None


def extract_effective_from_date(text: str) -> Optional[str]:
    match = re.search(
        r"(?:from|with effect from)\s+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def is_in_scope(text: str) -> bool:
    lowered = text.lower()
    keywords = [
        "maintenance",
        "alimony",
        "section 125 crpc",
        "interim maintenance",
        "permanent alimony",
    ]
    return any(keyword in lowered for keyword in keywords)


def build_case_row(document: Dict) -> MaintenanceCaseRow:
    text = document["text"].strip()
    monthly_amount, lump_sum_amount, amount_excerpt = detect_monthly_and_lump_sum_amounts(text)
    maintenance_granted = detect_maintenance_granted(text)
    if maintenance_granted == 0:
        monthly_amount = None
        lump_sum_amount = None
        amount_excerpt = None

    return MaintenanceCaseRow(
        case_id=stable_case_id(document),
        court_name=document.get("court_name"),
        court_level=document.get("court_level") or infer_court_level(document.get("court_name")),
        state=document.get("state"),
        decision_date=document.get("decision_date"),
        year=document.get("year"),
        law_basis=detect_law_basis(text),
        order_stage=detect_order_stage(text),
        recipient_type=detect_recipient_type(text),
        monthly_amount_awarded=monthly_amount,
        lump_sum_amount_awarded=lump_sum_amount,
        effective_from_date=extract_effective_from_date(text),
        maintenance_granted=maintenance_granted,
        parallel_maintenance_referenced=flag_from_keywords(
            text,
            ["parallel proceedings", "another maintenance case", "already receiving maintenance"],
        ),
        husband_income=extract_numeric_feature(text, ["husband income", "respondent income", "husband earns"]),
        wife_income=extract_numeric_feature(text, ["wife income", "petitioner income", "wife earns"]),
        husband_assets="asset_positive" if flag_from_keywords(text, ["multiple properties", "business owner", "substantial assets"]) else None,
        wife_assets="asset_positive" if flag_from_keywords(text, ["wife owns property", "wife has independent assets", "business owned by wife"]) else None,
        husband_liabilities=extract_numeric_feature(text, ["husband liabilities", "respondent liabilities", "outstanding debt"]),
        wife_liabilities=extract_numeric_feature(text, ["wife liabilities", "petitioner liabilities"]),
        children_count=extract_count_feature(text, ["children", "child"]),
        custody_status="wife_custody" if flag_from_keywords(text, ["custody with wife", "wife has custody"]) else (
            "shared_custody" if flag_from_keywords(text, ["shared custody", "joint custody"]) else None
        ),
        marriage_duration_years=extract_year_feature(text, ["marriage", "married"]),
        separation_duration_years=extract_year_feature(text, ["separated", "living separately"]),
        domestic_violence_flag=flag_from_keywords(text, ["domestic violence", "cruelty", "violence"]),
        neglect_flag=flag_from_keywords(text, ["neglect", "failed to maintain", "deserted"]),
        medical_expense_flag=flag_from_keywords(text, ["medical expenses", "treatment costs", "health condition"]),
        standard_of_living_signal="high" if flag_from_keywords(text, ["luxurious lifestyle", "high standard of living", "affluent"]) else None,
        source_text_full=text,
        source_text_reasoning_excerpt=extract_reasoning_excerpt(text),
        source_text_amount_excerpt=amount_excerpt,
        label_quality=document.get("label_quality", "auto"),
        case_outcome_type=infer_case_outcome_type(text),
    )


def deduplicate_rows(rows: List[MaintenanceCaseRow]) -> List[MaintenanceCaseRow]:
    deduped: Dict[Tuple[str, Optional[str], Optional[str]], MaintenanceCaseRow] = {}
    for row in rows:
        key = (row.case_id, row.court_name, row.decision_date)
        deduped[key] = row
    return list(deduped.values())


def build_dataset(input_path: Path, output_dir: Path) -> None:
    rows: List[MaintenanceCaseRow] = []
    for document in read_jsonl(input_path):
        text = document.get("text", "").strip()
        if not text or not is_in_scope(text):
            continue
        rows.append(build_case_row(document))

    rows = deduplicate_rows(rows)
    serializable_rows = [row.to_dict() for row in rows]

    errors = validate_dataset_rows(serializable_rows)
    if errors:
        raise ValueError("dataset validation failed:\n" + "\n".join(errors[:50]))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(serializable_rows, output_dir / "maintenance_cases.jsonl")
    write_csv(serializable_rows, output_dir / "maintenance_cases.csv")

    stats = {
        "rows_total": len(serializable_rows),
        "rows_with_monthly_amount": sum(1 for row in serializable_rows if row.get("monthly_amount_awarded")),
        "rows_granted": sum(1 for row in serializable_rows if str(row.get("maintenance_granted")) == "1"),
        "rows_auto": sum(1 for row in serializable_rows if row.get("label_quality") == "auto"),
    }
    with (output_dir / "dataset_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build maintenance dataset from raw judgment JSONL.")
    parser.add_argument("--input", required=True, help="Path to raw judgments JSONL.")
    parser.add_argument("--output-dir", required=True, help="Directory to write curated dataset.")
    args = parser.parse_args()
    build_dataset(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    main()
