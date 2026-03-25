from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional


DATASET_COLUMNS: List[str] = [
    "case_id",
    "court_name",
    "court_level",
    "state",
    "decision_date",
    "year",
    "law_basis",
    "order_stage",
    "recipient_type",
    "monthly_amount_awarded",
    "lump_sum_amount_awarded",
    "effective_from_date",
    "maintenance_granted",
    "parallel_maintenance_referenced",
    "husband_income",
    "wife_income",
    "husband_assets",
    "wife_assets",
    "husband_liabilities",
    "wife_liabilities",
    "children_count",
    "custody_status",
    "marriage_duration_years",
    "separation_duration_years",
    "domestic_violence_flag",
    "neglect_flag",
    "medical_expense_flag",
    "standard_of_living_signal",
    "source_text_full",
    "source_text_reasoning_excerpt",
    "source_text_amount_excerpt",
    "label_quality",
    "case_outcome_type",
    "split",
]


@dataclass
class MaintenanceCaseRow:
    case_id: str
    court_name: Optional[str] = None
    court_level: Optional[str] = None
    state: Optional[str] = None
    decision_date: Optional[str] = None
    year: Optional[int] = None
    law_basis: Optional[str] = None
    order_stage: Optional[str] = None
    recipient_type: Optional[str] = None
    monthly_amount_awarded: Optional[float] = None
    lump_sum_amount_awarded: Optional[float] = None
    effective_from_date: Optional[str] = None
    maintenance_granted: Optional[int] = None
    parallel_maintenance_referenced: Optional[int] = None
    husband_income: Optional[float] = None
    wife_income: Optional[float] = None
    husband_assets: Optional[str] = None
    wife_assets: Optional[str] = None
    husband_liabilities: Optional[float] = None
    wife_liabilities: Optional[float] = None
    children_count: Optional[int] = None
    custody_status: Optional[str] = None
    marriage_duration_years: Optional[float] = None
    separation_duration_years: Optional[float] = None
    domestic_violence_flag: Optional[int] = None
    neglect_flag: Optional[int] = None
    medical_expense_flag: Optional[int] = None
    standard_of_living_signal: Optional[str] = None
    source_text_full: Optional[str] = None
    source_text_reasoning_excerpt: Optional[str] = None
    source_text_amount_excerpt: Optional[str] = None
    label_quality: str = "auto"
    case_outcome_type: Optional[str] = None
    split: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        row = asdict(self)
        return {column: row.get(column) for column in DATASET_COLUMNS}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MaintenanceCaseRow":
        allowed = {field.name for field in fields(cls)}
        filtered = {key: raw.get(key) for key in allowed}
        return cls(**filtered)


def validate_row(row: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for required in ("case_id", "source_text_full", "label_quality"):
        if not row.get(required):
            errors.append(f"missing required field: {required}")

    label_quality = row.get("label_quality")
    if label_quality not in {"auto", "reviewed", "gold"}:
        errors.append("label_quality must be one of auto/reviewed/gold")

    maintenance_granted = row.get("maintenance_granted")
    if maintenance_granted not in {None, 0, 1}:
        errors.append("maintenance_granted must be null, 0, or 1")

    recipient_type = row.get("recipient_type")
    if recipient_type and recipient_type not in {
        "wife",
        "child",
        "wife_and_child",
        "other",
    }:
        errors.append("recipient_type has unsupported value")

    order_stage = row.get("order_stage")
    if order_stage and order_stage not in {"interim", "final"}:
        errors.append("order_stage has unsupported value")

    return errors
