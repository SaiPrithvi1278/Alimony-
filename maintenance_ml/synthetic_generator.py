from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


@dataclass(frozen=True)
class CourtProfile:
    court_name: str
    state: str


COURTS: list[CourtProfile] = [
    CourtProfile("Delhi High Court", "Delhi"),
    CourtProfile("Punjab and Haryana High Court", "Punjab"),
    CourtProfile("Family Court Mumbai", "Maharashtra"),
    CourtProfile("Karnataka High Court", "Karnataka"),
    CourtProfile("Madras High Court", "Tamil Nadu"),
    CourtProfile("Rajasthan High Court", "Rajasthan"),
    CourtProfile("Family Court Bengaluru", "Karnataka"),
    CourtProfile("Bombay High Court", "Maharashtra"),
    CourtProfile("Kerala High Court", "Kerala"),
    CourtProfile("Allahabad High Court", "Uttar Pradesh"),
    CourtProfile("Patna High Court", "Bihar"),
    CourtProfile("Gujarat High Court", "Gujarat"),
    CourtProfile("Family Court Jaipur", "Rajasthan"),
    CourtProfile("Calcutta High Court", "West Bengal"),
    CourtProfile("Telangana High Court", "Telangana"),
]

LAW_OPTIONS = [
    "Section 125 CrPC",
    "Protection of Women from Domestic Violence Act",
    "section 25 of the Hindu Marriage Act",
    "section 24 of the Hindu Marriage Act",
]

LABEL_QUALITY_OPTIONS = ["auto", "auto", "auto", "reviewed", "gold"]
STANDARD_OF_LIVING_OPTIONS = [
    "high standard of living",
    "affluent lifestyle",
    "luxurious lifestyle",
]
REASONING_OPTIONS = [
    "school expenses",
    "rent and household needs",
    "rising cost of living",
    "medical expenses",
    "treatment costs",
    "education expenses",
]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def rupees(amount: int) -> str:
    return f"Rs. {amount}"


def sample_date(rng: random.Random) -> date:
    start = date(2018, 1, 1)
    end = date(2025, 12, 31)
    return start + timedelta(days=rng.randint(0, (end - start).days))


def build_positive_text(
    rng: random.Random,
    law_basis: str,
    husband_income: int,
    wife_income: int,
    child_count: int,
    monthly_amount: int,
    marriage_years: int,
    separation_years: int,
    has_domestic_violence: bool,
    has_neglect: bool,
    has_medical_expenses: bool,
    has_parallel_case: bool,
    has_husband_assets: bool,
    has_wife_assets: bool,
    husband_liabilities: int,
    wife_liabilities: int,
    stage: str,
    outcome: str,
    decision_date: date,
) -> str:
    recipient = "wife and child" if child_count else "wife"
    child_sentence = (
        f"The petitioner wife has custody of {child_count} children."
        if child_count
        else "The parties have no children."
    )
    domestic_sentence = "Domestic violence allegations are supported by the record." if has_domestic_violence else ""
    neglect_sentence = "The respondent neglected and failed to maintain the petitioner." if has_neglect else ""
    medical_sentence = "The record notes medical expenses and treatment costs." if has_medical_expenses else ""
    parallel_sentence = "Another maintenance case is already pending." if has_parallel_case else ""
    husband_assets_sentence = "The husband has multiple properties and substantial assets." if has_husband_assets else ""
    wife_assets_sentence = "The wife owns property but has limited liquid income." if has_wife_assets else ""
    stage_phrase = "interim maintenance" if stage == "interim" else "permanent alimony"
    outcome_phrase = {
        "granted": "maintenance is granted",
        "enhanced": "maintenance is granted and enhanced",
        "reduced": "maintenance awarded is reduced",
    }[outcome]
    effective_date_text = decision_date.strftime("%d %B %Y")
    reasoning = rng.choice(REASONING_OPTIONS)
    standard_living = rng.choice(STANDARD_OF_LIVING_OPTIONS)
    return " ".join(
        part
        for part in [
            f"This petition under {law_basis} concerns {stage_phrase}.",
            child_sentence,
            f"The respondent income is {rupees(husband_income)} per month and the wife income is {rupees(wife_income)} per month.",
            f"The parties were married for {marriage_years} years and have been living separately for {separation_years} years.",
            f"Considering {reasoning}, the {standard_living}, and the needs of the {recipient}, {outcome_phrase} at {rupees(monthly_amount)} per month from {effective_date_text}.",
            f"The husband liabilities are {rupees(husband_liabilities)} and the wife liabilities are {rupees(wife_liabilities)}.",
            domestic_sentence,
            neglect_sentence,
            medical_sentence,
            parallel_sentence,
            husband_assets_sentence,
            wife_assets_sentence,
        ]
        if part
    )


def build_negative_text(
    law_basis: str,
    husband_income: int,
    wife_income: int,
    child_count: int,
    marriage_years: int,
    separation_years: int,
    stage: str,
) -> str:
    stage_phrase = "interim maintenance" if stage == "interim" else "permanent alimony"
    child_sentence = (
        f"The parties have {child_count} children, but shared custody is recorded."
        if child_count
        else "No child was born from the marriage."
    )
    return " ".join(
        [
            f"This application under {law_basis} concerns {stage_phrase}.",
            child_sentence,
            f"The husband earns {rupees(husband_income)} per month and the wife earns {rupees(wife_income)} per month.",
            f"The parties were married for {marriage_years} years and have been living separately for {separation_years} years.",
            "In view of the wife's independent income and absence of neglect, the application is dismissed and maintenance is rejected.",
        ]
    )


def generate_document(index: int, rng: random.Random) -> dict:
    court = rng.choice(COURTS)
    decision_date = sample_date(rng)
    granted = rng.random() < 0.78
    child_count = rng.choices([0, 1, 2, 3], weights=[20, 35, 30, 15], k=1)[0]
    husband_income = rng.randrange(30000, 250001, 5000)
    wife_income = rng.randrange(0, 90001, 5000)
    marriage_years = rng.randint(1, 20)
    separation_years = rng.randint(0, min(10, marriage_years))
    husband_liabilities = rng.randrange(0, 100001, 5000)
    wife_liabilities = rng.randrange(0, 40001, 5000)
    law_basis = rng.choice(LAW_OPTIONS)
    stage = rng.choice(["interim", "final"])

    if granted:
        monthly_amount = max(3000, int(husband_income * rng.uniform(0.18, 0.38) - wife_income * rng.uniform(0.03, 0.12)))
        monthly_amount = int(round(monthly_amount / 500.0) * 500)
        text = build_positive_text(
            rng=rng,
            law_basis=law_basis,
            husband_income=husband_income,
            wife_income=wife_income,
            child_count=child_count,
            monthly_amount=monthly_amount,
            marriage_years=marriage_years,
            separation_years=separation_years,
            has_domestic_violence=rng.random() < 0.35,
            has_neglect=rng.random() < 0.65,
            has_medical_expenses=rng.random() < 0.30,
            has_parallel_case=rng.random() < 0.18,
            has_husband_assets=rng.random() < 0.25,
            has_wife_assets=rng.random() < 0.08,
            husband_liabilities=husband_liabilities,
            wife_liabilities=wife_liabilities,
            stage=stage,
            outcome=rng.choices(["granted", "enhanced", "reduced"], weights=[70, 15, 15], k=1)[0],
            decision_date=decision_date,
        )
    else:
        text = build_negative_text(
            law_basis=law_basis,
            husband_income=husband_income,
            wife_income=wife_income,
            child_count=child_count,
            marriage_years=marriage_years,
            separation_years=separation_years,
            stage=stage,
        )

    return {
        "case_id": f"synthetic-{index:05d}",
        "court_name": court.court_name,
        "state": court.state,
        "decision_date": decision_date.isoformat(),
        "year": decision_date.year,
        "label_quality": rng.choice(LABEL_QUALITY_OPTIONS),
        "text": text,
    }


def generate_cases(count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [generate_document(index + 1, rng) for index in range(count)]


def write_jsonl(records: list[dict], output_path: Path) -> None:
    ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic maintenance raw judgments.")
    parser.add_argument("--count", type=int, default=3000, help="Number of synthetic cases to create.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    args = parser.parse_args()

    records = generate_cases(args.count, args.seed)
    write_jsonl(records, Path(args.output))


if __name__ == "__main__":
    main()
