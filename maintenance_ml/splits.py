from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .data import read_csv, write_csv


def assign_split(case_id: str, gold_case_ids: set[str]) -> str:
    if case_id in gold_case_ids:
        return "test"
    digest = int(hashlib.md5(case_id.encode("utf-8")).hexdigest(), 16) % 100
    if digest < 70:
        return "train"
    if digest < 85:
        return "validation"
    return "test"


def create_splits(dataset_csv: Path, output_csv: Path, gold_case_ids_path: Path | None = None) -> None:
    rows = read_csv(dataset_csv)
    gold_case_ids = set()
    if gold_case_ids_path and gold_case_ids_path.exists():
        gold_case_ids = {
            item["case_id"]
            for item in json.loads(gold_case_ids_path.read_text(encoding="utf-8"))
        }

    split_map = {row["case_id"]: assign_split(row["case_id"], gold_case_ids) for row in rows}
    for row in rows:
        row["split"] = split_map[row["case_id"]]

    write_csv(rows, output_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic train/validation/test splits.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--gold-case-ids", default=None)
    args = parser.parse_args()
    gold_path = Path(args.gold_case_ids) if args.gold_case_ids else None
    create_splits(Path(args.dataset_csv), Path(args.output_csv), gold_path)


if __name__ == "__main__":
    main()

