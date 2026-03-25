from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


def load_predictions(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["actual_amount"] = float(row["actual_amount"])
        row["predicted_amount"] = float(row["predicted_amount"])
        row["absolute_error"] = abs(row["actual_amount"] - row["predicted_amount"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit top structured prediction errors.")
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--top-k", type=int, default=25)
    args = parser.parse_args()

    rows = sorted(load_predictions(Path(args.predictions_csv)), key=lambda item: item["absolute_error"], reverse=True)
    audit = {
        "top_overall_errors": rows[: args.top_k],
        "top_over_predictions": [row for row in rows if row["predicted_amount"] > row["actual_amount"]][: args.top_k],
        "top_under_predictions": [row for row in rows if row["predicted_amount"] < row["actual_amount"]][: args.top_k],
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
