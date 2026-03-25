from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from .modeling import (
    evaluate_structured_models,
    load_rows,
    save_structured_artifacts,
    train_structured_amount_regressor,
    train_structured_grant_classifier,
    train_text_or_hybrid_model,
)


def split_rows(rows: List[Dict]) -> tuple[List[Dict], List[Dict], List[Dict]]:
    train_rows = [row for row in rows if row.get("split") == "train"]
    validation_rows = [row for row in rows if row.get("split") == "validation"]
    test_rows = [row for row in rows if row.get("split") == "test"]
    return train_rows, validation_rows, test_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train maintenance amount models.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--text-backbone", default="law-ai/InLegalBERT")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--model-mode",
        choices=["all", "structured"],
        default="all",
        help="Train all models or only the structured baseline pipeline.",
    )
    args = parser.parse_args()

    rows = load_rows(Path(args.dataset_csv))
    train_rows, validation_rows, test_rows = split_rows(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    structured_classifier = train_structured_grant_classifier(train_rows)
    structured_regressor = train_structured_amount_regressor(train_rows)
    save_structured_artifacts(structured_classifier, structured_regressor, output_dir / "structured")
    evaluate_structured_models(structured_classifier, structured_regressor, test_rows, output_dir / "structured")

    if args.model_mode == "all":
        train_text_or_hybrid_model(
            train_rows,
            validation_rows,
            backbone_name=args.text_backbone,
            output_dir=output_dir / "text",
            mode="text",
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        train_text_or_hybrid_model(
            train_rows,
            validation_rows,
            backbone_name=args.text_backbone,
            output_dir=output_dir / "hybrid",
            mode="hybrid",
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    with (output_dir / "training_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_mode": args.model_mode,
                "text_backbone": args.text_backbone,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
