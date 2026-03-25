# Maintenance ML MVP

This package adds an India-only maintenance amount dataset and model training pipeline next to the existing Streamlit app.

## What it includes

- `maintenance_ml/dataset_builder.py`: converts raw judgment JSONL into a curated CSV/JSONL dataset
- `maintenance_ml/splits.py`: creates deterministic train/validation/test splits while preserving case-level separation
- `maintenance_ml/train.py`: trains structured-only, text-only, and hybrid baselines
- `maintenance_ml/audit.py`: creates a manual-audit file for the largest prediction errors

## Raw input format

Each raw judgment should be one JSON object per line with at least:

```json
{
  "case_id": "optional-stable-id",
  "court_name": "Delhi High Court",
  "state": "Delhi",
  "decision_date": "2024-02-15",
  "year": 2024,
  "label_quality": "auto",
  "text": "Full judgment or order text"
}
```

See `data/raw_judgments.sample.jsonl` for a small runnable example.

## Dataset build

```powershell
.venv\Scripts\python.exe -m maintenance_ml.dataset_builder --input data/raw_judgments.sample.jsonl --output-dir artifacts/dataset
.venv\Scripts\python.exe -m maintenance_ml.splits --dataset-csv artifacts/dataset/maintenance_cases.csv --output-csv artifacts/dataset/maintenance_cases_split.csv --gold-case-ids data/gold_case_ids.sample.json
```

## Training

The structured baseline trains fully offline once dependencies are installed. The text-only and hybrid runs use `law-ai/InLegalBERT` by default and require the model to be locally cached or downloadable.

```powershell
.venv\Scripts\python.exe -m maintenance_ml.train --dataset-csv artifacts/dataset/maintenance_cases_split.csv --output-dir artifacts/models --epochs 1 --batch-size 2
```

## Manual audit

```powershell
.venv\Scripts\python.exe -m maintenance_ml.audit --predictions-csv artifacts/models/structured/structured_predictions.csv --output-json artifacts/models/audit/top_errors.json
```

## Notes

- Primary target: `monthly_amount_awarded`
- Lump-sum-only rows are kept in the dataset but naturally excluded from v1 amount training when `monthly_amount_awarded` is null
- `label_quality` is preserved so reviewed/gold subsets can be used for stricter evaluation later
