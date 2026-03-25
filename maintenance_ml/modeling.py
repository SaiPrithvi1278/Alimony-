from __future__ import annotations

import csv
import json
import joblib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .data import read_csv


TEXT_COLUMNS = ["source_text_reasoning_excerpt", "source_text_amount_excerpt"]
NUMERIC_COLUMNS = [
    "year",
    "husband_income",
    "wife_income",
    "husband_liabilities",
    "wife_liabilities",
    "children_count",
    "marriage_duration_years",
    "separation_duration_years",
]
CATEGORICAL_COLUMNS = [
    "court_level",
    "state",
    "law_basis",
    "order_stage",
    "recipient_type",
    "custody_status",
    "standard_of_living_signal",
    "case_outcome_type",
]
BOOLEAN_COLUMNS = [
    "parallel_maintenance_referenced",
    "domestic_violence_flag",
    "neglect_flag",
    "medical_expense_flag",
]


def _to_float(value: Optional[str]) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    return float(value)


def _to_int(value: Optional[str]) -> Optional[int]:
    if value in (None, "", "None"):
        return None
    return int(float(value))


def load_rows(dataset_csv: Path) -> List[Dict]:
    rows = read_csv(dataset_csv)
    parsed: List[Dict] = []
    for row in rows:
        item = dict(row)
        for column in NUMERIC_COLUMNS:
            item[column] = _to_float(item.get(column))
        for column in BOOLEAN_COLUMNS + ["maintenance_granted"]:
            item[column] = _to_int(item.get(column))
        item["monthly_amount_awarded"] = _to_float(item.get("monthly_amount_awarded"))
        parsed.append(item)
    return parsed


def train_structured_grant_classifier(train_rows: List[Dict]) -> Pipeline:
    features = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS
    eligible_rows = [row for row in train_rows if row.get("maintenance_granted") is not None]
    if not eligible_rows:
        raise ValueError("No rows with maintenance_granted labels were found for structured classification.")
    x_train = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in eligible_rows])
    y_train = [row["maintenance_granted"] for row in eligible_rows]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLUMNS + BOOLEAN_COLUMNS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)
    return model


def train_structured_amount_regressor(train_rows: List[Dict]) -> Pipeline:
    features = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS
    eligible_rows = [
        row for row in train_rows
        if row.get("maintenance_granted") == 1 and row.get("monthly_amount_awarded")
    ]
    if not eligible_rows:
        raise ValueError("No granted rows with monthly_amount_awarded were found for amount regression.")
    x_train = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in eligible_rows])
    y_train = [math.log1p(row["monthly_amount_awarded"]) for row in eligible_rows]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLUMNS + BOOLEAN_COLUMNS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)
    return model


def build_text_input(row: Dict) -> str:
    return " [SEP] ".join([row.get(column) or "" for column in TEXT_COLUMNS]).strip()


class TextRegressionDataset(Dataset):
    def __init__(self, rows: Sequence[Dict], tokenizer, max_length: int) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.rows[index]
        encoded = self.tokenizer(
            build_text_input(row),
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["amount"] = torch.tensor(math.log1p(row["monthly_amount_awarded"]), dtype=torch.float32)
        item["grant"] = torch.tensor(float(row.get("maintenance_granted") or 0), dtype=torch.float32)
        return item


class TextOnlyAmountModel(nn.Module):
    def __init__(self, backbone_name: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden_size = self.encoder.config.hidden_size
        self.grant_head = nn.Linear(hidden_size, 1)
        self.amount_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        grant_logits = self.grant_head(pooled).squeeze(-1)
        amount = self.amount_head(pooled).squeeze(-1)
        return pooled, grant_logits, amount


class HybridAmountModel(nn.Module):
    def __init__(self, backbone_name: str, structured_dim: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden_size = self.encoder.config.hidden_size
        self.structured_proj = nn.Sequential(
            nn.Linear(structured_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.grant_head = nn.Linear(hidden_size + 128, 1)
        self.amount_head = nn.Linear(hidden_size + 128, 1)

    def forward(self, input_ids, attention_mask, structured_features):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        structured = self.structured_proj(structured_features)
        fused = torch.cat([pooled, structured], dim=1)
        grant_logits = self.grant_head(fused).squeeze(-1)
        amount = self.amount_head(fused).squeeze(-1)
        return grant_logits, amount


@dataclass
class VectorizedRows:
    vectors: np.ndarray
    feature_names: List[str]


def vectorize_structured_rows(train_rows: List[Dict], all_rows: List[Dict]) -> VectorizedRows:
    model = train_structured_amount_regressor(train_rows)
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    features = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS
    x_all = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in all_rows])
    vectors = preprocessor.transform(x_all)
    if hasattr(vectors, "toarray"):
        vectors = vectors.toarray()
    feature_names = preprocessor.get_feature_names_out().tolist()
    return VectorizedRows(vectors=vectors, feature_names=feature_names)


def save_structured_artifacts(
    classifier: Pipeline,
    regressor: Pipeline,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, output_dir / "grant_classifier.joblib")
    joblib.dump(regressor, output_dir / "amount_regressor.joblib")
    joblib.dump(regressor.named_steps["preprocessor"], output_dir / "amount_preprocessor.joblib")


def train_text_or_hybrid_model(
    train_rows: List[Dict],
    validation_rows: List[Dict],
    backbone_name: str,
    output_dir: Path,
    mode: str,
    epochs: int = 1,
    batch_size: int = 4,
    max_length: int = 256,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eligible_train = [
        row for row in train_rows
        if row.get("maintenance_granted") is not None and row.get("monthly_amount_awarded")
    ]
    eligible_validation = [
        row for row in validation_rows
        if row.get("maintenance_granted") is not None and row.get("monthly_amount_awarded")
    ]
    if not eligible_train:
        raise ValueError("No eligible training rows with granted maintenance and monthly amount.")

    train_dataset = TextRegressionDataset(eligible_train, tokenizer, max_length=max_length)
    if not eligible_validation:
        eligible_validation = eligible_train[: min(len(eligible_train), batch_size)]
    validation_dataset = TextRegressionDataset(eligible_validation, tokenizer, max_length=max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size)

    if mode == "text":
        model = TextOnlyAmountModel(backbone_name).to(device)
        vectorized_train = None
        vectorized_validation = None
    else:
        vectorized_train = vectorize_structured_rows(train_rows, eligible_train)
        vectorized_validation = vectorize_structured_rows(train_rows, eligible_validation)
        model = HybridAmountModel(backbone_name, vectorized_train.vectors.shape[1]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for batch_index, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            grant_target = batch["grant"].to(device)
            amount_target = batch["amount"].to(device)

            if mode == "text":
                _, grant_logits, amount_pred = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                start = batch_index * batch_size
                end = start + input_ids.size(0)
                structured_features = torch.tensor(
                    vectorized_train.vectors[start:end],
                    dtype=torch.float32,
                    device=device,
                )
                grant_logits, amount_pred = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    structured_features=structured_features,
                )

            loss = bce_loss(grant_logits, grant_target) + mse_loss(amount_pred, amount_target)
            loss.backward()
            optimizer.step()

    model.eval()
    predictions: List[float] = []
    targets: List[float] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(validation_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            amount_target = batch["amount"].cpu().numpy()

            if mode == "text":
                _, _, amount_pred = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                start = batch_index * batch_size
                end = start + input_ids.size(0)
                structured_features = torch.tensor(
                    vectorized_validation.vectors[start:end],
                    dtype=torch.float32,
                    device=device,
                )
                _, amount_pred = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    structured_features=structured_features,
                )
            predictions.extend(np.expm1(amount_pred.cpu().numpy()).tolist())
            targets.extend(np.expm1(amount_target).tolist())

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / f"{mode}_model.pt")
    with (output_dir / f"{mode}_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "mae": mean_absolute_error(targets, predictions),
                "median_absolute_error": median_absolute_error(targets, predictions),
                "rows_validation": len(targets),
            },
            handle,
            indent=2,
        )


def evaluate_structured_models(
    classifier: Pipeline,
    regressor: Pipeline,
    test_rows: List[Dict],
    output_dir: Path,
) -> None:
    features = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS

    eligible_grant = [row for row in test_rows if row.get("maintenance_granted") is not None]
    x_grant = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in eligible_grant])
    y_grant = [row["maintenance_granted"] for row in eligible_grant]
    grant_predictions = classifier.predict(x_grant)

    eligible_amount = [
        row for row in test_rows
        if row.get("maintenance_granted") == 1 and row.get("monthly_amount_awarded")
    ]
    x_amount = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in eligible_amount])
    y_amount = [row["monthly_amount_awarded"] for row in eligible_amount]
    amount_predictions = np.expm1(regressor.predict(x_amount))

    slice_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    for field in ("court_level", "law_basis", "recipient_type"):
        grouped_rows: Dict[str, List[Dict]] = {}
        for row in eligible_amount:
            key = row.get(field) or "unknown"
            grouped_rows.setdefault(key, []).append(row)
        field_metrics: Dict[str, Optional[float]] = {}
        for key, group in grouped_rows.items():
            x_group = pd.DataFrame([{feature: row.get(feature) for feature in features} for row in group])
            y_group = [row["monthly_amount_awarded"] for row in group]
            predictions_group = np.expm1(regressor.predict(x_group))
            field_metrics[key] = mean_absolute_error(y_group, predictions_group) if y_group else None
        slice_metrics[field] = field_metrics

    metrics = {
        "grant_accuracy": accuracy_score(y_grant, grant_predictions) if y_grant else None,
        "amount_mae": mean_absolute_error(y_amount, amount_predictions) if y_amount else None,
        "amount_median_absolute_error": median_absolute_error(y_amount, amount_predictions) if y_amount else None,
        "test_rows": len(test_rows),
        "amount_rows": len(y_amount),
        "slice_mae": slice_metrics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "structured_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    with (output_dir / "structured_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_id", "actual_amount", "predicted_amount", "court_level", "law_basis", "recipient_type"],
        )
        writer.writeheader()
        for row, predicted in zip(eligible_amount, amount_predictions):
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "actual_amount": row["monthly_amount_awarded"],
                    "predicted_amount": round(float(predicted), 2),
                    "court_level": row.get("court_level"),
                    "law_basis": row.get("law_basis"),
                    "recipient_type": row.get("recipient_type"),
                }
            )
