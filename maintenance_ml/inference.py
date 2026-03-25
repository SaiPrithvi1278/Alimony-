from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd

from .modeling import BOOLEAN_COLUMNS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


DEFAULT_MODEL_DIR = Path("artifacts/models/structured")


def load_structured_models(model_dir: Path = DEFAULT_MODEL_DIR) -> Optional[Dict]:
    grant_path = model_dir / "grant_classifier.joblib"
    amount_path = model_dir / "amount_regressor.joblib"
    if not grant_path.exists() or not amount_path.exists():
        return None
    return {
        "grant_classifier": joblib.load(grant_path),
        "amount_regressor": joblib.load(amount_path),
        "model_dir": str(model_dir),
    }


def build_feature_row(
    husband_income: float,
    wife_income: float,
    children: int,
    debt: float,
    marriage_years: float,
    reason: str,
    husband_assets: str,
    wife_assets: str,
    custody: str = "not_applicable",
    law_basis: str = "Section 125 CrPC",
    order_stage: str = "interim",
    state: Optional[str] = None,
    court_level: str = "lower_court",
) -> pd.DataFrame:
    recipient_type = "wife_and_child" if children > 0 else "wife"
    standard_of_living_signal = "high" if husband_income >= 100000 or husband_assets in {
        "multiple_properties",
        "business_owner",
        "investments_savings",
    } else None
    case_outcome_type = "granted"

    feature_map = {
        "year": float(date.today().year),
        "husband_income": float(husband_income) if husband_income else None,
        "wife_income": float(wife_income) if wife_income else None,
        "husband_liabilities": float(debt) if debt else None,
        "wife_liabilities": None,
        "children_count": float(children) if children is not None else None,
        "marriage_duration_years": float(marriage_years) if marriage_years else None,
        "separation_duration_years": None,
        "parallel_maintenance_referenced": 0,
        "domestic_violence_flag": int(reason == "domestic violence"),
        "neglect_flag": int(reason == "financial neglect"),
        "medical_expense_flag": 0,
        "court_level": court_level,
        "state": state,
        "law_basis": law_basis,
        "order_stage": order_stage,
        "recipient_type": recipient_type,
        "custody_status": custody if custody != "not_applicable" else None,
        "standard_of_living_signal": standard_of_living_signal,
        "case_outcome_type": case_outcome_type,
    }

    ordered_columns = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS
    return pd.DataFrame([{column: feature_map.get(column) for column in ordered_columns}])


def predict_structured_amount(models: Dict, feature_row: pd.DataFrame) -> Dict[str, float]:
    grant_classifier = models["grant_classifier"]
    amount_regressor = models["amount_regressor"]

    grant_prediction = int(grant_classifier.predict(feature_row)[0])
    grant_proba = float(grant_classifier.predict_proba(feature_row)[0][1])
    amount_prediction = float(amount_regressor.predict(feature_row)[0])

    return {
        "grant_prediction": grant_prediction,
        "grant_confidence": round(grant_proba * 100, 2),
        "predicted_amount": max(0.0, round(float(math.expm1(amount_prediction)), 2)),
    }
