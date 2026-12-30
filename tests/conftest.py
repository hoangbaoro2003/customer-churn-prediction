"""Shared fixtures."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data_preprocessing import load_raw


@pytest.fixture(scope="session")
def real_raw() -> pd.DataFrame:
    """The real 20k raw file (read once per test session)."""
    return load_raw()


@pytest.fixture
def sample_raw() -> pd.DataFrame:
    """Two hand-written, schema-valid customers; one has a missing TotalCharges and tenure 0."""
    return pd.DataFrame(
        {
            "customerID": ["0001-ABC", "0002-XYZ"],
            "gender": ["Female", "Male"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [1, 0],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "No"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["No", "No"],
            "OnlineBackup": ["Yes", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "No"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [29.85, 70.35],
            "TotalCharges": ["29.85", None],  # second one is missing
            "Churn": ["No", "Yes"],
        }
    )


@pytest.fixture
def valid_raw(sample_raw: pd.DataFrame) -> pd.DataFrame:
    """Schema-valid frame (no missing TotalCharges), so each validation test isolates ONE defect."""
    out = sample_raw.copy()
    out["TotalCharges"] = ["29.85", "70.35"]
    return out
