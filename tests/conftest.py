"""Shared fixtures for the data-cleaning-agent test suite."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def dirty_df() -> pd.DataFrame:
    """A small DataFrame that exercises most issue types in one shot.

    Used by detector and executor tests to keep fixtures consistent.
    """
    return pd.DataFrame(
        {
            "name": ["alice ", " Bob", "alice", "CHARLIE", None, "Bob"],
            "age": [25, 30, 25, 200, 28, 30],  # 200 is an IQR outlier
            "email": [
                "alice@example.com",
                "BOB@EXAMPLE.COM",
                "alice@example.com",
                "not-an-email",
                "charlie@example.com",
                "BOB@EXAMPLE.COM",
            ],
            "active": ["yes", "true", "Y", "no", "FALSE", "true"],
            "joined": [
                "2024-01-01",
                "2024/02/15",
                "2024-01-01",
                "March 3, 2024",
                "2024-04-10",
                "2024/02/15",
            ],
        }
    )


@pytest.fixture
def numeric_series_with_outliers() -> pd.Series:
    """A series where the last value is a clear IQR outlier."""
    return pd.Series([10.0, 11.0, 12.0, 11.5, 10.5, 12.5, 9999.0])
