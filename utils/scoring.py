from typing import Tuple

import numpy as np
import pandas as pd


def min_max_normalise(series: pd.Series) -> pd.Series:
    """
    Standard min‑max normalisation helper.

    Returns values in [0, 1]. If all values are identical the function
    returns 0.5 for every entry to avoid division by zero.
    """
    min_v = series.min()
    max_v = series.max()
    if np.isclose(max_v, min_v):
        return pd.Series(0.5, index=series.index)
    return (series - min_v) / (max_v - min_v)


def inverse_normalise(series: pd.Series) -> pd.Series:
    """
    Convenience wrapper for cases where lower input values are better
    (e.g. cost, lead time) and we still want a score where larger is better.
    """
    return 1.0 - min_max_normalise(series)


def build_cost_speed_comparison(
    baseline_cost_per_unit: float,
    baseline_lead_time_days: int,
    alt_cost_per_unit: float,
    alt_lead_time_days: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare small DataFrames suitable for plotting cost vs speed comparisons
    in Streamlit bar charts.
    """
    cost_df = pd.DataFrame(
        {
            "Plan": ["Current", "Alternative"],
            "Cost per unit": [baseline_cost_per_unit, alt_cost_per_unit],
        }
    ).set_index("Plan")

    speed_df = pd.DataFrame(
        {
            "Plan": ["Current", "Alternative"],
            "Lead time (days)": [baseline_lead_time_days, alt_lead_time_days],
        }
    ).set_index("Plan")

    return cost_df, speed_df

