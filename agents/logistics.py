import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class LogisticsDecisionResult:
    recommended_supplier: Optional[str]
    reason: str
    expected_new_delivery_days: Optional[int]
    cost_impact_difference: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommended_supplier": self.recommended_supplier,
            "reason": self.reason,
            "expected_new_delivery_days": self.expected_new_delivery_days,
            "cost_impact_difference": self.cost_impact_difference,
        }


class LogisticsAgent:
    """
    Optimisation agent that selects an alternative supplier/route when
    disruption risk is high.

    Uses a weighted multi‑criteria score over cost, lead time, reliability
    and available inventory.
    """

    def __init__(
        self,
        supplier_csv_path: str = "data/supplier_matrix.csv",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.supplier_csv_path = supplier_csv_path
        self.logger = logger or logging.getLogger(self.__class__.__name__)

        # Tunable weights – these could be updated by a simple RL loop.
        self.weight_cost = 0.35
        self.weight_lead_time = 0.30
        self.weight_reliability = 0.20
        self.weight_inventory = 0.15

    def select_alternative(
        self, required_quantity: int, risk_score: float
    ) -> Dict[str, Any]:
        """
        Choose the best supplier when risk is high.

        If risk_score <= 7, the agent recommends keeping the current plan.
        """
        if risk_score <= 7:
            result = LogisticsDecisionResult(
                recommended_supplier=None,
                reason="Risk score below threshold; maintain current routing and supplier.",
                expected_new_delivery_days=None,
                cost_impact_difference=None,
            )
            self.logger.info("Risk score %.1f below threshold; no reroute.", risk_score)
            return result.to_dict()

        df = self._load_supplier_matrix()
        if df.empty:
            result = LogisticsDecisionResult(
                recommended_supplier=None,
                reason="No supplier data available.",
                expected_new_delivery_days=None,
                cost_impact_difference=None,
            )
            self.logger.warning("Supplier matrix is empty; cannot optimise.")
            return result.to_dict()

        # Filter by inventory
        df_filtered = df[df["inventory_available"] >= required_quantity].copy()
        if df_filtered.empty:
            result = LogisticsDecisionResult(
                recommended_supplier=None,
                reason="No suppliers with sufficient inventory for requested quantity.",
                expected_new_delivery_days=None,
                cost_impact_difference=None,
            )
            self.logger.warning(
                "No suppliers can satisfy quantity %s based on inventory.",
                required_quantity,
            )
            return result.to_dict()

        scored_df = self._score_suppliers(df_filtered)

        best_row = scored_df.sort_values("final_score", ascending=False).iloc[0]
        baseline_cost = df["cost_per_unit"].mean()
        alt_cost = best_row["cost_per_unit"]
        cost_impact_pct = ((alt_cost - baseline_cost) / baseline_cost) * 100.0

        decision = LogisticsDecisionResult(
            recommended_supplier=str(best_row["supplier_id"]),
            reason=(
                "Selected supplier with best trade‑off between cost, lead time, "
                "reliability and inventory."
            ),
            expected_new_delivery_days=int(best_row["lead_time_days"]),
            cost_impact_difference=round(cost_impact_pct, 2),
        )

        self.logger.info("Logistics decision: %s", decision.to_dict())
        return decision.to_dict()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_supplier_matrix(self) -> pd.DataFrame:
        """
        Load supplier matrix from CSV. Missing files are handled gracefully.
        """
        if not os.path.exists(self.supplier_csv_path):
            self.logger.warning(
                "Supplier matrix CSV not found at %s", self.supplier_csv_path
            )
            return pd.DataFrame()

        df = pd.read_csv(self.supplier_csv_path)
        # Ensure numeric columns have the right dtype.
        numeric_cols = [
            "cost_per_unit",
            "lead_time_days",
            "reliability_score",
            "inventory_available",
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=numeric_cols)
        return df

    def _score_suppliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the weighted scoring formula:

        Final Score =
            0.35 * normalized_cost_inverse +
            0.30 * normalized_lead_time_inverse +
            0.20 * reliability_score +
            0.15 * inventory_score
        """

        def _norm_inverse(series: pd.Series) -> pd.Series:
            min_v = series.min()
            max_v = series.max()
            if np.isclose(max_v, min_v):
                return pd.Series(1.0, index=series.index)
            # lower is better -> invert after min-max normalisation
            norm = (series - min_v) / (max_v - min_v)
            return 1.0 - norm

        df = df.copy()
        df["norm_cost_inv"] = _norm_inverse(df["cost_per_unit"])
        df["norm_lead_inv"] = _norm_inverse(df["lead_time_days"])

        # Inventory score: normalised so that higher stock gets closer to 1.
        inv_min = df["inventory_available"].min()
        inv_max = df["inventory_available"].max()
        if np.isclose(inv_max, inv_min):
            df["inventory_score"] = 1.0
        else:
            df["inventory_score"] = (df["inventory_available"] - inv_min) / (
                inv_max - inv_min
            )

        df["final_score"] = (
            self.weight_cost * df["norm_cost_inv"]
            + self.weight_lead_time * df["norm_lead_inv"]
            + self.weight_reliability * df["reliability_score"]
            + self.weight_inventory * df["inventory_score"]
        )

        return df

    # Placeholder for a simple weight‑update loop (bonus idea).
    def update_weights_from_feedback(
        self,
        delivered_on_time: bool,
        cost_overrun_pct: float,
        learning_rate: float = 0.01,
    ) -> None:
        """
        Very simple reinforcement‑style adjustment of weights.

        Called after a shipment completes; gradually pushes weights towards
        lower cost or higher reliability depending on observed outcomes.
        """
        if delivered_on_time:
            # Slightly increase emphasis on cost if reliability proved strong.
            self.weight_cost += learning_rate * 0.5
            self.weight_reliability -= learning_rate * 0.5
        else:
            # Shipment struggled to arrive; increase reliability importance.
            self.weight_reliability += learning_rate
            self.weight_lead_time += learning_rate * 0.5

        if cost_overrun_pct > 5:
            # Punish high cost overruns.
            self.weight_cost -= learning_rate * 0.5

        # Re‑normalise weights so they still sum to 1 (approximate).
        weights = np.array(
            [
                self.weight_cost,
                self.weight_lead_time,
                self.weight_reliability,
                self.weight_inventory,
            ]
        )
        weights = np.clip(weights, 0.01, None)
        weights = weights / weights.sum()

        (
            self.weight_cost,
            self.weight_lead_time,
            self.weight_reliability,
            self.weight_inventory,
        ) = weights.tolist()

