import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


EVENT_TYPE_WEIGHTS = {
    "Port Strike": 9,
    "Strike": 9,
    "Typhoon": 7,
    "Congestion": 6,
    "Port Shutdown": 9,
    "Sanctions": 8,
    "Other": 4,
}

SEVERITY_WEIGHTS = {
    "High": 10,
    "Medium": 7,
    "Low": 3,
}


LOCATION_IMPORTANCE = {
    # Example strategic ports; tweak freely for demos.
    "Shanghai": 10,
    "Los Angeles": 9,
    "Rotterdam": 9,
    "New York": 8,
}


@dataclass
class RiskAssessmentResult:
    risk_score: float
    predicted_delay_days: int
    impacted_skus: List[str]
    estimated_loss: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_score": self.risk_score,
            "predicted_delay_days": self.predicted_delay_days,
            "impacted_skus": self.impacted_skus,
            "estimated_loss": self.estimated_loss,
        }


class AnalystAgent:
    """
    Reasoning & risk scoring agent.

    Consumes structured threat information from the Sentinel agent and
    produces a quantitative risk assessment suitable for downstream
    optimisation.
    """

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger(self.__class__.__name__)

    def assess_risk(self, threat_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute a composite risk score and related impact metrics.

        The scoring formula is:

        Risk Score =
            (Severity Weight * 0.4) +
            (Location Importance * 0.3) +
            (Event Type Weight * 0.3)
        """
        if not threat_data.get("threat_detected"):
            result = RiskAssessmentResult(
                risk_score=1.0,
                predicted_delay_days=0,
                impacted_skus=[],
                estimated_loss=0.0,
            )
            self.logger.info("No threat detected. Returning baseline low risk.")
            return result.to_dict()

        event_type = threat_data.get("event_type") or "Other"
        severity_hint = threat_data.get("severity_hint") or "Low"
        location = threat_data.get("location") or ""

        event_weight = EVENT_TYPE_WEIGHTS.get(event_type, EVENT_TYPE_WEIGHTS["Other"])
        severity_weight = SEVERITY_WEIGHTS.get(
            severity_hint, SEVERITY_WEIGHTS["Low"]
        )
        location_weight = LOCATION_IMPORTANCE.get(location, 5)

        raw_score = (
            severity_weight * 0.4
            + location_weight * 0.3
            + event_weight * 0.3
        )

        # Normalise to a 1–10 scale for easy interpretation.
        risk_score = max(1.0, min(10.0, round(raw_score, 1)))

        predicted_delay_days = self._estimate_delay_days(risk_score, event_type)
        impacted_skus = self._infer_impacted_skus(location, event_type)
        estimated_loss = self._estimate_loss(risk_score, len(impacted_skus))

        result = RiskAssessmentResult(
            risk_score=risk_score,
            predicted_delay_days=predicted_delay_days,
            impacted_skus=impacted_skus,
            estimated_loss=estimated_loss,
        )

        self.logger.info("Analyst risk assessment result: %s", result.to_dict())
        return result.to_dict()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_delay_days(risk_score: float, event_type: str) -> int:
        """
        Heuristic delay estimate that scales with both risk and event type.
        """
        base = {
            "Port Strike": 10,
            "Port Shutdown": 12,
            "Typhoon": 8,
            "Sanctions": 7,
            "Congestion": 5,
        }.get(event_type, 3)

        # Higher risk increases the base delay but cap it to keep numbers sane.
        delay = int(base + (risk_score - 5) * 1.5)
        return max(0, min(delay, 30))

    @staticmethod
    def _infer_impacted_skus(location: str, event_type: str) -> List[str]:
        """
        Simple mock mapping from location/event to SKUs.

        This is deliberately deterministic so that demos and tests
        produce repeatable outputs.
        """
        key = f"{location}:{event_type}"
        mapping = {
            "Shanghai:Port Strike": ["SKU_101", "SKU_209", "SKU_305"],
            "Shanghai:Typhoon": ["SKU_101", "SKU_777"],
            "Rotterdam:Congestion": ["SKU_450", "SKU_451"],
        }

        skus = mapping.get(key)
        if skus:
            return skus

        # Generic fallback for unknown routes.
        return ["SKU_100", "SKU_200"]

    @staticmethod
    def _estimate_loss(risk_score: float, sku_count: int) -> float:
        """
        Rough revenue impact estimate based on risk level and breadth of impact.
        """
        base_per_sku = 20000  # pretend each SKU contributes this much revenue
        multiplier = risk_score / 10.0
        return round(base_per_sku * sku_count * multiplier, 2)

