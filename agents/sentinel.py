import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


THREAT_KEYWORDS = ["strike", "typhoon", "congestion", "port shutdown", "sanctions"]


@dataclass
class ThreatDetectionResult:
    threat_detected: bool
    event_type: Optional[str] = None
    location: Optional[str] = None
    severity_hint: Optional[str] = None
    article_summary: Optional[str] = None
    raw_article: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threat_detected": self.threat_detected,
            "event_type": self.event_type,
            "location": self.location,
            "severity_hint": self.severity_hint,
            "article_summary": self.article_summary,
        }


class SentinelAgent:
    """
    Monitoring layer that looks for disruptive events on a trade route.

    For hackathon/demo purposes this agent supports:
    - Real mode: queries NewsAPI when a valid API key is available.
    - Demo mode: returns deterministic mock events so the rest of the
      pipeline can be exercised without external dependencies.
    """

    NEWSAPI_ENDPOINT = "https://newsapi.org/v2/everything"

    def __init__(
        self,
        api_key: Optional[str] = None,
        demo_mode: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("NEWSAPI_KEY")
        self.demo_mode = demo_mode or not bool(self.api_key)
        self.logger = logger or logging.getLogger(self.__class__.__name__)

        mode = "DEMO" if self.demo_mode else "NEWSAPI"
        self.logger.info("SentinelAgent initialised in %s mode", mode)

    def detect_threat(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Main public API.

        Returns a serialisable dictionary so the agent can be easily
        tested and wired into other components.
        """
        if self.demo_mode:
            result = self._mock_threat(source, destination)
        else:
            try:
                result = self._query_newsapi(source, destination)
            except Exception as exc:  # fallback keeps system resilient
                self.logger.warning(
                    "NewsAPI call failed (%s). Falling back to mock data.", exc
                )
                result = self._mock_threat(source, destination)

        self.logger.info("Sentinel threat detection result: %s", result.to_dict())
        return result.to_dict()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _query_newsapi(self, source: str, destination: str) -> ThreatDetectionResult:
        """
        Query NewsAPI for potential disruptions on the chosen trade route.

        The logic here is intentionally simple: we look for any article whose
        title/description mentions one of the threat keywords and either the
        source or destination location.
        """
        query_keywords = " OR ".join(THREAT_KEYWORDS)
        query = f"({query_keywords}) AND ({source} OR {destination})"

        params = {
            "q": query,
            "language": "en",
            "pageSize": 10,
            "sortBy": "publishedAt",
            "apiKey": self.api_key,
        }

        self.logger.debug("Calling NewsAPI with query: %s", query)
        response = requests.get(self.NEWSAPI_ENDPOINT, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        articles = data.get("articles") or []
        if not articles:
            return ThreatDetectionResult(threat_detected=False)

        # For now, consider the first matching article as the representative event.
        article = articles[0]
        combined_text = f"{article.get('title', '')}. {article.get('description', '')}"
        event_type = self._infer_event_type(combined_text)
        severity_hint = self._infer_severity(combined_text)
        location = self._infer_location(combined_text, source, destination)

        summary = combined_text[:400]
        if len(combined_text) > 400:
            summary += "..."

        return ThreatDetectionResult(
            threat_detected=True,
            event_type=event_type,
            location=location,
            severity_hint=severity_hint,
            article_summary=summary,
            raw_article=article,
        )

    def _mock_threat(self, source: str, destination: str) -> ThreatDetectionResult:
        """
        Deterministic mock events for demo purposes.

        This keeps the rest of the system fully functional even when no
        external APIs are available.
        """
        route_key = f"{source.strip().lower()}->{destination.strip().lower()}"

        mock_scenarios = {
            "shanghai->los angeles": ThreatDetectionResult(
                threat_detected=True,
                event_type="Port Strike",
                location="Shanghai",
                severity_hint="High",
                article_summary=(
                    "Labor unions at Shanghai port have initiated a strike, "
                    "leading to significant loading and unloading delays for "
                    "trans‑Pacific routes."
                ),
            ),
            "rotterdam->new york": ThreatDetectionResult(
                threat_detected=True,
                event_type="Congestion",
                location="Rotterdam",
                severity_hint="Medium",
                article_summary=(
                    "Heavy congestion reported at Rotterdam container terminals "
                    "following a surge in inbound vessels and customs checks."
                ),
            ),
        }

        result = mock_scenarios.get(route_key)
        if result:
            return result

        # Default: no significant disruption.
        return ThreatDetectionResult(threat_detected=False)

    @staticmethod
    def _infer_event_type(text: str) -> str:
        lowered = text.lower()
        if "strike" in lowered or "walkout" in lowered:
            return "Port Strike"
        if "typhoon" in lowered or "hurricane" in lowered or "cyclone" in lowered:
            return "Typhoon"
        if "congestion" in lowered or "backlog" in lowered:
            return "Congestion"
        if "sanction" in lowered:
            return "Sanctions"
        if "shutdown" in lowered or "closure" in lowered:
            return "Port Shutdown"
        return "Other"

    @staticmethod
    def _infer_severity(text: str) -> str:
        lowered = text.lower()
        if any(word in lowered for word in ["severe", "major", "significant", "halt"]):
            return "High"
        if any(word in lowered for word in ["moderate", "disruption", "delay"]):
            return "Medium"
        return "Low"

    @staticmethod
    def _infer_location(text: str, source: str, destination: str) -> str:
        lowered = text.lower()
        if source.lower() in lowered:
            return source
        if destination.lower() in lowered:
            return destination
        return source

