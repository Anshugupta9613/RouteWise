import logging
import os
from typing import Any, Dict, Optional

import numpy as np
import streamlit as st

from agents.analyst import AnalystAgent
from agents.logistics import LogisticsAgent
from agents.sentinel import SentinelAgent
from utils.scoring import build_cost_speed_comparison


# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("routewise_app")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def generate_executive_summary(
    source: str,
    destination: str,
    threat: Dict[str, Any],
    risk: Dict[str, Any],
    logistics: Dict[str, Any],
) -> str:
    """
    Lightweight natural‑language summary. In a hackathon setting this
    could be replaced by an LLM call (OpenAI / Gemini) – for now we keep
    it deterministic and API‑free so the prototype always runs.
    """
    if not threat.get("threat_detected"):
        return (
            f"No significant disruptions detected on the {source} → {destination} "
            f"trade lane. Operations are expected to continue without material "
            f"impact on service levels."
        )

    event_type = threat.get("event_type") or "disruption"
    location = threat.get("location") or source
    risk_score = risk.get("risk_score", 1.0)
    delay_days = risk.get("predicted_delay_days", 0)
    loss = risk.get("estimated_loss", 0.0)

    if logistics.get("recommended_supplier"):
        supplier = logistics["recommended_supplier"]
        reroute_clause = (
            f"RouteWise recommends switching to supplier {supplier} to mitigate "
            f"exposure while maintaining service levels."
        )
    else:
        reroute_clause = (
            "RouteWise recommends maintaining the current sourcing strategy at "
            "this time."
        )

    return (
        f"RouteWise has identified a {event_type.lower()} at {location} affecting "
        f"the {source} → {destination} corridor. The composite risk score is "
        f"{risk_score:.1f} out of 10, with an expected delay of approximately "
        f"{delay_days} days and an estimated revenue exposure of "
        f"${loss:,.0f}. {reroute_clause}"
    )


def render_risk_indicator(risk_score: float) -> None:
    """
    Show a colour‑coded textual risk indicator (Low / Medium / High).
    """
    if risk_score < 4:
        label = "Low"
        color = "#16a34a"  # green
        description = "Minor disruption risk – monitor only."
    elif risk_score < 7:
        label = "Medium"
        color = "#facc15"  # amber
        description = "Meaningful disruption risk – prepare mitigation."
    else:
        label = "High"
        color = "#dc2626"  # red
        description = "Severe disruption risk – rerouting recommended."

    badge_html = f"""
    <div style="
        display:inline-block;
        padding:0.25rem 0.6rem;
        border-radius:999px;
        background-color:{color};
        color:#111827;
        font-weight:600;
        font-size:0.85rem;
        margin-bottom:0.25rem;
    ">
        Risk level: {label}
    </div>
    <div style="font-size:0.8rem;color:#6b7280;margin-bottom:0.5rem;">
        {description}
    </div>
    """
    st.markdown(badge_html, unsafe_allow_html=True)


def _get_baseline_cost_and_lead_time() -> (float, int):
    """
    Simple baseline used for comparison charts.

    In a more complete system this would come from the primary supplier
    or planning system; here we keep it configurable via environment
    variables with sensible defaults.
    """
    baseline_cost = float(os.getenv("ROUTEWISE_BASELINE_COST", "10"))
    baseline_lead = int(os.getenv("ROUTEWISE_BASELINE_LEAD_DAYS", "15"))
    return baseline_cost, baseline_lead


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="RouteWise – Self‑Healing Supply Chain",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ------------------------------------------------------------------
    # Hero section
    # ------------------------------------------------------------------
    st.title("RouteWise – Self‑Healing Supply Chain")
    st.markdown(
        "RouteWise is an **agentic AI control tower** that spots disruptions "
        "on global trade lanes and automatically recommends smarter sourcing "
        "and routing options before operations are hit."
    )

    hero_col1, hero_col2, hero_col3 = st.columns(3)
    with hero_col1:
        st.markdown("**Sentinel Agent**")
        st.caption("Continuously scans news and events for route‑specific threats.")
    with hero_col2:
        st.markdown("**Analyst Agent**")
        st.caption("Scores disruption severity, delay and business impact.")
    with hero_col3:
        st.markdown("**Logistics Agent**")
        st.caption("Chooses alternative suppliers/routes that balance cost and speed.")

    with st.expander("How RouteWise Works", expanded=False):
        st.markdown(
            """
            1. **Monitor** – Sentinel watches for strikes, weather, congestion, sanctions and other events near your origin/destination ports.
            2. **Assess** – Analyst converts those events into a **1–10 risk score**, predicted delay and estimated revenue exposure.
            3. **Self‑heal** – Logistics searches the supplier matrix to suggest the **best alternative** based on cost, lead time, reliability and inventory.

            Use the controls in the sidebar to simulate different trade lanes and demand levels.  
            The panels below walk you through each agent's decision step‑by‑step.
            """
        )

    st.markdown("---")

    # ------------------------------------------------------------------
    # Sidebar – scenario configuration
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Configure Trade Route")
        source_port = st.text_input("Source Port", value="Shanghai")
        destination_port = st.text_input("Destination Port", value="Los Angeles")
        required_quantity = st.number_input(
            "Required Quantity (units)", min_value=100, max_value=50000, value=5000, step=100
        )

        st.header("Agent Settings")
        demo_mode = st.checkbox(
            "Use demo / mock data",
            value=True,
        )

        if not demo_mode:
            st.info(
                "Live monitoring uses NewsAPI. Set the `NEWSAPI_KEY` environment "
                "variable to enable real‑time headlines."
            )

        run_button = st.button("Run RouteWise Simulation", type="primary", use_container_width=True)

    # ------------------------------------------------------------------
    # Layout placeholders
    # ------------------------------------------------------------------
    st.header("Live Monitoring & Risk Assessment")
    top_col1, top_col2 = st.columns(2)

    with top_col1:
        st.subheader("Sentinel Agent – Threat Detection")
        st.caption("Is anything happening on this lane that could disrupt flow?")
        threat_placeholder = st.empty()

    with top_col2:
        st.subheader("Analyst Agent – Risk & Impact")
        st.caption("How serious is the disruption and what does it mean for the business?")
        risk_placeholder = st.empty()

    st.markdown("---")
    st.header("Logistics Optimisation & Self‑Healing")
    logistics_col1, logistics_col2 = st.columns(2)
    with logistics_col1:
        st.subheader("Logistics Agent – Recommended Action")
        st.caption("Which alternative supplier/route best balances cost, speed and reliability?")
        logistics_placeholder = st.empty()
    with logistics_col2:
        st.subheader("Cost vs Speed Comparison")
        st.caption("Visualise the trade‑off between current plan and recommended alternative.")
        chart_placeholder = st.empty()

    st.markdown("---")
    st.header("Executive Summary for Stakeholders")
    summary_placeholder = st.empty()

    if not run_button:
        st.info("Configure the route on the left and click **Run RouteWise Simulation** to see RouteWise in action.")
        return

    # Instantiate agents
    sentinel = SentinelAgent(demo_mode=demo_mode, logger=logging.getLogger("Sentinel"))
    analyst = AnalystAgent(logger=logging.getLogger("Analyst"))
    logistics = LogisticsAgent(
        supplier_csv_path="data/supplier_matrix.csv",
        logger=logging.getLogger("Logistics"),
    )

    # ------------------------------------------------------------------
    # 1. Sentinel – threat detection
    # ------------------------------------------------------------------
    threat_data = sentinel.detect_threat(source_port, destination_port)

    if threat_data.get("threat_detected"):
        with threat_placeholder.container():
            st.success(
                f"**Threat Detected** – {threat_data.get('event_type')} at "
                f"{threat_data.get('location')}"
            )
            st.caption(
                "Sentinel scanned recent events mentioning your origin/destination and disruption keywords "
                "like strikes, typhoons, congestion and sanctions."
            )
            st.json(threat_data)
    else:
        with threat_placeholder.container():
            st.info("No significant threats detected on this route in the current scan.")
            st.caption("Sentinel did not find relevant disruptive events for this trade lane.")

    # ------------------------------------------------------------------
    # 2. Analyst – risk scoring
    # ------------------------------------------------------------------
    risk_data = analyst.assess_risk(threat_data)
    risk_score = float(risk_data["risk_score"])
    predicted_delay = int(risk_data["predicted_delay_days"])

    with risk_placeholder.container():
        risk_cols = st.columns(2)
        with risk_cols[0]:
            st.metric(
                label="Composite Risk Score (1–10)",
                value=risk_score,
            )
            st.caption(
                "Weighted blend of event severity, strategic importance of the location, and disruption type."
            )
        with risk_cols[1]:
            st.metric(
                label="Predicted Delay (days)",
                value=predicted_delay,
            )
            st.caption("Heuristic estimate of end‑to‑end delay if you do nothing.")

        st.markdown("**Risk Gauge**")
        st.progress(min(1.0, risk_score / 10.0))
        render_risk_indicator(risk_score)

    # ------------------------------------------------------------------
    # 3. Logistics – optimisation and re‑routing
    # ------------------------------------------------------------------
    logistics_data: Dict[str, Any] = logistics.select_alternative(
        required_quantity=required_quantity,
        risk_score=risk_score,
    )

    baseline_cost, baseline_lead = _get_baseline_cost_and_lead_time()

    with logistics_placeholder.container():
        if logistics_data.get("recommended_supplier"):
            log_cols = st.columns(2)
            with log_cols[0]:
                st.metric(
                    label="Recommended Supplier",
                    value=logistics_data["recommended_supplier"],
                )
                st.caption("Supplier with the highest blended score across cost, speed, reliability and inventory.")
            with log_cols[1]:
                st.metric(
                    label="Expected New Delivery Time (days)",
                    value=logistics_data["expected_new_delivery_days"],
                )
                st.caption("Lead time from the alternative supplier, assuming immediate switch.")

            if logistics_data.get("cost_impact_difference") is not None:
                st.metric(
                    label="Cost Impact vs Baseline",
                    value=f"{logistics_data['cost_impact_difference']:+.2f}%",
                )
                st.caption(
                    "Positive values mean more expensive than your current blended baseline; "
                    "negative values indicate savings."
                )

            st.write(logistics_data["reason"])
        else:
            st.info(logistics_data["reason"])
            st.caption("RouteWise will continue to monitor this lane and surface actions when risk justifies a change.")

    # Cost vs speed comparison chart
    with chart_placeholder.container():
        if logistics_data.get("recommended_supplier") and logistics_data.get(
            "expected_new_delivery_days"
        ):
            alt_lead = int(logistics_data["expected_new_delivery_days"])
            # Approximate alternative cost from baseline and cost impact.
            if logistics_data.get("cost_impact_difference") is not None:
                alt_cost = baseline_cost * (
                    1.0 + logistics_data["cost_impact_difference"] / 100.0
                )
            else:
                alt_cost = baseline_cost

            cost_df, speed_df = build_cost_speed_comparison(
                baseline_cost_per_unit=baseline_cost,
                baseline_lead_time_days=baseline_lead,
                alt_cost_per_unit=alt_cost,
                alt_lead_time_days=alt_lead,
            )

            st.markdown("**Cost per Unit – Current vs Alternative**")
            st.bar_chart(cost_df)

            st.markdown("**Lead Time – Current vs Alternative**")
            st.bar_chart(speed_df)
        else:
            st.caption(
                "Cost vs speed comparison will appear here when a high‑risk reroute "
                "is recommended."
            )

    # ------------------------------------------------------------------
    # Executive summary
    # ------------------------------------------------------------------
    summary_text = generate_executive_summary(
        source=source_port,
        destination=destination_port,
        threat=threat_data,
        risk=risk_data,
        logistics=logistics_data,
    )
    summary_placeholder.write(summary_text)


if __name__ == "__main__":
    main()

