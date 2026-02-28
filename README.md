# RouteWise – Self-Healing Supply Chain

RouteWise is an Agentic AI system that predicts supply chain disruptions and autonomously recommends optimized alternative sourcing and routing strategies before operational impact occurs.

---

## The Idea

Traditional supply chains operate reactively:

Disruption → Manual response → Delay → Revenue loss

RouteWise breaks this loop using a three-agent autonomous architecture.

---

## How It Works

### Sentinel Agent – Monitoring
Scans for disruption signals (strikes, typhoons, congestion, sanctions) using demo or live API mode.

### Analyst Agent – Risk & Impact
- Computes composite risk score (1–10)
- Predicts delay duration
- Estimates business impact

### Logistics Agent – Optimization
Uses multi-objective weighted scoring to:
- Evaluate alternative suppliers
- Balance cost, speed, reliability, and inventory
- Recommend the best rerouting strategy

---

## Dashboard Features

- Trade route configuration
- Threat detection panel
- Risk score & delay prediction
- Alternative supplier recommendation
- Cost vs Speed comparison charts
- Executive summary of system decisions

Built using **Python + Streamlit**.

---

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Requests
- Optional: NewsAPI

---

## Run Locally

```bash
git clone https://github.com/Anshugupta9613/RouteWise.git
cd RouteWise
py -m pip install -r requirements.txt
py -m streamlit run app.py
