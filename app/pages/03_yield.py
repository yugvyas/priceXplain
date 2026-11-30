"""
Rental Yield Estimator — gross/net yield, payback and city benchmarks.
"""

import math

import streamlit as st

from config.settings import CITIES
from models.explain import _fmt_price
from app.components.charts import create_yield_benchmark_chart


def compute_yield_metrics(price, monthly_rent, monthly_maintenance, annual_tax, annual_insurance) -> dict:
    """Return gross/net yield (%), price-to-rent ratio and payback years."""
    annual_rent = monthly_rent * 12
    net_income = annual_rent - monthly_maintenance * 12 - annual_tax - annual_insurance
    return {
        "annual_rent": annual_rent,
        "net_income": net_income,
        "gross_yield": annual_rent / price * 100 if price > 0 else 0.0,
        "net_yield": net_income / price * 100 if price > 0 else 0.0,
        "price_to_rent": price / annual_rent if annual_rent > 0 else math.inf,
        "payback_years": price / net_income if net_income > 0 else math.inf,
    }


def yield_verdict(net_yield: float) -> tuple[str, str]:
    """Return (css_class, label) for a net yield percentage."""
    if net_yield > 3.5:
        return "verdict-good", "🟢 Good Investment"
    if net_yield >= 2.0:
        return "verdict-avg", "🟡 Average"
    return "verdict-bad", "🔴 Below Average"


def render(df, model, explainer, feature_names):
    """Render the Yield Estimator tab."""
    st.markdown("### 💰 Rental Yield Estimator")
    st.caption("Work out the returns on a rental property and compare them with city averages.")

    cities = sorted(df["city"].dropna().unique().tolist()) if "city" in df.columns else list(CITIES)

    with st.form("yield_form"):
        c1, c2 = st.columns(2)
        with c1:
            price = st.number_input("Purchase Price (₹)", min_value=100_000, value=10_000_000,
                                    step=100_000, key="yield_price")
            rent = st.number_input("Expected Monthly Rent (₹)", min_value=0, value=30_000,
                                   step=1_000, key="yield_rent")
            maintenance = st.number_input("Monthly Maintenance (₹)", min_value=0, value=5_000,
                                          step=500, key="yield_maint")
        with c2:
            tax = st.number_input("Annual Property Tax (₹)", min_value=0, value=15_000,
                                  step=1_000, key="yield_tax")
            insurance = st.number_input("Annual Insurance (₹)", min_value=0, value=10_000,
                                        step=1_000, key="yield_ins")
            city = st.selectbox("City (for benchmark)", cities, key="yield_city")
        st.form_submit_button("Calculate Yield", use_container_width=True)

    # Inputs all have defaults, so show results immediately and on every submit.
    m = compute_yield_metrics(price, rent, maintenance, tax, insurance)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gross Yield", f"{m['gross_yield']:.2f}%")
    c2.metric("Net Yield", f"{m['net_yield']:.2f}%")
    c3.metric("Price-to-Rent", "—" if math.isinf(m["price_to_rent"]) else f"{m['price_to_rent']:.1f}×")
    c4.metric("Payback Period", "Never" if math.isinf(m["payback_years"]) else f"{m['payback_years']:.1f} yrs")

    css, label = yield_verdict(m["net_yield"])
    st.markdown(
        f"<div class='{css}'>{label} — net yield {m['net_yield']:.2f}%</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Annual rent {_fmt_price(m['annual_rent'])} · "
        f"net income after costs {_fmt_price(m['net_income'])}"
    )
    if m["net_income"] <= 0:
        st.warning("Costs exceed rent, so this property doesn't pay for itself.")

    st.plotly_chart(create_yield_benchmark_chart(m["gross_yield"], city), use_container_width=True)
