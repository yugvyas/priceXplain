"""
Rental Yield Estimator — gross/net yield, payback and city benchmarks.
"""

import math

import streamlit as st

from config.settings import CITIES
from models.explain import _fmt_price
from app.components.charts import CITY_YIELD_BENCHMARKS
from app.components import plan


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
        return "verdict-good", "good"
    if net_yield >= 2.0:
        return "verdict-avg", "average"
    return "verdict-bad", "below average"


STAMP_KIND = {"verdict-good": "below", "verdict-avg": "ink", "verdict-bad": "verify"}


def render(df, model, explainer, feature_names):
    """Render the Rental Yield sheet."""
    st.markdown(
        '<p class="lede">What a purchase returns as a rental, after running costs, and how that compares '
        'with typical city yields. Updates as you type.</p>',
        unsafe_allow_html=True,
    )
    cities = sorted(df["city"].dropna().unique().tolist()) if "city" in df.columns else list(CITIES)
    st.session_state.setdefault("yield_price", 10_000_000)

    inputs, result = st.columns([5, 7], gap="large")
    with inputs:
        st.markdown(plan.sheet_head("Purchase and running costs"), unsafe_allow_html=True)
        price = st.number_input("Purchase price (₹)", min_value=100_000, step=100_000, key="yield_price",
                                help="Use the Valuation sheet's 'Check rental yield' button to bring a fair value here.")
        st.markdown(f'<p class="field-echo num">{plan.inr(price)} · {_fmt_price(price)}</p>', unsafe_allow_html=True)
        rent = st.number_input("Expected monthly rent (₹)", min_value=0, value=30_000, step=1_000, key="yield_rent")
        st.markdown(f'<p class="field-echo num">{plan.inr(rent)} a month · {_fmt_price(rent * 12)} a year</p>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            maintenance = st.number_input("Maintenance / month (₹)", min_value=0, value=5_000, step=500,
                                          key="yield_maint")
            insurance = st.number_input("Insurance / year (₹)", min_value=0, value=10_000, step=1_000,
                                        key="yield_ins")
        with c2:
            tax = st.number_input("Property tax / year (₹)", min_value=0, value=15_000, step=1_000,
                                  key="yield_tax")
            city = st.selectbox("Benchmark city", cities, key="yield_city")

    m = compute_yield_metrics(price, rent, maintenance, tax, insurance)
    css, label = yield_verdict(m["net_yield"])
    costs = maintenance * 12 + tax + insurance
    never = math.isinf(m["payback_years"])

    with result:
        st.markdown(plan.sheet_head("Returns", f"on {_fmt_price(price)}"), unsafe_allow_html=True)
        st.markdown(plan.stamp(STAMP_KIND[css], f"Net yield · {label}", f"{m['net_yield']:.2f}%"),
                    unsafe_allow_html=True)
        st.markdown(plan.statement([
            ("Annual rent", _fmt_price(m["annual_rent"]), ""),
            ("Annual running costs", _fmt_price(costs), "maintenance, property tax, insurance"),
            ("Net income", _fmt_price(m["net_income"]), ""),
            ("Gross yield", f"{m['gross_yield']:.2f}%", "rent ÷ price"),
            ("Net yield", f"{m['net_yield']:.2f}%", "good above 3.5%, average 2–3.5%"),
            ("Price-to-rent ratio", "—" if math.isinf(m["price_to_rent"]) else f"{m['price_to_rent']:.1f}×", ""),
            ("Payback period", "Never" if never else f"{m['payback_years']:.1f} years", "price ÷ net income"),
        ], head=("Statement", "Value"), emphasize={4}), unsafe_allow_html=True)
        if m["net_income"] <= 0:
            st.markdown(plan.empty("<b>Running costs exceed the rent</b>, so this property never pays for "
                                   "itself as a rental. Raise the rent or lower the costs."),
                        unsafe_allow_html=True)

        st.markdown(plan.sheet_head("Gross yield against city benchmarks", "your property in violet"),
                    unsafe_allow_html=True)
        st.markdown(plan.benchmark_dimensions(CITY_YIELD_BENCHMARKS, city, m["gross_yield"]),
                    unsafe_allow_html=True)
        note = "" if city in CITY_YIELD_BENCHMARKS else f" No benchmark is available for {city}."
        st.markdown('<p class="dim-note">Benchmarks are typical market rules of thumb, not figures from '
                    f'this dataset.{note}</p>', unsafe_allow_html=True)
