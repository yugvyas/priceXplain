"""
Deal Finder — listings priced below the model's fair value.

Site plan (map) and Area Statement (ranked schedule) share one selection: the
plot chosen in the schedule is drawn in focus violet on the map, and its
dimension-string explanation opens beneath.
"""

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import APP_CONFIG
from models.explain import _fmt_price
from app.components.artifacts import fold_shap, scored_listings
from app.components.charts import site_plan
from app.components import plan

# Gaps this large are more often data errors (mistyped price/area) than
# bargains; flag them rather than present them as the best deals.
VERIFY_GAP_PCT = 50
MAX_ROWS = 200
ALL = "All cities"
BUDGET_STEPS = [20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000, 100000]  # ₹ lakhs


def _budget_label(lakhs: int) -> str:
    if lakhs >= 100000:
        return "No limit"
    return f"₹{lakhs / 100:g} Cr" if lakhs >= 100 else f"₹{lakhs}L"


def _short(text: str, n: int = 16) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def plot_no(listing_id: int) -> str:
    return f"P-{int(listing_id):05d}"


def _filters(cities: list[str]):
    c1, c2, c3 = st.columns([2.2, 1.5, 1.9], gap="medium")
    with c1:
        # Lead with one legible city sheet; "All cities" draws four small sheets.
        default = "Bangalore" if "Bangalore" in cities else ALL
        city = st.segmented_control("City", cities + [ALL], default=default, key="df_city") or ALL
    with c2:
        threshold = st.slider("Below fair value by at least", 10, 60,
                              APP_CONFIG["default_threshold_pct"], step=5, format="%d%%", key="df_threshold")
    with c3:
        bhk = st.pills("Bedrooms (BHK) — any if none selected", [1, 2, 3, 4, 5, 6],
                       selection_mode="multi", key="df_bhk")
    with st.expander("Budget and data-quality filters"):
        b1, b2 = st.columns([3, 2], gap="medium")
        with b1:
            budget = st.select_slider("Listed price", options=BUDGET_STEPS, value=(BUDGET_STEPS[0], BUDGET_STEPS[-1]),
                                      format_func=_budget_label, key="df_budget")
        with b2:
            show_verify = st.toggle(f"Include gaps of {VERIFY_GAP_PCT}%+ (likely data errors)",
                                    value=True, key="df_verify")
    return city, threshold, bhk, budget, show_verify


def render(df, model, explainer, feature_names):
    """Render the Deal Finder sheet."""
    scored, X = scored_listings()
    cities = sorted(scored["city"].unique().tolist())

    st.markdown(
        '<p class="lede">Each listing is priced by a model that never saw it in training, so the gap '
        'between its asking price and fair value is real, not an echo. Prices are 2020 asking prices; '
        'a deal is cheap <i>relative to similar listings</i>.</p>',
        unsafe_allow_html=True,
    )
    city, threshold, bhk, budget, show_verify = _filters(cities)

    d = scored[scored["gap_pct"] >= threshold]
    if city != ALL:
        d = d[d["city"] == city]
    if bhk:
        d = d[d["bedrooms"].isin(bhk)]
    lo, hi = budget
    d = d[(d["price"] >= lo * 1e5) & (d["price"] <= hi * 1e5)]
    if not show_verify:
        d = d[d["gap_pct"] < VERIFY_GAP_PCT]
    # Credible deals first; likely data errors (50%+ gaps) follow, still listed.
    d = d.assign(_verify=d["gap_pct"] >= VERIFY_GAP_PCT).sort_values(
        ["_verify", "gap_pct"], ascending=[True, False])

    n_verify = int((d["gap_pct"] >= VERIFY_GAP_PCT).sum())
    if d.empty:
        st.markdown(plan.empty(
            f"No plots are {threshold}% or more below fair value with these filters. "
            "<b>Lower the threshold</b>, clear the bedroom filter, or widen the budget."
        ), unsafe_allow_html=True)
        return

    shown = d.head(MAX_ROWS)  # keeps scored's index: row → feature matrix

    # Selection lives in the schedule; read it first so the site plan can focus it.
    sel_rows = (st.session_state.get("deal_schedule") or {}).get("selection", {}).get("rows", [])
    sel_pos = sel_rows[0] if sel_rows and sel_rows[0] < len(shown) else 0
    selected = shown.iloc[sel_pos]

    aside = (f"<b>{len(d):,}</b> plots ≥{threshold}% below fair value · median gap "
             f"<b>{d['gap_pct'].median():.0f}%</b>"
             + (f" · <b>{n_verify:,}</b> to verify" if n_verify else ""))

    left, right = st.columns([7, 5], gap="medium")
    with left:
        where = city if city != ALL else "4 cities"
        st.markdown(plan.sheet_head(f"Site plan — {where}", aside), unsafe_allow_html=True)
        st.plotly_chart(
            site_plan(d.head(4000), None if city == ALL else city, int(selected["listing_id"]), VERIFY_GAP_PCT),
            width="stretch", config={"displayModeBar": False, "scrollZoom": True}, key="site_plan",
        )
        st.markdown(plan.plan_key(VERIFY_GAP_PCT), unsafe_allow_html=True)

    with right:
        more = f" · top {MAX_ROWS} shown" if len(d) > MAX_ROWS else ""
        st.markdown(plan.sheet_head("Area statement", f"Ranked by gap, verify last{more} · select a row"),
                    unsafe_allow_html=True)
        shap_map = fold_shap((int(selected["listing_id"]),))
        # Fixed-width columns. Locality leads so it stays readable on phones:
        # Locality + Below + Listed + Fair fit a 390px screen; Plot (also on the
        # map pins and the detail heading) and City follow behind a scroll there.
        # Gap is floored so nothing under the verify line reads "50%".
        table = pd.DataFrame({
            "Locality": [_short(v) for v in shown["locality"]],
            "Below": np.floor(shown["gap_pct"]).astype(int).values,
            "Listed": (shown["price"] / 1e5).values,
            "Fair value": (shown["predicted_price"] / 1e5).values,
            "Plot": shown["listing_id"].map(plot_no).values,
        })
        if city == ALL:
            table["City"] = shown["city"].values
        verify_rows = shown["gap_pct"].values >= VERIFY_GAP_PCT
        styled = (table.style
                  .format({"Below": "{:d}%", "Listed": "{:.1f}L", "Fair value": "{:.1f}L"})
                  .apply(lambda col: [f"color: {plan.VERIFY if v else plan.BELOW}; font-weight: 650"
                                      for v in verify_rows], subset=["Below"]))
        st.dataframe(
            styled, key="deal_schedule", on_select="rerun", selection_mode="single-row",
            hide_index=True, width="stretch", height=478,
            column_config={
                "Locality": st.column_config.TextColumn(width=122),
                "Below": st.column_config.TextColumn("Below", width=52),
                "Listed": st.column_config.TextColumn("Listed ₹", width=60),
                "Fair value": st.column_config.TextColumn("Fair ₹", width=62),
                "Plot": st.column_config.TextColumn(width=72),
                "City": st.column_config.TextColumn(width=80),
            },
        )

    _detail(selected, X, scored, shap_map, feature_names)


def _detail(s: pd.Series, X: pd.DataFrame, scored: pd.DataFrame, shap_map: dict, feature_names):
    lid = int(s["listing_id"])
    verify = s["gap_pct"] >= VERIFY_GAP_PCT
    st.markdown(plan.sheet_head(f"{plot_no(lid)} · {s['title']}",
                                "Priced by a model that never saw this listing", cls="detail"),
                unsafe_allow_html=True)
    a, b = st.columns([4, 8], gap="large")
    loc_rows = scored[(scored["city"] == s["city"]) & (scored["locality"] == s["locality"])]
    with a:
        st.markdown(
            plan.stamp("verify" if verify else "below",
                       "Verify — likely data error" if verify else "Below fair value",
                       f"{int(np.floor(s['gap_pct']))}%"),
            unsafe_allow_html=True,
        )
        st.markdown(plan.statement([
            ("Listed price", _fmt_price(s["price"]), ""),
            ("Fair value", _fmt_price(s["predicted_price"]), "model estimate, ±15% typical error"),
            ("Difference", _fmt_price(s["predicted_price"] - s["price"]), ""),
            ("Carpet area", f"{s['area_sqft']:,.0f} sq ft", f"{int(s['bedrooms'])} BHK · "
             f"{'resale' if s['resale'] else 'new construction'}"),
            ("Listed price / sq ft", f"₹{s['price_per_sqft']:,.0f}", ""),
            (f"Median in {s['locality']}", f"₹{loc_rows['price_per_sqft'].median():,.0f}",
             f"{len(loc_rows):,} listings"),
        ], head=("Statement", "₹"), emphasize={1}), unsafe_allow_html=True)
        if verify:
            st.markdown(
                '<p class="dim-note">A gap this large usually means the price or area was mistyped in the '
                'source listing. Check the original before treating it as a bargain.</p>',
                unsafe_allow_html=True,
            )
    with b:
        if lid in shap_map:
            sv, base = shap_map[lid]
            sv = np.array(sv)
            x = dict(zip(feature_names, X.loc[s.name].values))
            st.markdown(plan.dimension_string(sv, base, feature_names, x, s["locality"], s["city"],
                                              listed=float(s["price"])), unsafe_allow_html=True)
            st.markdown(f'<p class="dim-note">{plan.explanation_sentence(sv, feature_names)} Each line '
                        'scales the running price by its effect; the chain closes exactly on the fair value.</p>',
                        unsafe_allow_html=True)
