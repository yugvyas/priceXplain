"""
PriceXplain — Streamlit entry point.

Run from the project root:
    streamlit run app/app.py
"""

import importlib
import sys
from datetime import datetime
from pathlib import Path

# `streamlit run app/app.py` puts app/ on sys.path, not the project root,
# so add the root to make `app.*`, `config.*` and `models.*` importable.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from config.settings import APP_CONFIG
from app.components import artifacts
from app.components.filters import render_sidebar_filters, apply_filters

CSS_PATH = ROOT / "app" / "assets" / "style.css"

st.set_page_config(
    page_title=APP_CONFIG["page_title"],
    page_icon=APP_CONFIG["page_icon"],
    layout="wide",
)

# Page modules start with digits, so they can't be imported with a plain
# `import` statement — importlib handles them fine.
deal_finder = importlib.import_module("app.pages.01_deal_finder")
valuation = importlib.import_module("app.pages.02_valuation")
yield_estimator = importlib.import_module("app.pages.03_yield")


def load_css():
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


def render_footer(metrics: dict):
    st.markdown("---")
    parts = []
    if artifacts.DATA_PATH.exists():
        updated = datetime.fromtimestamp(artifacts.DATA_PATH.stat().st_mtime)
        parts.append(f"Data refreshed {updated:%d %b %Y}")
    best = metrics.get("best_model")
    if best and best in metrics:
        parts.append(f"Model: {best} · test R² = {metrics[best]['r2']:.3f} · "
                     f"MAPE = {metrics[best]['mape']:.1f}%")
    if APP_CONFIG.get("github_url"):
        parts.append(f"[GitHub]({APP_CONFIG['github_url']})")
    st.caption(" · ".join(parts))


def main():
    load_css()

    st.title(f"{APP_CONFIG['page_icon']} {APP_CONFIG['page_title']}")
    st.caption("Real estate underpricing & rental yield intelligence for Indian cities")

    missing = artifacts.missing_files()
    if missing:
        st.error(
            "Missing required files:\n\n"
            + "\n".join(f"- `{p.relative_to(ROOT)}`" for p in missing)
            + "\n\nRun `python -m pipeline.pipeline` then `python -m models.train`."
        )
        st.stop()

    model = artifacts.load_model()
    explainer = artifacts.load_explainer()
    feature_names = artifacts.load_feature_names()
    df = artifacts.load_data()

    filters = render_sidebar_filters(df)
    st.sidebar.caption("Filters apply to the Deal Finder tab.")
    filtered = apply_filters(df, filters)

    tab_deals, tab_val, tab_yield = st.tabs(
        ["🔍 Deal Finder", "📊 Valuation Calculator", "💰 Yield Estimator"]
    )
    with tab_deals:
        deal_finder.render(filtered, model, explainer, feature_names)
    # Valuation and yield use the full dataset as reference data, so that
    # sidebar filters don't silently change a valuation's locality averages.
    with tab_val:
        valuation.render(df, model, explainer, feature_names)
    with tab_yield:
        yield_estimator.render(df, model, explainer, feature_names)

    render_footer(artifacts.load_model_metrics())


main()
