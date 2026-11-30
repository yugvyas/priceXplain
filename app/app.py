"""
PriceXplain — Streamlit entry point.

Run from the project root:
    streamlit run app/app.py

DIRECTION CONTRACT — "Sanctioned Plan"
THESIS: Every listing is drawn like a municipal-sanctioned building plan: the
  fair price is a dimension and its reasons are the dimension string that adds
  up to it. Refuses the KPI-cards-plus-tabs real-estate dashboard.
OWN-WORLD: Ammonia blueline print — cool paper #F3F6F8 on a 24px drafting
  grid, blue-violet line ink #24358A, title blocks and ruled statements,
  45° dimension ticks, rubber stamps that carry data. Violet #5B3E96 is
  reserved for what is in focus; green #1E7A4E = below fair value; red
  pencil #B3261E = verify. One face: Archivo, condensed width for labels.
STORY: A visitor sees ranked real deals on a city site plan, picks one, and
  reads exactly why the model prices it where it does — then values their
  own home and checks its rental yield the same way.
FIRST VIEWPORT: Title-block masthead (name, cities, listings, accuracy,
  source) over sheet tabs; Deal Finder controls inline; site-plan map (7/12)
  beside the Area Statement schedule (5/12); selecting a row focuses its plot
  violet and opens its stamp, statement and dimension string below.
FORM: Sanctioned building plan / blueline print, #5 on the ordered list;
  seed key 218b8335. Code-led.
FINISH: unreviewed and undocumented is unfinished; this build ends with the
  finish review, the verdict, and DESIGN.md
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
from app.components import artifacts, plan

CSS_PATH = ROOT / "app" / "assets" / "style.css"

st.set_page_config(
    page_title=f"{APP_CONFIG['page_title']} — fair-price survey",
    page_icon=":material/architecture:",
    layout="wide",
    initial_sidebar_state="collapsed",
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
    best = metrics.get("best_model")
    model = ""
    if best and best in metrics:
        m = metrics[best]
        model = (f"Model: {best.replace('xgboost', 'XGBoost')} on log price · typical error "
                 f"{m.get('median_ape', m['mape']):.0f}% · R² (log) {m.get('r2_log', m['r2']):.2f}")
    processed = ""
    if artifacts.DATA_PATH.exists():
        processed = f"Processed {datetime.fromtimestamp(artifacts.DATA_PATH.stat().st_mtime):%d %b %Y}"
    gh = APP_CONFIG.get("github_url")
    items = [
        'Data: <a href="https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india" '
        'target="_blank" rel="noopener">Housing Prices in Metropolitan Areas of India</a> (CC0), 2020 asking prices',
        "Locations © OpenStreetMap contributors (ODbL)",
        model, processed,
        f'<a href="{gh}" target="_blank" rel="noopener">GitHub</a>' if gh else "",
    ]
    st.markdown('<div class="foot">' + "".join(f"<span>{i}</span>" for i in items if i) + "</div>",
                unsafe_allow_html=True)


def main():
    load_css()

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
    metrics = artifacts.load_model_metrics()
    best = metrics.get(metrics.get("best_model", ""), {})

    st.markdown(plan.title_block(len(df), sorted(df["city"].unique()), best.get("median_ape"),
                                 APP_CONFIG.get("github_url")), unsafe_allow_html=True)

    tab_deals, tab_val, tab_yield = st.tabs([
        ":material/location_on: Deal Finder",
        ":material/straighten: Valuation",
        ":material/payments: Rental Yield",
    ])
    with tab_deals:
        deal_finder.render(df, model, explainer, feature_names)
    with tab_val:
        valuation.render(df, model, explainer, feature_names)
    with tab_yield:
        yield_estimator.render(df, model, explainer, feature_names)

    render_footer(metrics)


main()
