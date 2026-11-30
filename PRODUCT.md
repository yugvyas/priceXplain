# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: recruiters and hiring managers evaluating PriceXplain as a data-science / ML portfolio project. They skim quickly and judge whether it looks and works like a credible product, not a notebook demo.

Secondary (the product's fictional-but-real user): Indian home buyers and property investors in Bangalore, Chennai, Delhi NCR and Hyderabad who want to know whether a listing is fairly priced, what a home should cost, and whether renting it out pays.

## Product Purpose

Estimates the fair asking price of residential listings, surfaces listings priced well below that estimate, and explains every estimate in plain language. Also computes rental-yield returns. Success: a visitor understands within seconds what the tool does, finds a believable "deal", and sees *why* the model thinks so.

## Positioning

Explainable valuation, not a black box: every price comes with per-factor % effects (SHAP). Deals are priced by models that never saw that listing (cross-fitted), and the app openly flags gaps that are more likely data errors than bargains. Honesty about data limits is part of the product.

## Operating Context

- Leads with the **Deal Finder** (map + ranked deals + per-deal explanation). **Valuation Calculator** and **Yield Estimator** are secondary tools.
- Typically opened from a GitHub README link or a resume, on a laptop; must also hold up on a phone.
- Deployed on Streamlit Community Cloud.

## Capabilities and Constraints

- **Stack: Streamlit (Python)** — confirmed. No custom frontend. Design is achieved through Streamlit layout, theme (`.streamlit/config.toml`), custom CSS and Plotly charts.
- Data: 14,372 real 2020 asking-price listings (Kaggle, CC0) across 4 cities; 1,027 geocoded localities (OpenStreetMap, ODbL attribution required). Mumbai and Kolkata excluded for unreliable source data.
- Model: XGBoost on log(price); typical error ~15% (10% Hyderabad … 19% Bangalore); R² (log) 0.71. Tends to over-value cheap and under-value expensive listings.
- Deals ≥ 50% below prediction are flagged "verify listing" (likely data errors).
- Valuation inputs: city, locality, BHK (1–6), area, new/resale, amenities (35 flags; empty = unrecorded).
- Yield benchmarks are hardcoded rules of thumb (no Kolkata figure; Pune/Mumbai present only in benchmarks).
- Prices are asking prices from 2020, not transaction prices or today's market.

## Brand Commitments

Name "PriceXplain". No other binding brand assets (existing blue theme, emoji icon and CSS are not commitments).

## Evidence on Hand

- Real data and model metrics: `data/processed/listings_processed.csv`, `models/artifacts/model_comparison.json`.
- No testimonials, users, press, or market-accuracy claims exist — never fabricate them.

## Product Principles

1. Show the number, then the reason — every estimate is explained.
2. Be honest about uncertainty and data quality; flag rather than hide.
3. Deals first: the first screen answers "what's underpriced?"
4. Credible product over demo: no notebook feel, no developer jargon in the UI.
