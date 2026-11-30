# PriceXplain — Data Pipeline

## Overview

The app runs on **real listings**. A synthetic generator is kept as test data.

```bash
python -m pipeline.pipeline                     # real listings (default)
python -m pipeline.pipeline --source synthetic  # synthetic test data
```

| Source | Input | Output |
|--------|-------|--------|
| Real (default) | `data/raw/metro_housing/*.csv` + `data/reference/locality_coords.csv` | `data/processed/listings_processed.csv` (14,372 rows, 55 columns) |
| Synthetic | `data/raw/synthetic_listings.csv` | `data/processed/synthetic_processed.csv` |

---

## Part A — Real Listings

### Source

**"Housing Prices in Metropolitan Areas of India"** — Kaggle, user ruchi798,
licence **CC0 (public domain)**. About 33,000 listings scraped around 2020, one
CSV per city: Bangalore, Chennai, Delhi, Hyderabad, Kolkata, Mumbai.

Download the zip from
https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india
and unzip it into `data/raw/metro_housing/` (raw data is git-ignored; the
processed CSV is committed).

Raw columns: `Price`, `Area` (sq.ft), `Location`, `No. of Bedrooms`, `Resale`
(0 = new, 1 = resale), and 35 amenity flags coded **1 = yes, 0 = no, 9 = not
recorded**. There is no age, floor, furnishing, property type, bathrooms,
builder or listing date. Prices are **asking prices**, and the source drops
everything under ₹20L.

### Step 1: Load (`scrapers/metro_housing.py`)

`load_metro_housing()` reads all six CSVs, renames columns
(`SwimmingPool` → `amen_swimming_pool`), maps amenity code 9 → NaN, renames
Delhi → **Delhi NCR** (it includes Noida/Gurgaon-road listings) and drops exact
duplicate rows: 32,963 → **29,135**.

### Step 2: Exclude Mumbai and Kolkata (`pipeline/real_pipeline.py: EXCLUDED_CITIES`)

In these two cities price barely relates to flat size, consistent with prices
attached to the wrong listings in the original scrape. Evidence (after cleaning):

| City | corr(log price, log area) | Model alone: typical error (MdAPE) | log R² |
|------|---------------------------|-----------------------------------|--------|
| Hyderabad | 0.87–0.91 | 9.6% | 0.91 |
| Delhi NCR | 0.61–0.82 | 16.7% | 0.64 |
| Chennai | 0.54–0.68 | 15.9% | 0.52 |
| Bangalore | 0.39–0.61 | 17.5% | 0.53 |
| **Mumbai** | **~0.38** | **37.5%** | **0.28** |
| **Kolkata** | **~0.17** | **41.8%** | **−0.08** |

A Kolkata-only model does worse than predicting the average. Keeping them made
the overall model worse and filled the Deal Finder with data errors, so they're
excluded: 29,135 → **15,935** listings.

### Step 3: Clean (`clean_real`)

| Rule | Removed |
|------|---------|
| Bedrooms ≤ 6, area 250–10,000 sq.ft, price ≥ ₹1,500/sqft | 216 |
| Price/sqft outlier: robust z-score of log(price/sqft) > 3 against the listing's **locality** (or city, if the locality has < 10 listings) | 1,347 |

Robust z = |x − median| / (1.4826 × MAD), MAD floored at 0.05. Locality-level
is needed because city-level spread is too wide: a Kharghar flat at ₹1 lakh/sqft
looked normal next to Worli. The ₹1,500/sqft floor catches localities whose own
data is half wrong: Greater Kailash listings split between ~₹3.8k/sqft (errors)
and ₹35–50k (real), so its local median can't flag a 7,254 sqft flat at ₹20L.
Result: **14,372 listings**, 1,027 localities.

| City | Listings | Median price/sqft |
|------|----------|-------------------|
| Bangalore | 5,034 | ₹5,300 |
| Chennai | 3,786 | ₹5,400 |
| Delhi NCR | 3,666 | ₹6,900 |
| Hyderabad | 1,886 | ₹5,100 |

Some bad listings survive any filter. The Deal Finder flags gaps of 50%+ as
"⚠ Verify listing" for that reason.

### Step 4: Geocode (`pipeline/geocode.py`, run once)

```bash
python -m pipeline.geocode   # ~15 min; results committed, rarely needed
```

Looks up each (city, locality) with OpenStreetMap Nominatim (1 request/sec,
bounded to a box around the city centre; results outside it are rejected).
Tries `"<locality>, <city>"` then `"<locality>"`. Cached in
`data/reference/locality_coords.csv` and resumable.

Result: **892 / 1,069 localities (83%)**, covering **90% of listings**.
Misses are mostly messy names ("Residential FlatUttarahalli Hobli") and get
the city's median coordinates with `geo_known = 0`.

### Step 5: Features (`add_features`)

| Feature | Description |
|---------|-------------|
| `price_per_sqft` | price / area — **display only, never a model input** |
| `amen_*` (35) | Amenity flags; not recorded → 0 |
| `amenities_known` | 1 if the listing records any amenities (only ~29% do) — keeps "unknown" separate from "absent" |
| `amenity_score` | Count of amenities |
| `lat`, `lng`, `geo_known` | From the geocode cache; city median when not found |
| `dist_to_cbd` | Haversine km to the city centre (`config/settings.py: CITIES`) |
| `city_*` (4) | One-hot city |
| `locality_key` | `"<city>\|<locality>"` — names like "Sector 6" repeat across cities |
| `title` | `"3 BHK in Gachibowli, Hyderabad"` for display |
| `listing_id` | Row key matching listings to cross-fitted predictions |

### Features Used for ML Training (49)

`models/features.py: base_feature_names()` takes the numeric columns minus
`price`, `price_per_sqft` and `listing_id` (48), and `models/train.py` appends
`locality_encoded` from the fold-fitted `TargetEncoder`. The ordered list is in
`models/artifacts/feature_names.json`:

```
area_sqft, bedrooms, resale, amen_* (35), amenities_known, amenity_score,
lat, lng, geo_known, dist_to_cbd,
city_Bangalore, city_Chennai, city_Delhi NCR, city_Hyderabad,
locality_encoded
```

---

## Part B — Synthetic Test Data

`scrapers/synthetic_generator.py` generates 5,500 listings with messy Indian
strings (`"₹ 1.25 Cr"`, `"1,662 sqft"`, `"5 out of 12"`) for testing the string
parsers. Prices follow
`area × city rate × locality premium × age × furnishing × property type × Normal(1, 0.15)`.

The synthetic path runs `pipeline/cleaner.py` (price/area/age/floor parsers),
`pipeline/imputer.py` (KNN for area/age using bedrooms — never price; mode for
bathrooms; "Unknown" for furnishing/builder) and `pipeline/feature_engineer.py`.
Its output isn't used by the app.

---

## Target Leakage — How It's Prevented

A model input must not contain the listing's own price.

| Risk | Prevention |
|------|------------|
| `price_per_sqft` (= price / area) as a feature | Excluded from model inputs (`models/features.py: LEAKY_OR_ID_COLUMNS`); kept in the CSV for display |
| Locality price level computed over the whole dataset (includes the row itself and the test set) | `pipeline/target_encoder.py: TargetEncoder` is fitted in `models/train.py` on training rows only. Training rows get **out-of-fold** encodings (5 folds); test rows and the app use the train-fitted encoder. Smoothed toward the **city** mean (m = 10), so small localities aren't pulled toward other cities' prices. |
| Imputing features from price (synthetic path) | KNN imputer uses bedrooms/area only |
| Scoring listings with a model trained on them (Deal Finder) | Cross-fitted predictions — see `ML_MODELING.md` |

The price/sqft outlier filter in Step 3 does use price, but it removes rows; it
never creates a model input.

`tests/test_leakage.py` and `tests/test_real_data.py` guard these.
