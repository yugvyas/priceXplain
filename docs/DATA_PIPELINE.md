# PriceXplain — Data Pipeline

## Overview

The data pipeline transforms raw scraped/synthetic listings into a clean, feature-rich dataset ready for ML training. It runs as a single command:

```bash
python -m pipeline.pipeline
```

**Input:** `data/raw/synthetic_listings.csv` (5,500 rows, 17 columns)
**Output:** `data/processed/listings_processed.csv` (5,500 rows, 43 columns)

---

## Step 1: Synthetic Data Generation (`scrapers/synthetic_generator.py`)

Generates 5,500 realistic Indian real estate listings. Run:

```bash
python -m scrapers.synthetic_generator
```

### How Prices Are Computed (Correlated, Not Random)

Each listing's price follows this formula:

```
price = area_sqft × base_price_per_sqft × locality_premium × age_factor × furnishing_factor × property_type_factor × noise
```

Where:
- `base_price_per_sqft`: City-specific (Mumbai ₹18K, Bangalore ₹7.5K, Pune ₹6K, etc.)
- `locality_premium`: 0.55 (Faridabad) to 2.40 (Worli, Mumbai)
- `age_factor`: 1.08 (Under Construction) to 0.78 (10+ Years)
- `furnishing_factor`: 1.00 (Unfurnished) to 1.12 (Fully Furnished)
- `property_type_factor`: 0.92 (Builder Floor) to 1.55 (Penthouse)
- `noise`: Normal(1.0, 0.15) — ±15% random variation

### Realistic Messiness Injected

| Field | NaN Rate | Purpose |
|-------|----------|---------|
| bathrooms | ~5% | Tests imputation |
| age | ~3% | Tests imputation |
| furnishing | ~2% | Tests categorical fill |
| builder | ~17% (Nones + 1% NaN) | Tests handling unknowns |

### Raw Format (Mimics Real Scraping Output)

Prices are stored as strings like `"₹ 1.25 Cr"`, `"₹ 85.00 Lac"` — the cleaner must parse these.
Areas are stored as `"1200 sq.ft"`, `"1,662 sqft"` — varied formats.
Floors are stored as `"5 out of 12"`, `"Floor 2 of 31"`, `"18/25"`.

### Locality Coverage

75 real localities across 6 cities, each with:
- Accurate GPS coordinates (hardcoded in `feature_engineer.py`)
- Realistic premium factor relative to city base price

---

## Step 2: Cleaning (`pipeline/cleaner.py`)

**Function:** `clean_dataframe(df)` → adds/replaces numeric columns from raw strings.

### Price Parser (`parse_price`)

```python
"₹ 1.25 Cr"      → 12,500,000.0
"₹ 85 Lac"        → 8,500,000.0
"₹ 85,00,000"     → 8,500,000.0
"₹85L"            → 8,500,000.0
"Price on Request" → None
```

Handles: Cr, Crore, Lac, Lakh, L, K multipliers. Indian comma format. Currency symbol optional.

### Area Parser (`parse_area`)

```python
"1200 sq.ft"    → 1200
"1,200 sqft"    → 1200
"111.5 sq. m."  → 1200  (× 10.764 conversion)
```

### Age Parser (`parse_age`)

```python
"Under Construction" → 0.0
"0-1 Years"          → 0.5
"1-5 Years"          → 3.0
"5-10 Years"         → 7.5
"10+ Years"          → 15.0
```

### Floor Parser (`parse_floor`)

```python
"5 out of 12"   → (5, 12)
"Floor 5 of 12" → (5, 12)
"5/12"          → (5, 12)
"Ground"        → (0, None)
```

### Columns After Cleaning (21)

Original 17 raw columns + `area_sqft`, `age_years`, `floor_num`, `total_floors`.

---

## Step 3: Imputation (`pipeline/imputer.py`)

**Function:** `impute_missing(df)` → fills NaN values using appropriate strategies.

| Column | Strategy | Detail |
|--------|----------|--------|
| `price` | **Drop** rows | Target variable — cannot impute |
| `area_sqft` | KNN (k=5) | Neighbours by bedrooms (never price — that would leak the target) |
| `age_years` | KNN (k=5) | Neighbours by bedrooms and area (never price) |
| `bathrooms` | Mode by BHK group | e.g., 3 BHK → mode is 3 baths |
| `furnishing` | Fill "Unknown" | Treated as a category |
| `builder` | Fill "Unknown" | Treated as a category |

**Result:** 0 rows dropped (all 5,500 have valid prices), 275 bathrooms filled, 110 furnishing filled, 937 builders filled.

---

## Step 4: Feature Engineering (`pipeline/feature_engineer.py`)

**Function:** `engineer_features(df)` → adds 21 new columns. `pipeline.py` then adds a `listing_id` key (43 total).

### Core Derived Features

| Feature | Formula | Type |
|---------|---------|------|
| `price_per_sqft` | price / area_sqft — **display only, never a model input** | float |
| `amenity_score` | count of amenities (comma-split) | int |
| `floor_ratio` | floor_num / total_floors | float |
| `is_top_floor` | floor_num == total_floors | 0/1 |
| `is_ground_floor` | floor_num == 0 | 0/1 |
| `age_bucket` | pd.cut into 5 bins | categorical |
| `listing_age_days` | today - posted_date | int |

### Spatial Features

| Feature | Method |
|---------|--------|
| `lat`, `lng` | Static lookup of 75 known localities |
| `dist_to_cbd` | Haversine distance (km) from listing to city's CBD coords |

### Encoding Features

| Feature | Method |
|---------|--------|
| `city_*` (6 columns) | One-hot encoding |
| `property_type_*` (4 columns) | One-hot encoding |
| `furnishing_encoded` | Ordinal: Unfurnished=0, Semi=1, Fully=2, Unknown=-1 |

### Final Column List (43 columns)

```
listing_id, title, price, area, locality, city, bedrooms, bathrooms, furnishing, age, floor,
amenities, builder, listing_type, posted_date, property_type, url, source,
area_sqft, age_years, floor_num, total_floors,
price_per_sqft, amenity_score, floor_ratio, is_top_floor, is_ground_floor,
age_bucket, listing_age_days, lat, lng, dist_to_cbd,
city_Bangalore, city_Chennai, city_Delhi NCR, city_Hyderabad, city_Mumbai, city_Pune,
property_type_Apartment, property_type_Builder Floor, property_type_Penthouse, property_type_Villa,
furnishing_encoded
```

### Features Used for ML Training (27)

`models/features.py: base_feature_names()` takes the numeric columns minus the
target, anything derived from it, and IDs. `models/train.py` then appends the
two fold-fitted encodings. The ordered list is saved to
`models/artifacts/feature_names.json`:

```json
["bedrooms", "bathrooms", "area_sqft", "age_years", "floor_num", "total_floors",
 "amenity_score", "floor_ratio", "is_top_floor", "is_ground_floor",
 "listing_age_days", "lat", "lng", "dist_to_cbd",
 "city_Bangalore", "city_Chennai", "city_Delhi NCR", "city_Hyderabad", "city_Mumbai", "city_Pune",
 "property_type_Apartment", "property_type_Builder Floor", "property_type_Penthouse",
 "property_type_Villa", "furnishing_encoded", "locality_encoded", "builder_encoded"]
```

---

## Target Leakage — How It's Prevented

A model input must not contain the listing's own price. Three leaks existed
and have been fixed:

| Leak | Why it leaked | Fix |
|------|---------------|-----|
| `price_per_sqft` as a feature | It's `price / area_sqft`; with `area_sqft` also an input, the model just multiplies them back | Excluded from model inputs (`models/features.py: LEAKY_OR_ID_COLUMNS`). Kept in the CSV for display. |
| `locality_encoded`, `builder_encoded` | Mean `price_per_sqft` per category over the **whole** dataset — including the row itself and the test set | No longer computed by the pipeline. `pipeline/target_encoder.py: TargetEncoder` is fitted in `models/train.py` on training rows only; training rows get **out-of-fold** encodings (5 folds), test rows and the app use the train-fitted encoder. Smoothed toward the global mean (m=20). |
| KNN imputation of `age_years`/`area_sqft` | Used `price` as a neighbour signal | Neighbours chosen by bedrooms/area only |

`tests/test_leakage.py` guards each of these.
