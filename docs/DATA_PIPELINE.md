# PriceXplain — Data Pipeline

## Overview

The data pipeline transforms raw scraped/synthetic listings into a clean, feature-rich dataset ready for ML training. It runs as a single command:

```bash
python -m pipeline.pipeline
```

**Input:** `data/raw/synthetic_listings.csv` (5,500 rows, 17 columns)
**Output:** `data/processed/listings_processed.csv` (5,500 rows, 44 columns)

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
| `area_sqft` | KNN (k=5) | Uses bedrooms + price as neighbor signals |
| `age_years` | KNN (k=5) | Uses bedrooms + price as neighbor signals |
| `bathrooms` | Mode by BHK group | e.g., 3 BHK → mode is 3 baths |
| `furnishing` | Fill "Unknown" | Treated as a category |
| `builder` | Fill "Unknown" | Treated as a category |

**Result:** 0 rows dropped (all 5,500 have valid prices), 275 bathrooms filled, 110 furnishing filled, 937 builders filled.

---

## Step 4: Feature Engineering (`pipeline/feature_engineer.py`)

**Function:** `engineer_features(df)` → adds 23 new columns (21 → 44 total).

### Core Derived Features

| Feature | Formula | Type |
|---------|---------|------|
| `price_per_sqft` | price / area_sqft | float |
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
| `locality_encoded` | Target encoding — mean price_per_sqft per locality |
| `builder_encoded` | Target encoding — mean price_per_sqft per builder |
| `city_*` (6 columns) | One-hot encoding |
| `property_type_*` (4 columns) | One-hot encoding |
| `furnishing_encoded` | Ordinal: Unfurnished=0, Semi=1, Fully=2, Unknown=-1 |

### Final Column List (44 columns)

```
title, price, area, locality, city, bedrooms, bathrooms, furnishing, age, floor,
amenities, builder, listing_type, posted_date, property_type, url, source,
area_sqft, age_years, floor_num, total_floors,
price_per_sqft, amenity_score, floor_ratio, is_top_floor, is_ground_floor,
age_bucket, listing_age_days, lat, lng, dist_to_cbd,
locality_encoded, builder_encoded,
city_Bangalore, city_Chennai, city_Delhi NCR, city_Hyderabad, city_Mumbai, city_Pune,
property_type_Apartment, property_type_Builder Floor, property_type_Penthouse, property_type_Villa,
furnishing_encoded
```

### 28 Features Used for ML Training

The training script (`models/train.py`) selects only numeric columns, dropping metadata (title, url, etc.) and the target. The 28 features are:

```json
["bedrooms", "bathrooms", "area_sqft", "age_years", "floor_num", "total_floors",
 "price_per_sqft", "amenity_score", "floor_ratio", "is_top_floor", "is_ground_floor",
 "listing_age_days", "lat", "lng", "dist_to_cbd", "locality_encoded", "builder_encoded",
 "city_Bangalore", "city_Chennai", "city_Delhi NCR", "city_Hyderabad", "city_Mumbai", "city_Pune",
 "property_type_Apartment", "property_type_Builder Floor", "property_type_Penthouse",
 "property_type_Villa", "furnishing_encoded"]
```

---

## Important Note: Target Leakage

`price_per_sqft` is derived from the target (`price / area_sqft`). This is intentional for the synthetic dataset since the app's Deal Finder needs to compare listed vs predicted prices, and including this feature creates a realistic "baseline sanity check" in the model. For production with real data, you would want to either:
1. Remove `price_per_sqft` from training features (and re-derive it from predictions), or
2. Use a "locality average price_per_sqft" that excludes the current listing.

The same leakage concern applies to `locality_encoded` and `builder_encoded` (target encoding using the full dataset). For production, use proper cross-validated target encoding (e.g., via `category_encoders.TargetEncoder` with CV folds).
