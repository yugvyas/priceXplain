"""
Generate a realistic synthetic dataset of 5 000+ Indian real-estate listings.

Run directly:
    python -m scrapers.synthetic_generator
"""

import logging
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# =========================================================================== #
#  Locality data: (name, premium_factor) — premium_factor scales base price
# =========================================================================== #

LOCALITIES: dict[str, list[tuple[str, float]]] = {
    "Bangalore": [
        ("Whitefield", 1.10),
        ("Koramangala", 1.45),
        ("Indiranagar", 1.50),
        ("HSR Layout", 1.25),
        ("Electronic City", 0.85),
        ("Marathahalli", 1.05),
        ("Sarjapur Road", 0.95),
        ("Jayanagar", 1.30),
        ("Hebbal", 1.15),
        ("Yelahanka", 0.80),
        ("Banashankari", 1.00),
        ("JP Nagar", 1.10),
        ("Bellandur", 1.20),
        ("Rajajinagar", 1.15),
    ],
    "Mumbai": [
        ("Bandra West", 2.20),
        ("Andheri West", 1.60),
        ("Andheri East", 1.35),
        ("Powai", 1.50),
        ("Worli", 2.40),
        ("Goregaon East", 1.15),
        ("Thane West", 0.90),
        ("Navi Mumbai", 0.85),
        ("Malad West", 1.20),
        ("Borivali West", 1.10),
        ("Kandivali East", 1.00),
        ("Chembur", 1.25),
        ("Mulund West", 1.05),
    ],
    "Pune": [
        ("Kothrud", 1.10),
        ("Hinjewadi", 0.90),
        ("Baner", 1.15),
        ("Wakad", 0.95),
        ("Viman Nagar", 1.05),
        ("Hadapsar", 0.80),
        ("Kharadi", 1.00),
        ("Aundh", 1.10),
        ("Kondhwa", 0.75),
        ("Pimpri-Chinchwad", 0.70),
        ("Magarpatta", 1.05),
        ("Koregaon Park", 1.30),
    ],
    "Hyderabad": [
        ("Gachibowli", 1.25),
        ("HITEC City", 1.30),
        ("Madhapur", 1.20),
        ("Kondapur", 1.10),
        ("Kukatpally", 0.90),
        ("Banjara Hills", 1.60),
        ("Jubilee Hills", 1.65),
        ("Manikonda", 0.95),
        ("Uppal", 0.70),
        ("Miyapur", 0.80),
        ("Begumpet", 1.15),
        ("Secunderabad", 0.95),
    ],
    "Delhi NCR": [
        ("Dwarka", 1.00),
        ("Noida Sector 150", 0.80),
        ("Gurgaon Sector 56", 1.30),
        ("Greater Noida", 0.65),
        ("Gurgaon Golf Course Road", 1.70),
        ("Vasant Kunj", 1.35),
        ("Saket", 1.45),
        ("Rohini", 0.90),
        ("Ghaziabad", 0.60),
        ("Faridabad", 0.55),
        ("Indirapuram", 0.75),
        ("Noida Sector 62", 0.85),
        ("Greater Kailash", 1.80),
    ],
    "Chennai": [
        ("Adyar", 1.35),
        ("Anna Nagar", 1.25),
        ("T Nagar", 1.30),
        ("Velachery", 1.00),
        ("OMR", 0.90),
        ("Porur", 0.85),
        ("Tambaram", 0.70),
        ("Sholinganallur", 0.95),
        ("Perambur", 0.80),
        ("Guindy", 1.10),
        ("Thiruvanmiyur", 1.15),
        ("Chromepet", 0.75),
    ],
}

# Base price-per-sqft by city (₹) — broadly realistic
CITY_BASE_PRICE_PER_SQFT: dict[str, float] = {
    "Bangalore": 7_500,
    "Mumbai": 18_000,
    "Pune": 6_000,
    "Hyderabad": 6_500,
    "Delhi NCR": 8_000,
    "Chennai": 6_800,
}

BHK_OPTIONS = [1, 2, 3, 4, 5]
BHK_WEIGHTS = [0.10, 0.30, 0.35, 0.18, 0.07]

FURNISHING_OPTIONS = ["Unfurnished", "Semi-Furnished", "Fully Furnished"]
FURNISHING_WEIGHTS = [0.40, 0.40, 0.20]

AGE_OPTIONS = [
    "Under Construction",
    "0-1 Years",
    "1-5 Years",
    "5-10 Years",
    "10+ Years",
]
AGE_WEIGHTS = [0.15, 0.15, 0.30, 0.25, 0.15]

PROPERTY_TYPES = ["Apartment", "Villa", "Builder Floor", "Penthouse"]
PROPERTY_WEIGHTS = [0.60, 0.15, 0.20, 0.05]

BUILDER_NAMES = [
    "Prestige Group",
    "Sobha Ltd",
    "Brigade Group",
    "Godrej Properties",
    "DLF Ltd",
    "Lodha Group",
    "Hiranandani",
    "Puravankara",
    "Mahindra Lifespaces",
    "Tata Housing",
    "L&T Realty",
    "Oberoi Realty",
    "Shapoorji Pallonji",
    "Kolte-Patil",
    "Mantri Developers",
    None,  # unknown / individual
    None,
    None,
]

AMENITY_POOL = [
    "Swimming Pool",
    "Gym",
    "Clubhouse",
    "Children's Play Area",
    "Power Backup",
    "Lift",
    "Security",
    "Covered Parking",
    "Garden",
    "Indoor Games",
    "Jogging Track",
    "Intercom",
    "Rain Water Harvesting",
    "Visitor Parking",
    "Fire Safety",
    "Multipurpose Hall",
    "CCTV",
    "Piped Gas",
]


def _sqft_for_bhk(bhk: int, rng: np.random.Generator) -> int:
    """Return a realistic carpet/super-built-up area for the given BHK."""
    base = {1: 550, 2: 950, 3: 1400, 4: 2200, 5: 3200}
    spread = {1: 150, 2: 250, 3: 350, 4: 500, 5: 800}
    return max(300, int(rng.normal(base[bhk], spread[bhk])))


def _age_price_factor(age_str: str) -> float:
    """Newer properties command a premium."""
    return {
        "Under Construction": 1.08,
        "0-1 Years": 1.05,
        "1-5 Years": 1.00,
        "5-10 Years": 0.90,
        "10+ Years": 0.78,
    }.get(age_str, 1.0)


def _furnishing_price_factor(f: str) -> float:
    return {
        "Fully Furnished": 1.12,
        "Semi-Furnished": 1.05,
        "Unfurnished": 1.00,
    }.get(f, 1.0)


def _property_type_factor(pt: str) -> float:
    return {
        "Apartment": 1.0,
        "Villa": 1.40,
        "Builder Floor": 0.92,
        "Penthouse": 1.55,
    }.get(pt, 1.0)


def _format_price(price_val: float) -> str:
    """Format a numeric price into Indian real-estate notation."""
    if price_val >= 1e7:
        return f"₹ {price_val / 1e7:.2f} Cr"
    elif price_val >= 1e5:
        return f"₹ {price_val / 1e5:.2f} Lac"
    else:
        return f"₹ {price_val:,.0f}"


def _format_area(sqft: int) -> str:
    templates = ["{} sq.ft", "{} sqft", "{:,} sq.ft", "{:,} sqft"]
    return random.choice(templates).format(sqft)


def _format_floor(floor_num: int, total: int) -> str:
    templates = [
        f"{floor_num} out of {total}",
        f"Floor {floor_num} of {total}",
        f"{floor_num}/{total}",
    ]
    return random.choice(templates)


def generate_synthetic_data(
    n: int = 5500,
    seed: int = 42,
    output_path: str | Path = "data/raw/synthetic_listings.csv",
) -> pd.DataFrame:
    """
    Generate *n* synthetic listings and write to *output_path*.

    Returns the DataFrame.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    rows: list[dict] = []

    cities = list(LOCALITIES.keys())
    # Weight Mumbai and Bangalore slightly higher
    city_weights = [0.22, 0.22, 0.16, 0.16, 0.14, 0.10]

    for _ in range(n):
        city = rng.choice(cities, p=city_weights)
        locality_name, premium = random.choice(LOCALITIES[city])

        bhk = rng.choice(BHK_OPTIONS, p=BHK_WEIGHTS)
        sqft = _sqft_for_bhk(bhk, rng)
        bathrooms = max(1, bhk - rng.choice([0, 0, 0, 1]))

        furnishing = rng.choice(FURNISHING_OPTIONS, p=FURNISHING_WEIGHTS)
        age = rng.choice(AGE_OPTIONS, p=AGE_WEIGHTS)
        property_type = rng.choice(PROPERTY_TYPES, p=PROPERTY_WEIGHTS)
        builder = random.choice(BUILDER_NAMES)

        total_floors = int(rng.integers(3, 35))
        floor_num = int(rng.integers(0, total_floors + 1))  # 0 = ground

        num_amenities = int(rng.integers(2, min(len(AMENITY_POOL), 12)))
        amenities = random.sample(AMENITY_POOL, num_amenities)

        # ----- Price computation with correlated noise -----
        base_ppsf = CITY_BASE_PRICE_PER_SQFT[city]
        price_per_sqft = (
            base_ppsf
            * premium
            * _age_price_factor(age)
            * _furnishing_price_factor(furnishing)
            * _property_type_factor(property_type)
        )
        # Add ±15 % noise
        noise = rng.normal(1.0, 0.15)
        price_per_sqft = max(1500, price_per_sqft * noise)
        price = price_per_sqft * sqft

        # Listing type
        listing_type = rng.choice(
            ["Resale", "New Property"],
            p=[0.55, 0.45] if age != "Under Construction" else [0.05, 0.95],
        )

        # Posted date — random in the last 180 days
        days_ago = int(rng.integers(0, 180))
        posted_date = (datetime.now() - timedelta(days=days_ago)).strftime("%b %d, %Y")

        title = f"{bhk} BHK {property_type} for Sale in {locality_name}, {city}"

        row = {
            "title": title,
            "price": _format_price(price),
            "area": _format_area(sqft),
            "locality": locality_name,
            "city": city,
            "bedrooms": str(bhk),
            "bathrooms": str(bathrooms),
            "furnishing": furnishing,
            "age": age,
            "floor": _format_floor(floor_num, total_floors),
            "amenities": ", ".join(amenities),
            "builder": builder,
            "listing_type": listing_type,
            "posted_date": posted_date,
            "property_type": property_type,
            "url": f"https://example.com/listing/{random.randint(100000, 999999)}",
            "source": "SyntheticGenerator",
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # ----- Inject realistic missing values -----
    n_rows = len(df)
    # ~5 % NaN in bathrooms
    bath_mask = rng.choice(n_rows, size=int(n_rows * 0.05), replace=False)
    df.loc[bath_mask, "bathrooms"] = np.nan

    # ~3 % NaN in age
    age_mask = rng.choice(n_rows, size=int(n_rows * 0.03), replace=False)
    df.loc[age_mask, "age"] = np.nan

    # ~2 % NaN in furnishing
    furn_mask = rng.choice(n_rows, size=int(n_rows * 0.02), replace=False)
    df.loc[furn_mask, "furnishing"] = np.nan

    # ~1 % NaN in builder (on top of existing None-builders)
    bld_mask = rng.choice(n_rows, size=int(n_rows * 0.01), replace=False)
    df.loc[bld_mask, "builder"] = np.nan

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d synthetic listings to %s", len(df), output_path)
    print(f"✅ Generated {len(df)} synthetic listings → {output_path}")
    return df


# --------------------------------------------------------------------- #
# CLI entry-point
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_synthetic_data()
