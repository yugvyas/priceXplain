"""
Data cleaning: parse raw scraped strings into numeric / structured values.
"""

import logging
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Individual parsers
# --------------------------------------------------------------------------- #

def parse_price(raw: str) -> float | None:
    """
    Convert an Indian real-estate price string to a float (in ₹).

    Handles:
        "₹ 1.25 Cr"      → 12 500 000
        "₹ 85 Lac"        → 8 500 000
        "₹ 85,00,000"     → 8 500 000
        "Price on Request" → None
    """
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw or raw.lower() in ("price on request", "on request", "call", "n/a"):
        return None

    # Multiplier-based: "₹ 1.25 Cr", "85 Lac", "₹85L"
    m = re.search(
        r"(?:₹\s*)?(\d[\d,]*\.?\d*)\s*(Cr|Crore|Lac|Lakh|L|K)",
        raw,
        re.IGNORECASE,
    )
    if m:
        num = float(m.group(1).replace(",", ""))
        unit = m.group(2)
        multipliers = {"cr": 1e7, "crore": 1e7, "lac": 1e5, "lakh": 1e5, "l": 1e5, "k": 1e3}
        return num * multipliers.get(unit.lower(), 1)

    # Plain numeric with optional commas: "₹ 85,00,000"
    cleaned = re.sub(r"[₹,\s]", "", raw)
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def parse_area(raw: str) -> int | None:
    """
    Convert area string to square feet (int).

    Handles:
        "1200 sq.ft", "1,200 sqft" → 1200
        "111.5 sq. m." → 1200  (×10.764)
    """
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None

    # Square metres
    m_m = re.search(r"([\d,]+\.?\d*)\s*(?:sq\.?\s*m\.?|sqm|m²)", raw, re.IGNORECASE)
    if m_m:
        sqm = float(m_m.group(1).replace(",", ""))
        return int(round(sqm * 10.764))

    # Square feet
    m_ft = re.search(r"([\d,]+\.?\d*)\s*(?:sq\.?\s*ft\.?|sqft|sft|ft²)", raw, re.IGNORECASE)
    if m_ft:
        return int(round(float(m_ft.group(1).replace(",", ""))))

    # Bare number
    m_bare = re.search(r"([\d,]+\.?\d*)", raw)
    if m_bare:
        return int(round(float(m_bare.group(1).replace(",", ""))))

    return None


def parse_bhk(raw: str) -> tuple[int | None, int | None]:
    """
    Parse a BHK / bathroom string.

    Returns (bedrooms, bathrooms) — either may be None.

    Handles: "3 BHK", "2BHK 2Bath", "3", etc.
    """
    bedrooms = None
    bathrooms = None
    if not isinstance(raw, str):
        return (None, None)

    bed_m = re.search(r"(\d+)\s*BHK", raw, re.IGNORECASE)
    if bed_m:
        bedrooms = int(bed_m.group(1))
    else:
        bare = re.search(r"^(\d+)$", raw.strip())
        if bare:
            bedrooms = int(bare.group(1))

    bath_m = re.search(r"(\d+)\s*Bath", raw, re.IGNORECASE)
    if bath_m:
        bathrooms = int(bath_m.group(1))

    return (bedrooms, bathrooms)


def parse_age(raw: str) -> float | None:
    """
    Convert property age string to a numeric estimate (years).

    Mapping:
        "Under Construction" → 0
        "0-1 Years"          → 0.5
        "1-5 Years"          → 3
        "5-10 Years"         → 7.5
        "10+ Years"          → 15
    """
    if not isinstance(raw, str):
        return None
    raw = raw.strip().lower()
    if not raw:
        return None

    _map = {
        "under construction": 0.0,
        "new construction": 0.0,
        "0-1 years": 0.5,
        "0-1 year": 0.5,
        "1-5 years": 3.0,
        "5-10 years": 7.5,
        "10+ years": 15.0,
        "10-15 years": 12.5,
        "15-20 years": 17.5,
        "20+ years": 25.0,
    }
    if raw in _map:
        return _map[raw]

    # Try numeric
    m = re.search(r"(\d+\.?\d*)", raw)
    if m:
        return float(m.group(1))

    return None


def parse_floor(raw: str) -> tuple[int | None, int | None]:
    """
    Parse floor string → (floor_number, total_floors).

    Handles: "5 out of 12", "Floor 5 of 12", "5/12", "Ground"
    """
    if not isinstance(raw, str):
        return (None, None)
    raw = raw.strip()
    if not raw:
        return (None, None)

    # "5 out of 12", "Floor 5 of 12", "5/12"
    m = re.search(r"(\d+)\s*(?:out of|of|/)\s*(\d+)", raw, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)))

    if raw.lower().startswith("ground"):
        m2 = re.search(r"(\d+)", raw)
        total = int(m2.group(1)) if m2 else None
        return (0, total)

    # Bare number
    m3 = re.search(r"(\d+)", raw)
    if m3:
        return (int(m3.group(1)), None)

    return (None, None)


# --------------------------------------------------------------------------- #
# DataFrame-level cleaner
# --------------------------------------------------------------------------- #

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all parsers to a raw listings DataFrame.

    Adds / replaces columns:
        price       → float (₹)
        area_sqft   → int
        bedrooms    → int
        bathrooms   → int (may be NaN)
        age_years   → float
        floor_num   → int
        total_floors→ int
    """
    out = df.copy()
    logger.info("Cleaning %d rows …", len(out))

    # Price
    out["price"] = out["price"].apply(parse_price)

    # Area
    out["area_sqft"] = out["area"].apply(parse_area) if "area" in out.columns else np.nan

    # Bedrooms / bathrooms — prefer dedicated columns, fall back to title
    if "bedrooms" in out.columns:
        out["bedrooms"] = pd.to_numeric(out["bedrooms"], errors="coerce")
    if "bathrooms" in out.columns:
        out["bathrooms"] = pd.to_numeric(out["bathrooms"], errors="coerce")

    # Age
    if "age" in out.columns:
        out["age_years"] = out["age"].apply(parse_age)
    else:
        out["age_years"] = np.nan

    # Floor
    if "floor" in out.columns:
        floor_parsed = out["floor"].apply(parse_floor)
        out["floor_num"] = floor_parsed.apply(lambda x: x[0])
        out["total_floors"] = floor_parsed.apply(lambda x: x[1])
    else:
        out["floor_num"] = np.nan
        out["total_floors"] = np.nan

    logger.info("Cleaning done.  Rows with valid price: %d", out["price"].notna().sum())
    return out
