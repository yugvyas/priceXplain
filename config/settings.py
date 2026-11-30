"""
Centralized configuration for the PriceXplain project.
"""

# ---------------------------------------------------------------------------
# City CBD coordinates (latitude, longitude)
# ---------------------------------------------------------------------------
CITIES = {
    "Bangalore": {"lat": 12.9716, "lng": 77.5946},
    "Mumbai": {"lat": 19.0760, "lng": 72.8777},
    "Pune": {"lat": 18.5204, "lng": 73.8567},
    "Hyderabad": {"lat": 17.3850, "lng": 78.4867},
    "Delhi NCR": {"lat": 28.6139, "lng": 77.2090},
    "Chennai": {"lat": 13.0827, "lng": 80.2707},
    "Kolkata": {"lat": 22.5726, "lng": 88.3639},
}

# ---------------------------------------------------------------------------
# Scraper configuration
# ---------------------------------------------------------------------------
SCRAPER_CONFIG = {
    "delay_range": (2, 5),       # seconds between requests
    "max_retries": 3,
    "rotate_user_agent": True,
}

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_CONFIG = {
    "target_column": "price",
    "test_size": 0.2,
    "cv_folds": 5,
    "random_state": 42,
}

# ---------------------------------------------------------------------------
# Streamlit app configuration
# ---------------------------------------------------------------------------
APP_CONFIG = {
    "page_title": "PriceXplain",
    "page_icon": "🏠",
    "default_threshold_pct": 25,  # ~1.5× the model's typical error
    "github_url": "https://github.com/yugvyas/priceXplain",
}

# ---------------------------------------------------------------------------
# Price string multipliers (Indian notation)
# ---------------------------------------------------------------------------
PRICE_MULTIPLIERS = {
    "Cr": 10_000_000,
    "Lac": 100_000,
    "L": 100_000,
    "K": 1_000,
}
