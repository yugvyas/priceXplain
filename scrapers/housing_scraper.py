"""
Housing.com scraper — extracts buy-property listings.
"""

import logging
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from scrapers.base_scraper import BaseScraper

logger = logging.getLogger(__name__)

_BASE_URL_TEMPLATE = (
    "https://housing.com/in/buy/search?f=eyJiYXNlIjpbeyJ0IjoiY2l0eSIsInYiOiJ7Y2l0eV9zbHVnfSJ9XX0%3D"
)

_CITY_SLUGS = {
    "Bangalore": "Bengaluru",
    "Mumbai": "Mumbai",
    "Pune": "Pune",
    "Hyderabad": "Hyderabad",
    "Delhi NCR": "Delhi",
    "Chennai": "Chennai",
}


class HousingScraper(BaseScraper):
    """Scraper for Housing.com buy-listings."""

    def __init__(self, city: str, config: dict | None = None):
        slug = _CITY_SLUGS.get(city, city)
        base_url = _BASE_URL_TEMPLATE.replace("{city_slug}", slug)
        super().__init__(base_url, city, config)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _text(el, default: str = "") -> str:
        if el is None:
            return default
        return el.get_text(strip=True)

    # ------------------------------------------------------------------ #
    # Abstract method implementations
    # ------------------------------------------------------------------ #

    def parse_listing(self, card: Tag) -> dict:
        """Parse a single Housing.com listing card."""
        title = self._text(card.select_one("span.css-1k25xm, h2.css-1ynveei"))
        price = self._text(card.select_one("span.css-1a0ez3s, span[class*='price']"))
        area = self._text(card.select_one("span.css-z2edz3, span[class*='area']"))
        locality = self._text(card.select_one("span.css-nrd29h, div[class*='address']"))

        bhk_el = card.select_one("span.css-19t1y9p, span[class*='config']")
        bhk_raw = self._text(bhk_el)
        bedrooms = None
        bathrooms = None
        if bhk_raw:
            bhk_match = re.search(r"(\d+)\s*BHK", bhk_raw, re.IGNORECASE)
            if bhk_match:
                bedrooms = bhk_match.group(1)
            bath_match = re.search(r"(\d+)\s*Bath", bhk_raw, re.IGNORECASE)
            if bath_match:
                bathrooms = bath_match.group(1)

        furnishing_el = card.select_one("div[class*='furnish'], span[class*='furnish']")
        furnishing = self._text(furnishing_el) or None

        age_el = card.select_one("div[class*='age'], span[class*='age']")
        age = self._text(age_el) or None

        floor_el = card.select_one("div[class*='floor'], span[class*='floor']")
        floor = self._text(floor_el) or None

        amenities: list[str] = []
        for tag in card.select("div[class*='amenity'] span, ul[class*='amenity'] li"):
            txt = tag.get_text(strip=True)
            if txt:
                amenities.append(txt)

        builder_el = card.select_one("div[class*='builder'], span[class*='builder']")
        builder = self._text(builder_el) or None

        listing_type_el = card.select_one("span[class*='type'], div[class*='tag']")
        listing_type = self._text(listing_type_el) or None

        posted_el = card.select_one("div[class*='posted'], span[class*='posted']")
        posted_date = self._text(posted_el) or None

        link_el = card.select_one("a[href]")
        url = ""
        if link_el:
            url = urljoin("https://housing.com", link_el.get("href", ""))

        return {
            "title": title,
            "price": price,
            "area": area,
            "locality": locality,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "furnishing": furnishing,
            "age": age,
            "floor": floor,
            "amenities": amenities,
            "builder": builder,
            "listing_type": listing_type,
            "posted_date": posted_date,
            "url": url,
        }

    def parse_listings_page(self, soup: BeautifulSoup) -> list[dict]:
        cards = soup.select("div.css-1qjy3tm, div[class*='listing-card']")
        results: list[dict] = []
        for card in cards:
            try:
                listing = self.parse_listing(card)
                if listing.get("title") or listing.get("price"):
                    results.append(listing)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping malformed card: %s", exc)
        return results

    def get_next_page_url(self, soup: BeautifulSoup) -> str | None:
        next_btn = soup.select_one("a[class*='next'], li[class*='next'] a, a[rel='next']")
        if next_btn and next_btn.get("href"):
            return urljoin("https://housing.com", next_btn["href"])
        return None
