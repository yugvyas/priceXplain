"""
MagicBricks scraper — extracts buy-property listings.
"""

import logging
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from scrapers.base_scraper import BaseScraper

logger = logging.getLogger(__name__)

# Base search URL template: replace {city_slug} at runtime
_BASE_URL_TEMPLATE = (
    "https://www.magicbricks.com/property-for-sale/residential-real-estate"
    "?bedroom=&proptype=Multistorey-Apartment,Builder-Floor-Apartment,"
    "Penthouse,Studio-Apartment,Residential-House,Villa"
    "&cityName={city_slug}"
)

_CITY_SLUGS = {
    "Bangalore": "Bangalore",
    "Mumbai": "Mumbai",
    "Pune": "Pune",
    "Hyderabad": "Hyderabad",
    "Delhi NCR": "New-Delhi",
    "Chennai": "Chennai",
}


class MagicBricksScraper(BaseScraper):
    """Scraper for MagicBricks property buy-listings."""

    def __init__(self, city: str, config: dict | None = None):
        slug = _CITY_SLUGS.get(city, city)
        base_url = _BASE_URL_TEMPLATE.format(city_slug=slug)
        super().__init__(base_url, city, config)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _text(el, default: str = "") -> str:
        """Safely extract stripped text from a Tag or None."""
        if el is None:
            return default
        return el.get_text(strip=True)

    @staticmethod
    def _extract_amenities(card: Tag) -> list[str]:
        """Pull amenities from listing card."""
        amenities: list[str] = []
        for tag in card.select("div.mb-ldp__amenities span, div.mb-ldp__more-dtl span"):
            txt = tag.get_text(strip=True)
            if txt:
                amenities.append(txt)
        return amenities

    # ------------------------------------------------------------------ #
    # Abstract method implementations
    # ------------------------------------------------------------------ #

    def parse_listing(self, card: Tag) -> dict:
        """Parse a single listing card into a flat dict."""
        title = self._text(card.select_one("h2.mb-srp__card--title, a.mb-srp__card--title"))
        price = self._text(card.select_one("div.mb-srp__card__price--amount, span.mb-srp__card__price--amount"))
        area = self._text(card.select_one("div.mb-srp__card__summary--value[data-summary='super-area'], span.mb-srp__card__summary--value"))

        locality_el = card.select_one("span.mb-srp__card--locality, div.mb-srp__card__society--name")
        locality = self._text(locality_el)

        # BHK / bedrooms
        bhk_el = card.select_one("span.mb-srp__card__summary--value[data-summary='bedrooms'], div.mb-srp__card__summary--value")
        bedrooms_raw = self._text(bhk_el)
        bedrooms = None
        if bedrooms_raw:
            m = re.search(r"(\d+)", bedrooms_raw)
            if m:
                bedrooms = m.group(1)

        # Bathrooms
        bath_el = card.select_one("span.mb-srp__card__summary--value[data-summary='bathroom']")
        bathrooms = self._text(bath_el) or None

        furnishing_el = card.select_one("span.mb-srp__card__summary--value[data-summary='furnishing']")
        furnishing = self._text(furnishing_el) or None

        age_el = card.select_one("span.mb-srp__card__summary--value[data-summary='age']")
        age = self._text(age_el) or None

        floor_el = card.select_one("span.mb-srp__card__summary--value[data-summary='floor']")
        floor = self._text(floor_el) or None

        amenities = self._extract_amenities(card)

        builder_el = card.select_one("div.mb-srp__card__developer--name, span.mb-srp__card__developer--name")
        builder = self._text(builder_el) or None

        listing_type_el = card.select_one("span.mb-srp__card__type, div.mb-srp__card__type")
        listing_type = self._text(listing_type_el) or None

        posted_el = card.select_one("div.mb-srp__card__post--date, span.mb-srp__card__post--date")
        posted_date = self._text(posted_el) or None

        link_el = card.select_one("a[href]")
        url = ""
        if link_el:
            url = urljoin("https://www.magicbricks.com", link_el.get("href", ""))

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
        """Extract all listing cards from a search-results page."""
        cards = soup.select("div.mb-srp__card, div.mb-srp__list")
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
        """Find the 'Next' pagination link."""
        next_btn = soup.select_one("a.mb-pagination__next, li.mb-pagination__next a")
        if next_btn and next_btn.get("href"):
            return urljoin("https://www.magicbricks.com", next_btn["href"])
        return None
