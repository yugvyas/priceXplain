"""
Abstract base scraper with retry logic, random delays, and checkpoint/resume.
"""

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

from bs4 import BeautifulSoup
from fake_useragent import UserAgent

from scrapers.utils import (
    get_random_delay,
    load_checkpoint,
    save_checkpoint,
    setup_session,
)

logger = logging.getLogger(__name__)


class BaseScraper(ABC):
    """Base class for all property-listing scrapers."""

    def __init__(self, base_url: str, city: str, config: dict | None = None):
        """
        Parameters
        ----------
        base_url : str
            Starting URL template for the city.
        city : str
            City name (must match a key in config/settings.CITIES).
        config : dict, optional
            Override for SCRAPER_CONFIG values.
        """
        from config.settings import SCRAPER_CONFIG

        self.base_url = base_url
        self.city = city
        self.config = {**SCRAPER_CONFIG, **(config or {})}

        # Session setup with rotating User-Agent
        self.session = setup_session()
        try:
            self._ua = UserAgent()
        except Exception:
            self._ua = None

        self._rotate_ua()

        # Checkpoint path
        scraper_name = type(self).__name__.lower()
        self.checkpoint_path = (
            Path("data/raw") / f"{scraper_name}_{city.lower().replace(' ', '_')}_checkpoint.json"
        )

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _rotate_ua(self) -> None:
        """Set a fresh random User-Agent on the session."""
        if self._ua is not None:
            try:
                self.session.headers["User-Agent"] = self._ua.random
            except Exception:
                self.session.headers["User-Agent"] = (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
        else:
            self.session.headers["User-Agent"] = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )

    # --------------------------------------------------------------------- #
    # Fetching
    # --------------------------------------------------------------------- #

    def fetch_page(self, url: str) -> BeautifulSoup | None:
        """
        GET *url* with exponential-backoff retry and a random inter-request
        delay.  Returns a BeautifulSoup object or None on failure.
        """
        max_retries = self.config.get("max_retries", 3)
        delay_range = self.config.get("delay_range", (2, 5))

        for attempt in range(1, max_retries + 1):
            try:
                self._rotate_ua()
                time.sleep(get_random_delay(*delay_range))
                resp = self.session.get(url, timeout=30)
                resp.raise_for_status()
                return BeautifulSoup(resp.text, "lxml")
            except Exception as exc:
                wait = 2**attempt
                logger.warning(
                    "Attempt %d/%d failed for %s: %s — retrying in %ds",
                    attempt,
                    max_retries,
                    url,
                    exc,
                    wait,
                )
                time.sleep(wait)

        logger.error("All %d retries exhausted for %s", max_retries, url)
        return None

    # --------------------------------------------------------------------- #
    # Abstract interface (subclasses implement these)
    # --------------------------------------------------------------------- #

    @abstractmethod
    def parse_listing(self, soup_element) -> dict:
        """Extract a single listing from a BeautifulSoup element → dict."""

    @abstractmethod
    def parse_listings_page(self, soup: BeautifulSoup) -> list[dict]:
        """Extract all listings from a search-results page."""

    @abstractmethod
    def get_next_page_url(self, soup: BeautifulSoup) -> str | None:
        """Return the URL of the next page or None if there isn't one."""

    # --------------------------------------------------------------------- #
    # Orchestrator
    # --------------------------------------------------------------------- #

    def run(self, max_pages: int = 50) -> list[dict]:
        """
        Scrape up to *max_pages* of listings, with checkpoint/resume.

        Returns the full list of collected listing dicts.
        """
        # Resume from checkpoint if available
        state = load_checkpoint(self.checkpoint_path)
        if state:
            listings = state.get("listings", [])
            current_url = state.get("next_url", self.base_url)
            page_num = state.get("page_num", 1)
            logger.info(
                "Resuming %s from page %d (%d listings so far)",
                type(self).__name__,
                page_num,
                len(listings),
            )
        else:
            listings = []
            current_url = self.base_url
            page_num = 1

        while current_url and page_num <= max_pages:
            logger.info("Page %d: %s", page_num, current_url)
            soup = self.fetch_page(current_url)
            if soup is None:
                logger.error("Could not fetch page %d — stopping.", page_num)
                break

            page_listings = self.parse_listings_page(soup)
            if not page_listings:
                logger.info("No listings found on page %d — stopping.", page_num)
                break

            for item in page_listings:
                item["city"] = self.city
                item["source"] = type(self).__name__

            listings.extend(page_listings)

            current_url = self.get_next_page_url(soup)
            page_num += 1

            # Save checkpoint after each page
            save_checkpoint(
                {
                    "listings": listings,
                    "next_url": current_url,
                    "page_num": page_num,
                },
                self.checkpoint_path,
            )

        logger.info(
            "Scraping complete: %d listings collected for %s.",
            len(listings),
            self.city,
        )
        return listings
