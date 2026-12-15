import json
import logging
import random
import time
from typing import Any
from urllib.parse import urljoin
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import (
    BASE_URL,
    MAX_DELAY_SEC,
    MIN_DELAY_SEC,
    RAW_PRODUCTS_CSV,
    REQUEST_TIMEOUT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

class RandewooScraper:
    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.session = requests.Session()
        if headers:
            self.session.headers.update(headers)


    def _sleep(self) -> None:
        time.sleep(random.uniform(MIN_DELAY_SEC, MAX_DELAY_SEC))

    def fetch_html(self, url: str, retries: int = 3) -> BeautifulSoup | None:
        for attempt in range(1, retries + 1):
            try:
                response = self.session.get(
                    url,
                    timeout=REQUEST_TIMEOUT,
                )
                response.raise_for_status()
                return BeautifulSoup(response.text, "lxml")
            except Exception as exc:
                logger.warning(
                    "Попытка %d/%d не удалась для %s: %s",
                    attempt,
                    retries,
                    url,
                    exc,
                )
                if attempt < retries:
                    time.sleep(1.5 * attempt)
        return None

    def get_product_links(self, catalog_url: str, max_pages: int = 3) -> list[str]:
        seen: set[str] = set()
        links: list[str] = []

        for page in range(1, max_pages + 1):
            page_url = f"{catalog_url}?page={page}"
            logger.info("Сбор ссылок со страницы %d: %s", page, page_url)

            soup = self.fetch_html(page_url)
            if soup is None:
                break

            new_on_page = 0
            for a_tag in soup.select('a[href*="/product/"]'):
                href = a_tag.get("href")
                if not href:
                    continue
                clean_path = href.split("?")[0]
                full_url = urljoin(BASE_URL, clean_path)
                if full_url not in seen:
                    seen.add(full_url)
                    links.append(full_url)
                    new_on_page += 1

            logger.info("Найдено %d новых ссылок на странице из %d", new_on_page, len(links))
            if new_on_page == 0:
                break
            self._sleep()

        return links

    @staticmethod
    def _extract_spec(soup: BeautifulSoup) -> dict[str, str]:
        specs: dict[str, str] = {}
        for row in soup.select("dl.dl > div"):
            dt = row.select_one("dt")
            dd = row.select_one("dd")
            if dd and dt:
                specs[dt.get_text(strip=True)] = dd.get_text(" ", strip=True)
        return specs

    @staticmethod
    def _extract_product_json_ld(soup: BeautifulSoup) -> dict[str, Any]:
        for script in soup.select('script[type="application/ld+json"]'):
            raw_text = script.get_text(strip=True)
            if not raw_text:
                continue
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("@type") == "Product":
                return data
        return {}

    def parse_product_page(self, url: str) -> list[dict[str, Any]]:
        soup = self.fetch_html(url)
        if soup is None:
            return []

        # Одна карточка может содержать несколько вариантов товара.
        specs = self._extract_spec(soup)
        product_ld = self._extract_product_json_ld(soup)

        agg_rating = product_ld.get("aggregateRating") or {}
        offers = product_ld.get("offers") or []
        if isinstance(offers, dict):
            offers = [offers]

        brand = product_ld.get("brand")
        if isinstance(brand, dict):
            brand = brand.get("name")
        base_info = {
            "product_url": url,
            "product_name": product_ld.get("name"),
            "brand": specs.get("Бренд") or brand,
            "segment": specs.get("Сегмент"),
            "country": specs.get("Страна"),
            "gender": specs.get("Пол"),
            "release_year": specs.get("Год создания"),
            "concentration": specs.get("Концентрация"),
            "groups": specs.get("Группы"),
            "sillage": specs.get("Шлейф"),
            "longevity": specs.get("Стойкость"),
            "rating": agg_rating.get("ratingValue"),
            "reviews_count": agg_rating.get("reviewCount"),

        }

        records: list[dict[str, Any]] = []
        # Сохраняем исходные поля, в том числе пропуски.
        for offer in offers:
            if not isinstance(offer, dict):
                continue
            records.append(
                {
                    **base_info,
                    "sku": offer.get("sku"),
                    "offer_name": offer.get("name"),
                    "price": offer.get("price"),
                    "currency": offer.get("priceCurrency"),
                    "availability": offer.get("availability"),
                }
            )

        return records

    def scrape(
            self,
            catalog_url: str,
            max_pages: int = 3,
            max_products: int | None = None,
    ) -> list[dict[str, Any]]:
        links = self.get_product_links(catalog_url, max_pages=max_pages)
        if max_products is not None:
            links = links[:max_products]
        all_records: list[dict[str, Any]] = []
        total = len(links)

        for idx, url in enumerate(links, start=1):
            logger.info("[%d/%d] парсинг товара %s", idx, total, url)
            product_records = self.parse_product_page(url)
            all_records.extend(product_records)
            self._sleep()
        logger.info("Сбор завершен. Всего собрано %d строк", len(all_records))
        return all_records

    def save_to_csv(
            self,
            records: list[dict[str, Any]],
            output_path: Path = RAW_PRODUCTS_CSV.with_name("latest.csv"),
    ) -> None:
        if not records:
            logger.warning("Нет данных для сохранения")
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info("Сохранено %d строк в %s", len(df), output_path)

if __name__ == "__main__":
    scraper = RandewooScraper()
    data = scraper.scrape(
        catalog_url="https://randewoo.ru/category/parfyumeriya",
        max_pages=20,
        max_products=None,
    )
    scraper.save_to_csv(data)
