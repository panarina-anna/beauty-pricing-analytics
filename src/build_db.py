"""Сборка новой базы из снимка каталога без изменения исходного файла."""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.config import BASE_DIR, DB_PATH, RAW_PRODUCTS_CSV


def populate_db(csv_path=RAW_PRODUCTS_CSV, db_path=DB_PATH):
    raw = pd.read_csv(csv_path, dtype={"sku": "string"})
    if raw.empty or raw[["brand", "product_url"]].isna().any().any():
        raise ValueError("Проверьте наличие данных, бренда и адреса карточки")
    for col in ["release_year", "reviews_count", "rating", "price"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Сегмент и страна могут различаться у карточек одного бренда.
    brands = raw[["brand"]].drop_duplicates().reset_index(drop=True)
    brands["brand_id"] = brands.index + 1
    brands = brands.rename(columns={"brand": "brand_name"})
    raw["brand_id"] = raw.brand.map(brands.set_index("brand_name").brand_id)
    cols = ["brand_id", "product_url", "product_name", "segment", "country",
            "gender", "release_year", "concentration", "groups", "sillage",
            "longevity", "rating", "reviews_count"]
    products = raw[cols].drop_duplicates().reset_index(drop=True)
    products["product_id"] = products.index + 1
    ids = products.set_index("product_url").product_id
    offers = raw[["sku", "offer_name", "price", "currency", "availability"]].copy()
    offers["product_id"] = raw.product_url.map(ids)
    offers["offer_id"] = raw.index + 1

    # Подменяем прошлую базу только после проверки новой.
    schema = (BASE_DIR / "database/schema.sql").read_text(encoding="utf-8")
    tmp = Path(db_path).with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as conn:
        conn.executescript(schema)
        for name, frame in [("brands", brands), ("products", products), ("offers", offers)]:
            frame.to_sql(name, conn, if_exists="append", index=False)
            print(name, len(frame))
        if conn.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Нарушена целостность связей")
    tmp.replace(db_path)


if __name__ == "__main__":
    populate_db()
