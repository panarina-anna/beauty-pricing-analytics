"""Описательная статистика исходных строк и выборка одиночных позиций."""
import sqlite3
from contextlib import closing

import pandas as pd

from src.config import CLEAN, DB_PATH, REPORTS, SAMPLE

NUM = ["price", "volume_ml", "price_per_ml", "release_year", "rating", "reviews_count"]
QUERY = """
SELECT o.*, p.product_name, p.gender, p.release_year, p.concentration,
       p.groups, p.sillage, p.longevity, p.rating, p.reviews_count,
       b.brand_name AS brand, p.segment, p.country
FROM offers o
JOIN products p ON p.product_id = o.product_id
JOIN brands b ON b.brand_id = p.brand_id
ORDER BY o.offer_id
"""


def load_data_from_db(path=DB_PATH):
    with closing(sqlite3.connect(path)) as conn:
        df = pd.read_sql_query(QUERY, conn)
    # Первое значение в мл ещё не означает, что весь товар — один флакон.
    value = df.offer_name.str.extract(r"(\d+(?:[.,]\d+)?)\s*(?:мл|ml)\b", expand=False)
    df["volume_ml"] = pd.to_numeric(value.str.replace(",", ".", regex=False))
    df["price_per_ml"] = df.price / df.volume_ml.where(df.volume_ml > 0)
    return df


def select_perfume(df):
    valid = (df.price > 0) & (df.volume_ml > 0) & df.currency.eq("RUB")
    sample = df.loc[valid].copy()
    # Оставляем четыре однозначно указанных типа и одиночную фасовку.
    name = sample.apply(
        lambda row: row.offer_name.removeprefix(row.product_name).strip().lower(),
        axis=1)
    kind = name.str.extract(
        r"^(парфюмерная вода|туалетная вода|духи|одеколон)"
        r"\s+\d+(?:[.,]\d+)?\s*мл\b", expand=False)
    multi = name.str.contains(r"\bнабор\b|\+|\d\s*[*хx×]\s*\d")
    sample["kind"] = kind
    sample["markdown"] = name.str.contains("уценка").astype(int)
    return sample.loc[kind.notna() & ~multi].copy()


def main():
    df = load_data_from_db()
    sample = select_perfume(df)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(CLEAN, index=False, encoding="utf-8-sig")
    sample.to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    print("Все строки:", df.shape, "Для анализа:", sample.shape)
    df.isna().sum().to_csv(REPORTS / "missing.csv", header=["missing"])
    stats = df[NUM].agg(["count", "min", "max", "mean", "median", "var", "std"]).T
    stats["mode"] = df[NUM].mode().iloc[0]
    stats.round(4).to_csv(REPORTS / "statistics.csv")
    freq = []
    for col in ["segment", "gender", "country", "availability", "concentration"]:
        counts = df[col].fillna("Нет данных").value_counts()
        for value, n in counts.items():
            freq.append([col, value, n, round(n * 100 / len(df), 2)])
    pd.DataFrame(freq, columns=["field", "value", "n", "percent"]).to_csv(
        REPORTS / "frequencies.csv", index=False)


if __name__ == "__main__":
    main()
