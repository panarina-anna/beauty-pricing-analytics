PRAGMA foreign_keys = ON;

CREATE TABLE brands (
    brand_id INTEGER PRIMARY KEY,
    brand_name TEXT NOT NULL UNIQUE
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    brand_id INTEGER NOT NULL REFERENCES brands(brand_id),
    product_url TEXT UNIQUE NOT NULL,
    product_name TEXT,
    segment TEXT,
    country TEXT,
    gender TEXT,
    release_year INTEGER,
    concentration TEXT,
    groups TEXT,
    sillage TEXT,
    longevity TEXT,
    rating REAL,
    reviews_count INTEGER
);

CREATE TABLE offers (
    offer_id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    sku TEXT,
    offer_name TEXT,
    price REAL,
    currency TEXT,
    availability TEXT
);
