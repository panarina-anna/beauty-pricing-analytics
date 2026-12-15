-- 1. Контроль полноты и ненулевых цен
SELECT COUNT(*) AS total, COUNT(DISTINCT sku) AS skus,
       COUNT(*) - COUNT(price) AS missing_price,
       SUM(price = 0) AS zero_price,
       SUM(price > 0) AS positive_price
FROM offers;

-- 2. Сегменты по карточкам с положительной ценой
SELECT COALESCE(p.segment, 'Нет данных') AS segment,
       COUNT(DISTINCT p.product_id) AS cards,
       COUNT(*) AS offers, ROUND(AVG(o.price), 2) AS mean_price
FROM products p JOIN offers o ON o.product_id = p.product_id
WHERE o.price > 0
GROUP BY p.segment ORDER BY offers DESC;

-- 3. Бренды с наибольшим числом артикулов с ценой
SELECT b.brand_name, COUNT(DISTINCT p.product_id) AS cards,
       COUNT(DISTINCT o.sku) AS skus
FROM brands b JOIN products p ON p.brand_id = b.brand_id
JOIN offers o ON o.product_id = p.product_id
WHERE o.price > 0
GROUP BY b.brand_id ORDER BY skus DESC, b.brand_name LIMIT 10;

-- 4. Проверка связей
PRAGMA foreign_key_check;
