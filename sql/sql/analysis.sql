-- 1. Динамика преступлений по годам и доля арестов
SELECT
    year,
    COUNT(*) AS total_crimes,
    SUM(CASE WHEN arrest = 1 THEN 1 ELSE 0 END) AS arrests,
    ROUND(100.0 * SUM(CASE WHEN arrest = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS arrest_rate_pct
FROM crimes
GROUP BY year
ORDER BY year;

-- 2. Топ-10 районов (district) по числу преступлений
SELECT
    district,
    COUNT(*) AS total_crimes
FROM crimes
WHERE district IS NOT NULL
GROUP BY district
ORDER BY total_crimes DESC
LIMIT 10;

-- 3. Топ-10 типов преступлений и доля домашних инцидентов (domestic)
SELECT
    primary_type,
    COUNT(*) AS total,
    ROUND(100.0 * SUM(CASE WHEN domestic = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS domestic_pct
FROM crimes
GROUP BY primary_type
ORDER BY total DESC
LIMIT 10;