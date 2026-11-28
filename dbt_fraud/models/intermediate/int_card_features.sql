{{ config(materialized='table') }}

-- Intermediate: Karten- und Adress-Features — NUR aus der Vergangenheit.
--
-- WICHTIG (Leakage-Fix): Eine frühere Version zählte die Häufigkeiten über den
-- GESAMTEN Datensatz. Damit "wusste" eine Transaktion, wie viele weitere
-- Transaktionen derselben Karte in der ZUKUNFT folgen — klassischer Look-ahead
-- Bias. Ein Modell, das darauf trainiert, ist im echten Einsatz wertlos, weil
-- die Zukunft dort nicht bekannt ist.
--
-- Korrekt: kumulativ bis zur jeweiligen Transaktion, die aktuelle Zeile
-- ausgeschlossen (ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING).
-- Die erste Transaktion einer Karte bekommt damit count = 0.

WITH base AS (
    SELECT
        TransactionID, TransactionDT,
        card1, card2, card3, card4, card5, card6,
        addr1, addr2, dist1, dist2,
        P_emaildomain, R_emaildomain, ProductCD
    FROM {{ ref('stg_transactions') }}
),

past AS (
    SELECT
        TransactionID,
        card1,
        addr1,
        -- Wie viele Transaktionen gab es mit dieser Karte VORHER?
        COUNT(*) OVER (
            PARTITION BY card1 ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS card1_count,
        -- Wie viele verschiedene Adressen wurden mit dieser Karte VORHER genutzt?
        COUNT(DISTINCT addr1) OVER (
            PARTITION BY card1 ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS card1_addr_span
    FROM base
),

past_addr AS (
    SELECT
        TransactionID,
        COUNT(*) OVER (
            PARTITION BY addr1 ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS addr1_count,
        COUNT(DISTINCT card1) OVER (
            PARTITION BY addr1 ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS addr1_card_span
    FROM base
    WHERE addr1 IS NOT NULL
)

SELECT
    b.TransactionID,
    b.card1, b.card2, b.card3, b.card4, b.card5, b.card6,
    b.addr1, b.addr2, b.dist1, b.dist2,
    b.P_emaildomain, b.R_emaildomain,
    b.ProductCD,
    -- Frequency-Features: ausschliesslich Vergangenheit
    p.card1_count,
    p.card1_addr_span,
    pa.addr1_count,
    pa.addr1_card_span
FROM base b
LEFT JOIN past p       ON b.TransactionID = p.TransactionID
LEFT JOIN past_addr pa ON b.TransactionID = pa.TransactionID
