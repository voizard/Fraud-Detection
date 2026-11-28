{{ config(materialized='table') }}

-- Mart: die modellfertige Feature-Tabelle.
-- Eine Zeile pro Transaktion, mit Zielvariable und allen abgeleiteten Features.
-- Diese Tabelle ist der einzige Input fuer das Python-Modell (Schritt 4+).
--
-- Der zeitbasierte Split passiert im Modell (Schritt 2), NICHT hier —
-- so bleibt diese Tabelle unabhaengig von der Split-Entscheidung.

WITH tx AS (
    SELECT
        TransactionID, isFraud, TransactionDT, TransactionAmt,
        ProductCD, card4, card6, P_emaildomain, R_emaildomain,
        M1, M2, M3, M4, M5, M6,
        C1, C13, C14,
        D1, D2, D4, D10, D15
    FROM {{ ref('stg_transactions') }}
),

tf AS (SELECT * FROM {{ ref('int_time_features') }}),
cf AS (SELECT * FROM {{ ref('int_card_features') }})

SELECT
    tx.TransactionID,
    tx.isFraud,
    tx.TransactionDT,
    tx.TransactionAmt,
    tf.hour_of_day,
    tf.day_of_week,
    tf.day_index,
    tf.log_amount,
    tx.ProductCD,
    tx.card4,
    tx.card6,
    tx.P_emaildomain,
    tx.R_emaildomain,
    -- Deltas: je kleiner, desto juenger das Konto
    tx.D1, tx.D2, tx.D4, tx.D10, tx.D15,
    tx.C1, tx.C13, tx.C14,
    -- Match-Flags
    tx.M1, tx.M2, tx.M3, tx.M4, tx.M5, tx.M6,
    -- Frequency-Features aus int_card_features
    cf.card1_count,
    cf.card1_addr_span,
    cf.addr1_count,
    cf.addr1_card_span,
    -- Anzahl fehlender Deltas (Datenqualitaet als Feature)
    (CASE WHEN tx.D1  IS NULL THEN 1 ELSE 0 END
   + CASE WHEN tx.D2  IS NULL THEN 1 ELSE 0 END
   + CASE WHEN tx.D4  IS NULL THEN 1 ELSE 0 END
   + CASE WHEN tx.D10 IS NULL THEN 1 ELSE 0 END
   + CASE WHEN tx.D15 IS NULL THEN 1 ELSE 0 END) AS n_missing_deltas
FROM tx
LEFT JOIN tf ON tx.TransactionID = tf.TransactionID
LEFT JOIN cf ON tx.TransactionID = cf.TransactionID
