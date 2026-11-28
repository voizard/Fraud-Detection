{{ config(materialized='table') }}

-- Intermediate: Zeit-Features.
-- TransactionDT ist ein Sekunden-Offset. Wir leiten daraus Kalender- und
-- Verhaltensmerkmale ab. Diese Features sind interpretierbar und in der
-- Betrugserkennung klassisch stark (Betrug haeuft sich nachts, am Wochenende).
--
-- ACHTUNG: Alle zeitbezogenen Features werden ausschliesslich aus der
-- Zeitachse selbst gebildet — kein Blick auf die Zielvariable. Kein Leakage.

WITH base AS (
    SELECT
        TransactionID,
        TransactionDT,
        TransactionAmt
    FROM {{ ref('stg_transactions') }}
)

SELECT
    TransactionID,
    TransactionDT,
    TransactionAmt,
    -- Stunde des Tages (0-23)
    EXTRACT(hour FROM (TIMESTAMP '1970-01-01' + TransactionDT * INTERVAL 1 SECOND)) AS hour_of_day,
    -- Wochentag (0=Montag)
    EXTRACT(dow   FROM (TIMESTAMP '1970-01-01' + TransactionDT * INTERVAL 1 SECOND)) AS day_of_week,
    -- Tagesnummer seit Start (fuer zeitbasierte Aggregationen)
    CAST(TransactionDT / 86400 AS INTEGER) AS day_index,
    -- Log-Betrag: da Betraege stark schief verteilt sind, ist log oft stabiler
    LN(1 + TransactionAmt) AS log_amount
FROM base
