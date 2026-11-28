{{ config(materialized='view') }}

-- Staging: Rohdaten der Transaktionen, unveraendert in der Struktur.
-- Ziel: eine saubere Basis mit sprechenden Typen und nur den Spalten,
-- die wir fuer das Feature-Engineering wirklich brauchen.
--
-- Hinweis: Wir lassen die anonymisierten V1-V339 hier bewusst weg.
-- Sie sind PCA-komprimiert und nicht interpretierbar — fuer ein Projekt,
-- das Erklaerbarkeit zeigen soll, sind sie unbrauchbar. Spaeter koennen
-- sie als zusaetzliche Signale in ein zweites Modell einfliessen.

SELECT
    TransactionID,
    isFraud,
    TransactionDT,
    TransactionAmt,
    ProductCD,
    card1, card2, card3, card4, card5, card6,
    addr1, addr2,
    dist1, dist2,
    P_emaildomain,
    R_emaildomain,
    -- Match-Flags (M1-M9)
    M1, M2, M3, M4, M5, M6, M7, M8, M9,
    -- Zaehlwerte (C1-C14)
    C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14,
    -- Zeitdeltas (D1-D15)
    D1, D2, D3, D4, D5, D6, D7, D8, D9, D10, D11, D12, D13, D14, D15
FROM read_csv_auto('/data/.openclaw/workspace/fraud/data/train_transaction.csv',
                   sample_size=20000)
