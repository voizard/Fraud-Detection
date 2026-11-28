# Fraud Detection — Datenpipeline (dbt + DuckDB)

Pipeline für die IEEE-CIS-Fraud-Detection-Daten. Erzeugt aus den Rohdaten eine
**modellfertige Feature-Tabelle** (`fct_fraud_features`), die als einziger Input
für das Python-Modell dient.

## Warum DuckDB + dbt?

- **DuckDB** liest die 683-MB-CSV *streamend* — läuft auch mit wenig RAM.
- **dbt** macht die Transformationen testbar, dokumentiert und nachvollziehbar
  (Lineage). Feature-Engineering passiert in SQL, das Modell in Python.

## Struktur

```
dbt_fraud/
├── dbt_project.yml
├── models/
│   ├── _models.yml
│   ├── staging/
│   │   ├── stg_transactions.sql   Rohdaten, ohne anonyme V-Spalten
│   │   └── stg_identity.sql       Geräteinfos (~24% Abdeckung)
│   ├── intermediate/
│   │   ├── int_time_features.sql  Stunde, Wochentag, log(Betrag)
│   │   └── int_card_features.sql  Karten-/Adress-Häufigkeiten
│   └── marts/
│       └── fct_fraud_features.sql modellfertige Tabelle (32 Spalten)
```

## Ausführen

```bash
# 1. Abhängigkeit
pip install dbt-duckdb

# 2. Profil anlegen: ~/.dbt/profiles.yml
#    (siehe profiles.yml.example in diesem Ordner)

# 3. Pfad in den Staging-Modellen anpassen (DATA_DIR)

# 4. Bauen + testen
dbt build            # Modelle bauen UND alle Tests laufen lassen
dbt docs generate    # Dokumentation + Lineage-Graph
dbt docs serve       # im Browser ansehen
```

## Datenqualität (Schritt 1 — Ergebnis)

| Kennzahl | Wert |
|---|---|
| Zeilen × Spalten | 590.540 × 394 |
| Betrugsrate | 3,499 % (Imbalance 1:27) |
| Zeitraum | 182 Tage |
| Identity-Abdeckung | 24,4 % |
| Spalten > 50 % Missing | 174 |

Details: `notebooks/01_datenqualitaet.ipynb`

## Feature-Tabelle (`fct_fraud_features`)

32 Spalten, u. a.:

- **Zeit:** `hour_of_day`, `day_of_week`, `day_index`
- **Betrag:** `TransactionAmt`, `log_amount`
- **Deltas:** `D1, D2, D4, D10, D15` (je kleiner, desto jünger das Konto)
- **Häufigkeit:** `card1_count`, `card1_addr_span`, `addr1_count`, `addr1_card_span`
  — **nur aus der Vergangenheit** gezählt (kumulativ, aktuelle Zeile ausgeschlossen).
  Eine frühere Version zählte global → Look-ahead Bias (siehe `int_card_features.sql`).
- **Qualität:** `n_missing_deltas`

## Nächster Schritt

Schritt 2: zeitbasierter Split (Train/Val/Test) auf Basis von `TransactionDT`.
Der Split passiert bewusst **im Modell**, nicht in dbt — so bleibt die
Feature-Tabelle unabhängig von der Split-Entscheidung.

## Stand

Die Pipeline ist **fertig und getestet** (`dbt build` grün). Sie liefert die
Feature-Tabelle für alle Notebooks 01–10; die Schritte 2–10 (Split, Metriken,
Modelle, Kostenmatrix, Signifikanz, SHAP, Betrieb) laufen darüber.
Siehe Haupt-`README.md` und `notebooks/`.
