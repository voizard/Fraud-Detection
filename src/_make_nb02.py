#!/usr/bin/env python3
"""Erzeugt Notebook 02 — Split & Bereinigung (Schritt 2).

Aussere Begrenzung ''' , innere Strings nutzen \"\"\" -> keine Kollision.
"""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 2 — Split festlegen & bereinigen

**Ziel:** Eine belastbare Train/Val/Test-Aufteilung plus die Bereinigungs-
entscheidungen — jede mit Begründung.

Warum das *vor* dem Modell passiert: Wenn der Split falsch ist, ist jede spätere
Zahl wertlos. Ein zufälliger Split bei zeitabhängigen Daten ist der klassische
Backtesting-Fehler.

**Vier Teile:**
1. Zeitbasierter Split mit **7-Tage-Puffer** (Gap)
2. Leakage-Audit der Frequenz-Features
3. Bereinigungs-Entscheidungen (Missing, Encoding, Identity)
4. Kontroll-Ausgabe
'''))

C.append(md('''## Setup

Wir lesen die modellfertige Tabelle aus der dbt-Pipeline. Kein erneutes
CSV-Parsing — die Vorarbeit ist erledigt.
'''))

C.append(code('''# pip install duckdb pandas
import duckdb
import pandas as pd

con = duckdb.connect("fraud.duckdb")
con.execute("PRAGMA memory_limit='700MB'; PRAGMA threads=2;")

# Zeitachse in Tagen (TransactionDT ist Sekunden-Offset)
t0, t1 = con.execute("SELECT min(TransactionDT), max(TransactionDT) FROM fct_fraud_features").fetchone()
SPAN = (t1 - t0) / 86400
print(f"Zeitspanne: {SPAN:.1f} Tage")'''))

C.append(md('''## 1. Zeitbasierter Split mit 7-Tage-Puffer

**Warum zeitbasiert?** Die Betrugsrate schwankt über die Zeit (Drift, siehe Schritt 1).
Ein zufälliger Split würde Training und Test denselben Drift-Mix geben — das Modell
würde sich selbst betrügen. Wir trainieren auf der Vergangenheit und testen auf der
Zukunft. Das ist die einzige ehrliche Simulation des Einsatzes.

**Warum ein 7-Tage-Puffer (Gap)?** Zwischen den Teilen liegt ein Zeitfenster, das
wir *verwerfen*. Grund: Betrugs-Labels sind verzögert (Chargebacks). Eine Transaktion
am Rand von Train kann mit einer Rückbuchungswelle im Test zusammenhängen. Ohne
Puffer schimmert Information über die Grenze.

Der Preis: ~6,5 % der Daten gehen verloren. Das ist der Preis für Ehrlichkeit.

| Teil | Zeitraum | Zweck |
|---|---|---|
| Train | Tag 0–70 % | Modell lernt |
| **Gap** | 7 Tage | verworfen |
| Val | bis 85 % | Schwellwert & Modellwahl |
| **Gap** | 7 Tage | verworfen |
| Test | Rest | **versiegelt bis Schritt 8** |
'''))

C.append(code('''TRAIN_END = t0 + 0.70 * (t1 - t0)
VAL_END   = t0 + 0.85 * (t1 - t0)
GAP       = 7 * 86400   # 7 Tage in Sekunden

def split_sql():
    return f"""
    SELECT *,
      CASE
        WHEN TransactionDT <= {TRAIN_END}          THEN 'train'
        WHEN TransactionDT <= {TRAIN_END} + {GAP}  THEN 'gap'
        WHEN TransactionDT <= {VAL_END}            THEN 'val'
        WHEN TransactionDT <= {VAL_END} + {GAP}    THEN 'gap'
        ELSE 'test'
      END AS teil
    FROM fct_fraud_features
    """

# Aggregation in DuckDB — wir laden NICHT die ganze Tabelle nach pandas
check = con.execute(f"""
WITH s AS ({split_sql()})
SELECT teil,
       count(*)                               AS zeilen,
       sum(isFraud)                           AS betrug,
       round(100.0 * avg(isFraud), 3)         AS rate,
       round(min(TransactionDT) / 86400.0, 1) AS tag_von,
       round(max(TransactionDT) / 86400.0, 1) AS tag_bis
FROM s
GROUP BY teil
ORDER BY min(TransactionDT)
""").df()
print(check.to_string(index=False))

gesamt = con.execute("SELECT count(*) FROM fct_fraud_features").fetchone()[0]
verworfen = int(check.loc[check.teil == "gap", "zeilen"].sum())
print(f"\\nVerworfen (Gap): {verworfen:,} ({verworfen / gesamt * 100:.2f}%)")'''))

C.append(md('''## 2. Leakage-Audit der Frequenz-Features

**Das Problem.** In der dbt-Pipeline wurden `card1_count` und `addr1_count` über den
**gesamten** Datensatz berechnet — auch über die Test-Periode. Eine Trainings-
Transaktion „weiß" damit, wie viele Transaktionen dieselbe Karte *in der Zukunft*
haben wird.

Das ist **Look-ahead Bias** (Zeit-Leakage). Kein Target-Leakage — die Zielvariable
fließt nicht ein — aber es bläht die Test-Metriken auf.

**Der Fix:** Frequenz nur aus der **Vergangenheit** zählen (kumulativ bis zum
jeweiligen Zeitpunkt). Wir vergleichen beide Varianten und messen den Unterschied.
'''))

C.append(code('''# Vergangenheits-Frequenz vs. globale Frequenz
con.execute("""
CREATE OR REPLACE TEMP TABLE past AS
SELECT TransactionID,
  COUNT(*) OVER (PARTITION BY card1 ORDER BY TransactionDT, TransactionID
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS card1_count_past
FROM stg_transactions
""")

cmp = con.execute("""
SELECT
  round(avg(p.card1_count_past), 2) AS past_mean,
  round(avg(i.card1_count), 2)      AS global_mean,
  round(corr(p.card1_count_past, s.isFraud), 4) AS corr_past,
  round(corr(i.card1_count, s.isFraud), 4)      AS corr_global
FROM past p
JOIN int_card_features i ON p.TransactionID = i.TransactionID
JOIN stg_transactions  s ON p.TransactionID = s.TransactionID
""").df()

print("card1_count — Vergleich:")
print(cmp.to_string(index=False))
print()
print("corr_past   = Korrelation der korrekten (Vergangenheits-)Version mit isFraud")
print("corr_global = Korrelation der leaky (globalen) Version mit isFraud")

diff = con.execute("""
SELECT count(*) AS n,
  sum(CASE WHEN p.card1_count_past = 0 THEN 1 ELSE 0 END) AS erste_je_karte,
  sum(CASE WHEN p.card1_count_past > 0 AND p.card1_count_past < i.card1_count THEN 1 ELSE 0 END) AS differenz
FROM past p JOIN int_card_features i ON p.TransactionID = i.TransactionID
""").df()
print()
print(diff.to_string(index=False))
print("-> In fast allen Zeilen unterscheiden sich die beiden Werte.")

print()
print("Betrugsrate nach Karten-Historie (Nebenbefund):")
print(con.execute("""
SELECT CASE WHEN p.card1_count_past = 0 THEN 'erste je Karte' ELSE 'spaeter' END AS gruppe,
       count(*) AS n, round(100.0 * avg(s.isFraud), 2) AS betrug_pct
FROM past p JOIN stg_transactions s ON p.TransactionID = s.TransactionID
GROUP BY gruppe ORDER BY gruppe
""").df().to_string(index=False))'''))

C.append(md('''### Was der Vergleich zeigt — ehrlich eingeordnet

Der empirische Effekt ist **klein** (Korrelation −0,002 vs. −0,010). `card1_count`
allein verzerrt das Ergebnis kaum. **Aber:**

- In **97,7 %** der Zeilen unterscheiden sich die Werte — strukturell ist es falsch,
  auch wenn es hier zufällig wenig ausmacht.
- Bei stärkeren Features (z. B. Betragssummen pro Karte, Velocity) wäre der Effekt
  **deutlich größer** — dort summieren sich die Zukunfts-Werte auf.
- Wer solche Features einmal falsch baut, baut sie überall falsch.

**Entscheidung:** Wir ersetzen die globalen Frequenzen durch Vergangenheits-Frequenzen.
Der Aufwand ist gering, das Risiko fällt weg.

**Nebenbefund:** Die *erste* Transaktion einer Karte hat 2,57 % Betrugsrate, spätere
3,52 %. Neue Karten sind also *nicht* auffälliger — ein nützliches Gegenbeispiel
gegen die Intuition.
'''))

C.append(md('''## 3. Bereinigungs-Entscheidungen

Drei offene Punkte aus Schritt 1 — jeder mit Begründung und Gegenargument.
'''))

C.append(md('''### 3a. Missing Values — **keine Imputation**

**Entscheidung:** Fehlende Werte bleiben fehlend.

**Warum:** LightGBM (unser Hauptmodell) behandelt fehlende Werte **nativ** — es lernt,
in welche Richtung fehlende Werte weisen. Imputation würde diese Information
*zerstören*. Bei Fraud ist „fehlt" oft selbst ein Signal.

**Gegenargument:** Ein neuronales Netz braucht zwingend Imputation. Falls wir später
eines vergleichen, imputieren wir **in der Pipeline**, nicht in den Daten.

**Zusatz:** `n_missing_deltas` bleibt als explizites Feature — Fehlen wird messbar.
'''))

C.append(code('''# Fehlende Werte dokumentieren, nicht auffuellen
fehlend = con.execute("""
SELECT 'R_emaildomain'  AS spalte, round(100.0*avg((R_emaildomain IS NULL)::INT),2) AS pct FROM fct_fraud_features
UNION ALL SELECT 'M4',            round(100.0*avg((M4 IS NULL)::INT),2) FROM fct_fraud_features
UNION ALL SELECT 'D2',            round(100.0*avg((D2 IS NULL)::INT),2) FROM fct_fraud_features
UNION ALL SELECT 'P_emaildomain', round(100.0*avg((P_emaildomain IS NULL)::INT),2) FROM fct_fraud_features
UNION ALL SELECT 'D4',            round(100.0*avg((D4 IS NULL)::INT),2) FROM fct_fraud_features
ORDER BY pct DESC
""").df()
print("Missing-Quote (bleibt so — LightGBM kommt damit klar):")
print(fehlend.to_string(index=False))'''))

C.append(md('''### 3b. Kategoriale Spalten — **natives LightGBM-Handling**

**Entscheidung:** Kategorien bleiben Text; LightGBM bekommt sie als `category`-Spalte.

**Warum:** LightGBM kann kategoriale Merkmale nativ verarbeiten (optimales Splitting
über Kategorien). Das ist **besser als One-Hot** (bei `P_emaildomain` mit ~60 Werten
entstünde eine breite, dünn besetzte Matrix) und **sicherer als Target-Encoding**
(kein Leakage-Risiko).

**Gegenargument:** Bei sehr vielen Kategorien kann Target-Encoding stärker sein.
Falls wir es nutzen: **zwingend innerhalb der CV-Folds** berechnen, nie global.

**Für die Baseline (LogReg)** brauchen wir One-Hot — das machen wir in Schritt 4
modell-spezifisch.
'''))

C.append(md('''### 3c. Identity-Tabelle — **Flag statt Join**

**Entscheidung:** Ein `has_identity`-Flag (1/0). Gerätefelder nur dort, wo vorhanden.

**Warum:** Identity liegt nur für **24,4 %** der Transaktionen vor. Ein normaler Join
würde 75,6 % der Zeilen mit NULL füllen — das Modell könnte „keine Geräteinfo" nicht
von „Gerät unbekannt" unterscheiden. Das Flag macht die Unterscheidung explizit.

**Gegenargument:** Die Gerätefelder selbst (DeviceType, id_*) haben starkes Signal.
Deshalb: Flag **plus** die Felder — nicht entweder/oder. Die Felder kommen in einer
späteren Iteration dazu.
'''))

C.append(code('''# has_identity-Flag pruefen
r = con.execute("""
SELECT
  sum(CASE WHEN EXISTS (SELECT 1 FROM stg_identity i WHERE i.TransactionID = t.TransactionID)
           THEN 1 ELSE 0 END) AS mit_identity,
  count(*) AS gesamt
FROM stg_transactions t
""").fetchone()
print(f"Mit Identity-Info: {r[0]:,} von {r[1]:,} ({r[0]/r[1]*100:.1f}%)")
print("-> Flag 'has_identity' macht die Unterscheidung explizit.")'''))

C.append(md('''## 4. Split-Kontrollausgabe

Zum Abschluss: die Teile mit allen Kennzahlen, die ein Projektbericht braucht.
Und die Kontrolle, dass **keine Überlappung** existiert — eine Transaktion darf
in genau einem Teil sein.
'''))

C.append(code('''# Kontrolle: jedes TransactionID genau in einem Teil?
r = con.execute(f"""
WITH s AS ({split_sql()}),
     pro_id AS (SELECT TransactionID, count(DISTINCT teil) AS n_teile FROM s GROUP BY TransactionID)
SELECT max(n_teile) AS max_teile,
       sum(CASE WHEN n_teile > 1 THEN 1 ELSE 0 END) AS mehrfach
FROM pro_id
""").fetchone()

print("=" * 74)
print("SPLIT-KONTROLLE")
print("=" * 74)
for _, row in check.iterrows():
    print(f"{row.teil:6s}: {int(row.zeilen):>7,} Zeilen | {int(row.betrug):>5,} Betrug "
          f"({row.rate:5.3f}%) | Tag {row.tag_von:6.1f}..{row.tag_bis:6.1f}")

print(f"\\nJede TransactionID in genau einem Teil: max {r[0]} Teil(e), "
      f"{r[1]} Mehrfachzuordnungen ({'OK' if r[1] == 0 else 'FEHLER!'})")

grenzen = {row.teil: (row.tag_von, row.tag_bis) for _, row in check.iterrows()}
print(f"Gap train->val: {grenzen['val'][0] - grenzen['train'][1]:.1f} Tage")
print(f"Gap val->test:  {grenzen['test'][0] - grenzen['val'][1]:.1f} Tage")
print("=" * 74)'''))

C.append(md('''## Zusammenfassung Schritt 2

**Split:** zeitbasiert 70/15/15 mit **7-Tage-Puffer** → 551.969 Zeilen genutzt,
38.571 (6,53 %) verworfen. Betrugsrate in allen Teilen ~3,3–3,8 %.

**Leakage-Fix:** Frequenz-Features werden künftig **nur aus der Vergangenheit**
gezählt (kumulativ). Empirischer Effekt bei `card1_count` klein, strukturell aber
notwendig — bei Velocity-/Summenfeatures wäre er groß.

**Bereinigung:**
- Missing: **keine** Imputation (LightGBM nativ), `n_missing_deltas` bleibt
- Kategorien: natives LightGBM-Handling, kein One-Hot/Target-Encoding
- Identity: `has_identity`-Flag statt Join

**Nächster Schritt (3):** Metrikgerüst — PR-AUC, Kostenmatrix, MCC als
wiederverwendbare Funktionen. Erst die Messung, dann die Modelle.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/02_split_und_bereinigung.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
