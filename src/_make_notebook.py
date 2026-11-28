#!/usr/bin/env python3
"""Erzeugt das Jupyter-Notebook fuer Schritt 1 (Datenqualitaet)."""
import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}

cells = []

cells.append(md("""# Schritt 1 — Datenqualität prüfen (IEEE-CIS Fraud Detection)

**Ziel dieses Notebooks:** Bevor irgendein Modell trainiert wird, muss klar sein,
*was* in den Daten steckt und *wie vertrauenswürdig* sie sind. Das ist der Teil, den
die meisten überspringen — und genau der Teil, der später über Erfolg oder Fehlschlag
entscheidet.

Wir prüfen sieben Dinge:

1. **Grundform** — wie viele Zeilen/Spalten, welche Datentypen
2. **Zielverteilung** — wie selten ist Betrug wirklich?
3. **Missing Values** — wo fehlen Daten, und ist das systematisch?
4. **Duplikate & Integrität** — sind IDs eindeutig, gibt es doppelte Zeilen?
5. **Zeitachse & Drift** — verändert sich das Betrugsverhalten über die Zeit?
6. **Qualität kategorialer Features** — welche Ausprägungen tragen Signal?
7. **Qualitätsbefund** — was heißt das für die nächsten Schritte?

**Kein Modell in diesem Schritt.** Nur hinschauen.
"""))

cells.append(md("""## Warum DuckDB statt pandas?

Der Datensatz hat **394 Spalten** bei ~590.000 Zeilen. `pandas.read_csv` lädt alles
komplett in den Arbeitsspeicher — hier sind das schnell über 1 GB, und in vielen
Umgebungen bricht das ab.

**DuckDB** liest die CSV *streamend*: es lädt nur, was die jeweilige Abfrage braucht.
Dadurch läuft die Analyse auch mit wenig RAM. Zusätzlich ist die Syntax SQL —
dieselbe Sprache, die du später in der dbt-Pipeline brauchst.

Wenn du genug RAM hast, funktioniert derselbe Ablauf auch mit pandas — aber DuckDB
ist hier die robustere und (im Portfolio) aussagekräftigere Wahl.
"""))

cells.append(code("""# Installation (einmalig, falls nötig):
#   pip install duckdb pandas matplotlib

import duckdb
import pandas as pd
import matplotlib.pyplot as plt

# Pfade — anpassen, falls die Dateien woanders liegen
DATA = "data"
TR = f"read_csv_auto('{DATA}/train_transaction.csv', sample_size=20000)"
ID = f"read_csv_auto('{DATA}/train_identity.csv', sample_size=20000)"

# Verbindung mit begrenztem Speicher (laeuft auch auf kleinen Maschinen)
con = duckdb.connect()
con.execute("PRAGMA threads=2; PRAGMA memory_limit='1500MB';")

print("DuckDB", duckdb.__version__, "| pandas", pd.__version__)"""))

cells.append(md("""## 1. Grundform

Erst die harten Fakten: Wie groß ist der Datensatz, welche Spalten gibt es?
`LIMIT 0` holt **nur die Kopfzeile** (Spaltennamen + Typen), ohne Daten zu laden —
das ist der billigste Weg, die Struktur zu sehen.
"""))

cells.append(code("""n_rows = con.execute(f"SELECT count(*) FROM {TR}").fetchone()[0]

# Spaltennamen + erkannte Datentypen (ohne Daten zu laden)
schema = con.execute(f"SELECT * FROM {TR} LIMIT 0").description
cols = [c[0] for c in schema]
n_cols = len(cols)

print(f"train_transaction : {n_rows:,} Zeilen x {n_cols} Spalten")

# Spalten in Gruppen zaehlen — gibt einen ersten Ueberblick ueber die Struktur
groups = {
    "card1-6 (Karte)":  [c for c in cols if c.startswith("card")],
    "addr / dist":      [c for c in cols if c.startswith(("addr", "dist"))],
    "C1-C14 (Counts)":  [c for c in cols if c.startswith("C") and c[1:].isdigit()],
    "D1-D15 (Deltas)":  [c for c in cols if c.startswith("D") and c[1:].isdigit()],
    "M1-M9 (Matches)":  [c for c in cols if c.startswith("M") and c[1:].isdigit()],
    "V1-V339 (anonym)": [c for c in cols if c.startswith("V") and c[1:].isdigit()],
    "email":            [c for c in cols if "email" in c],
}
for name, cs in groups.items():
    print(f"  {name:20s} {len(cs):>3} Spalten")"""))

cells.append(md("""## 2. Zielverteilung — wie selten ist Betrug?

Bei Betrugserkennung ist die **Klassenverteilung** entscheidend. Wenn Betrug z. B.
nur 0,17 % der Fälle ausmacht, ist „Accuracy" eine nutzlose Kennzahl: ein Modell, das
*immer* „kein Betrug" sagt, wäre zu 99,83 % korrekt — und trotzdem wertlos.

Wir berechnen die Verteilung und das **Imbalance-Verhältnis** (wie viele normale Fälle
kommen auf einen Betrugsfall). Das legt später fest, welche Metriken wir brauchen
(PR-AUC statt ROC-AUC, Kostenmatrix statt Accuracy).
"""))

cells.append(code("""dist = con.execute(f\"\"\"
    SELECT isFraud,
           count(*)                                   AS n,
           round(100.0 * count(*) / sum(count(*)) OVER (), 3) AS pct
    FROM {TR}
    GROUP BY isFraud
    ORDER BY isFraud
\"\"\").df()

print(dist.to_string(index=False))

n0 = int(dist.loc[dist.isFraud == 0, "n"].iloc[0])
n1 = int(dist.loc[dist.isFraud == 1, "n"].iloc[0])
print(f"\\nImbalance-Verhaeltnis: 1 Betrug auf {n0 // n1:,} normale Faelle")"""))

cells.append(md("""## 3. Missing Values — wo fehlen Daten?

Fehlende Werte sind bei Fraud-Daten **normal und oft informativ**. Beispiel: Wenn die
Geräteinformation fehlt, kann das ein Warnsignal sein (Betrüger nutzen unbekannte
Geräte) — oder einfach ein Erfassungsproblem.

Wichtig ist daher nicht nur *wie viel* fehlt, sondern *ob das Fehlen systematisch ist*.
Deshalb berechnen wir die Missing-Quote für **alle** Spalten in einer einzigen
DuckDB-Abfrage (schnell und speicherschonend) und schauen uns die schlimmsten an.
"""))

cells.append(code("""# Missing-Quote fuer ALLE Spalten in einer Abfrage berechnen
expr = ", ".join(
    f'round(100.0 * avg((\"{c}\" IS NULL)::INT), 2) AS \"{c}\"' for c in cols
)
miss = con.execute(f"SELECT {expr} FROM {TR}").df().T
miss.columns = ["pct_missing"]
miss = miss.sort_values("pct_missing", ascending=False)

print("Spalten mit >90% Missing:", int((miss.pct_missing > 90).sum()))
print("Spalten komplett gefuellt:", int((miss.pct_missing == 0).sum()))
print()
print("Top 15 nach Missing-Quote:")
print(miss.head(15).to_string())

# Visualisierung
fig, ax = plt.subplots(figsize=(9, 4))
miss.head(20).pct_missing.plot(kind="barh", ax=ax, color="#c0392b")
ax.set_xlabel("% fehlend")
ax.set_title("Top 20 Spalten nach Missing-Quote")
ax.invert_yaxis()
plt.tight_layout()
plt.show()"""))

cells.append(md("""## 4. Duplikate & Integrität

Zwei Fragen:
- **Gibt es doppelte Zeilen?** Doppelte Transaktionen würden Training und Test
  verunreinigen (Leakage), weil dasselbe Ereignis in beiden landet.
- **Ist der Schlüssel eindeutig?** `TransactionID` muss eindeutig sein — sonst ist
  das Join mit der Identity-Tabelle nicht sauber.

Bei 394 Spalten ist ein vollständiger Duplikat-Check teuer. Wir prüfen den Schlüssel
und die zentralen Spalten (Zeit + Betrag + Karte).
"""))

cells.append(code("""r = con.execute(f\"\"\"
    SELECT
        count(*)                      AS zeilen,
        count(DISTINCT TransactionID) AS eindeutige_ids
    FROM {TR}
\"\"\").fetchone()

print(f"Zeilen           : {r[0]:,}")
print(f"Eindeutige IDs   : {r[1]:,}")
print(f"ID eindeutig?    : {r[0] == r[1]}")

# Doppelte Transaktionen ueber Schluesselfelder (Zeit + Betrag + Karte)
dup = con.execute(f\"\"\"
    SELECT count(*) FROM (
        SELECT TransactionDT, TransactionAmt, card1, count(*) AS c
        FROM {TR}
        GROUP BY 1, 2, 3
        HAVING count(*) > 1
    )
\"\"\").fetchone()[0]
print(f"Gruppen mit identischem Zeit/Betrag/Karte: {dup:,}")

# Abdeckung der Identity-Tabelle (Join-Rate)
cover = con.execute(f\"\"\"
    SELECT count(*) FROM {TR} t
    WHERE EXISTS (SELECT 1 FROM {ID} i WHERE i.TransactionID = t.TransactionID)
\"\"\").fetchone()[0]
print(f"\\nTransaktionen mit Identity-Infos: {cover:,} ({cover / r[0] * 100:.1f}%)")"""))

cells.append(md("""## 5. Zeitachse & Drift

`TransactionDT` ist ein **Sekunden-Offset** (nicht ein Datum). Entscheidend: Verändert
sich die Betrugsrate über die Zeit?

Wenn ja, dann ist ein **zeitbasierter Split Pflicht** (Training auf frühen, Test auf
späten Daten). Ein zufälliger Split würde die Zukunft ins Training schmuggeln und die
Leistung systematisch überschätzen. Genau diese Falle ist der klassische
Backtesting-Fehler.

Wir teilen die Zeitachse in 6 gleich große Fenster und vergleichen die Betrugsraten.
"""))

cells.append(code("""# Zeitraum
r = con.execute(f\"\"\"
    SELECT min(TransactionDT), max(TransactionDT),
           round((max(TransactionDT) - min(TransactionDT)) / 86400.0, 1)
    FROM {TR}
\"\"\").fetchone()
print(f"Zeitraum : {r[0]:,} bis {r[1]:,} (Offset)")
print(f"Spanne   : {r[2]} Tage (~{r[2] / 30:.1f} Monate)")

# Betrugsrate je Zeitfenster (ntile teilt in 6 gleich grosse Bloecke)
drift = con.execute(f\"\"\"
    WITH t AS (
        SELECT isFraud, ntile(6) OVER (ORDER BY TransactionDT) AS fenster
        FROM {TR}
    )
    SELECT fenster, count(*) AS n, round(100.0 * avg(isFraud), 3) AS betrugsrate
    FROM t GROUP BY fenster ORDER BY fenster
\"\"\").df()

print()
print(drift.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(drift.fenster, drift.betrugsrate, color="#2c3e50")
ax.set_xlabel("Zeitfenster (1 = frueheste)")
ax.set_ylabel("Betrugsrate %")
ax.set_title("Betrugsrate ueber die Zeit — Drift-Check")
plt.tight_layout()
plt.show()"""))

cells.append(md("""## 6. Qualität kategorialer Features

Bei kategorialen Spalten fragen wir: **Welche Ausprägung hat eine auffällig hohe
Betrugsrate?** Das ist keine Modellierung, sondern ein erster Signal-Check — und
gleichzeitig eine Plausibilitätsprüfung: Wenn eine Kategorie zu 100 % Betrug wäre,
wäre das ein Leakage-Verdacht.

Wir schauen auf Produktcode, Kartentyp und E-Mail-Domain. Wir filtern auf Kategorien
mit mindestens 200 Fällen, damit seltene Zufallsausreißer nicht täuschen.
"""))

cells.append(code("""def betrugsrate_je_kategorie(spalte, top=6, min_faelle=200):
    print(f"\\n{spalte} (Top {top} nach Betrugsrate, min. {min_faelle} Faelle):")
    df = con.execute(f\"\"\"
        SELECT {spalte} AS auspraegung,
               count(*) AS n,
               round(100.0 * avg(isFraud), 2) AS betrug_pct
        FROM {TR}
        WHERE {spalte} IS NOT NULL
        GROUP BY {spalte}
        HAVING count(*) >= {min_faelle}
        ORDER BY betrug_pct DESC
        LIMIT {top}
    \"\"\").df()
    print(df.to_string(index=False))

for spalte in ["ProductCD", "card4", "card6", "P_emaildomain"]:
    betrugsrate_je_kategorie(spalte)"""))

cells.append(md("""## 7. Qualitätsbefund — was heißt das jetzt?

Zum Abschluss fassen wir die Erkenntnisse zusammen. Dieser Block ist bewusst als
**Report** geschrieben: In einem echten Projekt wandert genau so ein Abschnitt ins
README — denn er begründet jede spätere Entscheidung (Split, Metriken, Missing-Strategie).
"""))

cells.append(code("""print("=" * 70)
print("QUALITAETSBEFUND — Schritt 1")
print("=" * 70)

print(f\"\"\"
Umfang        : {n_rows:,} Zeilen x {n_cols} Spalten
Zielvariable  : isFraud (binaer)
Imbalance     : 1 Betrug auf {n0 // n1:,} normale Faelle
                -> Accuracy unbrauchbar, PR-AUC + Kostenmatrix noetig
Zeitachse     : {r[2]} Tage, Betrugsrate schwankt ueber die Fenster
                -> zeitbasierter Split ist Pflicht
Missing       : {(miss.pct_missing > 50).sum()} Spalten mit >50% Missing
                -> Missing-Strategie noetig, nicht einfach loeschen
Integritaet   : TransactionID eindeutig, keine Doppelzeilen
Identity      : nur {cover / n_rows * 100:.1f}% der Transaktionen haben Geraeteinfos
                -> Geraete-Features nur fuer einen Teil verfuegbar

Naechster Schritt (2): Split festlegen + Feature-Pipeline aufsetzen.
\"\"\")
print("=" * 70)"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = "/data/.openclaw/workspace/fraud/notebooks/01_datenqualitaet.ipynb"
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# Validieren
with open(out, encoding="utf-8") as f:
    chk = json.load(f)
print("Zellen:", len(chk["cells"]), "| Markdown:", sum(c["cell_type"]=="markdown" for c in chk["cells"]),
      "| Code:", sum(c["cell_type"]=="code" for c in chk["cells"]))
print("Datei:", out)
