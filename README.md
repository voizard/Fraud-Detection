# Fraud Detection — IEEE-CIS

Ein Betrugserkennungs-Projekt auf dem **IEEE-CIS Fraud Detection**-Datensatz, gebaut als
durchgehender Weg von der Datenqualität bis zum Betrieb. Kein Notebook-Sammelbecken, sondern
**11 Schritte mit Begründung** — jeder Schritt erklärt, *warum* er so und nicht anders
gemacht ist.

Der Datensatz ist ein **kompromissloser** Fall: extrem unbalanciert (3,5 % Betrug), stark
anonymisiert (die meisten Merkmale heißen `C1`, `D15`, `V280`) und **zeitlich instabil**.
Genau deshalb taugt er als Übung — er verzeiht keine Nachlässigkeit.

---

## Ergebnis in einem Satz

Ein **LightGBM**-Modell mit **PR-AUC ≈ 0,47** auf dem Testset (Baseline 0,067), einer
**kostenbasierten Schwelle**, **SHAP-Erklärungen** für Einzelfälle und einem
**FastAPI-Scoring-Endpunkt** samt **PSI-Drift-Monitoring**.

---

## Der rote Faden

```
Datensorgfalt  →  ehrliches Messen  →  Modell  →  Kosten
      (1–2)            (3)            (4–6)       (7)
        ↓
   Beweis  →  Erklärung  →  Betrieb
    (8)         (9)          (10)
```

Jeder Schritt hat ein Notebook und ein PDF mit **Erklärungsboxen** je Code-Zelle
(*Worum es geht / Was hier passiert / Warum so und nicht anders*).

---

## Die 11 Schritte

| # | Schritt | Notebook | Kernaussage |
|---|---|---|---|
| 0 | Auftrag & Entscheidung klären | — | Was ist überhaupt die Entscheidung, die das Modell stützt? |
| 1 | Datenqualität prüfen | `01_datenqualitaet.ipynb` | Betrugsrate schwankt über die Zeit — das ist ein Datenproblem, kein Modellproblem |
| 2 | Split & Bereinigung | `02_split_und_bereinigung.ipynb` | Zeitbasierter Split 70/15/15 mit 7-Tage-Gap; Missing **nicht** imputieren |
| 3 | Metrikgerüst | `03_metrikgeruest.ipynb` | Bei 3,5 % Betrug ist Accuracy wertlos — PR-AUC und Lift zählen |
| 4 | Baseline | `04_baseline.ipynb` | Logistische Regression als Messlatte, nicht als Alibi |
| 5 | Imbalance | `05_imbalance.ipynb` | `scale_pos_weight` vs. Resampling — was hilft wirklich? |
| 6 | Modell ausbauen | `06_lightgbm.ipynb` | LightGBM: PR-AUC ≈ 0,43 → Modell mit Substanz |
| 7 | Schwelle über Kostenmatrix | `07_kostenmatrix.ipynb` | Die Schwelle ist eine **Geschäftsentscheidung**, keine Modellentscheidung |
| 8 | Signifikanz prüfen | `08_signifikanz.ipynb` | Walk-Forward-CV + Bootstrap: ist der Unterschied echt? |
| 9 | Erklärbarkeit (SHAP) | `09_shap.ipynb` | Global + lokal — und die ehrliche Grenze bei anonymisierten Merkmalen |
| 10 | Betrieb & Monitoring | `10_betrieb.ipynb` | Modell-Artefakt, FastAPI-Endpunkt, PSI-Drift-Check |

---

## Projektstruktur

```
.
├── notebooks/          # 11 Notebooks (01–10), alle real durchgelaufen
├── pdf/                # PDFs mit Erklärungsboxen je Zelle
├── src/
│   ├── metrics.py             # pr_auc, lift_at, kosten_pauschal
│   ├── psi.py                 # PSI-Drift (numerisch + kategorial)
│   ├── serving/
│   │   ├── app.py             # FastAPI: /health, /predict, /predict_batch
│   │   ├── model.txt          # trainiertes LightGBM-Modell
│   │   └── feature_config.json# Feature-Liste, Kategorien-Codes, Schwelle
│   ├── _make_nb0*.py          # Generatoren für die Notebooks (reproduzierbar)
│   ├── make_pdf.py            # Notebook -> PDF mit Erklärungsboxen
│   └── 01_datenprofil*.py     # erste Datenprofilerstellung
├── dbt_fraud/          # dbt-Pipeline (DuckDB): staging -> intermediate -> mart
└── requirements.txt
```

---

## Die dbt-Pipeline

Die Feature-Aufbereitung ist als **dbt-Projekt auf DuckDB** gebaut — nicht im Notebook
versteckt. Grund: Features, die im Notebook entstehen, sind nicht reproduzierbar und nicht
testbar.

```
staging/      stg_transactions, stg_identity        (Rohdaten, 1:1)
intermediate/ int_card_features, int_time_features  (Aggregate, nur vergangenheitsbasiert)
marts/        fct_fraud_features                    (fertige Feature-Tabelle)
```

**Zwei Entscheidungen, die den Unterschied machen:**

1. **Frequenz-Features sind rein vergangenheitsbasiert.** Ein Zähler wie „wie oft kam diese
   Karte bisher vor" darf **nur** Zeilen vor der aktuellen zählen. Sonst kennt das Modell die
   Zukunft — Leakage, und die Testmetrik wird zur Illusion.
2. **Ein 7-Tage-Gap zwischen Trainings- und Validierungszeitraum.** Aggregate „bluten" sonst
   über die Split-Grenze.

Beides ist im Notebook 02 und im Toggle „Leakage-Fix" dokumentiert.

---

## Betrieb (Schritt 10)

**Modell-Artefakt** — `model.txt` **plus** `feature_config.json`. Die Konfiguration ist kein
Beiwerk: ohne sie kennt der Server die Feature-*Reihenfolge* und die Kategorien-Codes nicht.
Ein Modell ohne Konfiguration ist unbrauchbar.

**Scoring-Endpunkt** (FastAPI):

```bash
cd src/serving
uvicorn app:app --host 127.0.0.1 --port 8130
```

```bash
curl -s localhost:8130/health
curl -s -X POST localhost:8130/predict -H 'Content-Type: application/json' \
  -d '{"TransactionAmt":150.0,"ProductCD":"W","card4":"visa","card6":"credit"}'
```

**Der stille Killer im Betrieb:** Der Server rechnet `log_amount` selbst
(`LN(1 + TransactionAmt)`) — genau wie die dbt-Pipeline. Rechnet das Serving anders als das
Training, stürzt nichts ab, die Scores sind einfach falsch. Das Notebook prüft deshalb
Server-Score **gegen** Notebook-Score: identisch.

**Drift-Monitoring (PSI):**

| PSI | Bedeutung | Aktion |
|---|---|---|
| < 0,10 | stabil | nichts |
| 0,10 – 0,25 | moderate Verschiebung | beobachten |
| ≥ 0,25 | deutlich verschoben | Modell prüfen / neu trainieren |

Befund Training → Test: **3 Merkmale deutlich verschoben** (`addr1_count` 3,85,
`addr1_card_span` 2,47, `card1_count` 0,67), 4 beobachten, 20 stabil. Der Drift sitzt in den
**Zähler-Features**, nicht im Betrag.

⚠️ **PSI ist ein Frühwarnsystem, kein Urteil.** Es misst die Verschiebung der
*Eingangsverteilung*, nicht die *Güte*. Deshalb steht im Notebook daneben die tatsächliche
PR-AUC je Zeitblock:

```
Block      n          Betrugsrate  PR-AUC  Lift Top5%
Training   438.125    3,507 %      0,5967  12,73
Val         56.669    3,300 %      0,4234   9,93
Test        57.175    3,753 %      0,4680  10,75
```

**Was die Minimalversion nicht ist:** kein Load-Balancer, keine Auth, keine Modell-Registry,
kein Rollback, kein Schattenmodus. Der Weg ist gedacht — nicht „fertig".

---

## Daten & Reproduktion

**Der Datensatz liegt nicht im Repo** (1,4 GB). Bezug:

1. Kaggle: <https://www.kaggle.com/c/ieee-fraud-detection/data>
2. Entpacken nach `data/`:
   ```
   data/train_transaction.csv
   data/train_identity.csv
   data/test_transaction.csv
   data/test_identity.csv
   ```

**Setup:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) dbt-Pipeline bauen (erzeugt fraud.duckdb)
cd dbt_fraud
dbt run --profiles-dir .        # profiles.yml aus profiles.yml.example ableiten
cd ..

# 2) Notebooks der Reihe nach ausführen (01 -> 10)
```

**Hinweis zum Speicher:** Die Umgebung hier hat ein 1-GB-Limit. Deshalb wird die große Tabelle
**nie** komplett nach pandas geladen — alles läuft über DuckDB-Aggregation und
`fetchnumpy()`. Wer mehr RAM hat, kann die Schritte vereinfachen; die inhaltlichen
Entscheidungen bleiben gleich.

---

## Was dieses Projekt bewusst ehrlich macht

- **Die Betrugsrate schwankt** (Schritt 1) — und das wird nicht weggerechnet.
- **Das Testset wurde genau einmal geöffnet** (Schritt 8). Danach keine Modellwahl mehr darauf.
- **`C1`, `C13`, `C14`, `D2`, `D15` sind anonymisierte Zählmerkmale.** SHAP zeigt sie ganz
  oben — und genau hier endet die Erklärbarkeit. Das steht im Notebook, statt es zu kaschieren.
- **Die Schwelle ist eine Kostenentscheidung**, keine Modellentscheidung (Schritt 7).
- **Monitoring findet Drift, behebt sie nicht.** Ein Alarm löst Arbeit aus.

---

## Lizenz / Kontext

Privates Lern- und Portfolioprojekt. Der IEEE-CIS-Datensatz unterliegt den
Kaggle-Nutzungsbedingungen.
