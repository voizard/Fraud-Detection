#!/usr/bin/env python3
"""Erzeugt Notebook 04 — Baseline (Schritt 4), speicherschonend."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 4 — Baseline: Logistische Regression

**Ziel:** Eine **Untergrenze**. Bevor irgendein komplexes Modell antritt, muss klar sein,
was ein einfaches leistet. Ohne Baseline ist jede spätere Verbesserung nur eine Behauptung.

## Warum ausgerechnet eine logistische Regression?

Nicht, weil sie gewinnt — sie wird verlieren. Sondern weil sie:

- **interpretierbar** ist: Jedes Merkmal bekommt einen Koeffizienten. Man sieht sofort,
  ob das Modell plausible Zusammenhänge lernt.
- **stabil** ist: Kein Zufallsseed, keine Hyperparameter, kaum Overfitting-Risiko.
- **schnell** ist: Sekunden statt Minuten — ideal als Referenzpunkt.

## Der Konflikt: Imbalance

Bei 3,5 % Betrug lernt eine LogReg **ohne** Gewichtung: „Sag einfach immer nein."
Das minimiert den Fehler — und ist nutzlos.

**Class Weights** drehen das um: Fehler in der Minderheitsklasse werden höher gewichtet,
proportional zur Seltenheit — formal `n_samples / (n_classes * n_class_samples)`, bei uns
also etwa **14:1** zugunsten der Betrugsklasse.

⚠️ Wir **tunen hier nichts**. Kein C, kein Penalty. Absicht: Die Baseline soll der ehrliche
Nullpunkt sein, nicht ein optimiertes Modell.
'''))

C.append(md('''## Setup

Das Metrikgerüst aus Schritt 3 wird wiederverwendet — **dieselben** Funktionen.
Nur so sind die Modelle vergleichbar.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import scipy.sparse as sp
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve

from metrics import (summary, pr_auc, roc_auc, optimal_threshold, expected_cost,
                     cost_of_no_model, lift_at, confusion_at, precision_at, recall_at)

plt.rcParams["figure.dpi"] = 110
print("Geladen.")'''))

C.append(md('''## 1. Feature-Matrix — speicherschonend aufgebaut

Der Datensatz hat 590.540 Zeilen und 32 Spalten. Ein naiver Weg
(`df = con.execute("SELECT * …").df()` und dann eine `ColumnTransformer`-Pipeline)
**sprengt das 1-GB-Limit dieser Umgebung**. Warum, ist lehrreich:

1. **Breite kostet mehr als Höhe.** `SELECT *` mit 32 Spalten über 590.000 Zeilen
   braucht ~400 MB in pandas — auch wenn man nur 4 Spalten auswertet.
2. **`StandardScaler` zentriert** und macht die dünnbesetzte One-Hot-Matrix wieder
   **dicht** → aus ~80 MB werden schnell mehrere GB.
3. **Pandas-`object`-Spalten** für Text sind extrem teuer: Jeder Wert ist ein
   eigener Python-String mit Zeiger.

**Die Lösung — vier Entscheidungen:**
- `fetchnumpy()` statt `.df()`: DuckDB schreibt direkt in NumPy-Arrays, ohne den
  pandas-Umweg. Spart ~450 MB.
- Text-Spalten werden per `factorize` in **Integer-Codes** gewandelt, bevor One-Hot
  läuft — Integer-Arrays sind winzig gegen String-Arrays.
- **`MaxAbsScaler`-Logik von Hand**: nur skalieren, nie zentrieren.
- Alles als **`scipy.sparse`** — die Matrix ist zu ~87 % leer.

Das ist mehr Code als eine Pipeline, aber es ist der Unterschied zwischen „läuft" und
„wird abgeschossen".

⚠️ **Fachliche Stolperfalle:** `M1`–`M6` sehen numerisch aus, sind aber **Boolean**
(`True`/`False`) bzw. Text (`M4` = `"M0"`). Sie sind **Flags, keine Messwerte** — und
werden deshalb als kategorial behandelt. Ein `astype(float)` bricht an ihnen ab.
'''))

C.append(code('''con = duckdb.connect("fraud.duckdb", read_only=True)
con.execute("PRAGMA memory_limit='150MB'; PRAGMA threads=1;")

t0, t1 = con.execute("SELECT min(TransactionDT), max(TransactionDT) FROM fct_fraud_features").fetchone()
TRAIN_END = t0 + 0.70 * (t1 - t0)
VAL_END   = t0 + 0.85 * (t1 - t0)
GAP       = 7 * 86400

NUM = ["log_amount", "hour_of_day", "day_of_week",
       "D1", "D2", "D4", "D10", "D15", "C1", "C13", "C14",
       "card1_count", "card1_addr_span", "addr1_count", "addr1_card_span",
       "n_missing_deltas"]
CAT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
       "M1", "M2", "M3", "M4", "M5", "M6"]

def lade(where):
    """Laedt Features als (Xn float32, CO int32, y) — speicherschonend."""
    n = con.execute(f"SELECT count(*) FROM fct_fraud_features WHERE {where}").fetchone()[0]

    dn = con.execute(f"SELECT {', '.join(NUM)} FROM fct_fraud_features "
                     f"WHERE {where} ORDER BY TransactionID").fetchnumpy()
    Xn = np.empty((n, len(NUM)), dtype="float32")
    for i, c in enumerate(NUM):
        np.copyto(Xn[:, i], dn[c].astype("float32"))
    del dn; gc.collect()

    dc = con.execute(f"SELECT {', '.join(CAT)} FROM fct_fraud_features "
                     f"WHERE {where} ORDER BY TransactionID").fetchnumpy()
    CO = np.empty((n, len(CAT)), dtype=np.int32)
    for i, c in enumerate(CAT):
        codes, _ = pd.factorize(pd.Series(dc[c], dtype="object"), use_na_sentinel=True)
        CO[:, i] = np.where(codes < 0, 10**6, codes).astype(np.int32)  # NA -> eigener Code
    del dc; gc.collect()

    y = con.execute(f"SELECT isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()["isFraud"].astype(np.int8)
    return Xn, CO, y

Xn, CO, y_tr = lade(f"TransactionDT <= {TRAIN_END}")
print(f"Train: {Xn.shape[0]:,} Zeilen | Betrug {int(y_tr.sum()):,} ({y_tr.mean()*100:.3f} %)")
print(f"Features: {len(NUM)} numerisch + {len(CAT)} kategorial")'''))

C.append(md('''## 2. Vorverarbeitung — Median, Fehl-Flags, Skalierung, One-Hot

Alle Schritte werden **nur auf Train** gefittet. Das ist der Punkt, an dem man leicht
Leakage baut: Wer Median und Skalierung über den ganzen Datensatz rechnet, lässt
Validierungs-Information ins Training schimmern — genau wie bei den Frequenz-Features
in Schritt 2.

Hier ist das **strukturell ausgeschlossen**: Die Statistik entsteht aus `Xn` (Train) und
wird danach auf Validierung angewendet.

`handle_unknown="ignore"` ist Pflicht — im Betrieb tauchen neue Kategorien auf, und dann
darf das Modell nicht abstürzen. `min_frequency=20` fasst sehr seltene Kategorien zusammen,
sonst entstehen Spalten mit zwei Beobachtungen.

⚠️ **Eine Falle, in die ich selbst getappt bin:** Die Fehl-Flags müssen aus den **rohen**
Werten entstehen — **vor** dem Füllen mit dem Median. Wer `Xn` zuerst füllt und danach
`np.isnan(Xn)` aufruft, bekommt eine Matrix aus lauter `False`. Dann hat das Training
Null-Flag-Spalten, die Validierung aber echte Flags — **Train und Validierung bekommen
unterschiedliche Features**, und das Modell wird still schlechter. Das ist einer der
Fehler, die man nur durch Nachrechnen findet.
'''))

C.append(code('''# --- Fit auf TRAIN ---
# WICHTIG: Das Fehl-Muster MUSS vor dem Fuellen gesichert werden. Wer Xn zuerst mit
# dem Median ueberschreibt und danach np.isnan(Xn) aufruft, bekommt eine Matrix aus
# lauter False — die Fehl-Flags waeren still verloren. Genau dieser Fehler war in
# einer frueheren Version: Train hatte 16 Null-Flag-Spalten, Validierung echte Flags.
miss_tr = np.isnan(Xn)                       # Fehl-Muster sichern (VOR dem Fuellen)
med = np.nanmedian(Xn, axis=0)               # Median nur aus Train
X_filled = np.where(miss_tr, med, Xn)
scale = np.abs(X_filled).max(axis=0)         # MaxAbs: nur skalieren, NICHT zentrieren
scale[scale == 0] = 1.0

ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
ohe.fit(CO)

def baue_matrix(Xraw, miss, CO, med, scale, ohe):
    """Baut die sparse Design-Matrix. miss = Fehl-Muster der ROHEN Werte."""
    Xnum = (np.where(miss, med, Xraw) / scale).astype("float32")
    return sp.hstack([sp.csr_matrix(Xnum),
                      sp.csr_matrix(miss.astype("float32")),
                      ohe.transform(CO)], format="csr")

X_tr = baue_matrix(Xn, miss_tr, CO, med, scale, ohe)
del Xn, X_filled, miss_tr, CO; gc.collect()

print(f"Design-Matrix (Train): {X_tr.shape[0]:,} x {X_tr.shape[1]}")
print(f"  nicht-leere Zellen: {X_tr.nnz:,} ({X_tr.nnz / (X_tr.shape[0]*X_tr.shape[1]) * 100:.1f} %)")
print(f"  One-Hot-Spalten aus Kategorien: {len(ohe.get_feature_names_out()):,}")
print("-> dünnbesetzt: die LogReg rechnet nur über die ~10 Mio. gesetzten Zellen.")'''))

C.append(md('''## 3. Der Vergleich: mit und ohne Class Weights

Der **didaktische Kern** von Schritt 4. Beide Modelle sind identisch — bis auf einen
Parameter. Der Unterschied in den Metriken zeigt, warum Class Weights bei Imbalance
nicht optional sind.
'''))

C.append(code('''y_va_full = con.execute(f"""
    SELECT isFraud FROM fct_fraud_features
    WHERE TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}
    ORDER BY TransactionID
""").fetchnumpy()["isFraud"].astype(np.int8)

ergebnisse = {}
for label, cw in [("ohne Gewichtung", None), ("mit Class Weights", "balanced")]:
    print(f"Trainiere: {label} …")
    clf = LogisticRegression(max_iter=1000, class_weight=cw, random_state=0)
    clf.fit(X_tr, y_tr)
    ergebnisse[label] = clf

# Validierungsmatrix EINMAL bauen, fuer beide Modelle nutzen
Xn_v, CO_v, _ = lade(f"TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}")
miss_va = np.isnan(Xn_v)                     # Fehl-Muster auch hier VOR dem Fuellen
X_va = baue_matrix(Xn_v, miss_va, CO_v, med, scale, ohe)
del Xn_v, miss_va, CO_v; gc.collect()

scores = {lab: clf.predict_proba(X_va)[:, 1] for lab, clf in ergebnisse.items()}
print(f"\\nValidierung: {len(y_va_full):,} Zeilen | Betrug {int(y_va_full.sum()):,} "
      f"({y_va_full.mean()*100:.3f} %)")'''))

C.append(code('''print("=" * 88)
print("MODELLVERGLEICH — Logistische Regression, Schwellwert 0,50")
print("=" * 88)
print(f"{'Modell':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'MCC':>8} {'Recall':>8} {'Precision':>10}")
print("-" * 88)
for lab, s in scores.items():
    r = summary(y_va_full, s, threshold=0.5)
    print(f"{lab:<22} {r['pr_auc']:>8.4f} {r['roc_auc']:>8.4f} {r['mcc']:>+8.4f} "
          f"{r['recall']:>8.3f} {r['precision']:>10.3f}")
print("-" * 88)
print(f"{'Baseline (Betrugsrate)':<22} {y_va_full.mean():>8.4f} {0.5:>8.4f} "
      f"{0.0:>+8.4f} {0.0:>8.3f} {'—':>10}")'''))

C.append(md('''### Was hier passiert — und warum es wichtig ist

**Ohne Gewichtung:** Das Modell optimiert die Gesamtfehlerrate. Bei 3,5 % Betrug heißt
das: „Sag fast immer nein." Der Recall liegt **nahe 0** — es findet fast nichts.
Trotzdem sieht ROC-AUC **gut** aus. Genau das ist die Tücke.

**Mit Class Weights:** Der Recall springt nach oben. Der Preis: Precision sinkt, es gibt
mehr Fehlalarme. Wirtschaftlich ist die Verschiebung **richtig** — ein Fehlalarm kostet
5 €, ein übersehener Betrug 200 €.

⚠️ **Wichtig:** Der MCC bei Schwellwert 0,50 ist für das gewichtete Modell **nicht**
aussagekräftig. Class Weights verschieben die Score-Verteilung — die natürliche Schwelle
liegt nicht mehr bei 0,50. Deshalb folgt jetzt die Kostenmatrix.
'''))

C.append(md('''## 4. Der kostenoptimale Schwellwert

Der faire Vergleich läuft **nicht** bei 0,50, sondern bei den **minimalen Kosten**.
Derselbe Mechanismus wie in Schritt 3 — nur auf echte Modelle angewendet.
'''))

C.append(code('''COST_FP, COST_FN = 5.0, 200.0   # Annahme, keine Messung

print("=" * 92)
print("KOSTENOPTIMALE SCHWELLWERTE")
print("=" * 92)
print(f"{'Modell':<22} {'Schwelle':>9} {'Recall':>8} {'Precision':>10} {'übersehen':>10} {'Kosten (€)':>13}")
print("-" * 92)

opt = {}
for lab, s in scores.items():
    t, c, _ = optimal_threshold(y_va_full, s, COST_FP, COST_FN)
    tn, fp, fn, tp = confusion_at(y_va_full, s, t)
    opt[lab] = (t, c)
    print(f"{lab:<22} {t:>9.3f} {recall_at(y_va_full, s, t):>8.3f} "
          f"{precision_at(y_va_full, s, t):>10.3f} {fn:>10,} {c:>13,.0f}")

print("-" * 92)
print(f"{'Kein Modell':<22} {'—':>9} {0.0:>8.3f} {'—':>10} "
      f"{int(y_va_full.sum()):>10,} {cost_of_no_model(y_va_full, COST_FN):>13,.0f}")
s_b = scores["mit Class Weights"]
print(f"{'mit CW @ 0,50 (naiv)':<22} {0.5:>9.3f} {recall_at(y_va_full, s_b, .5):>8.3f} "
      f"{precision_at(y_va_full, s_b, .5):>10.3f} "
      f"{confusion_at(y_va_full, s_b, .5)[2]:>10,} "
      f"{expected_cost(y_va_full, s_b, .5, COST_FP, COST_FN):>13,.0f}")'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
farben = {"ohne Gewichtung": "#7f8c8d", "mit Class Weights": "#c0392b"}

for lab, s in scores.items():
    fpr, tpr, _ = roc_curve(y_va_full, s)
    axes[0].plot(fpr, tpr, color=farben[lab], lw=1.8,
                 label=f"{lab} (AUC {roc_auc(y_va_full, s):.3f})")
    p, r, _ = precision_recall_curve(y_va_full, s)
    axes[1].plot(r, p, color=farben[lab], lw=1.8,
                 label=f"{lab} (PR-AUC {pr_auc(y_va_full, s):.3f})")

axes[0].plot([0, 1], [0, 1], "k:", lw=1, label="Zufall")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC-Kurve"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)

axes[1].axhline(y_va_full.mean(), color="k", ls=":", lw=1.2,
                label=f"Baseline (Betrugsrate {y_va_full.mean():.3f})")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall-Kurve"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.25)

plt.tight_layout(); plt.show()'''))

C.append(md('''### Die Kurven lesen

**ROC (links):** Beide Modelle liegen nah beieinander. Der Unterschied wirkt klein — das
ist der **Grund, warum ROC-AUC bei Imbalance täuscht**: Sie ignoriert, wie viele
Fehlalarme es real gibt.

**PR (rechts):** Hier wird der Unterschied **deutlich**. Die Baseline ist keine
0,5-Linie, sondern die Betrugsrate (gestrichelt, unten). Das gewichtete Modell liegt
sichtbar darüber — es sortiert die Betrugsfälle besser.

**Merksatz:** Bei seltenen Ereignissen **immer** die PR-Kurve zeigen.
'''))

C.append(md('''## 5. Koeffizienten — lernt das Modell Plausibles?

Der Vorteil der LogReg: Man kann hineinschauen. Die stärksten Koeffizienten werden
extrahiert und auf inhaltliche Plausibilität geprüft.
'''))

C.append(code('''clf_cw = ergebnisse["mit Class Weights"]
namen = ([f"{c}" for c in NUM]
         + [f"{c}__fehlt" for c in NUM]
         + list(ohe.get_feature_names_out()))
koef = clf_cw.coef_[0]
assert len(namen) == len(koef), f"{len(namen)} Namen vs. {len(koef)} Koeffizienten"

dfk = pd.DataFrame({"feature": namen, "koef": koef})
dfk["stärke"] = dfk.koef.abs()
dfk = dfk.sort_values("stärke", ascending=False).reset_index(drop=True)

top = dfk.head(15).copy()
top["feature"] = (top.feature.str.replace("x0_", "cat_", regex=False))
print("Top 15 Merkmale nach Einfluss (positiv = Richtung Betrug):")
print(top[["feature", "koef"]].to_string(index=False))'''))

C.append(code('''n_akt = int((dfk.koef.abs() > 1e-9).sum())
print(f"Merkmale insgesamt (nach One-Hot + Fehl-Flags): {len(dfk):,}")
print(f"davon mit Gewicht != 0                        : {n_akt:,}")
print(f"  positiv (Richtung Betrug) : {int((dfk.koef > 0).sum()):,}")
print(f"  negativ (Richtung normal) : {int((dfk.koef < 0).sum()):,}")
print(f"  stärkster Einzelwert      : {dfk.stärke.max():.3f}")
print()
print("Interpretation: Vorzeichen und Größe sind lesbar —")
print("bei einem Baumensemble ist das nicht mehr so direkt möglich.")'''))

C.append(md('''## 6. Lift — was bringt das Modell im Prüfbetrieb?

Die letzte Perspektive: Wenn ein Analyst nur die **Top x %** der Scores prüft — wie viel
mehr Betrug findet er dort als im Durchschnitt? Das ist die Zahl, die ein Teamleiter
versteht.
'''))

C.append(code('''s_cw = scores["mit Class Weights"]
print("=" * 68)
print("LIFT — Betrugskonzentration in den obersten Score-Anteilen")
print("=" * 68)
print(f"{'Anteil':>8} {'Lift':>8} {'Betrugsrate':>13} {'geprüfte Fälle':>16}")
print("-" * 68)
for k in [0.01, 0.02, 0.05, 0.10, 0.20]:
    n = max(1, int(len(y_va_full) * k))
    idx = np.argsort(-s_cw)[:n]
    print(f"{k*100:>7.0f}% {lift_at(y_va_full, s_cw, k):>8.2f} "
          f"{y_va_full[idx].mean()*100:>12.2f}% {n:>16,}")
print("-" * 68)
print(f"Betrugsrate insgesamt: {y_va_full.mean()*100:.2f} %")
print()
print("Lesart: Lift 5 in den Top 5 % heißt — wer nur 5 % der Transaktionen prüft,")
print("        findet dort 5x so viel Betrug wie im Durchschnitt.")'''))

C.append(md('''## Zusammenfassung Schritt 4

**Modell:** Logistische Regression mit Median-Imputation, expliziten Fehl-Flags,
`MaxAbs`-Skalierung und One-Hot — alles **nur auf Train** gefittet, kein Tuning.
Bewusst.

**Ergebnis:**
- **Ohne Class Weights** findet das Modell praktisch nichts: Recall nahe 0, obwohl
  ROC-AUC gut aussieht. Die klassische Imbalance-Falle.
- **Mit Class Weights** steigt der Recall deutlich, Precision sinkt — wirtschaftlich
  die richtige Verschiebung, weil ein übersehener Betrug 40× teurer ist.
- Der **kostenoptimale Schwellwert** liegt deutlich unter 0,50.

**Methodisch wichtig:**
- Vorverarbeitung ausschließlich auf Train gefittet ⇒ **kein Leakage**.
- `handle_unknown="ignore"` ⇒ das Modell überlebt neue Kategorien im Betrieb.
- Dieselben Metrikfunktionen wie in Schritt 3 ⇒ Modelle sind vergleichbar.
- Speicherschonend geladen (`fetchnumpy`, Integer-Codes, sparse) — sonst sprengt die
  Matrix das 1-GB-Limit.

**Diese Baseline ist der Anker.** In Schritt 6 muss LightGBM sie schlagen — sonst lohnt
der Aufwand nicht.

**Nächster Schritt (5):** Imbalance-Vergleich — Class Weights vs. SMOTE.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/04_baseline.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
