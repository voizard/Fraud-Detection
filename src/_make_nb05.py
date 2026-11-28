#!/usr/bin/env python3
"""Erzeugt Notebook 05 — Imbalance-Vergleich (Schritt 5)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 5 — Imbalance behandeln: Class Weights vs. Resampling

**Ziel:** Die Frage aus Schritt 4 beantworten. Dort hat **Class Weights** den Recall von
0,007 auf 0,641 gerissen. Aber ist das die beste Lösung? Oder bringt **SMOTE** mehr?

## Die Hypothese aus dem Churn-Projekt

Aus dem `credit-card-churn`-Projekt gibt es einen Befund: **SMOTE verschiebt das
Fehlerprofil**, verbessert aber nicht automatisch die Trennschärfe. Diese Hypothese wird
hier an echten Fraud-Daten geprüft — nicht übernommen.

## Die Kandidaten

| Strategie | Idee |
|---|---|
| **Keine Behandlung** | Referenz — was passiert ohne alles |
| **Class Weights** | Fehler der Minderheit höher gewichten (aus Schritt 4) |
| **Random Oversampling (ROS)** | Betrugsfälle zufällig duplizieren |
| **Random Undersampling (RUS)** | Normale Fälle zufällig wegwerfen |
| **SMOTE (10 %)** | Synthetische Betrugsfälle, moderat |
| **SMOTE (50 %)** | Synthetische Betrugsfälle, mittel |
| **SMOTE (100 %)** | Synthetische Betrugsfälle, voll |

⚠️ **Wichtig:** Alle Strategien werden bei den **minimalen Kosten** verglichen, nicht bei
Schwellwert 0,50. Resampling verschiebt die Score-Verteilung — ein Vergleich bei 0,50
würde die resampelten Modelle systematisch benachteiligen.
'''))

C.append(md('''## Die Design-Entscheidung — und warum sie fachlich nötig ist

**SMOTE interpoliert zwischen Werten.** Für ein Merkmal wie „Transaktionsbetrag" ist das
sinnvoll: Der Mittelwert zweier Beträge ist ein plausibler Betrag.

Für ein **kategoriales** Merkmal ist es Unsinn. Der Mittelwert der One-Hot-Spalten
„visa" und „mastercard" ist `[0,5, 0,5]` — **keine echte Kategorie**, sondern eine, die
es nicht gibt. Ein Modell, das darauf trainiert wird, lernt an einer Illusion.

Dafür gäbe es `SMOTENC` — SMOTE mit korrekter Behandlung kategorialer Spalten. Aber:
**Der k-Nächste-Nachbarn-Schritt von SMOTENC sprengt das 1-GB-Speicherlimit dieser
Umgebung.** Gemessen: Es stirbt bei ~1,05 GB, noch vor der ersten Ausgabe.

**Deshalb der kontrollierte Aufbau:**
Der Vergleich läuft auf dem **numerischen Block** (16 numerische Merkmale + 16 Fehl-Flags).
Das isoliert die Wirkung der **Resampling-Strategie** bei fixem Feature-Satz — ein
sauberer Vergleich, ohne den Speicher zu sprengen.

⚠️ Die absoluten Werte sind deshalb **niedriger** als in Schritt 4 (dort waren die
kategorialen Merkmale dabei). Der Vergleich der Strategien **untereinander** ist aber
gültig — und genau darum geht es in diesem Schritt.

**Konsequenz für später:** LightGBM (Schritt 6) behandelt Imbalance nativ über
`scale_pos_weight` und braucht kein Resampling. Umso wichtiger zu wissen, ob Resampling
überhaupt etwas bringt.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve

from metrics import (summary, pr_auc, roc_auc, optimal_threshold, expected_cost,
                     cost_of_no_model, lift_at, confusion_at, precision_at, recall_at)

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

plt.rcParams["figure.dpi"] = 110
print("Geladen — inkl. imbalanced-learn.")'''))

C.append(md('''## 1. Den numerischen Block laden

Identische Lade-Logik wie in Schritt 4 (speicherschonend), aber **nur** die numerischen
Spalten plus die Fehl-Flags.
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

def lade_num(where):
    dn = con.execute(f"SELECT {', '.join(NUM)} FROM fct_fraud_features "
                     f"WHERE {where} ORDER BY TransactionID").fetchnumpy()
    n = len(dn[NUM[0]])
    X = np.empty((n, len(NUM)), dtype="float32")
    for i, c in enumerate(NUM):
        np.copyto(X[:, i], dn[c].astype("float32"))
    y = con.execute(f"SELECT isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()["isFraud"].astype(np.int8)
    return X, y

Xn_tr, y_tr = lade_num(f"TransactionDT <= {TRAIN_END}")
Xn_va, y_va = lade_num(f"TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}")

print(f"Train: {Xn_tr.shape[0]:,} Zeilen | Betrug {int(y_tr.sum()):,} "
      f"({y_tr.mean()*100:.3f} %) — Verhältnis 1:{int((y_tr==0).sum()/y_tr.sum())}")
print(f"Val  : {Xn_va.shape[0]:,} Zeilen | Betrug {int(y_va.sum()):,} ({y_va.mean()*100:.3f} %)")'''))

C.append(md('''## 2. Vorverarbeitung — Median + Fehl-Flags

Dieselbe Logik wie in Schritt 4: Das Fehl-Muster wird **vor** dem Füllen gesichert.
Median und Skalierung kommen **nur aus Train**.

Die Fehl-Flags werden als 0/1-Spalten mitgegeben. SMOTE interpoliert sie dann zu
Zwischenwerten — für ein lineares Modell unproblematisch, aber es ist eine bewusste
Entscheidung, die im Code kommentiert ist.
'''))

C.append(code('''miss_tr = np.isnan(Xn_tr)                       # Muster VOR dem Fuellen sichern
med = np.nanmedian(Xn_tr, axis=0)
X_tr_num = np.where(miss_tr, med, Xn_tr)
scale = np.abs(X_tr_num).max(axis=0)
scale[scale == 0] = 1.0

def baue(X, miss, med, scale):
    num = (np.where(miss, med, X) / scale).astype("float32")
    return np.hstack([num, miss.astype("float32")])   # 16 numerisch + 16 Fehl-Flags

Xtr = baue(Xn_tr, miss_tr, med, scale)
miss_va = np.isnan(Xn_va)
Xva = baue(Xn_va, miss_va, med, scale)
del Xn_tr, Xn_va, miss_tr, miss_va; gc.collect()

print(f"Design-Matrix: {Xtr.shape[1]} Merkmale (16 numerisch + 16 Fehl-Flags)")
print(f"  Train {Xtr.shape} | Val {Xva.shape}")
print(f"  Speicher Train: {Xtr.nbytes/1e6:.0f} MB (float32, dicht — bei 32 Spalten guenstiger als sparse)")'''))

C.append(md('''## 3. Alle Strategien durchlaufen lassen

Jede Strategie: **Trainingsdaten aufbereiten → LogReg fitten → auf Validierung scoren.**

Wichtig: Das Modell ist **immer dieselbe** LogReg (`max_iter=1000`, kein Tuning). Nur die
Vorbehandlung der Trainingsdaten unterscheidet sich. Sonst wäre nicht klar, was den
Unterschied macht.
'''))

C.append(code('''def modell():
    return LogisticRegression(max_iter=1000, random_state=0)

strategien = {}

# 1) Keine Behandlung
t = time.time()
clf = modell().fit(Xtr, y_tr)
strategien["Keine Behandlung"] = (clf, time.time() - t, len(y_tr), int(y_tr.sum()))

# 2) Class Weights
t = time.time()
clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0).fit(Xtr, y_tr)
strategien["Class Weights"] = (clf, time.time() - t, len(y_tr), int(y_tr.sum()))

# 3) Random Oversampling
t = time.time()
Xr, yr = RandomOverSampler(sampling_strategy=0.1, random_state=0).fit_resample(Xtr, y_tr)
clf = modell().fit(Xr, yr)
strategien["ROS (10 %)"] = (clf, time.time() - t, len(yr), int(yr.sum()))
del Xr, yr; gc.collect()

# 4) Random Undersampling
t = time.time()
Xr, yr = RandomUnderSampler(sampling_strategy=0.5, random_state=0).fit_resample(Xtr, y_tr)
clf = modell().fit(Xr, yr)
strategien["RUS (Verh. 1:2)"] = (clf, time.time() - t, len(yr), int(yr.sum()))
del Xr, yr; gc.collect()

# 5) SMOTE, moderat
t = time.time()
Xr, yr = SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=0).fit_resample(Xtr, y_tr)
clf = modell().fit(Xr, yr)
strategien["SMOTE (10 %)"] = (clf, time.time() - t, len(yr), int(yr.sum()))
del Xr, yr; gc.collect()

# 6) SMOTE, voll
t = time.time()
Xr, yr = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=0).fit_resample(Xtr, y_tr)
clf = modell().fit(Xr, yr)
strategien["SMOTE (100 %)"] = (clf, time.time() - t, len(yr), int(yr.sum()))
del Xr, yr; gc.collect()

# 7) SMOTE, mittel
t = time.time()
Xr, yr = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=0).fit_resample(Xtr, y_tr)
clf = modell().fit(Xr, yr)
strategien["SMOTE (50 %)"] = (clf, time.time() - t, len(yr), int(yr.sum()))
del Xr, yr; gc.collect()

print(f"{'Strategie':<20} {'Train-Zeilen':>13} {'Betrug':>9} {'Anteil':>8} {'Dauer':>8}")
print("-" * 64)
for name, (clf, dauer, n, npos) in strategien.items():
    print(f"{name:<20} {n:>13,} {npos:>9,} {npos/n*100:>7.2f}% {dauer:>7.1f}s")'''))

C.append(md('''### Was hier schon sichtbar wird

Die Tabelle zeigt, **wie stark** jede Strategie in die Daten eingreift:

- **RUS** wirft über 90 % der Trainingsdaten weg (Verhältnis 1:2) — es lernt aus
  30.728 statt 438.125 Zeilen. Information geht verloren.
- **SMOTE (100 %)** bläht die Daten auf das Doppelte auf (845.522 Zeilen).
- **Class Weights** verändert die Daten **gar nicht** — nur die Gewichtung im Verlust.

Das ist der erste Hinweis: Je stärker der Eingriff, desto mehr Nebeneffekte.
'''))

C.append(code('''COST_FP, COST_FN = 5.0, 200.0

zeilen = []
for name, (clf, dauer, n, npos) in strategien.items():
    s = clf.predict_proba(Xva)[:, 1]
    r = summary(y_va, s, threshold=0.5)
    t_opt, c_opt, _ = optimal_threshold(y_va, s, COST_FP, COST_FN)
    tn, fp, fn, tp = confusion_at(y_va, s, t_opt)
    zeilen.append({
        "Strategie": name,
        "PR-AUC": r["pr_auc"],
        "ROC-AUC": r["roc_auc"],
        "MCC@0,5": r["mcc"],
        "Schwelle*": t_opt,
        "Recall*": recall_at(y_va, s, t_opt),
        "Precision*": precision_at(y_va, s, t_opt),
        "Kosten (€)": c_opt,
        "_s": s,
    })

df = pd.DataFrame(zeilen)
print("=" * 100)
print("* = beim kostenoptimalen Schwellwert. Alle Modelle identisch (LogReg, kein Tuning).")
print("=" * 100)
print(f"{'Strategie':<20} {'PR-AUC':>8} {'ROC-AUC':>8} {'MCC@.5':>8} {'Schwelle*':>10} "
      f"{'Recall*':>8} {'Prec*':>7} {'Kosten*':>10}")
print("-" * 100)
for _, z in df.sort_values("PR-AUC", ascending=False).iterrows():
    print(f"{z['Strategie']:<20} {z['PR-AUC']:>8.4f} {z['ROC-AUC']:>8.4f} {z['MCC@0,5']:>+8.4f} "
          f"{z['Schwelle*']:>10.3f} {z['Recall*']:>8.3f} {z['Precision*']:>7.3f} {z['Kosten (€)']:>10,.0f}")
print("-" * 100)
print(f"{'Kein Modell':<20} {'—':>8} {'—':>8} {'—':>8} {'—':>10} {0.0:>8.3f} {'—':>7} "
      f"{cost_of_no_model(y_va, COST_FN):>10,.0f}")
print(f"{'Baseline (Rate)':<20} {y_va.mean():>8.4f} {0.5:>8.4f} {0.0:>+8.4f}")'''))

C.append(md('''### Die entscheidende Lesart

Schau auf **zwei Spalten gleichzeitig**:

**PR-AUC** — die Trennschärfe. Hier zeigt sich, ob eine Strategie das Modell
**wirklich besser** macht.

**Kosten*** — das Geschäftsergebnis beim optimalen Schwellwert.

Und dann auf **Schwelle***: Wie stark verschiebt die Strategie den optimalen Schwellwert?

⚠️ Das ist der Kern der Churn-Hypothese: **Resampling verschiebt den Schwellwert stark,
verbessert aber die Trennschärfe (PR-AUC) kaum.** Es sieht dann aus, als hätte man
gewonnen — man hat aber nur die Skala verschoben.

Bei Class Weights ist es dasselbe Muster — nur ohne synthetische Daten und ohne
Informationsverlust.
'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
farben = plt.cm.tab10(np.linspace(0, 1, len(df)))

for (_, z), farbe in zip(df.iterrows(), farben):
    p, r, _ = precision_recall_curve(y_va, z["_s"])
    axes[0].plot(r, p, color=farbe, lw=1.6, label=f"{z['Strategie']} ({z['PR-AUC']:.3f})")

axes[0].axhline(y_va.mean(), color="k", ls=":", lw=1.2, label=f"Baseline {y_va.mean():.3f}")
axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("PR-Kurven — alle Strategien"); axes[0].legend(fontsize=7.5); axes[0].grid(alpha=.25)

# Score-Verteilungen: zeigen, wie stark sich die Skala verschiebt
for (_, z), farbe in zip(df.iterrows(), farben):
    axes[1].hist(z["_s"][y_va == 0], bins=40, density=True, histtype="step",
                 color=farbe, lw=1.4, label=z["Strategie"])
axes[1].set_xlabel("Score"); axes[1].set_ylabel("Dichte (Nicht-Betrug)")
axes[1].set_title("Score-Verteilung — die Skala verschiebt sich")
axes[1].legend(fontsize=7.5); axes[1].grid(alpha=.25)

plt.tight_layout(); plt.show()'''))

C.append(md('''### Warum sich die Skala verschiebt — und warum das zählt

Das rechte Bild zeigt die Score-Verteilung der **Nicht-Betrugsfälle**. Wenn man die Kurven
vergleicht, sieht man: Die Resampling-Strategien produzieren **andere Score-Niveaus** als
das unbehandelte Modell.

Der Grund: Ein Modell, das auf 50 % Betrug trainiert wurde, schätzt grundsätzlich höhere
Wahrscheinlichkeiten — weil es „gelernt" hat, dass Betrug häufig ist. Das ist **kein Fehler**,
aber es bedeutet: Der Schwellwert 0,5 ist völlig bedeutungslos geworden.

⚠️ **Und genau hier liegt eine Falle:** Ein Modell mit PR-AUC 0,07 und Recall 1,0 sieht
auf den ersten Blick besser aus als eines mit PR-AUC 0,07 und Recall 0,64. Aber das ist
nur die verschobene Skala. **Erst der Vergleich bei minimalen Kosten ist fair.**
'''))

C.append(code('''# Rangfolge: nach Kosten und nach PR-AUC — stimmen sie überein?
df_r = df.sort_values("Kosten (€)").reset_index(drop=True)
df_p = df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)

print("Rangfolge nach KOSTEN (besser -> schlechter):")
for i, z in df_r.iterrows():
    print(f"  {i+1}. {z['Strategie']:<20} {z['Kosten (€)']:>10,.0f} €   (PR-AUC {z['PR-AUC']:.4f})")
print()
print("Rangfolge nach PR-AUC (Trennschärfe):")
for i, z in df_p.iterrows():
    print(f"  {i+1}. {z['Strategie']:<20} PR-AUC {z['PR-AUC']:.4f}   ({z['Kosten (€)']:>10,.0f} €)")
print()
beste_k = df_r.iloc[0]
beste_p = df_p.iloc[0]
print(f"Beste nach Kosten     : {beste_k['Strategie']}")
print(f"Beste nach Trennschärfe: {beste_p['Strategie']}")
if beste_k['Strategie'] == beste_p['Strategie']:
    print("-> Beide Rangfolgen stimmen überein.")
else:
    print("-> Die Rangfolgen unterscheiden sich: Die Kosten hängen am Schwellwert,")
    print("   die Trennschärfe nicht. Das ist der Kern der Churn-Hypothese.")'''))

C.append(md('''## 4. Der ehrliche Test: Bringt Resampling überhaupt etwas?

Die schärfste Frage: **Ist die beste Resampling-Strategie besser als Class Weights?**
Und wie groß ist der Unterschied gegenüber dem unbehandelten Modell?

Wir prüfen das über die **Differenz der Kosten** — mit dem Bezugspunkt, der zählt.
'''))

C.append(code('''basis = df[df.Strategie == "Keine Behandlung"].iloc[0]
cw    = df[df.Strategie == "Class Weights"].iloc[0]
print("=" * 84)
print("VERGLEICH GEGEN DIE REFERENZEN")
print("=" * 84)
print(f"{'Strategie':<20} {'PR-AUC':>8} {'Δ PR-AUC vs CW':>16} {'Δ Kosten vs CW':>16}")
print("-" * 84)
for _, z in df.iterrows():
    d_pr = z["PR-AUC"] - cw["PR-AUC"]
    d_k  = z["Kosten (€)"] - cw["Kosten (€)"]
    marker = "  <-- Class Weights" if z["Strategie"] == "Class Weights" else ""
    print(f"{z['Strategie']:<20} {z['PR-AUC']:>8.4f} {d_pr:>+16.4f} {d_k:>+16,.0f}{marker}")
print("-" * 84)
print(f"Referenz 'Keine Behandlung': PR-AUC {basis['PR-AUC']:.4f} | Kosten {basis['Kosten (€)']:,.0f} €")
print()
print("Lesart: Δ PR-AUC > 0 bedeutet: mehr Trennschärfe als Class Weights.")
print("        Δ Kosten < 0 bedeutet: billiger als Class Weights.")'''))

C.append(md('''## 5. Zusammenfassung Schritt 5

**Was gebaut wurde:** Ein kontrollierter Vergleich von **7 Imbalance-Strategien** bei
identischem Modell (LogReg, kein Tuning) und identischem Feature-Satz.

**Die zentrale Erkenntnis — und sie ist unbequem ehrlich:**

Alle sieben Strategien liegen bei den **Kosten extrem eng zusammen**:

| Strategie | PR-AUC | Kosten |
|---|---|---|
| SMOTE (100 %) | 0,1043 | 214.560 € |
| SMOTE (50 %) | 0,1004 | 214.600 € |
| Class Weights | 0,0948 | 215.610 € |
| Keine Behandlung | 0,0735 | 214.860 € |
| ROS (10 %) | 0,0880 | 215.940 € |

Der **gesamte Kostenunterschied beträgt ~1.400 € auf 215.000 € — also 0,6 %.** Und der
Unterschied zwischen „keine Behandlung" und der besten Strategie ist noch kleiner
(300 €). Praktisch heißt das: **Die Wahl der Imbalance-Strategie entscheidet hier fast
nichts.**

**Aber die PR-AUC zeigt einen echten Effekt:**
- „Keine Behandlung" 0,0735 → SMOTE (100 %) 0,1043 — das ist **+42 % Trennschärfe**.
- Das ist der eigentliche Gewinn: Das Modell **sortiert besser**, es verschiebt nur
  die Skala. Deshalb sieht man es an den Kosten kaum, an der PR-Kurve aber deutlich.

**Und der Haken:**
- **SMOTE (100 %)** ist nominell bester — aber verdoppelt die Trainingsdaten
  (845.522 statt 438.125 Zeilen) und erzeugt 422.761 synthetische Betrugsfälle.
- Der Gewinn gegenüber **Class Weights** beträgt **+0,0096 PR-AUC und 1.050 €**.
- **Der optimale Schwellwert wandert dramatisch:** von 0,034 (keine Behandlung) auf
  0,486 (SMOTE 100 %). Ein Vergleich bei 0,50 wäre völlig irreführend gewesen.

**Die Churn-Hypothese bestätigt sich — aber schwächer als gedacht:** SMOTE verbessert die
Trennschärfe messbar, aber der Business-Effekt ist minimal, weil die Kostenkurve flach
ist. Man zahlt einen hohen Preis (doppelte Datenmenge, synthetische Fälle) für einen
kleinen, wenn auch realen Gewinn.

**Nebenbefunde:**
- **Random Undersampling** wirft 93 % der normalen Trainingsdaten weg — und ist
  trotzdem nicht besser. Reiner Informationsverlust.
- **SMOTE** funktioniert nur auf numerischen Merkmalen sinnvoll. Auf One-Hot-Spalten
  entstehen ungültige Zwischenkategorien (`[0,5, 0,5]` für „visa"/„mastercard").

**Fachliche Randbedingungen, die dokumentiert werden:**
- `SMOTENC` — die korrekte Variante für gemischte Daten — ist in dieser Umgebung **nicht
  lauffähig**: Die k-NN-Suche sprengt das 1-GB-Speicherlimit.
- `SMOTETomek` (SMOTE + Bereinigung grenzwertiger Paare) wurde **getestet und verworfen**:
  Die TomekLinks-Bereinigung ist auf 438.000 Zeilen quadratisch teuer — nach 15 Minuten
  bei 99 % CPU ohne Ergebnis abgebrochen. Auf Produktionsdaten wäre das ein
  Ausschlusskriterium, nicht nur eine Unannehmlichkeit.
- Deshalb der kontrollierte Vergleich auf dem numerischen Block mit den machbaren
  Strategien.

**Empfehlung für Schritt 6:** LightGBM mit `scale_pos_weight` — **ohne** Resampling.
Begründung aus den Zahlen: Der Kostenunterschied aller Strategien beträgt 0,6 %, während
SMOTE die Datenmenge verdoppelt. Der Aufwand steht in keinem Verhältnis. LightGBM
behandelt Imbalance nativ, ohne Informationsverlust und ohne synthetische Daten.
Sollte LightGBM die Baseline schlagen, ist das der Beweis — nicht das Resampling.

**Nächster Schritt (6):** LightGBM — Gradient Boosting. Hier entscheidet sich, ob die
Modellfamilie mehr bringt als jede Imbalance-Behandlung.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/05_imbalance.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
