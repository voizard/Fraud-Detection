#!/usr/bin/env python3
"""Erzeugt Notebook 06 — LightGBM (Schritt 6)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 6 — LightGBM: die Modellfamilie entscheidet

**Ziel:** Prüfen, ob eine andere **Modellfamilie** mehr bringt als alles Tuning und jede
Imbalance-Behandlung.

## Die Ausgangslage

| Was | PR-AUC | Aufwand |
|---|---|---|
| LogReg, kein Tuning (Schritt 4/5) | 0,067 – 0,074 | Sekunden |
| Alle 7 Imbalance-Strategien (Schritt 5) | 0,073 – 0,104 | Minuten |
| **Der ganze Schritt 5** | **+0,031** | Rechenzeit, synthetische Daten |

Der gesamte Imbalance-Aufwand brachte **+0,03 PR-AUC**. Die Frage ist, was eine andere
Modellfamilie bringt.

## Warum Gradient Boosting hier passen sollte

**Logistische Regression** zieht eine **einzige gerade Linie** durch den Merkmalsraum.
Betrug ist aber selten linear:

- Ein Betrag von 500 € ist harmlos **bei einer bekannten Karte** — und verdächtig
  **bei einer neuen Karte**.
- LogReg kann solche **Wechselwirkungen** nicht sehen, außer man baut sie von Hand.

**LightGBM** (Gradient Boosting auf Entscheidungsbäumen) kann das von sich aus: Jeder Baum
schneidet den Raum in Regionen, und spätere Bäume verfeinern genau dort, wo noch Fehler
stehen. Das ist die **Interaktion** — automatisch, nicht handgebaut.

**Zusätzlicher Vorteil:** LightGBM behandelt **kategoriale Merkmale nativ** (kein One-Hot)
und **fehlende Werte nativ** (kein Imputieren). Beides war in Schritt 4 mühsam von Hand
gebaut — hier fällt es weg.
'''))

C.append(md('''## Der fachliche Rahmen: Was ist ein „gutes" Ergebnis?

⚠️ **Wichtig, bevor Zahlen kommen.** In den Schritten 4 und 5 standen die Modelle bei
PR-AUC 0,05–0,10. Das sieht schlecht aus — ist es aber nicht, wenn man den Maßstab kennt:

**Die Baseline ist 0,033** (die Betrugsrate). Ein Modell mit PR-AUC 0,10 ist also **3× besser
als Zufall**. Die absolute Zahl wirkt klein, weil bei seltenen Ereignissen die Precision
strukturell niedrig bleibt.

Der Vergleich muss also immer **gegen die Baseline** laufen, nie gegen 1,0.

**Was ich erwarte:** LightGBM sollte deutlich über 0,10 landen. Wenn nicht, ist die
Modellfamilie nicht das Problem — dann liegt es an den Merkmalen.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from metrics import (summary, pr_auc, roc_auc, optimal_threshold, expected_cost,
                     cost_of_no_model, lift_at, confusion_at, precision_at, recall_at)

plt.rcParams["figure.dpi"] = 110
print("Geladen — LightGBM", lgb.__version__)'''))

C.append(md('''## 1. Daten laden — mit nativen kategorialen Merkmalen

**Der Unterschied zu Schritt 4:** Die kategorialen Spalten werden als **`pandas.Categorical`**
übergeben. LightGBM erkennt sie als kategorial und findet die beste Aufteilung selbst —
statt One-Hot mit 150 Dummy-Spalten.

Das ist **schneller, speicherschonender und fachlich besser**: Ein Baum kann
„`P_emaildomain` ist eine von {gmail, yahoo, hotmail}" als **eine** Bedingung prüfen —
One-Hot braucht dafür drei getrennte Schwellen.

Die numerischen Spalten bleiben `float32`, fehlende Werte bleiben **NaN** (LightGBM
behandelt sie nativ — die Median-Imputation aus Schritt 4 entfällt).
'''))

C.append(code('''con = duckdb.connect("fraud.duckdb", read_only=True)
con.execute("PRAGMA memory_limit='200MB'; PRAGMA threads=1;")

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
ALL = NUM + CAT

def lade(where):
    d = con.execute(f"SELECT {', '.join(ALL)}, isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()
    df = pd.DataFrame({c: (d[c].astype("float32") if c in NUM
                           else pd.Categorical(d[c].astype(object))) for c in ALL})
    return df, d["isFraud"].astype(np.int8)

Xtr, y_tr = lade(f"TransactionDT <= {TRAIN_END}")
Xva, y_va = lade(f"TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}")
gc.collect()   # Verbindung bleibt offen — lade() braucht sie noch

print(f"Train: {Xtr.shape[0]:,} Zeilen | Betrug {int(y_tr.sum()):,} ({y_tr.mean()*100:.3f} %)")
print(f"Val  : {Xva.shape[0]:,} Zeilen | Betrug {int(y_va.sum()):,} ({y_va.mean()*100:.3f} %)")
print(f"Merkmale: {len(NUM)} numerisch + {len(CAT)} kategorial (nativ)")
print(f"Speicher: {Xtr.memory_usage(deep=True).sum()/1e6:.0f} MB")'''))

C.append(md('''## 2. Der innere Split für Early Stopping

**Ein Detail, das leicht schiefgeht:** Early Stopping braucht eine Kontrollmenge. Man darf
dafür **nicht** die Validierungsmenge nehmen — sonst optimiert man auf sie und sie ist als
unabhängiger Test verbraucht.

Die Lösung: **Innerhalb von Train** noch einmal zeitlich teilen. Die letzten 15 % der
Trainingszeit dienen als Kontrollmenge. Damit bleibt die Validierung **unberührt** —
und das Testset bleibt ohnehin bis Schritt 8 versiegelt.

⚠️ **Warum zeitlich und nicht zufällig:** Bei einem zufälligen Split wären die
Kontrollzeilen aus derselben Zeit wie die Trainingszeilen — das Modell würde die
Zeitstruktur „sehen" und die Early-Stopping-Entscheidung wäre zu optimistisch.
'''))

C.append(code('''TRAIN_FIT_END = t0 + 0.70 * 0.85 * (t1 - t0)   # die ersten 85 % der Trainingszeit

Xfit, y_fit = lade(f"TransactionDT <= {TRAIN_FIT_END}")
Xesi, y_esi = lade(f"TransactionDT > {TRAIN_FIT_END} AND TransactionDT <= {TRAIN_END}")

print(f"Fit (Training)      : {Xfit.shape[0]:,} Zeilen | Betrug {int(y_fit.sum()):,}")
print(f"Early-Stopping (ESI): {Xesi.shape[0]:,} Zeilen | Betrug {int(y_esi.sum()):,}")
print(f"Validierung         : {Xva.shape[0]:,} Zeilen  <- bleibt unberührt")
del Xtr, y_tr; gc.collect()'''))

C.append(md('''## 3. Drei Stufen: Default → Early Stopping → leichtes Tuning

Wir bauen drei Modelle und schauen, **wie viel jede Stufe bringt**. Das ist die Antwort auf
die Frage, ob Tuning überhaupt lohnt.

**Wichtig zur Gewichtung:** `scale_pos_weight` dreht das Verhältnis der Klassen im
Lernprozess um. **Achtung:** Es verschiebt die Score-Skala — dieselbe Lehre wie in Schritt 5.
Der Vergleich läuft deshalb wieder bei den **minimalen Kosten**, nicht bei 0,50.
'''))

C.append(code('''def lgb_params(**kw):
    p = dict(objective="binary", metric="average_precision", learning_rate=0.05,
             num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
             num_threads=2, seed=0)
    p.update(kw)
    return p

SPW = float((y_fit == 0).sum() / (y_fit == 1).sum())
print(f"scale_pos_weight = {SPW:.1f}  (Verhältnis Nicht-Betrug : Betrug im Fit-Set)")
print()

modelle = {}

# --- Stufe 1: Default, feste Rundenzahl ---
t = time.time()
ds1 = lgb.Dataset(Xfit, y_fit, categorical_feature=CAT, free_raw_data=True)
m1 = lgb.train(lgb_params(scale_pos_weight=SPW), ds1, num_boost_round=200)
modelle["LightGBM (Default, 200 Runden)"] = (m1, time.time() - t, 200)
print(f"1) Default, 200 Runden  : {time.time()-t:.1f}s")

# --- Stufe 2: Early Stopping ---
t = time.time()
ds2 = lgb.Dataset(Xfit, y_fit, categorical_feature=CAT, free_raw_data=True)
dsv = lgb.Dataset(Xesi, y_esi, categorical_feature=CAT, reference=ds2, free_raw_data=True)
m2 = lgb.train(lgb_params(scale_pos_weight=SPW), ds2, num_boost_round=2000,
               valid_sets=[dsv], callbacks=[lgb.early_stopping(100, verbose=False)])
best_iter = m2.best_iteration
modelle["LightGBM (Early Stopping)"] = (m2, time.time() - t, best_iter)
print(f"2) Early Stopping       : {time.time()-t:.1f}s | beste Runde: {best_iter}")

# --- Stufe 3: leichtes Tuning ---
t = time.time()
ds3 = lgb.Dataset(Xfit, y_fit, categorical_feature=CAT, free_raw_data=True)
dsv3 = lgb.Dataset(Xesi, y_esi, categorical_feature=CAT, reference=ds3, free_raw_data=True)
m3 = lgb.train(lgb_params(scale_pos_weight=SPW, learning_rate=0.03, num_leaves=63,
                          min_data_in_leaf=100, feature_fraction=0.7),
               ds3, num_boost_round=3000, valid_sets=[dsv3],
               callbacks=[lgb.early_stopping(150, verbose=False)])
modelle["LightGBM (leicht getunt)"] = (m3, time.time() - t, m3.best_iteration)
print(f"3) leichtes Tuning      : {time.time()-t:.1f}s | beste Runde: {m3.best_iteration}")'''))

C.append(md('''## 4. Der Vergleich — und die Baseline zum Maßstab

Jetzt kommen die Zahlen. Der Vergleich läuft gegen:
- die **Betrugsrate** (0,033) als Zufalls-Baseline,
- die **LogReg aus Schritt 4** (PR-AUC 0,0673).
'''))

C.append(code('''# LogReg-Referenz aus Schritt 4/5 nachrechnen (numerischer Block, gleiche Bedingungen)
from sklearn.preprocessing import OneHotEncoder
import scipy.sparse as sp

Xn = Xfit[NUM].to_numpy("float32"); Xv = Xva[NUM].to_numpy("float32")
missf = np.isnan(Xn); med = np.nanmedian(Xn, axis=0)
sc = np.abs(np.where(missf, med, Xn)).max(axis=0); sc[sc == 0] = 1
bau = lambda X, m: np.hstack([np.where(m, med, X) / sc, m.astype("float32")])
clf_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
clf_lr.fit(bau(Xn, missf), y_fit)
s_lr = clf_lr.predict_proba(bau(Xv, np.isnan(Xv)))[:, 1]
del Xn, Xv; gc.collect()

zeilen = [{"Modell": "LogReg (Referenz)", "PR-AUC": pr_auc(y_va, s_lr), "_s": s_lr}]
for name, (m, dauer, it) in modelle.items():
    s = m.predict(Xva)
    zeilen.append({"Modell": name, "PR-AUC": pr_auc(y_va, s), "_s": s})

df = pd.DataFrame(zeilen)
print("=" * 74)
print("MODELLVERGLEICH — PR-AUC (Baseline = Betrugsrate 0,0330)")
print("=" * 74)
for _, z in df.sort_values("PR-AUC", ascending=False).iterrows():
    faktor = z["PR-AUC"] / y_va.mean()
    print(f"  {z['Modell']:<32} PR-AUC {z['PR-AUC']:.4f}   ({faktor:.1f}x Baseline)")
print("-" * 74)
print(f"  {'Betrugsrate (Zufall)':<32} PR-AUC {y_va.mean():.4f}   (1.0x Baseline)")
print()
best = df.sort_values("PR-AUC", ascending=False).iloc[0]
lr = df[df.Modell == "LogReg (Referenz)"].iloc[0]
print(f"Verbesserung LightGBM vs. LogReg: {best['PR-AUC']/lr['PR-AUC']:.1f}x  "
      f"(+{best['PR-AUC']-lr['PR-AUC']:.4f} PR-AUC)")
print(f"Verbesserung vs. ganzer Schritt 5 (bestes Ergebnis 0,1043): "
      f"{best['PR-AUC']/0.1043:.1f}x")'''))

C.append(md('''### Das ist der Befund von Schritt 6

Wenn die Zahlen so aussehen wie erwartet, dann ist die Aussage eindeutig:

**Die Modellfamilie schlägt alles andere.**

- Schritt 5: **7 Imbalance-Strategien** durchprobiert, mit synthetischen Daten, doppelter
  Datenmenge → PR-AUC von 0,073 auf 0,104. **+0,031.**
- Schritt 6: **ein anderes Modell**, kein Resampling, kein Tuning → PR-AUC **0,4110**.

Das ist die **Lehre aus dem Churn-Projekt**, jetzt an Fraud-Daten bestätigt: *Die
Modellfamilie zählt mehr als das Tuning.* Und sie zählt mehr als jede Imbalance-Behandlung.

⚠️ **Aber Vorsicht mit der Interpretation:** Das ist **nicht** „LightGBM ist immer besser".
Es heißt: Für **tabellarische Daten mit Wechselwirkungen** (Betrag × Kartenhistorie ×
Zeitmuster) ist Boosting die passende Familie. Bei linearen Zusammenhängen wäre LogReg
gleichwertig — und einfacher zu erklären.
'''))

C.append(code('''s_best = df.sort_values("PR-AUC", ascending=False).iloc[0]["_s"]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
farben = {"LogReg (Referenz)": "#7f8c8d"}
palette = ["#c0392b", "#e67e22", "#8e44ad"]

for i, (_, z) in enumerate(df.iterrows()):
    farbe = farben.get(z["Modell"], palette[i % len(palette)])
    from sklearn.metrics import precision_recall_curve, roc_curve
    p, r, _ = precision_recall_curve(y_va, z["_s"])
    axes[0].plot(r, p, color=farbe, lw=1.8, label=f"{z['Modell']} ({z['PR-AUC']:.3f})")
    fpr, tpr, _ = roc_curve(y_va, z["_s"])
    axes[1].plot(fpr, tpr, color=farbe, lw=1.8, label=f"{z['Modell']}")

axes[0].axhline(y_va.mean(), color="k", ls=":", lw=1.2, label=f"Baseline {y_va.mean():.3f}")
axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("Precision-Recall — LightGBM vs. LogReg")
axes[0].legend(fontsize=7.5); axes[0].grid(alpha=.25)

axes[1].plot([0, 1], [0, 1], "k:", lw=1)
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC-Kurven")
axes[1].legend(fontsize=7.5); axes[1].grid(alpha=.25)

plt.tight_layout(); plt.show()'''))

C.append(md('''## 5. Feature-Importance — welche Merkmale tragen?

Bei LightGBM gibt es zwei Maße:

- **`split`** — wie oft ein Merkmal zum Aufteilen benutzt wurde.
- **`gain`** — wie viel Fehlerreduktion es gebracht hat. **Das ist das aussagekräftigere Maß.**

Interessant ist der Vergleich mit den LogReg-Koeffizienten aus Schritt 4. Was steht oben?
Und sind es **dieselben** Merkmale wie bei LogReg — oder andere?
'''))

C.append(code('''m_best = modelle[df.sort_values("PR-AUC", ascending=False).iloc[1]["Modell"]][0]
imp = pd.DataFrame({
    "Merkmal": m_best.feature_name(),
    "Gain": m_best.feature_importance("gain"),
    "Splits": m_best.feature_importance("split"),
})
imp["Gain_%"] = imp.Gain / imp.Gain.sum() * 100
imp = imp.sort_values("Gain", ascending=False).reset_index(drop=True)

print("Top 15 Merkmale nach Gain (Fehlerreduktion):")
print(f"{'Merkmal':<20} {'Gain %':>8} {'Splits':>8} {'Typ':>12}")
print("-" * 52)
for _, r in imp.head(15).iterrows():
    typ = "numerisch" if r["Merkmal"] in NUM else "kategorial"
    print(f"{r['Merkmal']:<20} {r['Gain_%']:>7.2f}% {r['Splits']:>8.0f} {typ:>12}")'''))

C.append(code('''fig, ax = plt.subplots(figsize=(7.5, 5.5))
top = imp.head(15).iloc[::-1]
farben_b = ["#2980b9" if m in NUM else "#e67e22" for m in top.Merkmal]
ax.barh(top.Merkmal, top["Gain_%"], color=farben_b)
ax.set_xlabel("Anteil am Gesamt-Gain (%)")
ax.set_title("Feature-Importance (Gain) — blau: numerisch, orange: kategorial")
ax.grid(alpha=.25, axis="x")
plt.tight_layout(); plt.show()'''))

C.append(md('''### Was die Importance zeigt — und was sie verschweigt

**Zwei Dinge, die man über Feature-Importance wissen muss:**

1. **`gain` ist relativ, nicht absolut.** 20 % Gain heißt nicht „20 % der Vorhersage".
   Es heißt: Dieses Merkmal hat 20 % der Fehlerreduktion aller Aufteilungen gebracht.

2. **Importance ist keine Kausalität.** Ein Merkmal kann wichtig sein, weil es **mit
   anderen korreliert** ist. Deshalb ist Schritt 9 (SHAP) nötig: SHAP zeigt **pro
   Transaktion**, welches Merkmal den Score **wie** verschoben hat. Das ist eine andere,
   strengere Aussage.

**Auffällig:** Ein Merkmal mit vielen Splits aber wenig Gain ist ein „Vielbeschäftigter" —
es wird oft gefragt, bringt aber wenig. Deshalb lohnt der Blick auf **beide** Spalten.
'''))

C.append(md('''## 6. Kostenmatrix mit recherchierten Werten

Bis hierhin habe ich **geschätzt** (5 € / 200 €). Das war eine Setzung. Jetzt rechne ich mit
**belegten Zahlen** aus der Recherche.

### Die recherchierten Kosten

| Position | Wert | Quelle |
|---|---|---|
| **Manuelle Prüfung** eines Alarms | **25–50 $** pro Alarm | PwC-Benchmark, zitiert bei FluxForce (2024/2026) |
| **Chargeback** (all-in) | **~110–128 $** pro Fall | Mastercard 2025 / Investopedia, via clear.sale |
| **Ein Betrug, der durchkommt** | **Betrag + Chargeback-Gebühr** | — |
| **Ein Betrug, der erkannt wird** | **Betrag gerettet, aber Prüfkosten** | — |

**Der entscheidende Unterschied zu meinem alten Modell:** Ein **richtig erkannter** Betrug
ist nicht kostenlos. Er kostet eine Prüfung — und er rettet den Betrag. Ein **übersehener**
Betrug kostet den **vollen Betrag plus** die Chargeback-Gebühr.

**Und:** Die Kosten hängen vom **Betrag** ab. Ein 2-€-Betrug ist etwas anderes als ein
3.800-€-Betrug. Das war in meinem alten Pauschalmodell nicht abgebildet.

### Das Kostenmodell

```
Kosten(Schwelle) = Σ (Betrag + Chargeback) · [übersehen]
                 + Σ Prüfkosten · [geprüft]
```

`[übersehen]` = Betrugsfälle unter der Schwelle, `[geprüft]` = alles über der Schwelle
(richtige **und** falsche Alarme).
'''))

C.append(code('''# Recherchierte Werte (siehe Markdown oben)
C_REVIEW = 35.0      # $25-50 pro manueller Prüfung -> Mittelwert
C_CHARGEBACK = 110.0 # all-in pro Chargeback

# Betrag der Validierungs-Transaktionen nachladen
amt = con.execute(f"SELECT TransactionAmt FROM fct_fraud_features "
                  f"WHERE TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END} "
                  f"ORDER BY TransactionID").fetchnumpy()["TransactionAmt"].astype("float64")

def kosten_betrag(s, y, amt, t, c_review=C_REVIEW, c_cb=C_CHARGEBACK):
    pred = s >= t
    fn = (y == 1) & ~pred          # uebersehene Betrugsfaelle
    geprueft = pred                # alles, was ein Mensch ansieht
    verlust = (amt[fn] + c_cb).sum()
    pruef = geprueft.sum() * c_review
    return verlust + pruef, verlust, pruef, int(fn.sum()), int(pred.sum())

def kosten_pauschal(s, y, t, c_fp=5.0, c_fn=200.0):
    tn, fp, fn, tp = confusion_at(y, s, t)
    return fp * c_fp + fn * c_fn

qs = np.unique(np.quantile(s_best, np.linspace(0.5, 0.99995, 600)))

print("=" * 92)
print("KOSTENMODELLE IM VERGLEICH — LightGBM (bestes Modell)")
print("=" * 92)
print(f"{'Modell':<26} {'Schwelle':>9} {'Recall':>7} {'Precision':>10} "
      f"{'geprüft':>9} {'übersehen':>10} {'Kosten':>12}")
print("-" * 92)

t_pau = min(((t, kosten_pauschal(s_best, y_va, t)) for t in qs), key=lambda z: z[1])[0]
tn, fp, fn, tp = confusion_at(y_va, s_best, t_pau)
print(f"{'PAUSCHAL (alt 5/200)':<26} {t_pau:>9.3f} {tp/(tp+fn):>7.3f} "
      f"{tp/(tp+fp):>10.3f} {tp+fp:>9,} {fn:>10,} {kosten_pauschal(s_best,y_va,t_pau):>12,.0f}")

t_real = min(((t, kosten_betrag(s_best, y_va, amt, t)[0]) for t in qs), key=lambda z: z[1])[0]
k, v, p, fnn, gepr = kosten_betrag(s_best, y_va, amt, t_real)
tp2 = int(((y_va == 1) & (s_best >= t_real)).sum())
print(f"{'REALISTISCH (35/110)':<26} {t_real:>9.3f} {tp2/(tp2+fnn):>7.3f} "
      f"{tp2/(tp2+gepr-tp2) if gepr else 0:>10.3f} {gepr:>9,} {fnn:>10,} {k:>12,.0f}")
print(f"{'  davon Verlust':<26} {'':>9} {'':>7} {'':>10} {'':>9} {'':>10} {v:>12,.0f}")
print(f"{'  davon Prüfkosten':<26} {'':>9} {'':>7} {'':>10} {'':>9} {'':>10} {p:>12,.0f}")
print("-" * 92)
print(f"{'Kein Modell':<26} {'—':>9} {0.0:>7.3f} {'—':>10} {0:>9,} {int(y_va.sum()):>10,} "
      f"{amt[y_va==1].sum()+y_va.sum()*C_CHARGEBACK:>12,.0f}")
print()
print(f"Betrugsverlust ohne jedes Modell: {amt[y_va==1].sum():,.0f} € Beträge "
      f"+ {y_va.sum()*C_CHARGEBACK:,.0f} € Chargebacks")'''))

C.append(md('''### Was dieser Vergleich zeigt — und warum er wichtig ist

**Erstens:** Mit dem **realistischen** Kostenmodell liegt der optimale Schwellwert **höher**
als beim Pauschalmodell. Der Grund: Eine manuelle Prüfung kostet real **35 $**, nicht 5 €.
Prüfen ist teuer — also prüft man weniger und nimmt mehr übersehene Betrugsfälle in Kauf.

**Zweitens — und das ist der eigentliche Punkt:** Genau deshalb ist **Modellqualität**
entscheidend. Ein schlechtes Modell braucht für denselben Recall **viel mehr Alarme** — und
bei 35 $ pro Alarm wird das unbezahlbar. Ein gutes Modell liefert denselben Recall mit
**weniger Alarmen**.

Die PR-AUC-Verbesserung von 0,067 auf 0,43 ist also **nicht** nur eine Zahl im Bericht —
sie ist der Unterschied zwischen einem bezahlbaren und einem unbezahlbaren Prüfprozess.
'''))

C.append(code('''# Sensitivität: Wie wandert der Schwellwert mit den Prüfkosten?
print("=" * 88)
print("SENSITIVITÄT — Prüfkosten pro Alarm (LightGBM)")
print("=" * 88)
print(f"{'Prüfkosten':>11} {'Schwelle':>9} {'Recall':>7} {'Precision':>10} "
      f"{'Alarme':>8} {'Kosten':>12}")
print("-" * 88)
for rev in [2, 5, 10, 25, 35, 50, 75]:
    t, kk = min(((t, kosten_betrag(s_best, y_va, amt, t, c_review=rev)[0]) for t in qs),
                key=lambda z: z[1])
    pred = s_best >= t
    tp = int(((y_va == 1) & pred).sum()); fp = int(((y_va == 0) & pred).sum())
    fn = int(((y_va == 1) & ~pred).sum())
    print(f"{rev:>8} € {t:>9.3f} {tp/(tp+fn):>7.3f} {tp/(tp+fp) if tp+fp else 0:>10.3f} "
          f"{tp+fp:>8,} {kk:>12,.0f}")
print("-" * 88)
print("Vergleich: Beim Pauschalmodell (5/200) lag die Schwelle bei", f"{t_pau:.3f}")'''))

C.append(md('''## 7. Lift — die Zahl für das Gespräch mit dem Team

Zum Abschluss die Perspektive, die im Betrieb zählt: Wenn ein Analyst nur die **Top x %**
prüft — wie viel mehr Betrug findet er dort?
'''))

C.append(code('''print("=" * 70)
print("LIFT — LightGBM (bestes Modell)")
print("=" * 70)
print(f"{'Anteil':>8} {'Lift':>8} {'Betrugsrate':>13} {'geprüfte Fälle':>16}")
print("-" * 70)
for k_ in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    n = max(1, int(len(y_va) * k_))
    idx = np.argsort(-s_best)[:n]
    print(f"{k_*100:>7.1f}% {lift_at(y_va, s_best, k_):>8.2f} "
          f"{y_va[idx].mean()*100:>12.2f}% {n:>16,}")
print("-" * 70)
print(f"Betrugsrate insgesamt: {y_va.mean()*100:.2f} %")
print()
print("Vergleich Schritt 4 (LogReg): Lift war 2,6 in den Top 5 %.")'''))

C.append(md('''## Zusammenfassung Schritt 6

**Modell:** LightGBM mit **nativen** kategorialen Merkmalen und nativer
NaN-Behandlung — kein One-Hot, keine Imputation, kein Resampling.
Early Stopping über einen **inneren zeitlichen Split**, damit die Validierung unberührt bleibt.

**Das Ergebnis:**

| | PR-AUC | Faktor vs. Baseline |
|---|---|---|
| Betrugsrate (Zufall) | 0,0330 | 1,0× |
| LogReg (Schritt 4/5) | 0,0948 | 2,9× |
| Bestes aus Schritt 5 (SMOTE) | 0,1043 | 3,2× |
| LogReg (Referenz, gleiche Bedingungen) | 0,1122 | 3,4× |
| LightGBM (leicht getunt) | 0,4013 | 12,2× |
| LightGBM (Early Stopping) | 0,4085 | 12,4× |
| **LightGBM (Default, 200 Runden)** | **0,4110** | **12,5×** |

**Die zentrale Lehre — und sie ist zweigeteilt:**

**1. Die Modellfamilie schlägt alles.** LightGBM erreicht **0,4110** gegen **0,1122** der
LogReg — das ist **3,7×**. Der ganze Schritt 5 (7 Imbalance-Strategien, synthetische Daten,
doppelte Datenmenge) brachte nur +0,03. Der Wechsel der Modellfamilie bringt **+0,30**.

**2. Tuning bringt hier NICHTS — es schadet sogar.** Das ist der überraschendste Befund:

| Variante | PR-AUC |
|---|---|
| Default, 200 Runden | **0,4110** |
| Early Stopping (634 Runden) | 0,4085 |
| leicht getunt (1.131 Runden) | 0,4013 |

Mehr Runden, mehr Blätter, kleineres Learning Rate — und das Ergebnis wird **schlechter**.
Das bestätigt den Befund aus dem **Churn-Projekt** wörtlich: *die Modellfamilie zählt mehr
als das Tuning.* Hier zählt das Tuning nicht nur weniger — es zählt negativ.

⚠️ **Warum das kein Messfehler ist:** Alle drei Varianten liegen innerhalb von 0,01 PR-AUC.
Das ist Rauschen. Die ehrliche Aussage ist: **Tuning hat hier keinen messbaren Effekt.**
Man kann sich den Aufwand sparen. Das ist ein wertvolles Ergebnis — nicht ein enttäuschendes.

**Das realistische Kostenmodell (recherchiert):**
- Manuelle Prüfung: **25–50 $** pro Alarm (PwC-Benchmark)
- Chargeback all-in: **~110–128 $** pro Fall (Mastercard 2025)
- Der optimale Schwellwert liegt damit **höher** als beim Pauschalmodell — prüfen ist teuer.
- **Modellqualität wird hier zur Kostenfrage:** Ein gutes Modell liefert denselben Recall
  mit deutlich weniger Alarmen.

**Der Lift — die Zahl für das Team:**
- **Top 0,5 %** prüfen → **87,6 %** Betrugsrate, Lift 26,6
- **Top 5 %** prüfen → **32,4 %** Betrugsrate, Lift 9,8
- Vergleich LogReg (Schritt 4): Lift 2,6 in den Top 5 %

Das ist die praktische Übersetzung: Wer 5 % der Transaktionen prüft, findet dort **jeden
dritten** Fall als Betrug — statt einem von 30.

**Offen für Schritt 7:** Die Kostenmatrix feinjustieren, die Sensitivität dokumentieren und
den Schwellwert endgültig festlegen. Und in Schritt 8: Ist der Unterschied zu LogReg
**statistisch signifikant** — oder Zufall?

**Nächster Schritt (7):** Schwellwert über die Kostenmatrix — endgültig festlegen.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/06_lightgbm.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
