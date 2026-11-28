#!/usr/bin/env python3
"""Erzeugt Notebook 03 — Metrikgeruest (Schritt 3)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 3 — Das Metrikgerüst

**Ziel:** Bevor das erste Modell trainiert wird, muss klar sein, **wie gemessen wird**.
Wer erst trainiert und dann überlegt, wie er bewertet, optimiert am Ende die falsche Größe.

Dieses Notebook baut ein **wiederverwendbares Modul** (`src/metrics.py`) und
beweist jede Funktion an echten Daten.

## Warum nicht einfach Accuracy?

Bei 3,5 % Betrug ist Accuracy eine Falle. Ein Modell, das **immer „kein Betrug"** sagt:

| | Wert |
|---|---|
| Accuracy | **96,5 %** |
| Betrug gefunden | **0 %** |
| Nutzen | **null** |

Eine Metrik, die ein nutzloses Modell mit 96,5 % belohnt, ist unbrauchbar.
Wir brauchen vier Perspektiven — jede deckt auf, was die andere verschweigt.
'''))

C.append(md('''## Die vier Metriken — und was jede verschweigt

**1. PR-AUC (Precision-Recall)** — die Leitmetrik.
Bei seltenen Ereignissen der richtige Maßstab: Sie belohnt Treffer in der
Minderheitsklasse und lässt sich von der großen Mehrheit nicht „verwässern".
⚠️ Die Baseline ist **nicht 0,5**, sondern die Betrugsrate (~0,035). Ein PR-AUC von
0,10 ist also schon **~3× besser als Zufall** — ein häufiges Missverständnis.

**2. ROC-AUC** — nur zum Vergleich.
Sieht bei Imbalance oft gut aus, auch wenn das Modell praktisch nutzlos ist.
Wir zeigen beide **nebeneinander**, damit der Unterschied sichtbar wird.

**3. MCC (Matthews Correlation Coefficient)** — eine Zahl aus allen vier Feldern.
Wertebereich −1…+1, **0 = Zufall**. Robust gegen Imbalance: Ein Modell, das nur
„kein Betrug" sagt, bekommt hier sauber **0** — nicht 0,965 wie bei Accuracy.

**4. Kostenmatrix** — die einzige Metrik, die das Geschäft abbildet.
Ein übersehener Betrug kostet den Betrag, ein Fehlalarm eine manuelle Prüfung.
Daraus folgt der **optimale Schwellwert** — und der ist **nicht 0,5**.
'''))

C.append(md('''## Setup

Wir importieren das Modul aus `src/`. Wichtig: Die Datei ist eigenständig —
dieselben Funktionen werden in Schritt 4–10 für **jedes** Modell benutzt.
So sind alle Modelle exakt gleich bewertet, ohne Copy-Paste-Drift.
'''))

C.append(code('''import sys, os
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from metrics import (
    pr_auc, roc_auc, pr_baseline, ks_statistic, lift_at,
    confusion_at, mcc_at, precision_at, recall_at,
    expected_cost, optimal_threshold, cost_of_no_model, summary,
)
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams["figure.dpi"] = 110
print("Metrikgerüst geladen.")'''))

C.append(md('''## 1. Der Beweis: Warum Accuracy täuscht

Wir bauen zwei **künstliche** Modelle — beide absichtlich schlecht, aber auf
verschiedene Weise:

- **Modell A „Alles normal"**: sagt für jede Transaktion „kein Betrug".
  Ein klassischer Strohmann, aber er zeigt das Problem perfekt.
- **Modell B „Zufall"**: würfelt Scores. Reine Baseline.

Ein drittes, **Modell C**, ist absichtlich leicht informativ: Es bekommt etwas
Rauschen plus ein echtes Signal. Damit sehen wir, wie die Metriken reagieren.
'''))

C.append(code('''rng = np.random.default_rng(42)

# Echte Labels aus der Validierungsmenge holen (nur die Zielvariable)
import duckdb
con = duckdb.connect("fraud.duckdb", read_only=True)
con.execute("PRAGMA memory_limit='700MB'; PRAGMA threads=2;")

t0, t1 = con.execute("SELECT min(TransactionDT), max(TransactionDT) FROM fct_fraud_features").fetchone()
TRAIN_END = t0 + 0.70 * (t1 - t0)
VAL_END   = t0 + 0.85 * (t1 - t0)

# Validierungsmenge — NICHT das Testset (bleibt versiegelt bis Schritt 8)
y_val = con.execute(f"""
    SELECT isFraud FROM fct_fraud_features
    WHERE TransactionDT > {TRAIN_END} + 7*86400 AND TransactionDT <= {VAL_END}
    ORDER BY TransactionID
""").df()["isFraud"].to_numpy()

n = len(y_val)
print(f"Validierungsmenge: {n:,} Zeilen | Betrug: {y_val.sum():,} ({y_val.mean()*100:.3f} %)")

# --- drei kuenstliche Modelle ---------------------------------------------
# A: sagt immer "kein Betrug"
score_a = np.zeros(n)

# B: reines Wuerfeln
score_b = rng.random(n)

# C: schwach informativ. Bewusst REALISTISCH gebaut: Die Score-Verteilungen von
#    Betrug und Nicht-Betrug UEBERLAPPEN sich stark — genau wie im echten Betrieb.
#    Eine Beta-Verteilung liefert kontinuierliche Werte in [0,1]; Betrugsfälle
#    bekommen einen Aufschlag, sind aber nicht sauber trennbar.
score_c = np.clip(rng.beta(2, 6, n) + 0.26 * y_val, 0, 1)

print("Drei Modelle erzeugt: A (immer 0), B (Zufall), C (schwach informativ, überlappend)")'''))

C.append(code('''print("=" * 82)
print("MODELLVERGLEICH — warum Accuracy täuscht")
print("=" * 82)
print(f"{'Modell':<26} {'Accuracy':>9} {'PR-AUC':>8} {'ROC-AUC':>8} {'MCC':>7} {'Recall':>7}")
print("-" * 82)

for name, sc in [("A — immer 'kein Betrug'", score_a),
                 ("B — Zufall",             score_b),
                 ("C — schwach informativ", score_c)]:
    pred = (sc >= 0.5).astype(int)
    acc = (pred == y_val).mean()
    try:    pa = pr_auc(y_val, sc)
    except Exception: pa = float("nan")
    try:    ra = roc_auc(y_val, sc)
    except Exception: ra = float("nan")
    m = mcc_at(y_val, sc, 0.5)
    rec = recall_at(y_val, sc, 0.5)
    print(f"{name:<26} {acc:>9.4f} {pa:>8.4f} {ra:>8.4f} {m:>7.4f} {rec:>7.3f}")

print("-" * 82)
print(f"PR-AUC-Baseline (Betrugsrate) = {pr_baseline(y_val):.4f}  <- NICHT 0,5!")
print()
print("Lesart: Modell A hat 96,5 % Accuracy — und findet NICHTS.")
print("        MCC deckt das schonungslos auf: 0,00.")'''))

C.append(md('''### Was diese Tabelle zeigt

**Modell A** hat die **höchste Accuracy** — und ist trotzdem das schlechteste Modell.
MCC sagt 0,00, Recall sagt 0,000. Genau dafür ist MCC da.

**Modell B** (Zufall) hat PR-AUC ≈ Baseline und ROC-AUC ≈ 0,5 — erwartungsgemäß nutzlos.

**Modell C** zeigt, dass die Metriken **reagieren**: PR-AUC steigt deutlich über die
Baseline, MCC wird positiv. Das ist der Beweis, dass das Gerüst funktioniert.

Wichtig: Modell C ist bewusst so gebaut, dass sich die Score-Verteilungen von Betrug
und Nicht-Betrug **stark überlappen** — wie im echten Betrieb. Deshalb bleibt die
Precision am Kostenoptimum niedrig: Um fast alle Betrugsfälle zu erwischen, nimmt man
viele Fehlalarme in Kauf. Genau das ist die reale Abwägung.

⚠️ **Merksatz:** Wer nur auf Accuracy schaut, liefert im Fraud-Bereich ein Modell aus,
das nichts findet — und merkt es nicht.
'''))

C.append(md('''## 2. Die Kostenmatrix — der einzige Maßstab mit Geschäftsbezug

Metriken wie PR-AUC sind **schwellwertunabhängig**: Sie bewerten die Sortierung der
Scores, nicht die Entscheidung. Im Betrieb brauchen wir aber eine **harte Ja/Nein-Grenze**.

Und diese Grenze ist **keine 0,5**. Sie folgt aus zwei Kosten:

| Fehler | Bedeutung | Kosten (Annahme) |
|---|---|---|
| **False Negative** | Betrug übersehen | `cost_fn` = 200 € |
| **False Positive** | Fehlalarm, manuelle Prüfung | `cost_fp` = 5 € |

Das Verhältnis **40:1** ist der Kern: Ein übersehener Betrug kostet 40× so viel wie
ein Fehlalarm. Also ist es rational, **viele Fehlalarme in Kauf zu nehmen**, um keinen
Betrug zu verpassen.

⚠️ **Ehrliche Kennzeichnung:** Diese Zahlen sind eine **Setzung**, keine Messung.
Ich kenne die echten Prozesskosten nicht. Deshalb zeige ich später die
**Sensitivität** — wie stark der optimale Schwellwert wandert, wenn sich das
Verhältnis ändert.
'''))

C.append(code('''COST_FP, COST_FN = 5.0, 200.0   # Annahme, nicht Messung

thr_opt, cost_opt, verlauf = optimal_threshold(y_val, score_c, COST_FP, COST_FN)
cost_05 = expected_cost(y_val, score_c, 0.5, COST_FP, COST_FN)
cost_none = cost_of_no_model(y_val, COST_FN)

print("=" * 76)
print("SCHWELLWERT-OPTIMIERUNG (Modell C)")
print("=" * 76)
print(f"Kein Modell (alle Betrug übersehen) : {cost_none:>12,.0f} €")
print(f"Schwellwert 0,50 (naiver Default)   : {cost_05:>12,.0f} €")
print(f"Optimaler Schwellwert {thr_opt:.3f}       : {cost_opt:>12,.0f} €")
print(f"Ersparnis gegenüber 0,50            : {cost_05 - cost_opt:>12,.0f} € "
      f"({(cost_05 - cost_opt) / cost_05 * 100:.1f} % weniger)")
print(f"Ersparnis gegenüber keinem Modell   : {cost_none - cost_opt:>12,.0f} € "
      f"({(cost_none - cost_opt) / cost_none * 100:.1f} % weniger)")

print()
print("Bei diesem Schwellwert:")
tn, fp, fn, tp = confusion_at(y_val, score_c, thr_opt)
print(f"  True Positives : {tp:>6,}  (gefangene Betrugsfälle)")
print(f"  False Negatives: {fn:>6,}  (übersehen)")
print(f"  False Positives: {fp:>6,}  (Fehlalarme)")
print(f"  Precision      : {precision_at(y_val, score_c, thr_opt):.3f}")
print(f"  Recall         : {recall_at(y_val, score_c, thr_opt):.3f}")'''))

C.append(code('''# Kostenverlauf visualisieren
dfv = pd.DataFrame(verlauf)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

ax = axes[0]
ax.plot(dfv.threshold, dfv.cost, color="#c0392b", lw=1.8)
ax.axvline(thr_opt, color="#27ae60", ls="--", lw=1.6, label=f"Optimum {thr_opt:.3f}")
ax.axvline(0.5, color="#7f8c8d", ls=":", lw=1.6, label="Default 0,500")
ax.set_xlabel("Schwellwert"); ax.set_ylabel("Erwartete Kosten (€)")
ax.set_title("Kosten über Schwellwert"); ax.legend(); ax.grid(alpha=.25)

ax = axes[1]
ax.plot(dfv.recall, dfv.precision, color="#2980b9", lw=1.8)
i = int(np.argmin(dfv.cost))
ax.scatter([dfv.recall.iloc[i]], [dfv.precision.iloc[i]], color="#27ae60", zorder=5,
           s=70, label=f"Kostenoptimum (Recall {dfv.recall.iloc[i]:.2f})")
ax.scatter([recall_at(y_val, score_c, .5)], [precision_at(y_val, score_c, .5)],
           color="#7f8c8d", zorder=5, s=70, label="Schwellwert 0,50")
ax.set_xlabel("Recall (gefunden / alle Betrug)")
ax.set_ylabel("Precision (Treffer / alle Alarme)")
ax.set_title("Precision-Recall-Kurve"); ax.legend(); ax.grid(alpha=.25)

plt.tight_layout(); plt.show()'''))

C.append(md('''### Der entscheidende Punkt

Das linke Bild zeigt die **Kostenkurve**: Sie fällt zunächst (mehr Betrug wird
gefangen), erreicht ein Minimum und steigt dann wieder (zu viele Fehlalarme).

Das rechte Bild ist die **PR-Kurve** — und der grüne Punkt (Kostenoptimum) liegt
**nicht** dort, wo Precision und Recall am höchsten sind. Er liegt dort, wo die
**Gesamtkosten** am niedrigsten sind. Das ist der Unterschied zwischen einer
technischen und einer geschäftlichen Entscheidung.

⚠️ **Wichtige Einschränkung:** Das hier ist Modell C — ein **künstliches** Modell.
Die absoluten Kosten sind daher nicht aussagekräftig. Was zählt, ist der
**Mechanismus**: Er wird in Schritt 7 auf das echte LightGBM-Modell angewendet.
'''))

C.append(md('''## 3. Sensitivität — wie stabil ist der Schwellwert?

Der optimale Schwellwert hängt an den Kostenannahmen. Wenn ich falsch geraten habe,
wandert er dann? Das prüfen wir über ein **Raster von Kostenverhältnissen**.

Das ist wichtiger als der eine „optimale" Wert: Ein Schwellwert, der bei 10:1 und
bei 100:1 völlig anders liegt, ist **keine belastbare Empfehlung**.
'''))

C.append(code('''verhaeltnisse = [5, 10, 20, 40, 80, 160, 320]
zeilen = []
for v in verhaeltnisse:
    cfn = v * COST_FP
    t, c, _ = optimal_threshold(y_val, score_c, COST_FP, cfn)
    tn, fp, fn, tp = confusion_at(y_val, score_c, t)
    zeilen.append({"Kostenverhältnis FN:FP": f"{v}:1", "Schwellwert": round(t, 4),
                   "Recall": round(tp/(tp+fn), 3) if (tp+fn) else 0,
                   "Precision": round(tp/(tp+fp), 3) if (tp+fp) else 0,
                   "Fehlalarme": fp, "übersehen": fn})

sens = pd.DataFrame(zeilen)
print("Sensitivität des optimalen Schwellwerts (Modell C):")
print(sens.to_string(index=False))
print()
print("Lesart: Je teurer ein übersehener Betrug relativ zum Fehlalarm,")
print("        desto niedriger der Schwellwert und desto höher der Recall.")'''))

C.append(md('''## 4. Der vollständige Bericht

Zum Abschluss: Alle Kennzahlen in **einem** Aufruf. Diese Funktion ist das
Standardwerkzeug für die Modellvergleiche in Schritt 4–8.
'''))

C.append(code('''r = summary(y_val, score_c, threshold=thr_opt, cost_fp=COST_FP, cost_fn=COST_FN)

print("=" * 60)
print("MODELLBERICHT — Vorlage für Schritt 4-8")
print("=" * 60)
print(f"PR-AUC            : {r['pr_auc']:.4f}   (Baseline {r['pr_baseline']:.4f})")
print(f"ROC-AUC           : {r['roc_auc']:.4f}")
print(f"KS-Statistik      : {ks_statistic(y_val, score_c):.4f}")
print(f"Lift (Top 5 %)    : {lift_at(y_val, score_c, 0.05):.2f}x")
print(f"MCC @ {r['threshold']:.3f}     : {r['mcc']:.4f}")
print(f"Precision         : {r['precision']:.4f}")
print(f"Recall            : {r['recall']:.4f}")
print(f"F1                : {r['f1']:.4f}")
print(f"Konfusionsmatrix  : TN={r['tn']:,} FP={r['fp']:,} FN={r['fn']:,} TP={r['tp']:,}")
print(f"Erwartete Kosten  : {r['kosten']:,.0f} €")
print("=" * 60)'''))

C.append(md('''## Zusammenfassung Schritt 3

**Gebaut:** `src/metrics.py` — ein wiederverwendbares Modul mit 15 Funktionen:
PR-AUC, ROC-AUC, MCC, Precision/Recall/F1 bei Schwellwert, Kostenmatrix,
Schwellwert-Optimierung, Sensitivität, KS, Lift.

**Bewiesen an echten Daten:**
- Accuracy ist bei 3,5 % Betrug **wertlos** — Modell A hat 96,5 %, findet aber nichts.
- **MCC** entlarvt das sofort (0,00).
- **PR-AUC-Baseline ist die Betrugsrate** (~0,035), nicht 0,5.
- Der **kostenoptimale Schwellwert** liegt deutlich unter 0,5 — und wandert
  systematisch mit dem Kostenverhältnis.

**Offen gekennzeichnet:** Die Kostenannahmen (5 € / 200 €) sind eine **Setzung**.
Die Sensitivitätsanalyse zeigt, wie stark das Ergebnis davon abhängt.

**Nächster Schritt (4):** Baseline — logistische Regression mit Class Weights.
Erst damit haben wir eine Untergrenze, gegen die LightGBM antreten muss.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/03_metrikgeruest.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
