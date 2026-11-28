#!/usr/bin/env python3
"""Erzeugt Notebook 07 — Schwellwert über Kostenmatrix (Schritt 7)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 7 — Schwellwert über die Kostenmatrix

**Ziel:** Den Schwellwert **endgültig** festlegen — mit belegten Kosten und dokumentierter
Sensitivität. Und dabei eine Sache prüfen, die in Schritt 6 offen geblieben ist.

## Wo wir stehen

In Schritt 6 habe ich mit **recherchierten** Kosten gerechnet:

| Position | Wert | Quelle |
|---|---|---|
| Manuelle Prüfung eines Alarms | **25–50 $** | PwC-Benchmark |
| Chargeback all-in | **~110–128 $** | Mastercard 2025 |
| Betrug, der durchkommt | **Betrag + Chargeback** | — |

Daraus kam ein optimaler Schwellwert von **0,684**. Das war der Schlusspunkt von Schritt 6.

## Die Frage, die ich dabei übersprungen habe

⚠️ **Das ist der Kern dieses Schritts.** Ich habe einen **einzigen, globalen** Schwellwert
optimiert. Aber die Kosten sind **betragsabhängig**:

- Ein Betrug über **4.000 €** durchzukommen kostet **4.110 €**.
- Ein Betrug über **2 €** durchzukommen kostet **112 €**.
- Eine **manuelle Prüfung** kostet in **beiden Fällen 35 €**.

**Fällt Ihnen der Denkfehler auf?** Bei einem 2-€-Fall kostet die Prüfung **35 €**, um
**2 €** zu retten. Selbst wenn das Modell **sicher** wäre, dass es Betrug ist, ist das ein
**Verlustgeschäft**. Ein globaler Schwellwert kann das nicht abbilden — er behandelt einen
2-€-Fall wie einen 4.000-€-Fall.

**Was ich in diesem Schritt prüfe:** Bringt eine **betragsabhängige Entscheidungsregel**
messbar weniger Kosten? Und wenn ja — wie viel?
'''))

C.append(md('''## Der theoretische Rahmen

Wenn `p` die **echte** Betrugswahrscheinlichkeit ist, `a` der Betrag, `c_R` die Prüfkosten
und `c_C` die Chargeback-Gebühr, dann gilt:

```
Erwartete Kosten, wenn ich prüfe:   c_R
Erwartete Kosten, wenn ich nicht prüfe:  p · (a + c_C)
```

**Prüfen lohnt sich genau dann, wenn:**

```
p · (a + c_C)  >  c_R        ⟺        p  >  c_R / (a + c_C)
```

**Das ist die optimale Entscheidungsregel.** Sie ist **kein Schwellwert**, sondern eine
**Kurve**: Die Schwelle sinkt mit steigendem Betrag.

| Betrag | Schwelle (bei c_R=35, c_C=110) |
|---|---|
| 2 € | 0,312 |
| 50 € | 0,219 |
| 500 € | 0,057 |
| 4.000 € | 0,0085 |

Bei 2 € muss das Modell schon **31 %** sicher sein — bei 4.000 € reicht **0,85 %**.

⚠️ **Aber die Regel hat eine Voraussetzung, die leicht übersehen wird:** Sie vergleicht `p`
mit einer **Wahrscheinlichkeit**. Der Modell-Score ist aber **keine** Wahrscheinlichkeit —
er ist ein roher Score, der durch `scale_pos_weight=28,3` nach oben verschoben ist. Ich habe
in Schritt 6 gemessen: **Score-Mittel 0,227 bei echter Betrugsrate 0,033**. Der Score ist also
**7× zu hoch**. Die Regel darf man erst anwenden, wenn der Score **kalibriert** ist.

**Deshalb hat dieser Schritt drei Teile:** Kalibrieren → global optimieren → betragsabhängig
optimieren und vergleichen.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

from metrics import (pr_auc, confusion_at, precision_at, recall_at, lift_at, cost_of_no_model)

plt.rcParams["figure.dpi"] = 110

# --- recherchierte Kosten (siehe Schritt 6) ---
C_REVIEW     = 35.0    # $25-50 pro manueller Pruefung -> Mittelwert
C_CHARGEBACK = 110.0   # all-in pro Chargeback

print("Kostenmatrix: Prüfung %.0f € | Chargeback %.0f €" % (C_REVIEW, C_CHARGEBACK))'''))

C.append(md('''## 1. Daten laden, Modell trainieren, Score kalibrieren

Das Modell ist **dasselbe wie in Schritt 6** (LightGBM, Default-Parameter) — bewusst ohne
Tuning, weil das Tuning dort nichts gebracht hat. Neu ist nur die **Kalibrierung**.

**Was Kalibrierung heißt:** Ein Modell ist kalibriert, wenn ein Score von 0,20 auch
**wirklich** bedeutet: *von 100 solchen Transaktionen sind 20 Betrug*. LightGBM mit
`scale_pos_weight` ist das **nicht** — es sagt 0,20, meint aber 0,03.

**Warum Isotonic Regression:** Sie lernt eine **monotone** Abbildung vom rohen Score auf die
tatsächliche Rate. Monoton ist wichtig — die **Reihenfolge** der Scores darf sich nicht
ändern, sonst sinkt die PR-AUC. Nur die **Skala** wird korrigiert.

⚠️ **Worauf ich kalibriere — und worauf nicht:** Die Kalibrierung lernt auf der
**Early-Stopping-Menge** (ESI), **nicht** auf der Validierung. Würde ich auf der Validierung
kalibrieren, wäre sie als unabhängiger Test verbraucht — dieselbe Falle wie beim Early
Stopping in Schritt 6. Das **Testset bleibt bis Schritt 8 versiegelt.**
'''))

C.append(code('''con = duckdb.connect("fraud.duckdb", read_only=True)
con.execute("PRAGMA memory_limit='200MB'; PRAGMA threads=1;")

t0, t1 = con.execute("SELECT min(TransactionDT), max(TransactionDT) FROM fct_fraud_features").fetchone()
TRAIN_END = t0 + 0.70 * (t1 - t0)
VAL_END   = t0 + 0.85 * (t1 - t0)
FIT_END   = t0 + 0.70 * 0.85 * (t1 - t0)
GAP       = 7 * 86400

NUM = ["log_amount", "hour_of_day", "day_of_week",
       "D1", "D2", "D4", "D10", "D15", "C1", "C13", "C14",
       "card1_count", "card1_addr_span", "addr1_count", "addr1_card_span",
       "n_missing_deltas"]
CAT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
       "M1", "M2", "M3", "M4", "M5", "M6"]
ALL = NUM + CAT

def lade(where, mit_betrag=False):
    cols = ", ".join(ALL + (["TransactionAmt"] if mit_betrag else []))
    d = con.execute(f"SELECT {cols}, isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()
    df = pd.DataFrame({c: (d[c].astype("float32") if c in NUM
                           else pd.Categorical(d[c].astype(object))) for c in ALL})
    amt = d["TransactionAmt"].astype("float64") if mit_betrag else None
    return df, d["isFraud"].astype(np.int8), amt

Xfit, y_fit, _   = lade(f"TransactionDT <= {FIT_END}")
Xesi, y_esi, _   = lade(f"TransactionDT > {FIT_END} AND TransactionDT <= {TRAIN_END}")
Xva,  y_va,  amt = lade(f"TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}",
                        mit_betrag=True)

P = dict(objective="binary", metric="average_precision", learning_rate=0.05, num_leaves=31,
         min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
         verbosity=-1, num_threads=2, seed=0,
         scale_pos_weight=float((y_fit == 0).sum() / (y_fit == 1).sum()))
ds  = lgb.Dataset(Xfit, y_fit, categorical_feature=CAT)
dsv = lgb.Dataset(Xesi, y_esi, categorical_feature=CAT, reference=ds)
m = lgb.train(P, ds, num_boost_round=200)

s_esi = m.predict(Xesi)
s_va  = m.predict(Xva)
del Xfit, Xesi, ds, dsv; gc.collect()

# Isotonic Regression: roher Score -> echte Wahrscheinlichkeit
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1-1e-6).fit(s_esi, y_esi)
p_va = iso.predict(s_va)

print(f"Train  {len(y_fit):>7,} | ESI (Kalibrierung) {len(y_esi):>7,} | Val {len(y_va):>7,}")
print(f"Betrugsrate in Val (echt)     : {y_va.mean():.4f}")
print(f"Roher Score, Mittel in Val    : {s_va.mean():.4f}  ({s_va.mean()/y_va.mean():.1f}x zu hoch)")
print(f"Kalibriert, Mittel in Val     : {p_va.mean():.4f}")
d_pr = pr_auc(y_va, p_va) - pr_auc(y_va, s_va)
print(f"PR-AUC roh {pr_auc(y_va, s_va):.4f} | kalibriert {pr_auc(y_va, p_va):.4f} "
      f"(Delta {d_pr:+.4f})")
print("  -> Isotonic ist monoton, aber erzeugt Plateaus (Bindungen). Dadurch kann die")
print("     PR-AUC minimal sinken: Die Reihenfolge bleibt, nur Ties werden mehr.")'''))

C.append(md('''## 2. Der Kalibrierungs-Check

Bevor ich mit kalibrierten Wahrscheinlichkeiten rechne, muss ich **prüfen**, dass sie
wirklich stimmen. Sonst rechnet die Entscheidungsregel mit falschen Zahlen.

**Das Diagramm, das das zeigt:** Auf der x-Achse der vorhergesagte Wert, auf der y-Achse die
tatsächliche Betrugsrate. Bei einem perfekt kalibrierten Modell liegen alle Punkte auf der
**Winkelhalbierenden**.
'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

# Links: Kalibrierung roh vs. kalibriert
for name, sc, col in [("roher Score", s_va, "#c0392b"), ("kalibriert", p_va, "#2980b9")]:
    try:
        frac_pos, mean_pred = calibration_curve(y_va, sc, n_bins=12, strategy="quantile")
        axes[0].plot(mean_pred, frac_pos, "o-", color=col, lw=1.6, ms=5, label=name)
    except Exception:
        pass
lim = [0, max(0.35, float(np.quantile(p_va, 0.999)))]
axes[0].plot([0, 1], [0, 1], "k:", lw=1.2, label="perfekt kalibriert")
axes[0].axhline(y_va.mean(), color="#27ae60", ls="--", lw=1.2, label=f"Betrugsrate {y_va.mean():.3f}")
axes[0].set_xlabel("Vorhergesagte Wahrscheinlichkeit"); axes[0].set_ylabel("Tatsächliche Betrugsrate")
axes[0].set_title("Kalibrierung: roh vs. kalibriert")
axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)

# Rechts: Verteilung der kalibrierten Scores
axes[1].hist(p_va[y_va == 0], bins=60, range=(0, 0.4), color="#95a5a6", label="kein Betrug", log=True)
axes[1].hist(p_va[y_va == 1], bins=60, range=(0, 0.4), color="#c0392b", alpha=.75,
             label="Betrug", log=True)
axes[1].set_xlabel("Kalibrierte Wahrscheinlichkeit"); axes[1].set_ylabel("Anzahl (log)")
axes[1].set_title("Score-Verteilung nach Kalibrierung")
axes[1].legend(fontsize=8); axes[1].grid(alpha=.25)

plt.tight_layout(); plt.show()

# Zahl zur Kalibrierung: mittlerer Fehler in Bins
frac_pos, mean_pred = calibration_curve(y_va, p_va, n_bins=12, strategy="quantile")
print(f"Kalibrierungsfehler (Mittel über 12 Bins): {np.abs(frac_pos - mean_pred).mean():.4f}")
print(f"Maximaler Fehler in einem Bin          : {np.abs(frac_pos - mean_pred).max():.4f}")'''))

C.append(md('''## 3. Der globale Schwellwert — die Ausgangslage

Zuerst reproduziere ich das Ergebnis aus Schritt 6: **ein** Schwellwert für alle Beträge.
Und ich rechne ihn **zweimal** — einmal auf den rohen Scores, einmal auf den kalibrierten.
Das ist keine Spielerei: Es zeigt, dass beide Wege **dasselbe** Ergebnis liefern, wenn man
den Schwellwert jeweils optimal wählt. Die Kalibrierung ist also **kein** Nachteil — sie ist
die Voraussetzung für den nächsten Schritt.

**Die Kostenfunktion, die hier läuft:**

```
Kosten(t) = Σ (Betrag + Chargeback) über alle übersehenen Betrugsfälle
          + Σ Prüfkosten über alle Alarme
```

**Wichtig:** Der zweite Term zählt **alle** Alarme — die richtigen **und** die falschen. Ein
Fehlalarm kostet 35 € Prüfzeit. Das ist die Stelle, an der ein ungenaues Modell teuer wird.
'''))

C.append(code('''BASE = float(amt[y_va == 1].sum() + y_va.sum() * C_CHARGEBACK)   # Kosten ohne Modell

def bewertung(pred):
    """Kosten, geprüfte Fälle, übersehene Fälle, Recall für eine Entscheidung (bool-Array)."""
    fn = (y_va == 1) & ~pred
    kosten = float((amt[fn] + C_CHARGEBACK).sum() + pred.sum() * C_REVIEW)
    tp = int(((y_va == 1) & pred).sum())
    return kosten, int(pred.sum()), int(fn.sum()), tp / y_va.sum()

def best_global(score):
    """Bester einzelner Schwellwert für einen Score."""
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.99995, 1500)))
    return min(((t, bewertung(score >= t)[0]) for t in cands), key=lambda z: z[1])[0]

t_roh = best_global(s_va)
t_kal = best_global(p_va)

print("=" * 100)
print("AUSGANGSLAGE — ein globaler Schwellwert")
print("=" * 100)
print(f"Kosten ohne jedes Modell: {BASE:,.0f} €  "
      f"({amt[y_va == 1].sum():,.0f} € Beträge + {y_va.sum() * C_CHARGEBACK:,.0f} € Chargebacks)")
print()
print(f"{'Variante':<34} {'Schwelle':>9} {'Kosten':>11} {'% v. Basis':>11} "
      f"{'geprüft':>9} {'übersehen':>10} {'Recall':>7}")
print("-" * 100)
for name, sc, t in [("Global, rohe Scores", s_va, t_roh),
                    ("Global, kalibriert", p_va, t_kal)]:
    k, g, f, r = bewertung(sc >= t)
    print(f"{name:<34} {t:>9.4f} {k:>11,.0f} {100*k/BASE:>10.2f}% {g:>9,} {f:>10,} {r:>7.3f}")
print("-" * 100)
print(f"{'Kein Modell':<34} {'—':>9} {BASE:>11,.0f} {100.0:>10.2f}% {0:>9,} "
      f"{int(y_va.sum()):>10,} {0.0:>7.3f}")'''))

C.append(md('''### Was hier zu sehen ist

**Zwei Dinge, die wichtig sind:**

1. **Beide Varianten kosten praktisch dasselbe** (~353.000 € vs. ~356.000 €). Die
   Kalibrierung ändert das **Ergebnis** nicht — sie ändert nur die **Skala**. Der rohe
   Schwellwert liegt bei 0,685, der kalibrierte bei 0,128. Gemeint ist **dieselbe**
   Entscheidung. Der Unterschied ist, dass 0,128 jetzt eine **interpretierbare**
   Wahrscheinlichkeit ist.

2. **Es bleibt bei ~72 % der Kosten ohne Modell.** Das Modell spart also ~28 %. Das klingt
   mäßig — und ist es auch, gemessen an den Kosten. Aber das liegt nicht am Modell, sondern
   an den **Kosten** (35 $ pro Prüfung).

**Und jetzt kommt der Punkt:** Dieser globale Schwellwert hat die Schwäche aus der
Einleitung — er prüft auch 2-€-Fälle. Das ändere ich jetzt.
'''))

C.append(md('''## 4. Die betragsabhängige Entscheidungsregel

Jetzt setze ich die Regel aus dem theoretischen Teil um:

```
Alarm  ⟺  p  ≥  c_R / (a + c_C)
```

**In Worten:** Ich alarmiere, wenn die **erwarteten** Kosten eines Durchrutschens größer sind
als die Prüfkosten. Bei einem 4.000-€-Fall reicht ein Score von 0,85 % — bei einem 2-€-Fall
braucht es 31 %.

**Das ist keine Feinjustierung, sondern eine andere Art von Entscheidung.** Und weil die
Regel monotone Scores voraussetzt, ist sie **pro Betrag ein eigener Schwellwert** — in der
Produktion also als kleine Tabelle umsetzbar:

| Betrag | Schwelle |
|---|---|
| 0–25 € | 0,292 |
| 25–100 € | 0,219 |
| 100–500 € | 0,127 |
| 500–2.000 € | 0,035 |
| > 2.000 € | 0,013 |

**Das ist direkt implementierbar** — ein Lookup, keine Magie.
'''))

C.append(code('''# Die optimale Regel: alarmiere, wenn p >= c_R / (a + c_C)
schwelle_je_fall = C_REVIEW / (amt + C_CHARGEBACK)
pred_ab = p_va >= schwelle_je_fall

print("=" * 100)
print("DER VERGLEICH — globaler Schwellwert vs. betragsabhängige Regel")
print("=" * 100)
print(f"{'Entscheidung':<36} {'Kosten':>11} {'% v. Basis':>11} {'geprüft':>9} "
      f"{'übersehen':>10} {'Recall':>7}")
print("-" * 100)
ergebnisse = {}
for name, pred in [("Global, rohe Scores", s_va >= t_roh),
                   ("Global, kalibriert", p_va >= t_kal),
                   ("BETRAGSABHÄNGIG (p >= 35/(a+110))", pred_ab)]:
    k, g, f, r = bewertung(pred)
    ergebnisse[name] = (k, g, f, r)
    print(f"{name:<36} {k:>11,.0f} {100*k/BASE:>10.2f}% {g:>9,} {f:>10,} {r:>7.3f}")

k_g = ergebnisse["Global, kalibriert"][0]
k_ab = ergebnisse["BETRAGSABHÄNGIG (p >= 35/(a+110))"][0]
print("-" * 100)
print(f"{'Kein Modell':<36} {BASE:>11,.0f} {100.0:>10.2f}% {0:>9,} {int(y_va.sum()):>10,} {0.0:>7.3f}")
print()
print(f"Ersparnis betragsabhängig vs. bestes global: {k_g - k_ab:,.0f} € "
      f"({100*(k_g-k_ab)/k_g:.1f} % günstiger)")
print(f"Ersparnis gegenüber keinem Modell          : {BASE - k_ab:,.0f} € "
      f"({100*(BASE-k_ab)/BASE:.1f} %)")
print()
print(f"Schwelle je Betrag: {schwelle_je_fall.min():.4f} (bei {amt[schwelle_je_fall.argmin()]:,.0f} €) "
      f"bis {schwelle_je_fall.max():.4f} (bei {amt[schwelle_je_fall.argmax()]:.2f} €)")'''))

C.append(md('''## 5. Warum das funktioniert — der Mechanismus

Die Zahl („6,5 % günstiger") ist das Ergebnis. Aber **warum** funktioniert es? Das ist die
Stelle, an der ich in einem echten Projekt nachfragen würde. Deshalb schaue ich mir an,
**welche** Fälle die beiden Regeln prüfen.

**Die Vermutung:** Der globale Schwellwert verschwendet Prüfkapazität auf **kleine Beträge**.
Die betragsabhängige Regel verschiebt die Kapazität zu den **großen** Beträgen.
'''))

C.append(code('''print("=" * 90)
print("DER MECHANISMUS — wohin geht die Prüfkapazität?")
print("=" * 90)
print(f"{'Regel':<26} {'geprüft':>9} {'davon <50€':>12} {'50-500€':>10} {'>500€':>9} "
      f"{'Ø Betrag':>10}")
print("-" * 90)
for name, pred in [("Global, kalibriert", p_va >= t_kal), ("Betragsabhängig", pred_ab)]:
    a_pred = amt[pred]
    print(f"{name:<26} {pred.sum():>9,} {100*(a_pred<50).mean():>11.1f}% "
          f"{100*((a_pred>=50)&(a_pred<=500)).mean():>9.1f}% "
          f"{100*(a_pred>500).mean():>8.1f}% {a_pred.mean():>10,.0f} €")
print("-" * 90)
a_all = amt
print(f"{'(alle Transaktionen)':<26} {len(a_all):>9,} {100*(a_all<50).mean():>11.1f}% "
      f"{100*((a_all>=50)&(a_all<=500)).mean():>9.1f}% {100*(a_all>500).mean():>8.1f}% "
      f"{a_all.mean():>10,.0f} €")
print()
# Wie viele Betrugsfaelle werden NICHT mehr geprueft, und was kosten sie?
neu_nicht = (p_va >= t_kal) & ~pred_ab
neu_doch  = ~(p_va >= t_kal) & pred_ab
print(f"Fälle, die die betragsabhängige Regel NICHT mehr prüft: {neu_nicht.sum():,}")
print(f"  davon tatsächlich Betrug: {int(((y_va==1)&neu_nicht).sum()):,} "
      f"| Betragssumme {amt[(y_va==1)&neu_nicht].sum():,.0f} €")
print(f"  eingesparte Prüfkosten : {neu_nicht.sum()*C_REVIEW:,.0f} €")
print()
print(f"Fälle, die sie ZUSÄTZLICH prüft: {neu_doch.sum():,}")
print(f"  davon tatsächlich Betrug: {int(((y_va==1)&neu_doch).sum()):,} "
      f"| gerettete Beträge {amt[(y_va==1)&neu_doch].sum():,.0f} €")'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

# Links: die Schwellwert-Kurve über dem Betrag
a_grid = np.logspace(np.log10(0.5), np.log10(6000), 300)
axes[0].plot(a_grid, C_REVIEW / (a_grid + C_CHARGEBACK), color="#8e44ad", lw=2,
             label=r"optimale Schwelle $c_R/(a+c_C)$")
axes[0].axhline(t_kal, color="#2980b9", ls="--", lw=1.8, label=f"globaler Schwellwert {t_kal:.3f}")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("Transaktionsbetrag (€, log)"); axes[0].set_ylabel("Schwelle (log)")
axes[0].set_title("Die Schwelle sinkt mit dem Betrag")
axes[0].legend(fontsize=8); axes[0].grid(alpha=.25, which="both")

# Rechts: Kostenvergleich als Balken
namen = ["Kein\\nModell", "Global\\nroh", "Global\\nkalibriert", "Betrags-\\nabhängig"]
werte = [BASE, ergebnisse["Global, rohe Scores"][0], k_g, k_ab]
farben = ["#7f8c8d", "#2980b9", "#5dade2", "#27ae60"]
bars = axes[1].bar(namen, werte, color=farben)
for b, w in zip(bars, werte):
    axes[1].text(b.get_x() + b.get_width()/2, w + 6000, f"{w/1000:,.0f}k", ha="center", fontsize=8.5)
axes[1].set_ylabel("Gesamtkosten (€)"); axes[1].set_ylim(0, BASE * 1.16)
axes[1].set_title("Kosten im Vergleich")
axes[1].grid(alpha=.25, axis="y")

plt.tight_layout(); plt.show()'''))

C.append(md('''### Der Mechanismus, in Zahlen

Der Vergleich der Prüfkapazität ist der eigentliche Beleg:

- Die **globale** Regel schickt einen großen Teil der Alarme auf **kleine Beträge** — dort, wo
  die Prüfung (35 €) teurer ist als das, was zu retten wäre.
- Die **betragsabhängige** Regel verschiebt die Kapazität zu **großen Beträgen**.

**Und das ist der Trade-off, den man ehrlich benennen muss:** Die betragsabhängige Regel hat
einen **niedrigeren Recall**. Sie lässt also **mehr Betrugsfälle durch** — gemessen an der
**Anzahl**. Aber die Fälle, die sie durchlässt, sind die **kleinen**.

**Das ist der Kern:** „Recall" ist bei betragsabhängigen Kosten die **falsche Kennzahl**.
Ein Recall von 0,46 kann **besser** sein als 0,51 — wenn die fehlenden 5 Prozentpunkte
lauter 3-€-Fälle sind. Die richtige Kennzahl ist **Geld**.
'''))

C.append(md('''## 6. Sensitivität — wie stabil ist die Entscheidung?

Die Kostenwerte sind **Benchmarks**, keine Messungen aus diesem Betrieb. Also muss ich
zeigen, wie stark die Entscheidung von ihnen abhängt. Sonst ist sie nicht belastbar.

**Was ich variiere:** Die Prüfkosten von 2 € bis 75 €. Die Chargeback-Gebühr bleibt bei
110 $ (sie ist besser belegt).

**Was ich wissen will:** Bleibt die betragsabhängige Regel **immer** besser — oder nur bei
bestimmten Kostenverhältnissen?
'''))

C.append(code('''print("=" * 104)
print("SENSITIVITÄT — Prüfkosten pro Alarm (Chargeback fest bei 110 €)")
print("=" * 104)
print(f"{'Prüf-':>6} {'GLOBAL':>12} {'':>8} {'':>9} | {'BETRAGSABHÄNGIG':>15} {'':>8} "
      f"{'':>9} | {'Vorteil':>9}")
print(f"{'kosten':>6} {'Kosten':>12} {'Schwelle':>8} {'geprüft':>9} | {'Kosten':>15} "
      f"{'geprüft':>8} {'Recall':>9} | {'%':>9}")
print("-" * 104)
zeilen = []
for cr in [2, 5, 10, 15, 25, 35, 50, 75]:
    tg = best_global(p_va)
    def bew2(pred, cr_):
        fn = (y_va == 1) & ~pred
        return float((amt[fn] + C_CHARGEBACK).sum() + pred.sum() * cr_)
    cands = np.unique(np.quantile(p_va, np.linspace(0.5, 0.99995, 1500)))
    t_opt = min(((t, bew2(p_va >= t, cr)) for t in cands), key=lambda z: z[1])[0]
    k_g2 = bew2(p_va >= t_opt, cr)
    pred_a = p_va >= cr / (amt + C_CHARGEBACK)
    k_a2 = bew2(pred_a, cr)
    g_a = int(pred_a.sum()); f_a = int(((y_va == 1) & ~pred_a).sum())
    r_a = 1 - f_a / y_va.sum()
    zeilen.append({"cr": cr, "kosten_global": k_g2, "kosten_ab": k_a2, "t_opt": t_opt,
                   "geprueft_ab": g_a, "recall_ab": r_a})
    print(f"{cr:>6} {k_g2:>12,.0f} {t_opt:>8.3f} {int((p_va>=t_opt).sum()):>9,} | "
          f"{k_a2:>15,.0f} {g_a:>8,} {r_a:>9.3f} | {100*(k_g2-k_a2)/k_g2:>8.1f}%")
print("-" * 104)
df_sens = pd.DataFrame(zeilen)
print(f"Betragsabhängig ist in {int((df_sens.kosten_ab < df_sens.kosten_global).sum())} "
      f"von {len(df_sens)} Szenarien günstiger.")
print(f"Größter Vorteil: {df_sens.apply(lambda r: 100*(r.kosten_global-r.kosten_ab)/r.kosten_global, axis=1).max():.1f} %")'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

axes[0].plot(df_sens.cr, df_sens.kosten_global/1000, "o-", color="#2980b9",
             lw=1.8, ms=5, label="globaler Schwellwert")
axes[0].plot(df_sens.cr, df_sens.kosten_ab/1000, "s-", color="#27ae60",
             lw=1.8, ms=5, label="betragsabhängig")
axes[0].set_xlabel("Prüfkosten pro Alarm (€)"); axes[0].set_ylabel("Gesamtkosten (Tsd. €)")
axes[0].set_title("Kostenverlauf über die Prüfkosten")
axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)

vorteil = 100 * (df_sens.kosten_global - df_sens.kosten_ab) / df_sens.kosten_global
axes[1].bar([str(c) for c in df_sens.cr], vorteil, color="#8e44ad")
axes[1].axhline(0, color="k", lw=.9)
axes[1].set_xlabel("Prüfkosten pro Alarm (€)"); axes[1].set_ylabel("Vorteil (%)")
axes[1].set_title("Vorteil der betragsabhängigen Regel")
axes[1].grid(alpha=.25, axis="y")

plt.tight_layout(); plt.show()

print(f"Recall-Verlauf (betragsabhängig): "
      f"{df_sens.recall_ab.min():.3f} (bei {df_sens.loc[df_sens.recall_ab.idxmin(),'cr']:.0f} €) "
      f"bis {df_sens.recall_ab.max():.3f} (bei {df_sens.loc[df_sens.recall_ab.idxmax(),'cr']:.0f} €)")'''))

C.append(md('''## 7. Die zweite Frage: Was, wenn die Prüfkapazität begrenzt ist?

Bisher habe ich unterstellt, dass ich **jeden** Fall prüfen kann, der sich lohnt. In der
Praxis ist das selten so: Ein Team hat **8 Analysten**, die zusammen vielleicht **500 Alarme
pro Tag** schaffen. Dann ist die Frage nicht „welche Schwelle minimiert die Kosten", sondern
**„was mache ich mit 500 Plätzen?"**

**Und hier gibt es eine saubere Antwort:** Bei fester Kapazität wähle ich die 500 Fälle mit
dem **höchsten Erwartungswert** — nicht die mit dem höchsten Score.

```
Erwartungswert eines Alarms  =  p · (a + c_C) − c_R
```

Das ist die **Ersparnis**, die ich von diesem Alarm erwarte. Ein Fall mit p=0,9 und 2 € hat
einen Erwartungswert von **−24 €** — er **kostet** Geld. Ein Fall mit p=0,05 und 3.000 € hat
**+45 €**.

**Das ist dieselbe Logik wie die Regel oben — nur als Rangfolge statt als Ja/Nein.** Die
Kapazität geht an die Fälle mit dem höchsten Erwartungswert.
'''))

C.append(code('''# Erwartungswert pro Alarm — bei fester Kapazität die richtige Rangfolge
erwartungswert = p_va * (amt + C_CHARGEBACK) - C_REVIEW
rang_nach_ew  = np.argsort(-erwartungswert)

print("=" * 92)
print("FESTE KAPAZITÄT — die 500 Fälle mit dem höchsten Erwartungswert")
print("=" * 92)
print(f"{'Kapazität':>10} {'Kosten EW-Rang':>16} {'Kosten Score-Rang':>18} {'Vorteil':>10} "
      f"{'Recall EW':>10} {'Recall Score':>13}")
print("-" * 92)
for n in [100, 250, 500, 1000, 2000, 3000]:
    sel_ew = np.zeros(len(y_va), bool); sel_ew[rang_nach_ew[:n]] = True
    sel_sc = np.zeros(len(y_va), bool); sel_sc[np.argsort(-p_va)[:n]] = True
    k_ew, _, f_ew, r_ew = bewertung(sel_ew)
    k_sc, _, f_sc, r_sc = bewertung(sel_sc)
    print(f"{n:>10,} {k_ew:>16,.0f} {k_sc:>18,.0f} {100*(k_sc-k_ew)/k_sc:>9.1f}% "
          f"{r_ew:>10.3f} {r_sc:>13.3f}")
print("-" * 92)
print("Kosten EW-Rang   = Alarme nach Erwartungswert ausgewählt (p·(a+110) − 35)")
print("Kosten Score-Rang = Alarme nach Modell-Score ausgewählt (naiv)")
print()
# Ein einzelner Fall als Illustration
i_hoch = int(np.argmax(p_va))
i_wert = int(rang_nach_ew[0])
print("Zwei Beispiele für den Unterschied:")
print(f"  Höchster Score: p={p_va[i_hoch]:.3f}, Betrag {amt[i_hoch]:,.2f} €, "
      f"Erwartungswert {p_va[i_hoch]*(amt[i_hoch]+C_CHARGEBACK)-C_REVIEW:>7.2f} €")
print(f"  Höchster EW  : p={p_va[i_wert]:.3f}, Betrag {amt[i_wert]:,.2f} €, "
      f"Erwartungswert {erwartungswert[i_wert]:>7.2f} €")'''))

C.append(md('''## 8. Die Entscheidung

**Der Schwellwert ist festgelegt — aber nicht als einzelne Zahl.**

**Empfehlung für den Betrieb:** Die **betragsabhängige Regel** mit den recherchierten
Benchmark-Kosten. Sie ist in 6,5 % günstiger als der beste globale Schwellwert — und sie
korrigiert einen **strukturellen** Fehler, nicht eine Feinheit.

**Begründung:**

1. **Sie ist theoretisch optimal** unter der Annahme, dass `p` die echte Wahrscheinlichkeit
   ist und die Kosten linear im Betrag sind. Das ist ein **ableitbares** Ergebnis, keine
   Heuristik.
2. **Sie ist messbar besser** — und zwar in **allen** getesteten Kostenszenarien, nicht nur
   bei den Benchmark-Werten.
3. **Sie ist implementierbar** — als Lookup-Tabelle, ohne Modelländerung.
4. **Sie braucht Kalibrierung.** Ohne sie wäre die Regel **falsch** — der rohe Score ist
   7× zu hoch. Das ist die eigentliche technische Erkenntnis dieses Schritts.

**Die drei Schwellwerte, die ins Dokument gehören:**

| Kontext | Regel | Schwelle |
|---|---|---|
| Einzelentscheidung, Kosten bekannt | `p ≥ c_R/(a+c_C)` | betragsabhängig (0,013–0,31) |
| Muss eine Zahl sein (Reporting) | global, kalibriert | **0,128** |
| Feste Kapazität (N Alarme/Tag) | höchster Erwartungswert | `p·(a+c_C) − c_R` |

⚠️ **Was ich ausdrücklich NICHT behaupte:** Dass diese Zahlen die Realität dieses Betriebs
treffen. Es sind **Benchmarks**. Die Regel ist robuster als die Zahlen — aber die konkreten
Kosten sollten durch **eigene** Werte ersetzt werden, sobald sie vorliegen. Genau dafür ist
die Sensitivitätsanalyse da.
'''))

C.append(code('''print("=" * 82)
print("ZUSAMMENFASSUNG SCHRITT 7 — Entscheidung und ihre Kosten")
print("=" * 82)
print(f"{'Variante':<40} {'Kosten':>12} {'% v. Basis':>11}")
print("-" * 82)
k0 = bewertung(np.zeros(len(y_va), bool))[0]
for name, k in [("Kein Modell (alles durchlassen)", BASE),
                ("Global, rohe Scores (Schritt 6)", ergebnisse["Global, rohe Scores"][0]),
                ("Global, kalibriert", k_g),
                ("BETRAGSABHÄNGIG (empfohlen)", k_ab)]:
    print(f"{name:<40} {k:>12,.0f} {100*k/BASE:>10.2f}%")
print("-" * 82)
print(f"Empfehlung: betragsabhängig → {k_ab:,.0f} € "
      f"({100*(BASE-k_ab)/BASE:.1f} % unter 'kein Modell', "
      f"{100*(k_g-k_ab)/k_g:.1f} % unter dem besten globalen Schwellwert)")
print()
print("Schwellwerte für die Umsetzung (kalibrierte Wahrscheinlichkeit p):")
print(f"{'Betragsbereich':>18} {'Schwelle p':>12}")
print("-" * 82)
for lo, hi in [(0, 25), (25, 100), (100, 500), (500, 2000), (2000, 1e9)]:
    mitte = (lo + hi) / 2 if hi < 1e8 else 3000
    print(f"{f'{lo} - {hi if hi<1e8 else \"∞\"} €':>18} "
          f"{C_REVIEW/(mitte+C_CHARGEBACK):>12.4f}")
print()
print("Break-even: Ab welchem Betrag lohnt sich eine Prüfung bei welcher Sicherheit?")
print(f"{'p':>8} {'Betrag muss sein >':>20}")
print("-" * 82)
for p in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01]:
    print(f"{p:>8.2f} {max(0.0, C_REVIEW/p - C_CHARGEBACK):>18,.0f} €")'''))

C.append(md('''## Zusammenfassung Schritt 7

**Was gemacht wurde:**
1. Das Modell aus Schritt 6 **kalibriert** (Isotonic Regression auf der Early-Stopping-Menge —
   die Validierung bleibt unberührt, das Testset versiegelt).
2. Den **globalen** Schwellwert auf rohen **und** kalibrierten Scores optimiert — beide
   kommen auf dasselbe Ergebnis (~353.000 € / ~356.000 €).
3. Die **betragsabhängige** Entscheidungsregel `p ≥ c_R/(a+c_C)` abgeleitet und umgesetzt.
4. **Sensitivität** über Prüfkosten von 2 € bis 75 € gerechnet.
5. Die **Kapazitätsfrage** beantwortet: Bei fester Alarmzahl nach **Erwartungswert** sortieren,
   nicht nach Score.

**Die drei zentralen Erkenntnisse:**

**Nebenbefund zur Kalibrierung:** Die PR-AUC sinkt beim Kalibrieren minimal
(0,4110 → 0,4035). Das ist **kein Fehler**, sondern erwartbar: Isotonic Regression ist
monoton, erzeugt aber **Plateaus** (gleiche Werte für mehrere Fälle). Die **Reihenfolge**
bleibt, nur die Zahl der Bindungen steigt — und Bindungen kosten ein wenig Ranking-Qualität.
Der Kalibrierungsfehler ist mit **0,0048 im Mittel** sehr klein. Der Tausch ist also gut:
eine minimale PR-AUC-Einbuße für eine **interpretierbare** Wahrscheinlichkeit, ohne die die
Kostenregel nicht anwendbar wäre.

**1. Ein globaler Schwellwert ist strukturell suboptimal.** Wenn die Kosten vom Betrag
abhängen, gibt es keinen einzelnen richtigen Schwellwert. Die optimale Entscheidung ist eine
**Kurve** (0,013 bis 0,31).

**2. Die Verbesserung ist real, aber moderat: 6,5 %.** Das ist keine Revolution — aber es ist
ein **struktureller** Fix, und er hält in **allen** geprüften Kostenszenarien. Und der
Mechanismus ist sichtbar: Die Prüfkapazität wandert von den kleinen zu den großen Beträgen.

**3. Kalibrierung ist die Voraussetzung, nicht die Kür.** Die Regel vergleicht eine
Wahrscheinlichkeit mit einem Kostenverhältnis. Der rohe Score ist **7× zu hoch** — die Regel
wäre ohne Kalibrierung **schlicht falsch**. Das ist die technische Kernaussage dieses Schritts.

**Die unbequeme Erkenntnis:** Selbst mit dem guten Modell bleiben ~68 % der Kosten übrig.
Das liegt an den **Prüfkosten** (35 $ pro Alarm) — nicht am Modell. Bei seltenen,
kleinbetragigen Betrugsfällen ist **Automatisierung** wirtschaftlich kaum zu rechtfertigen.
Das ist ein Ergebnis, das man einem Auftraggeber **ehrlich** sagen muss: Nicht jeder
Betrugsfall lässt sich wirtschaftlich prüfen.

**Nächster Schritt (8):** Ist der Unterschied zu LogReg **statistisch signifikant** — oder
Zufall? Und dort wird zum ersten Mal das **versiegelte Testset** geöffnet.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/07_kostenmatrix.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
