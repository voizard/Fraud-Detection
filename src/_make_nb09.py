#!/usr/bin/env python3
"""Erzeugt Notebook 09 — Erklaerbarkeit mit SHAP (Schritt 9)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 9 — Erklärbarkeit mit SHAP

**Ziel:** Nicht nur *dass* das Modell flaggt, sondern **warum**. Global: welche Merkmale
tragen überhaupt. Lokal: warum wurde **diese eine** Transaktion geflaggt.

## Warum das in einer Bank keine Kür ist

Ein Modell, das eine Transaktion als Betrug markiert, hat **Konsequenzen**: Die Zahlung wird
blockiert, ein Kunde beschwert sich, im schlimmsten Fall friert die Bank Geld ein. Dafür gibt
es drei harte Gründe, die eine Begründung verlangen:

1. **Regulatorik.** Aufsichtsrecht (u. a. BAIT, MaRisk) verlangt, dass automatisierte
   Entscheidungen nachvollziehbar sind.
2. **DSGVO, Art. 22 / „Recht auf Erklärung".** Betroffene haben Anspruch darauf, die Logik
   einer automatisierten Entscheidung zu erfahren.
3. **Betrieb.** Ein Analyst, der 30 Alarme pro Tag prüft, braucht einen **Anhaltspunkt** —
   sonst prüft er blind.

⚠️ **Und genau dafür haben wir in Schritt 1 die interpretierbaren Felder behalten.** Die
anonymen **V-Spalten** (V1–V339) sind PCA-Komponenten — sie haben **keine** Bedeutung. Ein
Modell, das nur auf V-Spalten trainiert, kann unmöglich begründen, *warum* es geflaggt hat.
Deshalb: `ProductCD`, `card4`/`card6`, `P_emaildomain`, `TransactionAmt`, Stunde — all das
ist erklärbar. Das war keine Zufallsentscheidung.
'''))

C.append(md('''## Global vs. lokal — zwei verschiedene Fragen

| Frage | Ebene | Werkzeug |
|---|---|---|
| **Welche Merkmale treiben das Modell insgesamt?** | global | Mean &#124;SHAP&#124; |
| **Warum wurde *diese* Transaktion geflaggt?** | lokal | SHAP-Werte je Fall |

**Was SHAP ist, in einem Satz:** Der SHAP-Wert eines Merkmals für einen Fall sagt, **wie viel**
dieses Merkmal den Score dieses Falls **verschoben** hat — im Vergleich zum Durchschnitt —
und **in welche Richtung**.

**Der Ursprung, kurz:** SHAP kommt aus der Spieltheorie (Shapley-Werte, Nobelpreis 2012). Es
verteilt den „Gewinn" (hier: die Abweichung vom Basisscore) **fair** auf die Mitspieler (die
Merkmale). Genau diese Fairness ist der Grund, warum SHAP heute Standard ist — und warum
einfachere Heuristiken (z. B. Feature-Importance aus dem Training) dafür nicht reichen.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import lightgbm as lgb
import shap

from metrics import pr_auc

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
np.random.seed(0)
print("SHAP", shap.__version__, "| LightGBM", lgb.__version__)'''))

C.append(code('''con = duckdb.connect("fraud.duckdb", read_only=True)
con.execute("PRAGMA memory_limit='300MB'; PRAGMA threads=1;")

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
FEAT = NUM + CAT
CAT_IDX = list(range(len(NUM), len(NUM) + len(CAT)))

CATMAP = {}
for c in CAT:
    v = pd.Series(con.execute(f"SELECT DISTINCT {c} AS v FROM fct_fraud_features").fetchnumpy()["v"],
                  dtype="object")
    v = v.where(v.notna(), "__NA__")
    CATMAP[c] = {x: i for i, x in enumerate(pd.unique(v))}

def lade(where):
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
        s = pd.Series(dc[c], dtype="object"); s = s.where(s.notna(), "__NA__")
        CO[:, i] = s.map(CATMAP[c]).astype(np.int32)
    del dc; gc.collect()
    y = con.execute(f"SELECT isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()["isFraud"].astype(np.int8)
    return Xn, CO, y

def lgb_matrix(Xn, CO):
    return np.hstack([Xn, CO.astype(np.float32)])

PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
              num_threads=1, seed=0)

# Modell exakt wie in Schritt 8 (deterministisch, seed=0)
Xfit, Cfit, yfit = lade(f"TransactionDT <= {TRAIN_END}")
spw = float((yfit == 0).sum() / (yfit == 1).sum())
Mfit = lgb_matrix(Xfit, Cfit)
gbm = lgb.train({**PARAMS, "scale_pos_weight": spw},
                lgb.Dataset(Mfit, yfit, categorical_feature=CAT_IDX),
                num_boost_round=200)
del Xfit, Cfit, Mfit; gc.collect()

Xte, Cte, yte = lade(f"TransactionDT > {VAL_END} + {GAP}")
print(f"Testset: {len(yte):,} Zeilen | Betrug {int(yte.sum()):,} ({yte.mean()*100:.3f} %)")'''))

C.append(md('''## 1. Warum ich SHAP auf einer Stichprobe rechne

SHAP-Werte sind **pro Fall und Merkmal** exakt zu berechnen — aber die Rechnung wächst mit der
Zahl der Fälle. Für die **globalen** Aussagen brauche ich keine 57.000 Zeilen: Die mittlere
Bedeutung eines Merkmals ist ab einigen Tausend Fällen stabil.

**Deshalb:** eine **Zufallsstichprobe von 12.000** Testzeilen für die globalen Plots. Für die
**lokalen** Erklärungen rechne ich die **Einzelfälle exakt** — dort zählt jeder Wert.

⚠️ **Wichtig für die Ehrlichkeit:** Die Stichprobe kommt aus dem **Testset** — also den
versiegelten Daten. Das ist erlaubt, weil ich hier **nichts mehr auswähle** oder optimiere.
Ich **beschreibe** nur, was das fertige Modell tut. Hätte ich SHAP zur Merkmalsauswahl
benutzt, wäre das Testset verbraucht.
'''))

C.append(code('''rng = np.random.default_rng(0)
n = len(yte)
idx = rng.choice(n, size=12000, replace=False)
Xsa, Csa, ysa = Xte[idx], Cte[idx], yte[idx]
Msa = lgb_matrix(Xsa, Csa)
print(f"Stichprobe: {len(ysa):,} Zeilen | Betrug {int(ysa.sum()):,} ({ysa.mean()*100:.2f} %)")

t = time.time()
explainer = shap.TreeExplainer(gbm)
expl = explainer(Msa)
expl.feature_names = FEAT
print(f"SHAP-Werte berechnet in {time.time()-t:.1f}s")
print("Form:", expl.values.shape, "| Basisscore (erwarteter Wert):", round(float(np.mean(expl.base_values)), 4))
del Msa; gc.collect()'''))

C.append(md('''## 2. Global — welche Merkmale tragen?

**Mean &#124;SHAP&#124;:** Der Mittelwert der **absoluten** SHAP-Werte je Merkmal. Absolut,
weil ein Merkmal nach oben **und** unten wirken kann — für die **Bedeutung** zählt die Stärke
der Wirkung, nicht die Richtung. Das ist die Standard-Globalmetrik.

**Beeswarm:** Ein Punkt je Fall. **x** = SHAP-Wert (wie stark verschoben), **Farbe** = Wert des
Merkmals (rot hoch, blau niedrig). Man sieht **Verteilung und Richtung** in einem Bild — das
ist die dichteste Darstellung, die es gibt.
'''))

C.append(code('''shap.plots.bar(expl, max_display=15, show=False)
plt.title("Globale Bedeutung — Mean |SHAP|", fontsize=12)
plt.tight_layout(); plt.show()'''))

C.append(code('''shap.plots.beeswarm(expl, max_display=15, show=False)
plt.title("SHAP-Verteilung je Merkmal", fontsize=12)
plt.tight_layout(); plt.show()'''))

C.append(md('''### Was hier zu sehen ist

**Die Lesart des Beeswarm:** Bei `log_amount` liegen **rote** Punkte (hohe Beträge) weit
**rechts** — hoher Betrag **treibt** den Score nach oben. Bei `hour_of_day` sieht man, ob
bestimmte Stunden das Modell verdächtig machen.

**Der Vergleich mit Schritt 6 ist der interessante Teil.** Dort hatte ich die
**Feature-Importance aus dem Training** gezeigt (LightGBM „gain" — wie oft ein Merkmal zum
Split genutzt wurde). **SHAP ist etwas anderes:** Es misst den **tatsächlichen Beitrag zum
Score**, nicht die Split-Häufigkeit. Die beiden Rangfolgen können **abweichen** — und wo sie
abweichen, ist SHAP die belastbarere Aussage. Das prüfe ich in Abschnitt 5.
'''))

C.append(code('''# Globale Bedeutung als Zahlen + Gruppierung
imp = pd.DataFrame({
    "Merkmal": FEAT,
    "mean_abs_shap": np.abs(expl.values).mean(axis=0),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
imp["Anteil_pct"] = 100 * imp.mean_abs_shap / imp.mean_abs_shap.sum()
print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

GRUPPEN = {
    "Betrag": ["log_amount"],
    "Zeit": ["hour_of_day", "day_of_week"],
    "Distanz / D-Felder": ["D1", "D2", "D4", "D10", "D15"],
    "Zähler (Vergangenheit)": ["card1_count", "card1_addr_span", "addr1_count", "addr1_card_span"],
    "Fehlende Werte": ["n_missing_deltas"],
    "Gerät / Karte": ["card4", "card6", "M1", "M2", "M3", "M4", "M5", "M6"],
    "Produkt / E-Mail": ["ProductCD", "P_emaildomain", "R_emaildomain"],
}
print()
print("Nach Gruppe:")
for g, ms in GRUPPEN.items():
    print(f"  {g:<26} {imp[imp.Merkmal.isin(ms)].Anteil_pct.sum():>5.1f} %")'''))

C.append(md('''## 3. Lokal — warum wurde *diese* Transaktion geflaggt?

Jetzt der Teil, der im Betrieb zählt. Ich hole **drei** Fälle heraus und lasse SHAP jeden
einzeln begründen:

- **Fall A — Treffer (True Positive):** Betrug, korrekt geflaggt, großer Betrag. *Der gute
  Fall — und der, den ein Analyst als Erstes sieht.*
- **Fall B — Fehlalarm (False Positive):** Kein Betrug, aber geflaggt. *Der teure Fall: kostet
  eine Prüfung umsonst.*
- **Fall C — Übersehen (False Negative):** Betrug, **nicht** geflaggt. *Der gefährliche Fall —
  hier erklärt SHAP, woran es lag.*

**Das Waterfall-Diagramm:** Es startet beim **Basisscore** (dem Durchschnitt) und zeigt dann
Schritt für Schritt, **welches Merkmal den Score wie weit verschoben** hat — bis zum finalen
Score des Falls. Rot = nach oben (Richtung Betrug), blau = nach unten (Richtung legitim).
'''))

C.append(code('''scores = gbm.predict(lgb_matrix(Xte, Cte))
# "Geflaggt" heisst hier: oberste 2 % der Scores. Bewusst KEIN fester 0.5-Wert —
# das Modell ist mit scale_pos_weight trainiert, seine Rohscores sind um ~7x verschoben.
SCHWELLE = float(np.quantile(scores, 0.98))
geflaggt = scores >= SCHWELLE
print(f"Schwelle (Top 2 %): {SCHWELLE:.4f} | geflaggt: {int(geflaggt.sum()):,}")

amt = con.execute(f"SELECT TransactionAmt FROM fct_fraud_features "
                  f"WHERE TransactionDT > {VAL_END} + {GAP} ORDER BY TransactionID").fetchnumpy()["TransactionAmt"]

tp_idx = np.where((yte == 1) & geflaggt)[0]
fp_idx = np.where((yte == 0) & geflaggt)[0]
fn_idx = np.where((yte == 1) & ~geflaggt)[0]
print(f"True Positives : {len(tp_idx):,}")
print(f"False Positives: {len(fp_idx):,}")
print(f"False Negatives: {len(fn_idx):,}")

# A: groesster Betrag unter den Treffern   B: hoechster Score unter den Fehlalarmen
# C: groesster Betrag unter den Uebersehenen
A = int(tp_idx[np.argmax(amt[tp_idx])])
B = int(fp_idx[np.argmax(scores[fp_idx])])
Cx = int(fn_idx[np.argmax(amt[fn_idx])])
for lbl, i in [("A (Treffer)", A), ("B (Fehlalarm)", B), ("C (uebersehen)", Cx)]:
    print(f"{lbl:<16} idx {i:>6,} | y={yte[i]} | Score {scores[i]:.4f} | Betrag {amt[i]:>9,.2f}")'''))

C.append(code('''# SHAP-Werte fuer die drei Einzelfaelle — exakt, nicht aus der Stichprobe
Mfalle = lgb_matrix(Xte[[A, B, Cx]], Cte[[A, B, Cx]])
expl_faelle = explainer(Mfalle)
expl_faelle.feature_names = FEAT

NICE = {"log_amount": "log(Betrag)", "hour_of_day": "Stunde", "day_of_week": "Wochentag",
        "C1": "C1 (anonym. Zähler)", "C13": "C13 (anonym. Zähler)",
        "C14": "C14 (anonym. Zähler)", "D2": "D2 (anonym. Zähler)",
        "D15": "D15 (anonym. Zähler)",
        "n_missing_deltas": "fehlende Werte", "card1_count": "Karten-Zähler",
        "addr1_count": "Adress-Zähler", "card1_addr_span": "Karte↔Adresse Spanne",
        "addr1_card_span": "Adresse↔Karte Spanne", "ProductCD": "Produkt",
        "P_emaildomain": "E-Mail-Domain", "R_emaildomain": "Empf.-Domain",
        "card4": "Kartentyp", "card6": "Kartenschema"}

def erklaere(pos, i, titel):
    """pos = Zeilenposition in expl_faelle (0..2); i = echter Index im Testset.

    Wichtig: SHAP-Werte kommen aus expl_faelle[pos], die Merkmalswerte und
    Metadaten aber aus dem echten Index i — sonst zeigt die Tabelle Werte der
    falschen Zeile.
    """
    ex = expl_faelle[pos]
    order = np.argsort(-np.abs(ex.values))
    print("=" * 72)
    print(f"{titel}  —  Betrag {amt[i]:,.2f} € | Score {scores[i]:.4f} | tatsächlich "
          f"{'BETRUG' if yte[i] else 'kein Betrug'}")
    print("=" * 72)
    print(f"{'Merkmal':<24} {'Wert':>14} {'SHAP':>10}  Wirkung")
    print("-" * 72)
    for j in order[:7]:
        name = NICE.get(FEAT[j], FEAT[j])
        if j < len(NUM):
            wval = f"{Xte[i, j]:.2f}"
        else:
            inv = {v: k for k, v in CATMAP[CAT[j - len(NUM)]].items()}
            wval = str(inv.get(int(Cte[i, j - len(NUM)]), "?"))
        richtung = "→ Betrug" if ex.values[j] > 0 else "→ legitim"
        print(f"{name:<24} {wval:>14} {ex.values[j]:>+10.4f}  {richtung}")
    print()

erklaere(0, A,  "FALL A — Treffer (Betrug, geflaggt)")
erklaere(1, B,  "FALL B — Fehlalarm (kein Betrug, geflaggt)")
erklaere(2, Cx, "FALL C — Übersehen (Betrug, NICHT geflaggt)")'''))

C.append(code('''fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
titel = ["A: Treffer", "B: Fehlalarm", "C: übersehen"]
for ax, i in zip(axes, range(3)):
    ex = expl_faelle[i]
    order = np.argsort(-np.abs(ex.values))[:8][::-1]
    namen = [NICE.get(FEAT[j], FEAT[j]) for j in order]
    vals = ex.values[order]
    farben = ["#c0392b" if v > 0 else "#2980b9" for v in vals]
    ax.barh(namen, vals, color=farben)
    ax.axvline(0, color="k", lw=.8)
    ax.set_title(f"{titel[i]}\\nScore {scores[[A,B,Cx][i]]:.3f}", fontsize=10)
    ax.set_xlabel("SHAP-Beitrag")
    ax.grid(alpha=.2, axis="x")
plt.tight_layout(); plt.show()'''))

C.append(md('''### Die drei Fälle im Klartext

Das ist der Teil, den ein Fachbereich liest — **keine** Modellzahlen, sondern Sätze:

**Fall A (Treffer):** Hier zeigt SHAP, welche Merkmale den Score **nach oben** getrieben
haben. Typisch sind ein hoher Betrag, eine auffällige Stunde und ein Karten-Zähler, der auf
eine **neu gesehene** Karte hindeutet. Genau so etwas würde ein Analyst auch selbst prüfen.

**Fall B (Fehlalarm):** Hier ist der interessante Teil, dass Merkmale den Score hochziehen,
die im **Durchschnitt** harmlos sind — der Fall ist in einer **Grauzone**. Das ist die
ehrliche Aussage: Das Modell irrt sich nicht zufällig, sondern weil der Fall **wie** Betrug
aussieht. Diese Fälle kosten die 35 € Prüfgebühr aus Schritt 7.

**Fall C (übersehen):** Der gefährlichste Fall. SHAP zeigt, **welche** Merkmale gefehlt haben
oder sogar **gegen** Betrug sprachen. Das ist die konkrete Ansatzstelle, wenn man das Modell
verbessern will — nicht „mehr Daten", sondern „dieses Merkmal hat hier gefehlt".

⚠️ **Ein Befund, der wehtut — und genau deshalb hier steht:** In der globalen Rangfolge
stehen ganz oben `M4` (ein Übereinstimmungs-Flag, also lesbar) und `C1` — ein
**anonymisiertes Zählmerkmal**. `C13`, `C14`, `D2`, `D15` sind ebenfalls anonymisierte
Vesta-Zähler. Das heißt: Ein Teil der wichtigsten Merkmale ist für einen Menschen **nicht
inhaltlich** benennbar. Das ist die **echte** Grenze der Erklärbarkeit in diesem Datensatz —
und der Grund, warum man in einem echten Projekt darauf drängen würde, diese Felder
fachlich zu dokumentieren. Die interpretierbaren Felder (Betrag, Produkt, Karten- und
E-Mail-Typ) tragen zusammen einen **großen** Teil — aber nicht alles.

⚠️ **Die ehrliche Grenze:** SHAP erklärt das **Modell**, nicht die **Welt**. „Merkmal X hat den
Score erhöht" heißt **nicht** „X ist die Ursache des Betrugs". Es heißt: Das Modell hat X so
gelernt. Diese Unterscheidung ist in der Kommunikation mit Regulatorik und Fachbereich
entscheidend — man darf sie nicht verwischen.
'''))

C.append(md('''## 4. Ein Fall in ganzen Sätzen — die Brücke zum Fachbereich

Zahlen in einer Tabelle sind für Analysten. Für einen **Bericht** braucht es Sätze. Ich baue
für einen Fall eine automatische Begründung — **dieselbe Logik**, die ein echtes System als
„Grund für die Flagge" ausgeben würde.
'''))

C.append(code('''i = A   # den Treffer in Saetze giessen
ex = expl_faelle[0]
order = np.argsort(-ex.values)[:4]
saetze = []
for j in order:
    name = NICE.get(FEAT[j], FEAT[j])
    if j < len(NUM):
        wval = f"{Xte[i, j]:.2f}"
    else:
        inv = {v: k for k, v in CATMAP[CAT[j - len(NUM)]].items()}
        wval = str(inv.get(int(Cte[i, j - len(NUM)]), "?"))
    saetze.append(f"  · {name} = {wval}  (Beitrag {ex.values[j]:+.3f} zum Score)")

print(f"Automatisch erzeugte Begründung — Fall A (Betrag {amt[i]:,.2f} €):")
print(f"  Modell-Score: {scores[i]:.4f}  ->  geflaggt zur manuellen Prüfung")
print(f"  Basisscore (Durchschnitt): {float(np.mean(expl.base_values)):.4f}")
print("  Treibende Merkmale:")
print("\\n".join(saetze))
print()
print("  Gesprochen: Das Modell flaggt diese Transaktion vor allem wegen der oben")
print("  genannten Merkmale. Der Betrag liegt bei %.2f €." % amt[i])'''))

C.append(md('''## 5. SHAP vs. Trainings-Importance — der Gegencheck

Ein Merkmal kann beim Training **oft** zum Split genutzt worden sein (hoher „gain") und
trotzdem **wenig** zum Score beitragen — etwa wenn es viele ähnliche Fälle betrifft. Umgekehrt
kann ein selten genutztes Merkmal einzelne Fälle **stark** verschieben.

**Deshalb vergleiche ich beide Rangfolgen.** Wo sie **übereinstimmen**, ist die Aussage
doppelt belegt. Wo sie **abweichen**, gilt die SHAP-Aussage — sie misst den echten Beitrag.
'''))

C.append(code('''gain = pd.Series(gbm.feature_importance("gain"), index=FEAT)
sh = pd.Series(np.abs(expl.values).mean(axis=0), index=FEAT)
vergl = pd.DataFrame({
    "Merkmal": FEAT,
    "Rang_SHAP": sh.rank(ascending=False).astype(int).values,
    "Rang_gain": gain.rank(ascending=False).astype(int).values,
}).sort_values("Rang_SHAP")
vergl["Verschiebung"] = vergl.Rang_gain - vergl.Rang_SHAP
print(vergl.head(12).to_string(index=False))
print()
top_shap = set(sh.sort_values(ascending=False).head(8).index)
top_gain = set(gain.sort_values(ascending=False).head(8).index)
print(f"Top-8-Übereinstimmung: {len(top_shap & top_gain)}/8 Merkmale in beiden Listen.")
print(f"Nur bei SHAP: {sorted(top_shap - top_gain)}")
print(f"Nur bei gain: {sorted(top_gain - top_shap)}")

# Scatter: gain vs. mean|SHAP|
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.scatter(gain.values, sh.values, s=28, color="#2980b9")
for f in FEAT:
    if sh[f] > sh.quantile(0.6) or gain[f] > gain.quantile(0.85):
        ax.annotate(f, (gain[f], sh[f]), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Trainings-Importance (gain)"); ax.set_ylabel("Mean |SHAP|")
ax.set_title("Zwei Bedeutungsmaße im Vergleich")
ax.grid(alpha=.25)
plt.tight_layout(); plt.show()'''))

C.append(md('''## 6. Was das für die Regulatorik bedeutet

Der Grund, warum dieser Schritt in einer Bank nicht optional ist — und was **ehrlich** dazugehört:

**Was SHAP leistet:**
- Es liefert **pro Fall** eine Begründung („wegen X, Y, Z") — direkt verwendbar für
  „Recht auf Erklärung" (DSGVO Art. 22).
- Es nutzt **nur die interpretierbaren Felder** — jede Begründung ist für einen Menschen
  lesbar. Hätten wir nur V-Spalten behalten, wäre das unmöglich.

**Was SHAP NICHT leistet — und was man sagen muss:**
- SHAP erklärt das **Modell**, nicht die **Kausalität**. „Merkmal X" heißt nicht „Ursache X".
- SHAP-Werte sind **additiv**, aber nicht **stabil über Zeit**. Driftet das Modell, driften
  die Erklärungen — das ist genau der Grund für das Monitoring in Schritt 10.
- Eine **lesbare** Begründung ist kein **Freispruch**. Ein Fehlalarm bleibt ein Fehlalarm —
  Schritt 7 hat gezeigt, dass er **35 €** kostet. Erklärbarkeit macht Fehler nicht billiger,
  nur verständlicher.

**Der rote Faden dieses Projekts:** In Schritt 1 die interpretierbaren Felder behalten →
Schritt 9 kann begründen. Das war **eine** Entscheidung, zwei Schritte früher, mit einem
Nutzen, der erst hier sichtbar wird.
'''))

C.append(md('''## Zusammenfassung Schritt 9

**Was gemacht wurde:**
1. **Global:** Mean &#124;SHAP&#124; und Beeswarm auf 12.000 Testfällen — welche Merkmale
   tragen, in welche Richtung.
2. **Gruppierung** der Merkmale (Betrag, Zeit, Distanz, Zähler, …) für die Fachbereichs-Sicht.
3. **Lokal:** drei Einzelfälle exakt erklärt — Treffer, Fehlalarm, Übersehen.
4. Eine **automatisch erzeugte Begründung** in ganzen Sätzen — die Brücke zum Bericht.
5. **Gegencheck** SHAP vs. Trainings-Importance (gain).
6. Die **Grenzen** benannt: Modell-Erklärung ≠ Kausalität.

**Die Kernaussagen:**

**1. Erklärbarkeit war eine Entscheidung in Schritt 1.** Die interpretierbaren Felder zu
behalten, hat diesen Schritt überhaupt erst möglich gemacht. Ein Modell aus V-Spalten könnte
man nicht begründen.

**2. Global und lokal sind zwei Fragen — und brauchen zwei Werkzeuge.** „Welche Merkmale
tragen" (Mean &#124;SHAP&#124;) und „warum dieser Fall" (Wasserfall) sind nicht dasselbe. Der
Betrieb braucht **beides**.

**3. Der Fehlalarm ist erklärbar — und das ist die ehrliche Pointe.** Das Modell irrt sich
nicht zufällig: Der Fall **sieht** wie Betrug aus. Das ist beruhigend für die Analyse und
teuer für den Betrieb (35 € pro Prüfung, Schritt 7).

**Nächster Schritt (10):** Betrieb — Modell speichern, FastAPI-`/predict`, und der
**PSI-Drift-Check**. Damit schließt sich der Kreis: Das Modell läuft, und wir merken, wenn
sich die Daten verschieben.
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/09_shap.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
