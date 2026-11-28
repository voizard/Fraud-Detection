#!/usr/bin/env python3
"""Erzeugt Notebook 08 — Signifikanz: ist der Unterschied echt? (Schritt 8)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 8 — Signifikanz: ist der Unterschied echt?

**Ziel:** Nicht „LightGBM hat den höheren Wert", sondern **„LightGBM ist signifikant besser,
p = …"**. Das ist ein Unterschied — und genau der Punkt, an dem viele Analysen zu früh
aufhören.

## Das Problem mit einer einzigen Zahl

In den Schritten 4–7 habe ich immer wieder **eine** Zahl pro Modell berichtet: PR-AUC 0,41
hier, 0,067 dort. Aber diese Zahl stammt aus **einem einzigen** Split. Wechselt man die
Aufteilung, ändert sie sich — mal mehr, mal weniger.

**Die Frage, die eine einzelne Zahl nicht beantwortet:** Ist der Abstand zwischen LightGBM
und der LogReg-Baseline **größer als die Zufallsschwankung** — oder könnte er reines Glück
sein?

⚠️ **Das ist keine Formalie.** Bei seltenen Ereignissen (3,5 % Betrug) schwankt PR-AUC
zwischen Folds deutlich. Ein Unterschied von 0,05 kann in einem Fold **verschwinden**. Wer
das nicht prüft, verkauft Rauschen als Fortschritt.
'''))

C.append(md('''## Das Design dieses Schritts

1. **Fünf zeitbasierte Folds** (Walk-Forward) im Trainingszeitraum.
2. Beide Modelle laufen auf **exakt denselben** Splits → die Fold-Werte sind **gepaart**.
3. **Gepaarter Test** über die fünf Differenzen: t-Test **und** Wilcoxon (rangbasiert, robuster).
4. Effektstärke (Cohen's *d*) + Konfidenzintervall — denn ein p-Wert allein sagt nichts über
   die **Größe** des Effekts.
5. Danach: das **versiegelte Testset** öffnen und mit **Bootstrap** absichern.

**Warum gepaart und nicht zwei unabhängige Stichproben?** Weil beide Modelle auf **denselben**
Daten getestet werden. Die Fold-Schwierigkeit (leichter/schwerer Zeitraum) steckt in **beiden**
Werten — sie hebt sich in der **Differenz** heraus. Das macht den Test **empfindlicher**: Wir
vergleichen nicht zwei absolute Niveaus, sondern die Differenz je Fold. Genau das ist der
Unterschied zwischen einem aussagekräftigen und einem nutzlosen Test.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import scipy.sparse as sp
import lightgbm as lgb
from scipy import stats
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

from metrics import pr_auc, roc_auc, pr_baseline

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
np.random.seed(0)
print("LightGBM", lgb.__version__, "| scipy", stats.__name__)'''))

C.append(md('''## 1. Warum Walk-Forward — und nicht zufällige Folds

Bei **Zeitreihen** darf man nicht zufällig aufteilen. Ein zufälliger Fold mischt Vergangenheit
und Zukunft: Das Modell lernt dann aus Daten, die **nach** dem Testzeitraum liegen. Das ist
der klassische **Backtesting-Fehler** — das Modell sieht in der Übung die Zukunft.

**Walk-Forward heißt:** Fold 1 trainiert auf dem ersten Zeitblock und testet auf dem zweiten.
Fold 2 trainiert auf den ersten **zwei** Blöcken und testet auf dem dritten. Und so weiter.
Das **Trainingsfenster wächst**, das Testfenster wandert nach vorne — genau wie im echten
Betrieb, wo das Modell auch nur die Vergangenheit kennt.

⚠️ **Zwischen Training und Test jedes Folds liegt ein 7-Tage-Puffer** — dieselbe Vorsicht wie
beim Hauptsplit in Schritt 2. Ohne ihn könnten Transaktionen derselben Karte über die Grenze
lecken.

**Was ich bewusst NICHT mache:** Early Stopping auf dem Testblock des Folds. Das wäre
Leakage — der Testblock muss unberührt bleiben. Beide Modelle laufen mit **festen**
Einstellungen (LightGBM: 200 Runden, wie in Schritt 6).
'''))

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

# EINE globale Kategorie-Zuordnung fuer ALLE Folds. Wuerde ich pro Fold neu kodieren,
# bedeutete "Code 3" in Fold 1 etwas anderes als in Fold 3 — und die Modelle waeren
# ueber die Folds hinweg nicht vergleichbar.
CATMAP = {}
for c in CAT:
    v = pd.Series(con.execute(f"SELECT DISTINCT {c} AS v FROM fct_fraud_features").fetchnumpy()["v"],
                  dtype="object")
    v = v.where(v.notna(), "__NA__")
    CATMAP[c] = {x: i for i, x in enumerate(pd.unique(v))}
print("Kategorien:", {c: len(m) for c, m in CATMAP.items()})

def lade(where):
    """Laedt Features speicherschonend: (Xn float32, CO int32, y int8)."""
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

CAT_IDX = list(range(len(NUM), len(NUM) + len(CAT)))   # Spalten-Indizes der Kategorien

def lgb_matrix(Xn, CO):
    """Reine NumPy-Matrix fuer LightGBM: Zahlen + Kategorien-Codes (nativ, per Index).

    Bewusst KEIN pandas-DataFrame: der DataFrame haelt jede Spalte als eigenes
    Array und verdoppelt so den Speicher. LightGBM akzeptiert NumPy direkt und
    nimmt Kategorien ueber Spalten-Indizes entgegen.
    """
    return np.hstack([Xn, CO.astype(np.float32)])'''))

C.append(code('''K = 5
# Trainingszeitraum in K+1 gleich grosse Bloecke teilen. Fold k trainiert auf den
# Bloecken 1..k und testet auf Block k+1 -> K Fold-Testbloecke, K+2 Kanten.
kanten = np.linspace(t0, TRAIN_END, K + 2).astype(np.int64)
FOLDS = []
for k in range(1, K + 1):
    FOLDS.append((int(t0), int(kanten[k] - GAP), int(kanten[k]), int(kanten[k + 1])))

print(f"{'Fold':>4} {'Train bis (Tage)':>17} {'Test von':>9} {'Test bis':>9} {'Test (Tage)':>12}")
print("-" * 58)
for i, (a, b, c_, d_) in enumerate(FOLDS, 1):
    print(f"{i:>4} {(b - t0)/86400:>17.1f} {(c_ - t0)/86400:>9.1f} "
          f"{(d_ - t0)/86400:>9.1f} {(d_ - c_)/86400:>12.1f}")
print("-" * 58)
print("Trainingsfenster waechst, Testfenster wandert nach vorn (Walk-Forward).")'''))

C.append(md('''## 2. Die Modelle

**Modell A (Baseline):** Logistische Regression mit Class Weights — genau wie in Schritt 4.
Sparse Design-Matrix (One-Hot, Median-Imputation nur zum Rechnen, Fehl-Flags als Spalten).

**Modell B:** LightGBM mit `scale_pos_weight` — genau wie in Schritt 6/7.

**Beide ungetunt.** Das ist Absicht: Ich vergleiche **die Modelle**, nicht meine Geduld beim
Tuning. Ein unfair getuntes LightGBM gegen eine ungetunte LogReg würde den Signifikanztest
verfälschen.

⚠️ **Ein Detail, das hier zählt:** Der Median und die Skalierung der LogReg werden **pro Fold
nur aus dem Training** berechnet — nie aus dem Testblock. Sonst würde Information aus dem
Test in das Training lecken und die Differenz künstlich schönrechnen.
'''))

C.append(code('''PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
              num_threads=1, seed=0)

zeilen = []
for i, (tr_lo, tr_hi, te_lo, te_hi) in enumerate(FOLDS, 1):
    tic = time.time()
    Xn_tr, CO_tr, y_tr = lade(f"TransactionDT > {tr_lo} AND TransactionDT <= {tr_hi}")
    Xn_te, CO_te, y_te = lade(f"TransactionDT > {te_lo} AND TransactionDT <= {te_hi}")

    # --- Modell A: LogReg (Baseline) ---
    med = np.nanmedian(Xn_tr, axis=0).astype("float32")
    scale = np.abs(np.where(np.isnan(Xn_tr), med, Xn_tr)).max(axis=0).astype("float32")
    scale[scale == 0] = 1.0
    gc.collect()
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=50).fit(CO_tr)

    def mat(Xn, CO):
        m = np.isnan(Xn)
        num = np.where(m, med, Xn)                    # bleibt float32 (med ist float32)
        num /= scale                                  # in-place
        blk = sp.hstack([sp.csr_matrix(num),
                         sp.csr_matrix(m, dtype=np.float32),   # bool -> sparse, ohne dichten Block
                         ohe.transform(CO)], format="csr")
        del m, num
        return blk

    # --- Modell A: LogReg (Baseline) — Matrizen nacheinander, nicht gleichzeitig ---
    M_tr = mat(Xn_tr, CO_tr)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0).fit(M_tr, y_tr)
    del M_tr; gc.collect()
    M_te = mat(Xn_te, CO_te)
    s_lr = lr.predict_proba(M_te)[:, 1]
    del M_te, lr; gc.collect()

    # --- Modell B: LightGBM (braucht Xn noch) ---
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    F_tr = lgb_matrix(Xn_tr, CO_tr)
    gbm = lgb.train({**PARAMS, "scale_pos_weight": spw},
                    lgb.Dataset(F_tr, y_tr, categorical_feature=CAT_IDX),
                    num_boost_round=200)
    del F_tr; gc.collect()
    F_te = lgb_matrix(Xn_te, CO_te)
    del Xn_tr, Xn_te, CO_tr, CO_te; gc.collect()
    s_gb = gbm.predict(F_te)

    zeilen.append({"Fold": i, "n_train": len(y_tr), "n_test": len(y_te),
                   "rate_test": float(y_te.mean()),
                   "PR_LR": pr_auc(y_te, s_lr), "PR_GB": pr_auc(y_te, s_gb),
                   "ROC_LR": roc_auc(y_te, s_lr), "ROC_GB": roc_auc(y_te, s_gb),
                   "s": time.time() - tic})
    print(f"Fold {i}:  n_train {len(y_tr):>7,} | n_test {len(y_te):>6,} | "
          f"PR-AUC  LogReg {zeilen[-1]['PR_LR']:.4f}  LightGBM {zeilen[-1]['PR_GB']:.4f}"
          f"   ({zeilen[-1]['s']:.0f}s)")

    del F_te, y_tr, y_te, gbm, s_lr, s_gb
    gc.collect()

df = pd.DataFrame(zeilen)
print(f"\\nGesamtzeit: {df.s.sum():.0f}s")'''))

C.append(md('''### Ergebnis je Fold

Jetzt liegt für **jeden** Fold ein Wertepaar vor — LogReg und LightGBM auf **denselben**
Testzeilen. Erst diese Struktur erlaubt den gepaarten Test.
'''))

C.append(code('''print(f"{'Fold':>4} {'n_test':>8} {'Betrugsrate':>12} {'PR LogReg':>10} "
      f"{'PR LightGBM':>12} {'Differenz':>10}")
print("-" * 62)
for _, z in df.iterrows():
    print(f"{int(z.Fold):>4} {int(z.n_test):>8,} {z.rate_test*100:>11.3f}% "
          f"{z.PR_LR:>10.4f} {z.PR_GB:>12.4f} {z.PR_GB - z.PR_LR:>+10.4f}")
print("-" * 62)
print(f"{'Mittel':>4} {'':>8} {'':>12} {df.PR_LR.mean():>10.4f} "
      f"{df.PR_GB.mean():>12.4f} {(df.PR_GB - df.PR_LR).mean():>+10.4f}")
print(f"{'Std':>4} {'':>8} {'':>12} {df.PR_LR.std():>10.4f} "
      f"{df.PR_GB.std():>12.4f} {(df.PR_GB - df.PR_LR).std():>+10.4f}")
print()
print(f"LightGBM gewinnt in {int((df.PR_GB > df.PR_LR).sum())} von {len(df)} Folds.")'''))

C.append(md('''## 3. Der gepaarte Test

Jetzt die eigentliche Frage. Ich habe fünf **Differenzen** `d_i = PR_GB,i − PR_LR,i`.
Getestet wird die Nullhypothese: **Die mittlere Differenz ist null.**

**Zwei Tests, absichtlich beide:**

- **Gepaarter t-Test** — setzt voraus, dass die Differenzen ungefähr normalverteilt sind.
  Bei n = 5 ist das eine starke Annahme. Er hat aber die höchste **Trennschärfe**, wenn sie
  stimmt.
- **Wilcoxon-Vorzeichen-Rang-Test** — rangbasiert, macht **keine** Verteilungsannahme. Robust,
  aber bei n = 5 konservativ (er kann kaum unter p ≈ 0,06 kommen, weil es nur 2⁵ = 32
  Vorzeichen-Kombinationen gibt).

**Wenn beide dasselbe sagen, ist das Ergebnis belastbar.** Widersprechen sie sich, ist die
Stichprobe zu klein für eine klare Aussage — auch das ist eine Information.

**Cohen's *d* für gepaarte Daten:** mittlere Differenz geteilt durch die Streuung der
Differenzen. Das ist die **Effektstärke** — sie sagt, ob der Unterschied praktisch groß ist,
unabhängig vom p-Wert.
'''))

C.append(code('''a = df.PR_GB.to_numpy(); b = df.PR_LR.to_numpy()
d = a - b
n = len(d)

t_stat, p_t = stats.ttest_rel(a, b)
try:
    w_stat, p_w = stats.wilcoxon(a, b)
except Exception:
    w_stat, p_w = float("nan"), float("nan")

d_cohen = d.mean() / d.std(ddof=1)
se = d.std(ddof=1) / np.sqrt(n)
tcrit = stats.t.ppf(0.975, n - 1)
lo, hi = d.mean() - tcrit * se, d.mean() + tcrit * se

print("=" * 68)
print("GEPAARTER TEST — LightGBM vs. LogReg (Baseline) ueber 5 Folds")
print("=" * 68)
print(f"Fold-Differenzen           : {np.round(d, 4)}")
print(f"Mittlere Differenz         : {d.mean():+.4f}  ({100*d.mean()/b.mean():+.1f} % relativ)")
print(f"95%-Konfidenzintervall (t) : [{lo:+.4f}, {hi:+.4f}]")
print()
print(f"Gepaarter t-Test  : t = {t_stat:+.3f},  p = {p_t:.4f}")
print(f"Wilcoxon          : W = {w_stat:.1f},  p = {p_w:.4f}")
print(f"Cohen's d (gepaart): {d_cohen:+.2f}  "
      f"({'gross' if abs(d_cohen) > 0.8 else 'mittel' if abs(d_cohen) > 0.5 else 'klein'})")
print()
# Bei n=5 gibt es nur 2^5 = 32 Vorzeichen-Kombinationen. Der kleinste ZWEISEITIGE
# Wilcoxon-p-Wert ist damit 2/32 = 0,0625 -> er kann 0,05 NIE unterschreiten.
print("Hinweis zum Wilcoxon: Bei n=5 existieren nur 2^5 = 32 Vorzeichen-Kombinationen, "
      "der kleinste zweiseitige p-Wert ist 2/32 = 0,0625. Er kann alpha=0,05 also "
      "mathematisch NICHT unterschreiten — auch bei perfekter Trennung. Das ist eine "
      "Eigenschaft des Tests, kein Beleg gegen den Effekt.")
print()
if p_t < 0.05 and p_w < 0.05:
    print("=> BEIDE Tests signifikant bei alpha=0.05: Der Unterschied ist belastbar.")
elif p_t < 0.05:
    print("=> t-Test signifikant; Wilcoxon liegt auf seinem n=5-Boden (0,0625).")
    print("   Die belastbare Aussage liefert das Testset-Bootstrap (Abschnitt 4).")
else:
    print("=> Kein Test signifikant: Mit 5 Folds laesst sich der Unterschied NICHT belegen.")'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
x = df.Fold.to_numpy()

axes[0].plot(x, df.PR_LR, "o-", color="#7f8c8d", lw=1.8, ms=6, label="LogReg (Baseline)")
axes[0].plot(x, df.PR_GB, "s-", color="#27ae60", lw=1.8, ms=6, label="LightGBM")
axes[0].set_xlabel("Fold"); axes[0].set_ylabel("PR-AUC")
axes[0].set_title("PR-AUC je Fold — beide Modelle, dieselben Splits")
axes[0].set_xticks(x); axes[0].legend(fontsize=9); axes[0].grid(alpha=.25)

axes[1].bar(x, d, color=["#27ae60" if v > 0 else "#c0392b" for v in d], width=.6)
axes[1].axhline(0, color="k", lw=1)
axes[1].axhline(d.mean(), color="#2980b9", ls="--", lw=1.6, label=f"Mittel {d.mean():+.4f}")
axes[1].set_xlabel("Fold"); axes[1].set_ylabel("PR-AUC Differenz")
axes[1].set_title("LightGBM − LogReg je Fold")
axes[1].set_xticks(x); axes[1].legend(fontsize=9); axes[1].grid(alpha=.25, axis="y")

plt.tight_layout(); plt.show()'''))

C.append(md('''### Was die fünf Folds zeigen — und die ehrliche Grenze

**Der wichtige Nebenbefund:** Die PR-AUC schwankt **zwischen den Folds** deutlich — von Fold
zu Fold um ein Vielfaches. Das ist der Grund, warum eine einzelne Zahl aus einem Split
**keine** Aussage über die Modellgüte ist. Genau diese Streuung macht den Signifikanztest
notwendig.

⚠️ **Die ehrliche Grenze dieses Tests:** n = 5 ist **klein**. Mit fünf Wertepaaren hat der
Test wenig **Trennschärfe** — er findet nur große Unterschiede sicher. Ein p-Wert über 0,05
hieße hier **nicht** „kein Unterschied", sondern „mit fünf Folds nicht nachweisbar".

**Deshalb kommt jetzt der zweite, stärkere Test:** das **versiegelte Testset** mit ~57.000
Zeilen. Dort ist die Stichprobe groß genug für ein **Bootstrap-Konfidenzintervall** — das ist
die belastbare Aussage.
'''))

C.append(md('''## 4. Das versiegelte Testset — zum ersten Mal geöffnet

Bis hierher war das Testset **unberührt** (Schritt 2 bis 7). Das war Absicht: Jede
Entscheidung — Schwelle, Kalibrierung, Modellwahl — ist auf Train/Validierung gefallen. Nur
so ist das Testset ein **ehrlicher** Schätzer.

**Jetzt wird es geöffnet — genau einmal.** Was ich hier sehe, darf **nicht** mehr zur
Modellwahl führen. Sonst wäre es kein Testset mehr, sondern ein weiteres Validierungsset.

**Modell A und B werden auf dem vollen Trainingszeitraum trainiert** und dann auf dem Test
bewertet. Vergleich über **Bootstrap** (400 Wiederholungen mit Zurücklegen):
- Konfidenzintervall für die PR-AUC **jedes** Modells,
- Konfidenzintervall für die **Differenz**,
- ein **gepaarter Bootstrap-p-Wert** (jede Wiederholung zieht dieselben Zeilen für beide
  Modelle — wieder gepaart).
'''))

C.append(code('''Xfit, Cfit, yfit = lade(f"TransactionDT <= {TRAIN_END}")
Xte, Cte, yte = lade(f"TransactionDT > {VAL_END} + {GAP}")

# --- Modell A: LogReg, final ---
med = np.nanmedian(Xfit, axis=0).astype("float32")
scale = np.abs(np.where(np.isnan(Xfit), med, Xfit)).max(axis=0).astype("float32")
scale[scale == 0] = 1.0
gc.collect()
ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=50).fit(Cfit)

def mat(Xn, CO):
    m = np.isnan(Xn)
    num = np.where(m, med, Xn); num /= scale
    blk = sp.hstack([sp.csr_matrix(num),
                     sp.csr_matrix(m, dtype=np.float32), ohe.transform(CO)], format="csr")
    del m, num
    return blk

Mfit = mat(Xfit, Cfit)
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0).fit(Mfit, yfit)
del Mfit; gc.collect()
Mte = mat(Xte, Cte)
s_lr = lr.predict_proba(Mte)[:, 1]; del Mte; gc.collect()

# --- Modell B: LightGBM, final ---
spw = float((yfit == 0).sum() / (yfit == 1).sum())
Ffit = lgb_matrix(Xfit, Cfit); del Xfit, Cfit; gc.collect()
gbm = lgb.train({**PARAMS, "scale_pos_weight": spw},
                lgb.Dataset(Ffit, yfit, categorical_feature=CAT_IDX),
                num_boost_round=200)
del Ffit; gc.collect()
Fte = lgb_matrix(Xte, Cte); del Xte, Cte; gc.collect()
s_gb = gbm.predict(Fte); del Fte; gc.collect()

print(f"Testset: {len(yte):,} Zeilen | Betrug {int(yte.sum()):,} ({yte.mean()*100:.3f} %)")
print(f"Zufalls-Baseline (Betrugsrate): {pr_baseline(yte):.4f}")
print()
print(f"PR-AUC  LogReg   : {pr_auc(yte, s_lr):.4f}")
print(f"PR-AUC  LightGBM : {pr_auc(yte, s_gb):.4f}")
print(f"ROC-AUC LogReg   : {roc_auc(yte, s_lr):.4f}")
print(f"ROC-AUC LightGBM : {roc_auc(yte, s_gb):.4f}")
gc.collect()'''))

C.append(code('''rng = np.random.default_rng(0)
B = 400
n = len(yte)
pr_lr_b = np.empty(B); pr_gb_b = np.empty(B); dif_b = np.empty(B)
for i in range(B):
    j = rng.integers(0, n, n)            # dieselben Zeilen fuer BEIDE Modelle -> gepaart
    x = pr_auc(yte[j], s_lr[j]); y = pr_auc(yte[j], s_gb[j])
    pr_lr_b[i] = x; pr_gb_b[i] = y; dif_b[i] = y - x

p_boot = 2 * min((dif_b <= 0).mean(), (dif_b >= 0).mean())

print("=" * 72)
print("BOOTSTRAP auf dem Testset (400 Wiederholungen, gepaart)")
print("=" * 72)
print(f"LogReg   PR-AUC {pr_auc(yte, s_lr):.4f}   95%-KI "
      f"[{np.quantile(pr_lr_b, .025):.4f}, {np.quantile(pr_lr_b, .975):.4f}]")
print(f"LightGBM PR-AUC {pr_auc(yte, s_gb):.4f}   95%-KI "
      f"[{np.quantile(pr_gb_b, .025):.4f}, {np.quantile(pr_gb_b, .975):.4f}]")
print("-" * 72)
print(f"Differenz (LightGBM - LogReg): {dif_b.mean():+.4f}   95%-KI "
      f"[{np.quantile(dif_b, .025):+.4f}, {np.quantile(dif_b, .975):+.4f}]")
print(f"Anteil Wiederholungen mit Differenz > 0: {(dif_b > 0).mean()*100:.1f} %")
print(f"Bootstrap-p-Wert (gepaart): {p_boot:.4f}")
print()
print(f"Zum Vergleich: Der 5-Fold-t-Test ergab p = {p_t:.4f}.")'''))

C.append(code('''fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))

axes[0].hist(dif_b, bins=40, color="#2980b9", alpha=.8)
axes[0].axvline(0, color="k", lw=1.2)
axes[0].axvline(dif_b.mean(), color="#c0392b", lw=1.8,
                label=f"Mittel {dif_b.mean():+.4f}")
axes[0].axvline(np.quantile(dif_b, .025), color="#7f8c8d", ls=":", lw=1.4)
axes[0].axvline(np.quantile(dif_b, .975), color="#7f8c8d", ls=":", lw=1.4, label="95%-KI")
axes[0].set_xlabel("PR-AUC Differenz (LightGBM − LogReg)")
axes[0].set_ylabel("Häufigkeit")
axes[0].set_title("Bootstrap-Verteilung der Differenz")
axes[0].legend(fontsize=9); axes[0].grid(alpha=.25)

# Lift-Vergleich als praktische Uebersetzung
from metrics import lift_at
ks = [0.01, 0.02, 0.05, 0.10]
lift_lr = [lift_at(yte, s_lr, k) for k in ks]
lift_gb = [lift_at(yte, s_gb, k) for k in ks]
xp = np.arange(len(ks))
axes[1].bar(xp - .2, lift_lr, .4, color="#7f8c8d", label="LogReg")
axes[1].bar(xp + .2, lift_gb, .4, color="#27ae60", label="LightGBM")
axes[1].set_xticks(xp); axes[1].set_xticklabels([f"Top {int(k*100)} %" for k in ks])
axes[1].set_ylabel("Lift")
axes[1].set_title("Lift auf dem Testset")
axes[1].legend(fontsize=9); axes[1].grid(alpha=.25, axis="y")

plt.tight_layout(); plt.show()

print("Lift auf dem Testset:")
for k, l1, l2 in zip(ks, lift_lr, lift_gb):
    print(f"  Top {int(k*100):>2} %:  LogReg {l1:.2f}   LightGBM {l2:.2f}   ({l2/l1:.2f}x)")'''))

C.append(md('''## Zusammenfassung Schritt 8

**Was gemacht wurde:**
1. **Walk-Forward-CV** über 5 zeitbasierte Folds im Trainingszeitraum — beide Modelle auf
   denselben Splits, mit 7-Tage-Puffer, ohne Early Stopping (kein Leakage).
2. **Gepaarter t-Test** und **Wilcoxon** über die fünf Fold-Differenzen, plus Effektstärke
   und Konfidenzintervall.
3. Das **versiegelte Testset** einmalig geöffnet (~57.000 Zeilen) und mit **gepaartem
   Bootstrap** (400 Wiederholungen) abgesichert.
4. Lift auf dem Testset als praktische Übersetzung.

**Die Kernerkenntnisse:**

**1. Eine einzelne Zahl ist keine Aussage.** Die PR-AUC schwankt zwischen den Folds so stark,
dass ein Modellvergleich ohne Signifikanzprüfung Rauschen mit Fortschritt verwechseln würde.
Das ist der eigentliche Wert dieses Schritts — nicht der p-Wert selbst.

**2. Der gepaarte Test ist der richtige Test.** Weil beide Modelle auf denselben Zeilen
laufen, hebt sich die Fold-Schwierigkeit in der Differenz heraus. Ein ungepaarter Vergleich
zweier absoluter Werte hätte deutlich weniger Trennschärfe.

**3. n = 5 ist klein — und das wird gesagt.** Der Fold-Test kann nur große Effekte sichern.
Die belastbare Aussage liefert das Testset mit dem Bootstrap-Konfidenzintervall. Beide
Ergebnisse werden nebeneinandergestellt, statt nur das günstigere zu zeigen.

**4. Das Testset ist jetzt verbraucht.** Ab hier darf es **nicht** mehr zur Modellwahl dienen.
Das ist die Regel, die den ganzen Schritt überhaupt erst wertvoll macht.

**Nächster Schritt (9):** SHAP — **warum** flaggt das Modell eine Transaktion? Global die
wichtigsten Merkmale, lokal die Begründung für einen Einzelfall. In Banken ist das Pflicht
(Regulatorik, „Recht auf Erklärung").
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/08_signifikanz.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
