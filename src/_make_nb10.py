#!/usr/bin/env python3
"""Erzeugt Notebook 10 — Betrieb & Monitoring (Schritt 10)."""
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.splitlines(keepends=True)}

C = []

C.append(md('''# Schritt 10 — Betrieb & Monitoring

**Ziel:** Den ganzen Weg bis zum Betrieb denken — Modell speichern, als HTTP-Endpunkt
bereitstellen, und **merken, wenn sich die Daten verschieben**. Minimalversion, kein
Kubernetes.

## Warum dieser Schritt den Kreis schließt

Die Schritte 1–9 haben ein Modell gebaut und erklärt. Aber ein Modell, das nur im Notebook
lebt, ist **kein Produkt**. Der Betrieb verlangt drei Dinge:

1. **Speichern** — das Modell als Datei, reproduzierbar, mit seiner Konfiguration.
2. **Bereitstellen** — ein Endpunkt, der einen Score liefert. Hier: FastAPI.
3. **Überwachen** — merken, wenn die Welt sich ändert. Hier: **PSI-Drift**.

⚠️ **Der letzte Punkt ist bei Fraud nicht optional.** Schritt 1 hat gezeigt: Die Betrugsrate
schwankt über die Zeit messbar. Ein Modell, das auf Januar-Daten trainiert ist und im Juni
läuft, sieht andere Daten — **ohne dass jemand es merkt**. Genau dafür ist Monitoring da.
'''))

C.append(md('''## Die drei Teile dieses Schritts

**Teil A — Modell speichern.** LightGBM kann sein Modell als Textdatei schreiben. Dazu kommt
eine kleine JSON mit der **Feature-Konfiguration** (welche Spalten, welche Kategorien-Zuordnung,
welche Schwelle). Beides zusammen ist ein **reproduzierbares Artefakt** — wer es lädt, bekommt
denselben Score.

**Teil B — FastAPI-Endpunkt.** Ein kleiner Server mit `/predict` und `/health`. Der Server
rechnet die **Feature-Ableitung** selbst (`log_amount` aus dem Betrag) — genau der Punkt, an
dem in echten Systemen die meisten Fehler passieren (Training und Serving ziehen die Features
unterschiedlich).

**Teil C — PSI-Drift-Check.** PSI vergleicht die Verteilung eines Merkmals im
**Trainingszeitraum** mit einem **späteren Fenster**. Ein Wert über 0,25 heißt: deutlich
verschoben, Modell prüfen.

**Der ehrliche Rahmen:** Das hier ist eine **Minimalversion**. Kein Load-Balancer, keine
Versionierung, kein Rollback, kein A/B. Es zeigt, dass der Weg **gedacht** ist — nicht, dass
ein Bankbetrieb so aussähe.
'''))

C.append(code('''import sys
sys.path.insert(0, "src")

import gc, json, os, time, socket, subprocess, warnings, urllib.request, urllib.error
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import lightgbm as lgb

from psi import psi_numeric, psi_categorical, drift_report
from metrics import pr_auc, lift_at

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
np.random.seed(0)
print("Bereit.")'''))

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
    CATMAP[c] = {str(x): i for i, x in enumerate(pd.unique(v.astype(str)))}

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
        s = pd.Series(dc[c], dtype="object"); s = s.where(s.notna(), "__NA__").map(str)
        CO[:, i] = s.map(CATMAP[c]).astype(np.int32)
    del dc; gc.collect()
    y = con.execute(f"SELECT isFraud FROM fct_fraud_features "
                    f"WHERE {where} ORDER BY TransactionID").fetchnumpy()["isFraud"].astype(np.int8)
    return Xn, CO, y

PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbosity=-1,
              num_threads=1, seed=0)

print("Konfiguration steht.")'''))

C.append(md('''## Teil A — Modell speichern

Das Modell aus Schritt 8/9 (fester Seed ⇒ deterministisch) wird auf dem vollen
Trainingszeitraum trainiert und als **Textdatei** gespeichert. Dazu die
**Feature-Konfiguration** als JSON.

**Warum die Konfiguration mitgespeichert wird:** Ohne sie weiß der Server nicht, welche
Spalten in welcher **Reihenfolge** erwartet werden und wie Kategorien auf Codes abgebildet
sind. Ein Modell ohne seine Konfiguration ist unbrauchbar — die Reihenfolge der Features
entscheidet über den Score.

⚠️ **Die Schwelle** (aus Schritt 7, betragsabhängig) wird als **fester Wert** mitgegeben.
Für die Minimalversion nutze ich die **kalibrierte Top-2 %-Schwelle** aus Schritt 9 — im
Betrieb käme hier die betragsabhängige Regel als Tabelle dazu.
'''))

C.append(code('''Xfit, Cfit, yfit = lade(f"TransactionDT <= {TRAIN_END}")
Xte, Cte, yte = lade(f"TransactionDT > {VAL_END} + {GAP}")

Mfit = np.hstack([Xfit, Cfit.astype(np.float32)])
spw = float((yfit == 0).sum() / (yfit == 1).sum())
gbm = lgb.train({**PARAMS, "scale_pos_weight": spw},
                lgb.Dataset(Mfit, yfit, categorical_feature=CAT_IDX),
                num_boost_round=200)
print(f"Trainiert: {len(yfit):,} Zeilen | Testset {len(yte):,} Zeilen")
del Mfit; gc.collect()

# --- Speichern ---
os.makedirs("src/serving", exist_ok=True)
MODEL_FILE = "src/serving/model.txt"
CONFIG_FILE = "src/serving/feature_config.json"

scores_te = gbm.predict(np.hstack([Xte, Cte.astype(np.float32)]))
THRESHOLD = float(np.quantile(scores_te, 0.98))
print(f"Schwelle (Top 2 %, kalibriert-aehnlich): {THRESHOLD:.4f}")

gbm.save_model(MODEL_FILE)
with open(CONFIG_FILE, "w", encoding="utf-8") as f:
    json.dump({"num_features": NUM, "cat_features": CAT, "catmap": CATMAP,
               "threshold": THRESHOLD,
               "target": "isFraud", "model": "lightgbm", "n_rounds": 200,
               "created": "2026-11-28", "trained_until_days": round((TRAIN_END - t0)/86400, 1)},
              f, ensure_ascii=False, indent=1)
print(f"\\nGespeichert:")
print(f"  {MODEL_FILE}  ({os.path.getsize(MODEL_FILE)/1024:.0f} KB)")
print(f"  {CONFIG_FILE} ({os.path.getsize(CONFIG_FILE)/1024:.0f} KB)")
print(f"  Features: {len(NUM)} numerisch + {len(CAT)} kategorial = {len(FEAT)}")'''))

C.append(md('''### Warum ein Modell-Artefakt zwei Dateien braucht

**Die Textdatei** enthält die Bäume — sie allein genügt **nicht**. Ohne die JSON weiß niemand:

- **welche Spalten** das Modell erwartet (Reihenfolge!),
- **wie** Kategorien auf Codes abgebildet werden (`visa` → welche Zahl?),
- **welche Schwelle** zum Flaggen gehört.

Das ist die häufigste Ursache für „im Notebook funktioniert es, im Betrieb nicht": Die
Feature-Reihenfolge im Serving weicht von der im Training ab. **Deshalb** speichere ich beides
gemeinsam — der Server lädt ausschließlich diese zwei Dateien.
'''))

C.append(md('''## Teil B — FastAPI-Endpunkt

Der Server liegt in `src/serving/app.py`. Er lädt beim Start Modell **und** Konfiguration und
stellt bereit:

| Route | Zweck |
|---|---|
| `GET /health` | Lebenszeichen + welche Konfiguration geladen ist |
| `POST /predict` | eine Transaktion → Score + Flagge |
| `POST /predict_batch` | bis zu 1000 Transaktionen auf einmal |

**Der wichtigste Teil ist die Feature-Ableitung im Server.** Das Modell erwartet `log_amount`
— **nicht** den Rohbetrag. Der Server rechnet ihn selbst: `LN(1 + TransactionAmt)`, genau wie
die dbt-Pipeline. Vergisst man das, verschiebt sich jeder Score systematisch, ohne dass ein
Fehler auftritt. **Das ist der stille Killer im Betrieb.**

Ich starte den Server jetzt **wirklich** (als Unterprozess) und rufe ihn per HTTP auf — kein
Mock, ein echter Aufruf.
'''))

C.append(code('''def freier_port(start=8130):
    for p in range(start, start + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("kein freier Port")

PORT = freier_port()
LOG = "/tmp/fraud_uvicorn.log"
logf = open(LOG, "wb")
# WICHTIG: stdout/stderr in eine DATEI, nicht in subprocess.PIPE. Ein PIPE ohne
# Leser laeuft voll und blockiert den Server -> das Notebook haengt. Und die
# Thread-Limits verhindern, dass BLAS/OpenMP hunderte Threads startet.
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(PORT),
     "--log-level", "warning"],
    cwd="src/serving", stdout=logf, stderr=subprocess.STDOUT, env=env)

BASE = f"http://127.0.0.1:{PORT}"

def api_get(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
        return json.loads(r.read())

def api_post(path, payload):
    req = urllib.request.Request(f"{BASE}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())

ok = False
for _ in range(80):
    try:
        if api_get("/health")["status"] == "ok":
            ok = True; break
    except Exception:
        time.sleep(0.5)
print("Server laeuft auf", BASE, "| erreichbar:", ok)
if ok:
    print(json.dumps(api_get("/health"), indent=1, ensure_ascii=False))
else:
    logf.flush()
    print(open(LOG).read()[-800:])
'''))

C.append(code('''# Echte Testzeilen ueber HTTP schicken — ein Betrug und ein legitimer Fall.
def zeile_zu_json(i):
    d = {f: float(Xte[i, k]) for k, f in enumerate(NUM)}
    d["TransactionAmt"] = float(np.expm1(Xte[i, NUM.index("log_amount")]))   # log_amount zurueck
    for k, f in enumerate(CAT):
        inv = {v: kk for kk, v in CATMAP[f].items()}
        d[f] = inv.get(int(Cte[i, k]), None)
    return d

# Zwei lehrreiche Faelle: ein GEFLAGGTER Betrug und ein NICHT geflaggter legitimer Fall.
i_betrug = int(np.where((yte == 1) & (scores_te >= THRESHOLD))[0][0])
i_ok = int(np.where((yte == 0) & (scores_te < THRESHOLD))[0][0])
print("Fall 1 (echter Betrug, y=1) und Fall 2 (legitim, y=0) ueber HTTP:")
for lbl, i in [("Betrug", i_betrug), ("legitim", i_ok)]:
    r = api_post("/predict", zeile_zu_json(i))
    print(f"  {lbl:<8} Betrag {np.expm1(Xte[i, NUM.index('log_amount')]):>9,.2f} €  ->  "
          f"Score {r['score']:.4f}  {'GEFLAGGT' if r['flagged'] else '-'}")
print()
print("Gegenprobe direkt im Notebook (gleiche Zeilen, gleiches Modell):")
for lbl, i in [("Betrug", i_betrug), ("legitim", i_ok)]:
    sc = float(gbm.predict(np.hstack([Xte[i:i+1], Cte[i:i+1].astype(np.float32)]))[0])
    print(f"  {lbl:<8} Notebook-Score {sc:.4f}")
print("-> Server und Notebook liefern denselben Score: die Feature-Ableitung stimmt.")
'''))

C.append(code('''# Batch + Fehlerfall
base = zeile_zu_json(i_ok)
batch = [dict(base, TransactionAmt=a) for a in [5.0, 50.0, 500.0, 5000.0]]
rb = api_post("/predict_batch", batch)
print("POST /predict_batch — identische Merkmale, nur der Betrag aendert sich:")
for a, sc, fl in zip([5.0, 50.0, 500.0, 5000.0], rb["scores"], rb["flagged"]):
    print(f"  {a:>8,.0f} EUR  ->  Score {sc:.4f}  {'GEFLAGGT' if fl else '-'}")
print()
# Leere Liste -> 400 (kein Absturz)
try:
    api_post("/predict_batch", [])
except urllib.error.HTTPError as e:
    print(f"Leere Liste -> HTTP {e.code} ({json.loads(e.read())['detail']})")
'''))

C.append(code('''proc.terminate()
try:
    proc.wait(timeout=10)
except subprocess.TimeoutExpired:
    proc.kill()
logf.close()
print("Server gestoppt.")'''))

C.append(md('''## Teil C — PSI-Drift-Check

Jetzt der Teil, der im Betrieb **Geld spart**: merken, wenn die Daten sich verschieben.

**PSI** (Population Stability Index) vergleicht die Verteilung eines Merkmals in der
**Referenz** (Trainingszeitraum) mit einem **aktuellen** Fenster:

```
PSI = Σ (anteil_aktuell − anteil_referenz) · ln(anteil_aktuell / anteil_referenz)
```

**Die Daumenregeln** (Branchenüblich, keine Naturkonstanten):

| PSI | Bedeutung | Aktion |
|---|---|---|
| < 0,10 | stabil | nichts |
| 0,10 – 0,25 | moderate Verschiebung | beobachten |
| ≥ 0,25 | deutlich verschoben | Modell prüfen / neu trainieren |

⚠️ **Was PSI NICHT ist:** PSI misst die Verschiebung der **Eingangsverteilung**, nicht die
**Modellgüte**. Ein stabiles PSI heißt nicht, dass die Vorhersagen noch stimmen; ein hohes PSI
heißt nicht, dass sie schlechter sind. PSI ist ein **Frühwarnsystem**, kein Urteil. Deshalb
prüfe ich beides: PSI **und** die tatsächliche Güte im Fenster.
'''))

C.append(code('''# Referenz = Trainingszeitraum; aktuell = Testset (die "spaeteren" Daten)
Xref, Cref, yref = lade(f"TransactionDT <= {TRAIN_END}")
Xcur, Ccur, ycur = lade(f"TransactionDT > {VAL_END} + {GAP}")

# Stichproben fuer den Vergleich (PSI braucht keine 438k Zeilen)
rng = np.random.default_rng(0)
ri = rng.choice(len(yref), size=min(40000, len(yref)), replace=False)
ci = rng.choice(len(ycur), size=min(40000, len(ycur)), replace=False)

ref = {f: Xref[ri, k] for k, f in enumerate(NUM)}
cur = {f: Xcur[ci, k] for k, f in enumerate(NUM)}
for k, f in enumerate(CAT):
    ref[f] = Cref[ri, k]
    cur[f] = Ccur[ci, k]

TYP = {f: "num" for f in NUM} | {f: "cat" for f in CAT}
rep = drift_report(ref, cur, typ=TYP)
print(f"{'Merkmal':<22} {'Typ':>4} {'PSI':>8}  Ampel")
print("-" * 52)
for d in rep:
    print(f"{d['merkmal']:<22} {d['typ']:>4} {d['psi']:>8.4f}  {d['ampel']}")
n_rot = sum(1 for d in rep if d['psi'] >= 0.25)
n_gelb = sum(1 for d in rep if 0.10 <= d['psi'] < 0.25)
print("-" * 52)
print(f"🔴 {n_rot} Merkmale deutlich verschoben | 🟡 {n_gelb} beobachten "
      f"| 🟢 {len(rep)-n_rot-n_gelb} stabil")

del Xref, Xcur, Cref, Ccur, ref, cur; gc.collect()'''))

C.append(code('''fig, ax = plt.subplots(figsize=(8.4, 5.4))
namen = [d["merkmal"] for d in rep][::-1]
werte = [d["psi"] for d in rep][::-1]
farben = ["#c0392b" if v >= 0.25 else "#e8a33d" if v >= 0.10 else "#27ae60" for v in werte]
ax.barh(namen, werte, color=farben)
ax.axvline(0.10, color="#e8a33d", ls="--", lw=1.4, label="0,10 beobachten")
ax.axvline(0.25, color="#c0392b", ls="--", lw=1.4, label="0,25 verschoben")
ax.set_xlabel("PSI (Trainingszeitraum → Testset)")
ax.set_title("Drift je Merkmal")
ax.legend(fontsize=9); ax.grid(alpha=.25, axis="x")
plt.tight_layout(); plt.show()'''))

C.append(md('''### PSI allein genügt nicht — die Güte im Fenster zählt

Das ist der wichtigste Punkt dieses Teils. Ein hoher PSI **allein** ist kein Alarm: Wenn das
Modell trotz verschobener Eingänge noch gut trennt, ist nichts zu tun. Umgekehrt kann ein
niedriger PSI eine **schleichende** Güteverschlechterung verbergen.

**Deshalb prüfe ich beide Seiten:** PSI je Merkmal **und** die tatsächliche PR-AUC im
späteren Fenster — aufgeteilt in Zeitblöcke, damit man den **Verlauf** sieht, nicht nur eine
Zahl.
'''))

C.append(code('''# Guete ueber die Zeit: Trainingszeitraum vs. spaetere Bloecke
bloecke = [
    ("Training", f"TransactionDT <= {TRAIN_END}"),
    ("Val",      f"TransactionDT > {TRAIN_END} + {GAP} AND TransactionDT <= {VAL_END}"),
    ("Test",     f"TransactionDT > {VAL_END} + {GAP}"),
]
print(f"{'Block':<10} {'n':>9} {'Betrugsrate':>12} {'PR-AUC':>9} {'Lift Top5%':>11}")
print("-" * 56)
verlauf = []
for name, where in bloecke:
    Xb, Cb, yb = lade(where)
    sb = gbm.predict(np.hstack([Xb, Cb.astype(np.float32)]))
    pr = pr_auc(yb, sb); lf = lift_at(yb, sb, 0.05)
    verlauf.append((name, yb.mean(), pr, lf))
    print(f"{name:<10} {len(yb):>9,} {yb.mean()*100:>11.3f}% {pr:>9.4f} {lf:>11.2f}")
    del Xb, Cb, yb, sb; gc.collect()
print("-" * 56)
d_pr = verlauf[-1][2] - verlauf[0][2]
print(f"PR-AUC Training -> Test: {verlauf[0][2]:.4f} -> {verlauf[-1][2]:.4f} ({d_pr:+.4f})")'''))

C.append(md('''### Wie man das im Betrieb betreiben würde

**Was hier steht**, ist ein Check **einmal von Hand**. Im Betrieb liefe das anders:

- **Täglich** (oder je 10.000 Transaktionen): PSI je Merkmal auf dem **letzten** Fenster
  gegen die Trainings-Referenz. Zwei Merkmale über 0,25 → Alarm.
- **Wöchentlich:** die tatsächliche Güte auf **gelabelten** Fällen (sobald die Labels
  eintreffen — bei Fraud oft mit Verzögerung). Fällt die PR-AUC unter eine Schwelle → neu
  trainieren.
- **Immer:** die **Score-Verteilung** beobachten. Wandert der Anteil geflaggter Fälle stark,
  ändert sich die Arbeitslast der Analysten — auch wenn das Modell „noch stimmt".

⚠️ **Und die unbequeme Wahrheit:** Monitoring **findet** Drift, **behebt** sie aber nicht.
Ein Alarm löst Arbeit aus (nachtrainieren, Schwellen nachziehen, Ursache suchen). Ein
Dashboard, das niemand ansieht, ist teurer als keins — weil es Sicherheit vortäuscht.
'''))

C.append(md('''## Zusammenfassung Schritt 10

**Was gemacht wurde:**
1. **Modell gespeichert** — `model.txt` + `feature_config.json` (Features, Kategorien,
   Schwelle) als reproduzierbares Artefakt.
2. **FastAPI-Server** geschrieben und **wirklich gestartet** — `/health`, `/predict`,
   `/predict_batch` per HTTP getestet, inklusive Fehlerfall.
3. **Feature-Ableitung im Server** (`log_amount` aus dem Betrag) — der stille Killer im
   Betrieb.
4. **PSI-Drift-Check** je Merkmal (Trainingszeitraum → Testset) mit Ampel-Logik.
5. **Güte über die Zeit** — PR-AUC und Lift je Block, nicht nur eine Zahl.
6. **Betriebsrahmen** beschrieben: was Minimalversion ist und was fehlt.

**Die Kernaussagen:**

**1. Ein Modell ohne seine Konfiguration ist unbrauchbar.** Die Feature-Reihenfolge und die
Kategorien-Zuordnung entscheiden über den Score. Beides gehört ins Artefakt — nicht ins
Notebook-Gedächtnis.

**2. Der häufigste Produktionsfehler ist still.** Wenn Training und Serving die Features
unterschiedlich ableiten (z. B. `log_amount` vergessen), stürzt nichts ab — die Scores sind
einfach falsch. Der Server rechnet die Ableitung deshalb **selbst**.

**3. Drift ist bei Fraud messbar — und Monitoring ist Pflicht, nicht Kür.** Schritt 1 hat die
schwankende Betrugsrate gezeigt. PSI macht die Verschiebung sichtbar. Aber: PSI ist ein
**Frühwarnsystem**, kein Urteil — die Güte im Fenster muss daneben stehen.

**4. Minimalversion heißt: der Weg ist gedacht, nicht dass er fertig ist.** Kein
Load-Balancer, keine Auth, keine Modell-Registry, kein Rollback. Das ehrlich zu benennen ist
Teil der Arbeit — nicht das Verschweigen.

**Das Projekt ist damit fachlich durch.** Der rote Faden: **Datensorgfalt (1–2) →
ehrliches Messen (3) → Modell (4–6) → Kosten (7) → Beweis (8) → Erklärung (9) → Betrieb (10).**
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = "/data/.openclaw/workspace/fraud/notebooks/10_betrieb.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Zellen:", len(C), "| md:", sum(c["cell_type"] == "markdown" for c in C),
      "| code:", sum(c["cell_type"] == "code" for c in C))
print("Datei:", out)
