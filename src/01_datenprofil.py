#!/usr/bin/env python3
"""Schritt 1 — Datenprofil IEEE-CIS (speichersparsam, < 1 GB RAM).

Strategie: nur interpretierbare Spalten laden (V-Spalten ausgelassen),
kategoriale als category, Missing quotenweite in Chunks zaehlen.
"""
import pandas as pd
import numpy as np

D = "/data/.openclaw/workspace/fraud/data"
pd.set_option("display.width", 120)

# --- Kopfzeile lesen, Spalten auswaehlen ---
hdr = pd.read_csv(f"{D}/train_transaction.csv", nrows=0).columns.tolist()
keep = [c for c in hdr if not (c.startswith("V") and c[1:].isdigit())]
print("=" * 78)
print("SCHRITT 1 — DATENPROFIL (speichersparsam)")
print("=" * 78)
print(f"Gesamtspalten: {len(hdr)} | geladen: {len(keep)} (V1-V339 ausgelassen)")

CAT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
       "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "addr1", "addr2"]
dtypes = {c: "category" for c in CAT if c in keep}
for c in keep:
    if c.startswith(("C", "D", "card", "id_")):
        dtypes.setdefault(c, "float32")

tr = pd.read_csv(f"{D}/train_transaction.csv", usecols=keep, dtype=dtypes,
                 low_memory=False)
print(f"train_transaction: {tr.shape[0]:,} Zeilen x {tr.shape[1]} Spalten")
print(f"RAM: {tr.memory_usage(deep=True).sum()/1e6:.0f} MB")

vc = tr["isFraud"].value_counts().sort_index()
print("\n--- Zielverteilung ---")
for k, v in vc.items():
    print(f"  {int(k)}: {v:,}  ({v/len(tr)*100:.3f}%)")
print(f"  Imbalance 1:{int(vc[0]/vc[1])}")

dt = tr["TransactionDT"]
print("\n--- Zeitachse ---")
print(f"  min={dt.min():,} max={dt.max():,} Spanne={(dt.max()-dt.min())/86400:.1f} Tage")
tr["_w"] = pd.qcut(dt, 6, labels=False)
g = tr.groupby("_w", observed=True).agg(n=("isFraud", "size"), f=("isFraud", "mean"))
print("  Betrugsrate je 1/6-Zeitfenster:")
for w, row in g.iterrows():
    print(f"    F{int(w)+1}: n={int(row['n']):>7,}  {row['f']*100:6.3f}%")

miss = tr.isna().mean().sort_values(ascending=False)
print("\n--- Missing (Top 12) ---")
for c, m in miss.head(12).items():
    print(f"  {c:20s} {m*100:6.2f}%")
print(f"  >90% Missing: {(miss > 0.9).sum()} | komplett voll: {(miss == 0).sum()}")

print("\n--- Interpretierbare Features je Klasse ---")
def rate_by(col, top=6):
    v = tr.groupby(col, observed=True)["isFraud"].agg(["size", "mean"])
    v = v[v["size"] >= 200].sort_values("mean", ascending=False)
    print(f"\n  {col} (Top {top}, min. 200 Faelle):")
    for idx, row in v.head(top).iterrows():
        print(f"    {str(idx)[:24]:26s} n={int(row['size']):>7,}  {row['mean']*100:6.2f}%")

for c in ["ProductCD", "card4", "card6", "P_emaildomain"]:
    rate_by(c)

print("\n--- TransactionAmt ---")
for lab, sub in tr.groupby("isFraud")["TransactionAmt"]:
    print(f"  isFraud={int(lab)}: mean={sub.mean():8.2f} median={sub.median():7.2f} max={sub.max():11.2f}")

print("\n--- Deltas/Counts: Median je Klasse ---")
for c in ["D1", "D2", "D4", "D10", "D15", "C13", "C14"]:
    if c in tr.columns:
        a = tr.loc[tr.isFraud == 0, c].median()
        b = tr.loc[tr.isFraud == 1, c].median()
        print(f"  {c:5s} kein-Betrug={a:>10.2f}  Betrug={b:>10.2f}")

print(f"\n--- Duplikate (ohne TransactionID) ---")
print(f"  exakte Duplikate: {tr.drop(columns=['TransactionID']).duplicated().sum():,}")
print(f"  TransactionID eindeutig: {tr['TransactionID'].is_unique}")

# Identity-Abdeckung (nur ID-Spalte, billig)
idn = pd.read_csv(f"{D}/train_identity.csv", usecols=["TransactionID"])
m = tr[["TransactionID"]].merge(idn.assign(h=1), on="TransactionID", how="left")
print(f"\n--- Identity-Abdeckung ---")
print(f"  mit Identity: {m['h'].notna().sum():,} ({m['h'].notna().mean()*100:.1f}%)")

print("\n" + "=" * 78)
print("PROFIL FERTIG")
print("=" * 78)
