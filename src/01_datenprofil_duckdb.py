#!/usr/bin/env python3
"""Schritt 1 — Datenprofil via DuckDB (streamt CSV, minimaler RAM).

DuckDB liest die 683-MB-CSV ohne sie komplett in den Speicher zu laden.
"""
import duckdb

D = "/data/.openclaw/workspace/fraud/data"
con = duckdb.connect()
con.execute("PRAGMA threads=2; PRAGMA memory_limit='700MB';")

TR = f"read_csv_auto('{D}/train_transaction.csv', sample_size=20000)"
ID = f"read_csv_auto('{D}/train_identity.csv', sample_size=20000)"

print("=" * 74)
print("SCHRITT 1 — DATENPROFIL (DuckDB)")
print("=" * 74)

n, c = con.execute(f"SELECT count(*), count(*) FROM (SELECT * FROM {TR})").fetchone()
cols = con.execute(f"SELECT * FROM {TR} LIMIT 0").description
print(f"train_transaction: {n:,} Zeilen x {len(cols)} Spalten")

print("\n--- Zielverteilung ---")
for r in con.execute(f"""SELECT isFraud, count(*) n,
        round(100.0*count(*)/sum(count(*)) OVER (),3) pct
        FROM {TR} GROUP BY isFraud ORDER BY isFraud""").fetchall():
    print(f"  isFraud={r[0]}: {r[1]:,} ({r[2]}%)")
ratio = con.execute(f"SELECT sum(isFraud=0)/sum(isFraud=1) FROM {TR}").fetchone()[0]
print(f"  Imbalance 1:{int(ratio)}")

print("\n--- Zeitachse ---")
r = con.execute(f"""SELECT min(TransactionDT), max(TransactionDT),
       round((max(TransactionDT)-min(TransactionDT))/86400.0,1) FROM {TR}""").fetchone()
print(f"  min={r[0]:,} max={r[1]:,} Spanne={r[2]} Tage (~{r[2]/30:.1f} Monate)")
print("  Betrugsrate je 1/6-Zeitfenster:")
for r in con.execute(f"""
    WITH t AS (SELECT isFraud, ntile(6) OVER (ORDER BY TransactionDT) w FROM {TR})
    SELECT w, count(*) n, round(100.0*avg(isFraud),3) f FROM t GROUP BY w ORDER BY w""").fetchall():
    print(f"    F{r[0]}: n={r[1]:>7,}  {r[2]:6.3f}%")

print("\n--- Interpretierbare Features je Klasse ---")
def rate(col, top=6):
    print(f"\n  {col}:")
    for r in con.execute(f"""
        SELECT {col}, count(*) n, round(100.0*avg(isFraud),2) f
        FROM {TR} WHERE {col} IS NOT NULL GROUP BY {col}
        HAVING count(*) >= 200 ORDER BY f DESC LIMIT {top}""").fetchall():
        print(f"    {str(r[0])[:22]:24s} n={r[1]:>7,}  {r[2]:6.2f}%")
for c_ in ["ProductCD", "card4", "card6", "P_emaildomain"]:
    rate(c_)

print("\n--- TransactionAmt ---")
for r in con.execute(f"""SELECT isFraud, round(avg(TransactionAmt),2),
       round(median(TransactionAmt),2), round(max(TransactionAmt),2)
       FROM {TR} GROUP BY isFraud ORDER BY isFraud""").fetchall():
    print(f"  isFraud={r[0]}: mean={r[1]:8.2f} median={r[2]:7.2f} max={r[3]:11.2f}")

print("\n--- Deltas/Counts: Median je Klasse ---")
for c_ in ["D1", "D2", "D4", "D10", "D15", "C13", "C14"]:
    r = con.execute(f"""SELECT
        round(median(CASE WHEN isFraud=0 THEN {c_} END),2),
        round(median(CASE WHEN isFraud=1 THEN {c_} END),2) FROM {TR}""").fetchone()
    print(f"  {c_:5s} kein-Betrug={r[0]:>10}  Betrug={r[1]:>10}")

print("\n--- Identity-Abdeckung ---")
r = con.execute(f"""SELECT count(*) FROM {TR} t
    WHERE EXISTS (SELECT 1 FROM {ID} i WHERE i.TransactionID=t.TransactionID)""").fetchone()
print(f"  mit Identity: {r[0]:,} ({r[0]/n*100:.1f}%)")

print("\n--- Missing (ausgewaehlte Spalten) ---")
cols_miss = ["D1", "D2", "D3", "D4", "dist1", "dist2", "R_emaildomain",
             "addr2", "P_emaildomain", "card2", "M1"]
parts = [f"SELECT '{c}' c, round(100.0*avg(({c} IS NULL)::INT),2) m FROM {TR}"
         for c in cols_miss]
miss = con.execute(" UNION ALL ".join(parts) + " ORDER BY m DESC").fetchall()
for c_, m in miss:
    print(f"  {c_:16s} {m:6.2f}%")

print("\n--- Duplikate / Integritaet ---")
r = con.execute(f"SELECT count(*), count(DISTINCT TransactionID) FROM {TR}").fetchone()
print(f"  Zeilen={r[0]:,}  eindeutige IDs={r[1]:,}")
print("\n" + "=" * 74)
print("PROFIL FERTIG")
print("=" * 74)
