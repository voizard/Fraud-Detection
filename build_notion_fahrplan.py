#!/usr/bin/env python3
"""Erzeugt die Notion-Unterseite 'Projekt-Fahrplan: Fraud Detection (0-10)'
unter 'Data Science im Finanzumfeld'."""
import json, os, subprocess

# Ziel-Seite: Parent-Seite "Data Science im Finanzumfeld".
# Die Page-ID wird NICHT im Code hinterlegt, sondern per Umgebungsvariable gesetzt.
PARENT = os.environ["NOTION_PARENT_PAGE_ID"]
TOKEN = os.environ["NOTION_API_KEY"]
VER = "2022-06-28"


def rtt(text):
    """Parst **fett** und *kursiv* zu echten Notion-Annotationen."""
    import re
    out, i = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*|\*(.+?)\*", text):
        if m.start() > i:
            out.append({"type": "text", "text": {"content": text[i:m.start()]}})
        if m.group(1) is not None:
            out.append({"type": "text", "text": {"content": m.group(1)},
                        "annotations": {"bold": True}})
        else:
            out.append({"type": "text", "text": {"content": m.group(2)},
                        "annotations": {"italic": True}})
        i = m.end()
    if i < len(text):
        out.append({"type": "text", "text": {"content": text[i:]}})
    return out or [{"type": "text", "text": {"content": text}}]


def h1(t): return {"object": "block", "type": "heading_1", "heading_1": {"rich_text": rtt(t)}}
def h2(t): return {"object": "block", "type": "heading_2", "heading_2": {"rich_text": rtt(t)}}
def h3(t): return {"object": "block", "type": "heading_3", "heading_3": {"rich_text": rtt(t)}}
def p(t):  return {"object": "block", "type": "paragraph", "paragraph": {"rich_text": rtt(t)}}
def bul(t): return {"object": "block", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": rtt(t)}}
def num(t): return {"object": "block", "type": "numbered_list_item", "numbered_list_item": {"rich_text": rtt(t)}}
def div(): return {"object": "block", "type": "divider", "divider": {}}
def callout(t, emoji="🎯"):
    return {"object": "block", "type": "callout",
            "callout": {"rich_text": rtt(t), "icon": {"type": "emoji", "emoji": emoji}}}
def toggle(title, children, emoji="📂"):
    return {"object": "block", "type": "toggle",
            "toggle": {"rich_text": rtt(f"{emoji} {title}"), "children": children}}
def todo(t, checked=False):
    return {"object": "block", "type": "to_do",
            "to_do": {"rich_text": rtt(t), "checked": checked}}


def curl(args, body=None):
    r = subprocess.run(["curl", "-s"] + args, input=body, capture_output=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"object": "error", "message": r.stdout[:400].decode(errors="replace")}


def post(parent, children, chunk=80):
    for i in range(0, len(children), chunk):
        part = children[i:i + chunk]
        d = curl(["-X", "PATCH", f"https://api.notion.com/v1/blocks/{parent}/children",
                  "-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}",
                  "-H", "Content-Type: application/json", "--data-binary", "@-", "--max-time", "60"],
                 json.dumps({"children": part}, ensure_ascii=False).encode())
        if d.get("object") == "error":
            print("ERROR:", d.get("code"), d.get("message"))
            return False
        print(f"  +{len(d.get('results', []))} Blöcke")
    return True


# ---------- Bestehende Unterseite aktualisieren (sonst neu anlegen) ----------
EXISTING = os.environ["NOTION_FAHRPLAN_PAGE_ID"]   # Projekt-Fahrplan (liegt ganz oben)

page = curl(["-X", "GET", f"https://api.notion.com/v1/pages/{EXISTING}",
             "-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}",
             "--max-time", "30"])
if page.get("object") == "error" or page.get("in_trash"):
    print("Bestehende Seite nicht nutzbar -> neu anlegen")
    page = curl(["-X", "POST", "https://api.notion.com/v1/pages",
                 "-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}",
                 "-H", "Content-Type: application/json", "--data-binary", "@-", "--max-time", "60"],
                json.dumps({
                    "parent": {"page_id": PARENT},
                    "properties": {"title": {"title": [{"text": {"content":
                        "Projekt-Fahrplan: Fraud Detection (Schritte 0–10)"}}]}},
                    "icon": {"type": "emoji", "emoji": "🗺️"},
                }, ensure_ascii=False).encode())
    if page.get("object") == "error":
        print("Anlegen fehlgeschlagen:", page.get("code"), page.get("message"))
        raise SystemExit(1)

PID = page["id"]
print("Unterseite (aktualisiere):", PID)

# Alte Inhaltsbloecke loeschen (Titel/Icon bleiben, da Seiteneigenschaft)
d = curl(["-X", "GET", f"https://api.notion.com/v1/blocks/{PID}/children?page_size=100",
          "-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}", "--max-time", "30"])
n = 0
for blk in d.get("results", []):
    curl(["-X", "DELETE", f"https://api.notion.com/v1/blocks/{blk['id']}",
          "-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}", "--max-time", "30"])
    n += 1
print("  alte Bloecke geloescht:", n)

# ---------- Inhalt ----------
b = []

b.append(callout(
    "Fahrplan für ein Fraud-Detection-Projekt auf dem **IEEE-CIS-Datensatz**. "
    "Jeder Schritt baut auf dem vorigen auf. Reihenfolge ist bewusst: **verstehen vor "
    "modellieren** — die meisten Projekte scheitern daran, dass sie Schritt 5 vor "
    "Schritt 1 machen.", "🗺️"))

b.append(h2("Status auf einen Blick"))
b.append(bul("✅ **Schritt 1 abgeschlossen** — Datenqualität geprüft (Notebook 01)"))
b.append(bul("✅ **Schritt 2 abgeschlossen** — zeitbasierter Split mit 7-Tage-Puffer + Bereinigung (Notebook 02)"))
b.append(bul("✅ **dbt-Pipeline läuft** — 5 Modelle, 15/15 Tests grün; **Leakage-Fix eingebaut**"))
b.append(bul("⬜ **Schritte 3–10 offen** — als To-dos am Ende der Seite"))

b.append(div())
b.append(h2("Datensatz — Kurzprofil"))
b.append(bul("**IEEE-CIS Fraud Detection** — echte, interpretierbare Felder (Karten, "
             "Adressen, E-Mail-Domains, Geräte)"))
b.append(bul("590.540 Transaktionen × 394 Spalten · 182 Tage · **Betrugsrate 3,499 %** "
             "(Imbalance 1:27)"))
b.append(bul("Betrugsrate **schwankt über die Zeit** (2,57 % → 4,12 % → 3,45 %) → Concept Drift"))
b.append(bul("Identity-Tabelle (Geräte) nur bei **24,4 %** der Transaktionen"))
b.append(bul("174 Spalten mit > 50 % Missing"))

b.append(div())
b.append(h2("Die 10 Schritte"))

steps = [
    ("0", "Auftrag & Entscheidung klären", "✅",
     "Fraud ist ein **Entscheidungsproblem**, kein Modell-Problem. Vorab festlegen: "
     "Was ist teurer — übersehener Betrug oder Fehlalarm? Wer entscheidet bei Alarm? "
     "Wie hoch ist die Prüf-Kapazität? Was ist die heutige Baseline?",
     ["Diese Antworten legen Metrik, Schwellwert und Modellwahl fest — nicht umgekehrt.",
      "Ohne Baseline ist jede Modellzahl bedeutungslos."]),

    ("1", "Datenqualität prüfen", "✅ erledigt",
     "Shape, Zielverteilung, Missing, Duplikate, Zeitachse, Kategorien. **Kein Modell.**",
     ["Ergebnis: Imbalance 1:27, Drift über 6 Zeitfenster, 174 Spalten > 50 % Missing.",
      "Notebook: `01_datenqualitaet.ipynb` — 17 Zellen, alle Code-Zellen real durchgelaufen.",
      "Stärkste Trenner: D-Deltas (Betrugskonten sind jung), ProductCD=C (11,69 %), "
      "P_emaildomain mail.com (18,96 %)."]),

    ("2", "Split festlegen & bereinigen", "✅ erledigt",
     "**Zeitbasierter Split 70/15/15 mit 7-Tage-Puffer.** Training auf der Vergangenheit, "
     "Test auf der Zukunft — die einzige ehrliche Simulation des Einsatzes.",
     ["Ergebnis: train 438.125 (3,507 %), val 56.669 (3,300 %), test 57.175 (3,753 %). "
      "38.571 Zeilen (6,53 %) als Puffer verworfen. **0 Überlappungen.**",
      "**Leakage-Fund:** Frequenz-Features wurden global gezählt (Look-ahead Bias). "
      "Jetzt nur aus der Vergangenheit — in dbt korrigiert und verifiziert.",
      "Bereinigung: keine Imputation (LightGBM nativ), Kategorien nativ (kein One-Hot), "
      "`has_identity`-Flag statt Join.",
      "Notebook: `02_split_und_bereinigung.ipynb`."]),

    ("3", "Metrikgerüst schreiben", "✅ erledigt",
     "**Erst messen, dann modellieren.** Bei 3,5 % Betrug ist Accuracy wertlos — "
     "ein Modell, das immer „kein Betrug“ sagt, hat 96,5 % und findet nichts.",
     ["Modul `src/metrics.py`: 15 Funktionen — PR-AUC, ROC-AUC, MCC, Precision/Recall/F1, "
      "Kostenmatrix, Schwellwert-Optimierung, Sensitivität, KS, Lift.",
      "**Bewiesen:** Modell „immer kein Betrug“ hat 96,7 % Accuracy, MCC 0,00, Recall 0,000.",
      "**PR-AUC-Baseline ist die Betrugsrate (0,033)** — nicht 0,5.",
      "Kostenoptimaler Schwellwert 0,311 statt 0,50 → 54 % weniger Kosten.",
      "Sensitivität über Kostenverhältnisse 5:1 bis 320:1 — Schwellwert wandert monoton.",
      "Notebook: `03_metrikgeruest.ipynb`."]),

    ("4", "Baseline trainieren", "✅ erledigt",
     "Logistische Regression mit Class Weights. **Kein Tuning** — bewusst. Der Anker, gegen "
     "den alles gemessen wird.",
     ["**Ohne Gewichtung:** Recall 0,007 — das Modell findet 0,7 % aller Betrugsfälle, "
      "obwohl ROC-AUC 0,65 aussieht. Die klassische Imbalance-Falle.",
      "**Mit Class Weights:** Recall 0,641, Precision 0,057. Wirtschaftlich die richtige "
      "Verschiebung (Fehlalarm 5 € vs. übersehener Betrug 200 €).",
      "Kostenoptimaler Schwellwert 0,466 statt 0,50 → 229.915 € statt 232.910 €.",
      "Lift ≈ 2,6 in den Top 5 % — ehrlich schwach, aber der Anker für LightGBM.",
      "**Bug gefunden und gefixt:** Fehl-Flags wurden durch Füllen überschrieben → Train und "
      "Validierung hatten unterschiedliche Features. Erkannt nur durch Nachrechnen.",
      "Notebook: `04_baseline.ipynb`."]),

    ("5", "Imbalance behandeln", "✅ erledigt",
     "**7 Strategien kontrolliert verglichen** — identisches Modell, identische Features. "
     "Nur die Trainings-Aufbereitung unterscheidet sich.",
     ["**Befund:** Alle Strategien liegen bei den Kosten extrem eng zusammen — der gesamte "
      "Unterschied ist ~1.400 € auf 215.000 € (**0,6 %**).",
      "**Aber:** Die PR-AUC steigt von 0,0735 (keine Behandlung) auf 0,1043 (SMOTE 100 %) — "
      "**+42 % Trennschärfe**. Das Modell sortiert besser, es verschiebt nur die Skala.",
      "Optimaler Schwellwert wandert von 0,034 bis 0,486 — ein Vergleich bei 0,50 wäre "
      "irreführend gewesen.",
      "**Churn-Hypothese bestätigt:** SMOTE verbessert das Fehlerprofil, aber der "
      "Business-Effekt bleibt klein (flache Kostenkurve).",
      "RUS wirft 93 % der Trainingsdaten weg — ohne Gewinn. Reiner Informationsverlust.",
      "**Nicht machbar dokumentiert:** SMOTENC sprengt das 1-GB-Limit; SMOTETomek ist auf "
      "438k Zeilen quadratisch teuer (nach 15 min abgebrochen).",
      "Notebook: `05_imbalance.ipynb`."]),

    ("6", "Modell ausbauen", "✅ erledigt",
     "LightGBM mit **nativen** kategorialen Merkmalen und nativer NaN-Behandlung. "
     "Early Stopping über einen **inneren zeitlichen Split** — die Validierung bleibt unberührt.",
     ["**PR-AUC 0,4110** gegen LogReg 0,1122 — das ist **3,7×**. Gegenüber dem besten "
      "Ergebnis aus Schritt 5 (0,1043) sind es **3,9×**.",
      "**Tuning bringt nichts — es schadet sogar:** Default 0,4110 · Early Stopping 0,4085 · "
      "leicht getunt 0,4013. Alle innerhalb 0,01 (Rauschen).",
      "**Lehre:** Modellfamilie (+0,30) >> Imbalance-Behandlung (+0,03) > Tuning (~0). "
      "Bestätigt den Befund aus dem Churn-Projekt.",
      "Top-Merkmale nach Gain: `R_emaildomain` (12,4 %), `C1` (11,2 %), `P_emaildomain` (6,7 %) "
      "— kategoriale Merkmale sind keine Nebensache.",
      "**Lift:** Top 0,5 % → 87,6 % Betrugsrate (Lift 26,6); Top 5 % → 32,4 % (Lift 9,8). "
      "LogReg hatte 2,6.",
      "**Kostenmatrix recherchiert:** 25–50 $ pro Prüfung (PwC), ~110 $ Chargeback all-in "
      "(Mastercard 2025). Optimaler Schwellwert steigt dadurch auf 0,684.",
      "Notebook: `06_lightgbm.ipynb`."]),

    ("7", "Schwellwert über Kostenmatrix", "✅ erledigt",
     "Kosten mit **belegten** Benchmarks: 35 $ pro Prüfung (PwC), 110 $ Chargeback "
     "(Mastercard 2025). Erst **kalibrieren** (Isotonic auf ESI), dann global optimieren, "
     "dann **betragsabhängig**.",
     ["**Der rohe Score ist 6,9× zu hoch** (Mittel 0,2274 bei echter Rate 0,0330). Ohne "
      "Kalibrierung wäre jede Kostenregel falsch. Kalibrierungsfehler danach: 0,0048.",
      "**Globaler Schwellwert:** roh 0,685 → 353.137 € · kalibriert 0,128 → 355.749 €. "
      "Dieselbe Entscheidung, nur interpretierbare Skala.",
      "**Betragsabhängige Regel `p ≥ c_R/(a+c_C)`: 332.584 €** — 6,5 % unter dem besten "
      "globalen Schwellwert, 31,9 % unter „kein Modell“.",
      "**Mechanismus:** Alarme unter 50 € sinken von 33,1 % auf 18,2 %; über 500 € steigen "
      "sie von 6,8 % auf 24,3 %. Ø Betrag pro Alarm 168 € → 406 €.",
      "**Trade-off ehrlich:** Recall sinkt 0,495 → 0,463, aber die 121 zusätzlich "
      "übersehenen Fälle sind nur 6.742 € wert; dafür 28.525 € Prüfkosten gespart.",
      "**Sensitivität:** in **8 von 8** Szenarien günstiger (Prüfkosten 2–75 €), Vorteil "
      "6,1 % bis 14,0 %.",
      "**Feste Kapazität:** Nach Erwartungswert `p·(a+c_C) − c_R` sortieren statt nach Score "
      "— 5,2 % bis 8,2 % günstiger. Höchster Score gehört zu 17,21 €, höchster "
      "Erwartungswert zu 944 €.",
      "**Lookup-Tabelle:** 0–25 € → 0,286 · 25–100 € → 0,203 · 100–500 € → 0,085 · "
      "500–2.000 € → 0,026 · > 2.000 € → 0,011.",
      "⚠️ **Unbequem:** Selbst mit gutem Modell bleiben **68 %** der Kosten. Das liegt an "
      "den Prüfkosten, nicht am Modell. Nicht jeder Fall ist wirtschaftlich prüfbar.",
      "Notebook: `07_kostenmatrix.ipynb`."]),

    ("8", "Signifikanz prüfen", "⬜ offen",
     "Wiederholte CV oder Bootstrap + **gepaarter Test** Modell A vs. B.",
     ["Ziel: „LightGBM ist signifikant besser als die Baseline (p = …)“ — nicht nur "
      "„hat höheren F1“.",
      "Muster aus dem Stocks-Projekt (`analyze_seeds.py`) — hier auf CV-Folds übertragen."]),

    ("9", "Erklärbarkeit (SHAP)", "⬜ offen",
     "Global: welche Features tragen. Lokal: warum wurde **diese** Transaktion geflaggt?",
     ["In Banken Pflicht (Regulatorik, GDPR, „Recht auf Erklärung“).",
      "Funktioniert nur, weil wir die interpretierbaren Felder behalten haben — "
      "nicht die anonymen V-Spalten."]),

    ("10", "Betrieb & Monitoring", "⬜ offen",
     "Modell speichern → FastAPI-`/predict` → **PSI-Drift-Check**. Minimalversion, "
     "kein Kubernetes.",
     ["Zeigt, dass der Weg bis zum Betrieb gedacht ist.",
      "Drift ist bei Fraud nicht optional — die Daten haben ihn messbar (siehe Schritt 1)."]),
]

for nr, title, status, desc, notes in steps:
    emoji = {"✅": "✅", "✅ erledigt": "✅"}.get(status, "⬜")
    kids = [p(desc)]
    kids += [bul(n) for n in notes]
    b.append(toggle(f"Schritt {nr} — {title}  [{status}]", kids, emoji))

b.append(div())
b.append(h2("Bereits vorhandene Bausteine"))

b.append(toggle("dbt-Pipeline (Schritt 1+ — fertig & getestet)", [
    bul("5 Modelle, **15/15 Tests grün**, `dbt build` in 16 Sekunden."),
    bul("`stg_transactions`, `stg_identity` — Rohdaten ohne anonyme V-Spalten"),
    bul("`int_time_features`, `int_card_features` — abgeleitete Features"),
    bul("`fct_fraud_features` — **590.540 × 32**, modellfertig"),
    bul("Features: hour_of_day, day_of_week, day_index, log_amount, D1/D2/D4/D10/D15, "
        "card1_count, card1_addr_span, addr1_count, addr1_card_span, n_missing_deltas"),
], "🧱"))

b.append(toggle("Bereinigungs-Entscheidungen (Schritt 2 — getroffen)", [
    bul("**Missing Values:** keine Imputation — LightGBM behandelt sie nativ. "
        "`n_missing_deltas` bleibt als explizites Feature."),
    bul("**Kategorien:** natives LightGBM-Handling (kein One-Hot, kein Target-Encoding) — "
        "sicherer und schmaler."),
    bul("**Identity:** `has_identity`-Flag statt Join (24,4 % Abdeckung)."),
    callout("Absicht: Bereinigung ist eine Entscheidung pro Modell. Bäume brauchen keine "
            "Imputation, neuronale Netze zwingend.", "💡"),
], "🧹"))

b.append(toggle("Leakage-Fix in der Pipeline (Schritt 2 — erledigt)", [
    bul("**Problem:** `card1_count`/`addr1_count` wurden über den **gesamten** Datensatz "
        "gezählt — auch über die Zukunft. Look-ahead Bias."),
    bul("**Messung:** mean 2.528,82 (global) vs. 1.263,91 (Vergangenheit); "
        "97,7 % der Zeilen betroffen."),
    bul("**Fix:** Fensterfunktion `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` — "
        "kumulativ, aktuelle Zeile ausgeschlossen."),
    bul("**Status:** in `int_card_features.sql` umgesetzt, `dbt build` 15/15 Tests grün."),
], "🔒"))

b.append(div())
b.append(h2("Offene To-dos"))
for t, done in [
    ("Schritt 1: Datenqualität prüfen (Notebook 01)", True),
    ("Schritt 2: zeitbasierter Split mit 7-Tage-Puffer + Bereinigung (Notebook 02)", True),
    ("Schritt 2b: Leakage-Fix in dbt (Frequenz-Features auf Vergangenheit)", True),
    ("Schritt 3: Metrikgerüst (PR-AUC, Kostenmatrix, MCC) als wiederverwendbare Funktion", True),
    ("Schritt 4: Baseline Logistische Regression mit Class Weights", True),
    ("Schritt 5: Imbalance-Vergleich (Class Weights vs. SMOTE)", False),
    ("Schritt 6: LightGBM + Feature-Importance", False),
    ("Schritt 7: Schwellwert über Kostenmatrix optimieren", False),
    ("Schritt 8: Signifikanztest (gepaarter Test über CV-Folds)", False),
    ("Schritt 9: SHAP — global + lokal", False),
    ("Schritt 10: FastAPI-Scoring + PSI-Drift-Check", False),
]:
    b.append(todo(t, checked=done))

print("Blöcke:", len(b))
post(PID, b)
print("FERTIG | PAGE_ID:", PID)
