#!/usr/bin/env python3
"""Erzeugt die aussagekraeftigen Grafiken fuer die Ergebnis-Uebersicht.

Alle Zahlen stammen aus den realen Notebook-Laeufen (01-10).
Jede Grafik zeigt EINEN Punkt, nicht viele.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT = "charts"
os.makedirs(OUT, exist_ok=True)

# Einheitlicher Stil
plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

GRUEN = "#27ae60"
GELB = "#e8a33d"
ROT = "#c0392b"
BLAU = "#2c6fbb"
GRAU = "#7f8c8d"
DUNKEL = "#2c3e50"


def speichere(fig, name):
    p = f"{OUT}/{name}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {p}")


# =====================================================================
# 1) Die Modell-Kette — PR-AUC. Der Sprung bei LightGBM.
# =====================================================================
schritte = [
    ("Zufall\n(Betrugsrate)", 0.0330, GRAU),
    ("LogReg\nohne Gewicht", 0.0545, GRAU),
    ("LogReg\nClass Weights", 0.0673, GRAU),
    ("LogReg\n(Schritt 4/5, best)", 0.1043, BLAU),
    ("LightGBM\n(Default)", 0.4110, GRUEN),
    ("LightGBM\n(Testset)", 0.4680, GRUEN),
]
labels = [s_[0] for s_ in schritte]
werte = [s_[1] for s_ in schritte]
farben = [s_[2] for s_ in schritte]

fig, ax = plt.subplots(figsize=(9.6, 5.2))
b = ax.bar(labels, werte, color=farben, width=0.62)
for r, v in zip(b, werte):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}",
            ha="center", fontsize=10.5, fontweight="bold")
# Baseline-Linie + Legende oben links (dort ist Platz)
ax.axhline(0.0330, color=GRAU, ls="--", lw=1.4)
ax.text(0.02, 0.505, "gestrichelt = Baseline (Betrugsrate 0,033)", color=GRAU,
        fontsize=9.5, ha="left", va="center")
# Der grosse Sprung
ax.annotate("", xy=(4.0, 0.4110), xytext=(4.0, 0.1043),
            arrowprops=dict(arrowstyle="<->", color=ROT, lw=2.2))
ax.text(4.18, 0.258, "Modellfamilie\n+0,307", color=ROT, fontsize=11,
        fontweight="bold", va="center")
# Der kleine Sprung — Label in die Luecke zwischen Balken 4 und 5
ax.annotate("", xy=(3.0, 0.1043), xytext=(3.0, 0.0330),
            arrowprops=dict(arrowstyle="<->", color=DUNKEL, lw=1.6))
ax.text(3.0, 0.163, "alle 7 Imbalance-Strategien\n= +0,071", color=DUNKEL,
        fontsize=9.5, ha="center", va="bottom")
ax.set_ylabel("PR-AUC")
ax.set_ylim(0, 0.55)
ax.set_title("Der Sprung kam von der Modellfamilie — nicht vom Tuning")
speichere(fig, "01_modellkette_prauc")


# =====================================================================
# 2) Was hat gewirkt? — Wasserfall: Baseline -> +Imbalance -> +Modellfamilie -> Tuning
# =====================================================================
schritte2 = [
    ("Zufalls-\nbaseline", 0.0330, 0.0, GRAU, "abs"),
    ("+ Imbalance\n(7 Strategien)", 0.0713, 0.0330, BLAU, "delta"),
    ("+ Modellfamilie\n(→ LightGBM)", 0.3067, 0.1043, GRUEN, "delta"),
    ("− Tuning\n(schadet)", -0.0097, 0.4110, ROT, "delta"),
    ("Endstand\nLightGBM", 0.4013, 0.0, DUNKEL, "abs"),
]
fig, ax = plt.subplots(figsize=(9.8, 5.2))
x = np.arange(len(schritte2))
for i, (lab, val, base, col, art) in enumerate(schritte2):
    if art == "abs":
        ax.bar(i, val, color=col, width=0.58)
        ax.text(i, val + 0.012, f"{val:.4f}", ha="center", fontsize=10.5,
                fontweight="bold")
    else:
        bottom = base if val > 0 else base + val
        ax.bar(i, abs(val), bottom=bottom, color=col, width=0.58)
        # Delta-Label ueber dem Balken
        ax.text(i, bottom + abs(val) + 0.012, f"{val:+.4f}", ha="center",
                fontsize=10.5, fontweight="bold", color=col)
        # Verbindungslinie zum naechsten
        if i < len(schritte2) - 1:
            ax.plot([i + 0.29, i + 0.71], [base + val, base + val],
                    color=GRAU, ls=":", lw=1.3, zorder=0)
ax.set_xticks(x); ax.set_xticklabels([s_[0] for s_ in schritte2])
ax.set_ylabel("PR-AUC")
ax.set_ylim(0, 0.52)
ax.set_title("Die Entscheidungskette: ein Hebel wirkt, einer schadet")
ax.text(2.0, 0.045, "der ganze Imbalance-Aufwand\n= +0,071", ha="center",
        fontsize=9.5, color=BLAU, style="italic")
ax.text(1.0, 0.36, "ein anderes Modell\n= +0,307", ha="center",
        fontsize=10, color=GRUEN, fontweight="bold")
speichere(fig, "02_hebel_vergleich")


# =====================================================================
# 3) Kosten — von „kein Modell" zur betragsabhängigen Regel
# =====================================================================
var = ["Kein Modell\n(alles durchlassen)", "Globaler\nSchwellwert",
       "Global\nkalibriert", "BETRAGS-\nABHÄNGIG\n(empfohlen)"]
kosten = [488271, 353137, 355749, 332584]
farben3 = [ROT, GELB, GELB, GRUEN]

fig, ax = plt.subplots(figsize=(9.2, 4.8))
b = ax.bar(var, [k / 1000 for k in kosten], color=farben3, width=0.6)
for r, k in zip(b, kosten):
    ax.text(r.get_x() + r.get_width() / 2, k / 1000 + 10, f"{k:,.0f} €".replace(",", "."),
            ha="center", fontsize=10.5, fontweight="bold")
ax.axhline(488271 / 1000, color=ROT, ls="--", lw=1.3)
ax.set_ylabel("Kosten auf dem Validierungsset (Tausend €)")
ax.set_ylim(0, 560)
ax.annotate("", xy=(3.34, 332.584), xytext=(3.34, 488.271),
            arrowprops=dict(arrowstyle="<->", color=GRUEN, lw=2))
ax.text(3.44, 410, "−31,9 %\n(155.687 €)", color=GRUEN, fontsize=11,
        fontweight="bold", va="center")
ax.annotate("6,5 % günstiger als der beste\nglobale Schwellwert",
            xy=(2.30, 360), xytext=(1.35, 215), fontsize=9.5, color=DUNKEL,
            ha="center",
            arrowprops=dict(arrowstyle="->", color=DUNKEL, lw=1.2,
                            connectionstyle="arc3,rad=-0.25"))
ax.set_xlim(-0.6, 4.0)
ax.set_title("Was die Entscheidungsregel kostet")
speichere(fig, "03_kosten_vergleich")


# =====================================================================
# 4) Die betragsabhängige Schwelle — der Mechanismus
# =====================================================================
a = np.linspace(1, 6000, 500)
p = 35 / (a + 110)          # c_R=35, c_C=110

fig, ax = plt.subplots(figsize=(9.4, 5.2))
ax.plot(a, p, color=BLAU, lw=2.8, zorder=4)
ax.set_xscale("log")
ax.set_xlabel("Transaktionsbetrag (€, logarithmisch)")
ax.set_ylabel("nötige Betrugswahrscheinlichkeit p")
ax.set_ylim(0, 0.38)
ax.set_xlim(0.7, 9000)

# Punkte mit Labels — Positionen so gewaehlt, dass nichts kollidiert
punkte = [
    (2,    "2 € → p ≥ 0,312",    18,  26),
    (50,   "50 € → p ≥ 0,219",   22,  30),
    (500,  "500 € → p ≥ 0,057",  20,  26),
    (4000, "4.000 € → p ≥ 0,009", 6, -34),
]
for amt, txt, dx, dy in punkte:
    pv = 35 / (amt + 110)
    ax.plot([amt], [pv], "o", color=ROT, ms=8, zorder=6)
    ax.annotate(txt, xy=(amt, pv), xytext=(dx, dy), textcoords="offset points",
                fontsize=9.5, color=DUNKEL,
                bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#d5dbdb", lw=0.9))
# Flaechen
ax.fill_between(a, p, 0.38, color=GRUEN, alpha=0.09)
ax.fill_between(a, 0, p, color=ROT, alpha=0.06)
ax.text(1.0, 0.345, "PRÜFEN  (p über der Schwelle)", fontsize=10, color=GRUEN,
        fontweight="bold", va="top")
ax.text(1.0, 0.022, "NICHT prüfen — Prüfung teurer als der Schaden",
        fontsize=9.5, color=ROT, fontweight="bold", va="bottom")
ax.set_title("Ein Schwellwert ist keine Zahl, sondern eine Kurve:  p ≥ 35 / (Betrag + 110)")
speichere(fig, "04_betragsschwelle")


# =====================================================================
# 5) Walk-Forward — LightGBM gewinnt 5 von 5 Folds
# =====================================================================
folds = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"]
lr = [0.0920, 0.1311, 0.1325, 0.1223, 0.2040]
gb = [0.3487, 0.4727, 0.5026, 0.4470, 0.5422]

fig, ax = plt.subplots(figsize=(9.2, 4.6))
x = np.arange(len(folds)); w = 0.36
b1 = ax.bar(x - w/2, lr, w, label="LogReg (Baseline)", color=GRAU)
b2 = ax.bar(x + w/2, gb, w, label="LightGBM", color=GRUEN)
for r, v in zip(b2, gb):
    ax.text(r.get_x() + r.get_width()/2, v + 0.012, f"{v:.3f}", ha="center",
            fontsize=9.5, fontweight="bold")
for r, v in zip(b1, lr):
    ax.text(r.get_x() + r.get_width()/2, v + 0.012, f"{v:.3f}", ha="center",
            fontsize=9, color="#555")
for i, (a_, b_) in enumerate(zip(lr, gb)):
    ax.text(i, max(a_, b_) + 0.075, f"+{b_-a_:.3f}", ha="center",
            color=ROT, fontsize=9.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(folds)
ax.set_ylabel("PR-AUC")
ax.set_ylim(0, 0.68)
ax.legend(frameon=False, loc="upper left")
ax.set_title("LightGBM gewinnt in 5 von 5 Folds (Walk-Forward, 7-Tage-Puffer)")
speichere(fig, "05_walkforward_folds")


# =====================================================================
# 6) SHAP — welche Merkmalsgruppen treiben die Entscheidung
# =====================================================================
gruppen = ["Gerät / Karte", "Distanz / D-Felder", "Zähler (Vergangenheit)",
           "Produkt / E-Mail", "Betrag", "Fehlende Werte", "Zeit"]
anteil = [25.4, 16.6, 14.6, 14.2, 6.9, 3.1, 1.7]

fig, ax = plt.subplots(figsize=(9.0, 4.6))
y = np.arange(len(gruppen))[::-1]
farben6 = [GRUEN if v >= 14 else (GELB if v >= 6 else GRAU) for v in anteil]
b = ax.barh(y, anteil, color=farben6, height=0.62)
for r, v in zip(b, anteil):
    ax.text(v + 0.5, r.get_y() + r.get_height()/2, f"{v:.1f} %", va="center",
            fontsize=10, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(gruppen)
ax.set_xlabel("Anteil an der mittleren |SHAP|-Wirkung")
ax.set_xlim(0, 30)
ax.set_title("Was das Modell wirklich benutzt (12.000 Testfälle)")
speichere(fig, "06_shap_gruppen")


# =====================================================================
# 7) Drift — PSI je Merkmal
# =====================================================================
psi = [("addr1_count", 3.8496), ("addr1_card_span", 2.4725), ("card1_count", 0.6703),
       ("M2", 0.2229), ("M1", 0.2203), ("M3", 0.2202), ("card1_addr_span", 0.1363),
       ("ProductCD", 0.0582), ("log_amount", 0.0057), ("C1", 0.0141)]
namen = [p[0] for p in psi][::-1]
werte = [p[1] for p in psi][::-1]
farben7 = [ROT if v >= 0.25 else (GELB if v >= 0.10 else GRUEN) for v in werte]

fig, ax = plt.subplots(figsize=(9.0, 5.0))
ax.barh(namen, werte, color=farben7, height=0.6)
ax.axvline(0.10, color=GELB, ls="--", lw=1.5)
ax.axvline(0.25, color=ROT, ls="--", lw=1.5)
ax.text(0.10, -0.9, "0,10", color=GELB, fontsize=9, ha="center")
ax.text(0.25, -0.9, "0,25", color=ROT, fontsize=9, ha="center")
ax.set_xscale("log")
ax.set_xlabel("PSI (Trainingszeitraum → Testset, logarithmisch)")
ax.set_xlim(0.004, 8)
ax.set_title("Drift sitzt in den Zähler-Features — nicht im Betrag")
speichere(fig, "07_psi_drift")


# =====================================================================
# 8) Kalibrierung — warum sie Pflicht ist
# =====================================================================
fig, ax = plt.subplots(figsize=(7.4, 4.4))
b = ax.bar(["Roher Score", "Kalibriert", "Echte Rate\n(Referenz)"],
           [0.2274, 0.0332, 0.0330], color=[ROT, GRUEN, GRAU], width=0.55)
for r, v in zip(b, [0.2274, 0.0332, 0.0330]):
    ax.text(r.get_x() + r.get_width()/2, v + 0.005, f"{v:.4f}", ha="center",
            fontsize=11, fontweight="bold")
ax.annotate("", xy=(-0.34, 0.2274), xytext=(-0.34, 0.0330),
            arrowprops=dict(arrowstyle="<->", color=ROT, lw=2))
ax.annotate("roher Score ist 6,9× zu hoch\n→ die Kostenregel wäre FALSCH",
            xy=(0.05, 0.215), xytext=(1.25, 0.175), fontsize=10, color=ROT,
            fontweight="bold", ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color=ROT, lw=1.4,
                            connectionstyle="arc3,rad=0.2"))
ax.set_xlim(-0.62, 2.62)
ax.set_ylabel("mittlerer Score / tatsächliche Rate")
ax.set_ylim(0, 0.26)
ax.set_title("Kalibrierung: erst danach darf die Kostenregel laufen")
speichere(fig, "08_kalibrierung")

print("\nFertig.")
