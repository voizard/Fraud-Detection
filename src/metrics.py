"""Metrikgerüst für unbalancierte Klassifikation (Fraud Detection).

Warum ein eigenes Modul?
------------------------
Bei 3,5 % Betrug ist **Accuracy wertlos**: Ein Modell, das immer "kein Betrug" sagt,
trifft 96,5 % richtig — und findet keinen einzigen Betrug. Gebraucht werden:

  * **PR-AUC** (Precision-Recall) — die Leitmetrik bei seltenen Ereignissen.
    Sie belohnt Treffer in der Minderheitsklasse, während die große Mehrheit
    den Wert kaum "verwässern" kann (anders als ROC-AUC).
  * **ROC-AUC** — zum Vergleich. Sieht bei Imbalance oft gut aus, obwohl das
    Modell praktisch nutzlos ist. Deshalb zeigen wir beide nebeneinander.
  * **MCC** (Matthews Correlation Coefficient) — eine einzige Zahl aus allen vier
    Feldern der Konfusionsmatrix. Robust gegen Imbalance, nur hoch wenn das Modell
    in BEIDEN Klassen funktioniert.
  * **Kostenmatrix** — die einzige Metrik, die das Geschäft abbildet. Ein
    übersehener Betrug kostet den Betrag; ein Fehlalarm kostet eine manuelle
    Prüfung. Daraus folgt der **optimale Schwellwert** — nicht 0,5.

Alle Funktionen sind reine Funktionen: (y_true, y_score) -> Zahl.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# --------------------------------------------------------------------- Basis
def pr_auc(y_true, y_score) -> float:
    """Precision-Recall AUC. Leitmetrik bei seltenen Ereignissen.

    Baseline ist NICHT 0,5, sondern die Betrugsrate (~0,035). Ein PR-AUC von 0,10
    ist also schon ~3x besser als Zufall — das wird oft falsch interpretiert.
    """
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true, y_score) -> float:
    """ROC-AUC — nur zum Vergleich. Optimistisch bei Imbalance."""
    return float(roc_auc_score(y_true, y_score))


def pr_baseline(y_true) -> float:
    """Zufalls-Baseline für PR-AUC = Anteil der positiven Klasse."""
    return float(np.mean(y_true))


# ------------------------------------------------------------ Schwellwert-Metriken
def confusion_at(y_true, y_score, threshold: float):
    """Konfusionsmatrix bei festem Schwellwert -> (tn, fp, fn, tp)."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def precision_at(y_true, y_score, threshold: float) -> float:
    tn, fp, fn, tp = confusion_at(y_true, y_score, threshold)
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall_at(y_true, y_score, threshold: float) -> float:
    tn, fp, fn, tp = confusion_at(y_true, y_score, threshold)
    return tp / (tp + fn) if (tp + fn) else 0.0


def mcc_at(y_true, y_score, threshold: float) -> float:
    """Matthews Correlation Coefficient bei festem Schwellwert.

    Wertebereich -1..+1. 0 = Zufall. Robust gegen Imbalance, weil alle vier
    Felder der Konfusionsmatrix eingehen. Ein Modell, das nur "kein Betrug"
    sagt, bekommt hier sauber 0 — nicht 0,965 wie bei Accuracy.
    """
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return float(matthews_corrcoef(y_true, y_pred))


def f1_at(y_true, y_score, threshold: float) -> float:
    p, r = precision_at(y_true, y_score, threshold), recall_at(y_true, y_score, threshold)
    return 2 * p * r / (p + r) if (p + r) else 0.0


# ------------------------------------------------------------------- Kosten
def expected_cost(y_true, y_score, threshold: float,
                  cost_fp: float = 5.0, cost_fn: float = 200.0) -> float:
    """Erwartete Gesamtkosten bei einem Schwellwert.

    cost_fp = Kosten eines Fehlalarms (manuelle Prüfung)
    cost_fn = Kosten eines übersehenen Betrugs (Verlust)

    Standardwerte sind bewusst als Annahme markiert und in der Analyse
    variierbar — die Zahlen sind eine Setzung, keine Messung.
    """
    tn, fp, fn, tp = confusion_at(y_true, y_score, threshold)
    return float(fp * cost_fp + fn * cost_fn)


def optimal_threshold(y_true, y_score, cost_fp: float = 5.0, cost_fn: float = 200.0,
                      grid: int = 400):
    """Schwellwert mit minimalen erwarteten Kosten.

    Sucht über alle Kandidaten-Schwellwerte (Quantile der Scores) und gibt
    (bester_schwellwert, minimale_kosten, kostenverlauf) zurück.
    """
    y_score = np.asarray(y_score, dtype=float)
    lo, hi = float(y_score.min()), float(y_score.max())
    cands = np.unique(np.quantile(y_score, np.linspace(0.5, 0.9999, grid)))
    costs, rows = [], []
    for t in cands:
        tn, fp, fn, tp = confusion_at(y_true, y_score, t)
        c = fp * cost_fp + fn * cost_fn
        costs.append(c)
        rows.append({"threshold": float(t), "cost": float(c),
                     "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                     "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                     "recall": tp / (tp + fn) if (tp + fn) else 0.0})
    i = int(np.argmin(costs))
    return float(cands[i]), float(costs[i]), rows


def cost_of_no_model(y_true, cost_fn: float = 200.0) -> float:
    """Referenz: gar kein Modell -> jeder Betrug wird übersehen."""
    return float(np.sum(y_true) * cost_fn)


# -------------------------------------------------------------- Komfort
def summary(y_true, y_score, threshold: float = 0.5,
            cost_fp: float = 5.0, cost_fn: float = 200.0) -> dict:
    """Alle Kennzahlen in einem Aufruf — für Berichte."""
    tn, fp, fn, tp = confusion_at(y_true, y_score, threshold)
    return {
        "pr_auc": pr_auc(y_true, y_score),
        "pr_baseline": pr_baseline(y_true),
        "roc_auc": roc_auc(y_true, y_score),
        "threshold": threshold,
        "precision": precision_at(y_true, y_score, threshold),
        "recall": recall_at(y_true, y_score, threshold),
        "f1": f1_at(y_true, y_score, threshold),
        "mcc": mcc_at(y_true, y_score, threshold),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "kosten": expected_cost(y_true, y_score, threshold, cost_fp, cost_fn),
    }


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: maximale Trennung der beiden Score-Verteilungen."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def lift_at(y_true, y_score, k: float = 0.05) -> float:
    """Lift im obersten k-Anteil der Scores (z. B. k=0,05 = Top 5 %).

    Lift 10 heißt: In den Top 5 % der Scores steckt 10x so viel Betrug
    wie im Durchschnitt — direkt übersetzbar in Prüfaufwand.
    """
    y_true = np.asarray(y_true)
    n = max(1, int(len(y_true) * k))
    idx = np.argsort(-np.asarray(y_score))[:n]
    base = y_true.mean()
    return float(y_true[idx].mean() / base) if base else 0.0
