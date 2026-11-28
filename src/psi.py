#!/usr/bin/env python3
"""PSI — Population Stability Index fuer Drift-Monitoring (Schritt 10).

Idee
----
PSI vergleicht die Verteilung eines Merkmals in einer **Referenz** (z. B. dem
Trainingszeitraum) mit der Verteilung in einem **aktuellen** Fenster. Dazu wird
das Merkmal in Bins geschnitten (bei Zahlen: Quantile der Referenz) und je Bin
der Anteil verglichen:

    PSI = sum( (anteil_aktuell - anteil_referenz) * ln(anteil_aktuell / anteil_referenz) )

Daumenregeln (Branchenueblich, keine Naturkonstanten):
    PSI < 0.10          -> stabil, kein Handlungsbedarf
    0.10 <= PSI < 0.25  -> beobachten (moderate Verschiebung)
    PSI >= 0.25         -> deutlich verschoben, Modell pruefen / neu trainieren

Wichtig: PSI misst die **Verschiebung der Eingangsverteilung**, nicht die
Modellguete. Ein stabiles PSI heisst nicht automatisch, dass die Vorhersagen noch
stimmen — und ein hohes PSI heisst nicht automatisch, dass die Guete faellt. PSI ist
ein **Fruehwarnsystem**, kein Urteil.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def _anteile(x: np.ndarray, kanten: np.ndarray) -> np.ndarray:
    """Anteile je Bin, inkl. Randfaecher (-inf, erste] ... (letzte, +inf)."""
    innen = np.histogram(x, bins=kanten)[0].astype(float)
    unten = float(np.sum(x <= kanten[0]))
    oben = float(np.sum(x > kanten[-1]))
    counts = np.concatenate([[unten], innen, [oben]])
    return counts / max(counts.sum(), 1.0)


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """PSI fuer ein numerisches Merkmal. Bin-Kanten = Quantile der Referenz."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    qs = np.linspace(0, 1, bins + 1)
    kanten = np.unique(np.quantile(ref, qs))
    if len(kanten) < 3:                      # fast konstantes Merkmal
        kanten = np.unique(np.concatenate([kanten, kanten + 1e-9]))
        if len(kanten) < 2:
            return 0.0
    p = np.clip(_anteile(ref, kanten), EPS, None)
    q = np.clip(_anteile(cur, kanten), EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref: np.ndarray, cur: np.ndarray) -> float:
    """PSI fuer ein kategoriales Merkmal. Kategorien = Auspraegungen der Referenz."""
    ref = np.asarray(ref, dtype=object)
    cur = np.asarray(cur, dtype=object)
    ref = ref[~_ist_nan(ref)]
    cur = cur[~_ist_nan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    kat, cnt_ref = np.unique(ref, return_counts=True)
    p_map = {k: c for k, c in zip(kat, cnt_ref)}
    n_ref, n_cur = len(ref), len(cur)
    psi = 0.0
    for k in kat:
        p = p_map[k] / n_ref
        q = float(np.sum(cur == k)) / n_cur
        p = max(p, EPS); q = max(q, EPS)
        psi += (q - p) * np.log(q / p)
    # Kategorien, die NEU im aktuellen Fenster auftauchen
    neu = set(cur) - set(kat)
    for k in neu:
        q = float(np.sum(cur == k)) / n_cur
        psi += q * np.log(q / EPS)
    return float(psi)


def _ist_nan(a: np.ndarray) -> np.ndarray:
    return np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in a])


def drift_report(ref: dict, cur: dict, typ: dict | None = None,
                 bins: int = 10) -> list[dict]:
    """PSI fuer mehrere Merkmale.

    ref/cur: {merkmal: array}. typ: {merkmal: 'num'|'cat'}; ohne Angabe wird ein
    numerischer dtype als 'num' gewertet, alles andere als 'cat'.
    Rueckgabe: Liste von Dicts, absteigend nach PSI sortiert.
    """
    typ = typ or {}
    out = []
    for k, r in ref.items():
        c = cur.get(k)
        if c is None:
            continue
        r = np.asarray(r); c = np.asarray(c)
        t = typ.get(k)
        if t is None:
            t = "num" if np.issubdtype(r.dtype, np.number) else "cat"
        val = psi_numeric(r, c, bins) if t == "num" else psi_categorical(r, c)
        ampel = "🟢 stabil" if val < 0.10 else ("🟡 beobachten" if val < 0.25 else "🔴 verschoben")
        out.append({"merkmal": k, "typ": t, "psi": val, "ampel": ampel})
    return sorted(out, key=lambda d: (np.isnan(d["psi"]), -d["psi"]))
