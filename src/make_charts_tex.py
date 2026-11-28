#!/usr/bin/env python3
"""Erzeugt die Ergebnis-Grafiken als echte LaTeX/TikZ-Figuren (englisch).

Alle Zahlen stammen aus den realen Notebook-Laeufen (01-10).
Ablauf: LaTeX-Quelle schreiben -> mit tectonic kompilieren -> PDF-Seite als PNG
rendern (PyMuPDF). Ergebnis landet in charts/ (gleiche Dateinamen wie zuvor).
"""
import math
import os
import subprocess
import sys

import pymupdf  # PyMuPDF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TECTONIC = os.environ.get("TECTONIC", "/tmp/tectonic")
BUILD = os.path.join(ROOT, "build_charts")
OUT = os.path.join(ROOT, "charts")
os.makedirs(BUILD, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

PREAMBLE = r"""\documentclass[border=12pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.95]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[italic,defaultmathsizes]{mathastext}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18, every axis/.append style={font=\sffamily}}
\usepgfplotslibrary{fillbetween}
\usepackage{eurosym}
\usepackage{xcolor}
\definecolor{cgruen}{HTML}{27AE60}
\definecolor{cgelb}{HTML}{E8A33D}
\definecolor{crot}{HTML}{C0392B}
\definecolor{cblau}{HTML}{2C6FBB}
\definecolor{cgrau}{HTML}{7F8C8D}
\definecolor{cdunkel}{HTML}{2C3E50}
\usetikzlibrary{arrows.meta,calc,positioning}
\begin{document}
<<<BODY>>>
\end{document}
"""

CHARTS = []

# =====================================================================
# 1) Model chain — PR-AUC. The jump at LightGBM.
# =====================================================================
CHARTS.append(("01_modellkette_prauc", r"""
\begin{tikzpicture}[x=1.55cm, y=8.2cm, font=\small]
  \draw[->, thick] (-0.5,0) -- (5.9,0);
  \draw[->, thick] (0,0) -- (0,0.645);
  \node[anchor=south, font=\small\bfseries] at (2.9,0.655)
    {The jump came from the model family --- not from tuning};
  \foreach \y in {0.1,0.2,0.3,0.4,0.5,0.6}{
    \draw[cgrau!40, densely dotted] (0,\y) -- (5.78,\y);
    \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,\y) {\y};
  }
  \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,0) {0};
  \draw[cgrau, dashed, thick] (0,0.0330) -- (5.80,0.0330);
  \foreach \i/\v/\c in {0/0.0330/cgrau,1/0.0545/cgrau,2/0.0673/cgrau,
                        3/0.1043/cblau,4/0.4110/cgruen,5/0.4680/cgruen}{
    \fill[\c] (\i-0.30,0) rectangle (\i+0.30,\v);
    \node[anchor=south, font=\scriptsize\bfseries] at (\i,\v+0.020) {\v};
  }
  \draw[<->, crot, very thick] (3.5,0.1043) -- (3.5,0.4110);
  \node[crot, font=\small\bfseries, anchor=east] at (3.38,0.255)
    {model family: $+0.307$};
  \node[cdunkel, font=\small, anchor=west] at (0.02,0.590)
    {all 7 imbalance strategies together: $+0.071$};
  \node[cgrau, font=\small, anchor=west] at (0.02,0.535)
    {dashed line = baseline (fraud rate 0.033)};
  \node[anchor=north, font=\scriptsize, align=center] at (0,-0.010) {Random\\\tiny(fraud rate)};
  \node[anchor=north, font=\scriptsize, align=center] at (1,-0.010) {LogReg\\\tiny(unweighted)};
  \node[anchor=north, font=\scriptsize, align=center] at (2,-0.010) {LogReg\\\tiny(class weights)};
  \node[anchor=north, font=\scriptsize, align=center] at (3,-0.010) {LogReg\\\tiny(best, step 5)};
  \node[anchor=north, font=\scriptsize, align=center] at (4,-0.010) {LightGBM\\\tiny(default)};
  \node[anchor=north, font=\scriptsize, align=center] at (5,-0.010) {LightGBM\\\tiny(test set)};
\end{tikzpicture}
"""))

# =====================================================================
# 2) What worked? Waterfall: baseline -> +imbalance -> +model family -> tuning
# =====================================================================
CHARTS.append(("02_hebel_vergleich", r"""
\begin{tikzpicture}[x=1.75cm, y=9.0cm, font=\small]
  \draw[->, thick] (-0.6,0) -- (4.75,0);
  \draw[->, thick] (0,0) -- (0,0.605);
  \node[anchor=south, font=\small\bfseries] at (2.05,0.610)
    {The decision chain: one lever works, one hurts};
  \foreach \y in {0.1,0.2,0.3,0.4}{
    \draw[cgrau!40, densely dotted] (0,\y) -- (4.62,\y);
    \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,\y) {\y};
  }
  \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,0) {0};
  \fill[cgrau] (-0.30,0) rectangle (0.30,0.0330);
  \node[anchor=south, font=\scriptsize\bfseries] at (0,0.0330) {0.0330};
  \fill[cblau] (0.70,0.0330) rectangle (1.30,0.1043);
  \node[anchor=south, font=\scriptsize\bfseries, cblau] at (1,0.1043) {$+0.0713$};
  \fill[cgruen] (1.70,0.1043) rectangle (2.30,0.4110);
  \node[anchor=south, font=\scriptsize\bfseries, cgruen] at (2,0.4110) {$+0.3067$};
  \fill[crot] (2.70,0.4013) rectangle (3.30,0.4110);
  \node[anchor=south, font=\scriptsize\bfseries, crot] at (3,0.4110) {$-0.0097$};
  \fill[cdunkel] (3.70,0) rectangle (4.30,0.4013);
  \node[anchor=south, font=\scriptsize\bfseries] at (4,0.4013) {0.4013};
  \draw[cgrau, densely dotted] (0.30,0.0330) -- (0.70,0.0330);
  \draw[cgrau, densely dotted] (1.30,0.1043) -- (1.70,0.1043);
  \draw[cgrau, densely dotted] (2.30,0.4110) -- (2.70,0.4110);
  \draw[cgrau, densely dotted] (3.30,0.4013) -- (3.70,0.4013);
  \node[anchor=north, font=\scriptsize, align=center] at (0,-0.010) {random\\baseline};
  \node[anchor=north, font=\scriptsize, align=center] at (1,-0.010) {+ imbalance\\(7 strategies)};
  \node[anchor=north, font=\scriptsize, align=center] at (2,-0.010) {+ model family\\($\to$ LightGBM)};
  \node[anchor=north, font=\scriptsize, align=center] at (3,-0.010) {$-$ tuning\\(hurts)};
  \node[anchor=north, font=\scriptsize, align=center] at (4,-0.010) {final\\LightGBM};
  \node[cblau, font=\small, anchor=west] at (0.02,0.560)
    {imbalance (all 7 strategies): $+0.071$};
  \node[cgruen, font=\small\bfseries, anchor=west] at (0.02,0.505)
    {model family ($\to$ LightGBM): $+0.307$};
\end{tikzpicture}
"""))

# =====================================================================
# 3) Cost — from "no model" to the amount-dependent rule
# =====================================================================
CHARTS.append(("03_kosten_vergleich", r"""
\begin{tikzpicture}[x=1.95cm, y=0.0092cm, font=\small]
  \draw[->, thick] (-0.6,0) -- (4.6,0);
  \draw[->, thick] (0,0) -- (0,560);
  \node[anchor=south, font=\small\bfseries] at (2.0,565)
    {What the decision rule costs (validation set)};
  \foreach \y in {100,200,300,400,500}{
    \draw[cgrau!40, densely dotted] (0,\y) -- (4.55,\y);
    \node[anchor=east, font=\scriptsize, cgrau] at (-0.08,\y) {\y};
  }
  \node[anchor=east, font=\scriptsize, cgrau] at (-0.08,0) {0};
  \node[anchor=south, font=\scriptsize, cgrau, rotate=90] at (-0.55,280)
    {cost (thousand \euro{})};
  \draw[crot, dashed, thick] (0,488.271) -- (4.55,488.271);
  \fill[crot] (0.20,0) rectangle (0.80,488.271);
  \node[anchor=south, font=\scriptsize\bfseries] at (0.5,488.271) {488,271 \euro{}};
  \fill[cgelb] (1.20,0) rectangle (1.80,353.137);
  \node[anchor=south, font=\scriptsize\bfseries] at (1.5,353.137) {353,137 \euro{}};
  \fill[cgelb] (2.20,0) rectangle (2.80,355.749);
  \node[anchor=south, font=\scriptsize\bfseries] at (2.5,355.749) {355,749 \euro{}};
  \fill[cgruen] (3.20,0) rectangle (3.80,332.584);
  \node[anchor=south, font=\scriptsize\bfseries] at (3.5,332.584) {332,584 \euro{}};
  \draw[<->, cgruen, very thick] (4.15,332.584) -- (4.15,488.271);
  \node[cgruen, font=\scriptsize\bfseries, anchor=west] at (4.22,410)
    {$-31.9\,\%$\\$\ (155{,}687$ \euro{}$)$};
  \node[anchor=north, font=\scriptsize, align=center] at (0.5,-0.010) {No model\\(let all through)};
  \node[anchor=north, font=\scriptsize, align=center] at (1.5,-0.010) {Global\\threshold};
  \node[anchor=north, font=\scriptsize, align=center] at (2.5,-0.010) {Global\\calibrated};
  \node[anchor=north, font=\scriptsize, align=center] at (3.5,-0.010) {AMOUNT-\\DEPENDENT\\(recommended)};
\end{tikzpicture}
"""))

# =====================================================================
# 4) The amount-dependent threshold — the mechanism (pgfplots, log axis)
# =====================================================================
CHARTS.append(("04_betragsschwelle", r"""
\begin{tikzpicture}
\begin{axis}[
  width=15cm, height=8.2cm,
  xmode=log, xmin=0.7, xmax=9000,
  ymin=0, ymax=0.42,
  xlabel={Transaction amount (\euro{}, log scale)},
  ylabel={required fraud probability $p$},
  title={A threshold is not a number but a curve: $p \ge 35/(\text{amount}+110)$},
  title style={font=\small\bfseries},
  label style={font=\small},
  tick label style={font=\scriptsize},
  grid=major, grid style={cgrau!25, densely dotted},
  axis lines=left,
]
\addplot[name path=A, draw=none, domain=1:6000, samples=200] {35/(x+110)};
\addplot[name path=B, draw=none, domain=1:6000, samples=200] {0.42};
\addplot[cgruen, opacity=0.10] fill between[of=A and B];
\addplot[name path=C, draw=none, domain=1:6000, samples=200] {0};
\addplot[crot, opacity=0.07] fill between[of=A and C];
\addplot[cblau, very thick, domain=1:6000, samples=300] {35/(x+110)};
\addplot[only marks, mark=*, crot, mark size=2.6pt]
  coordinates {(2,0.3125)(50,0.21875)(500,0.0574)(4000,0.00852)};
\node[cgruen, font=\small\bfseries, anchor=north west] at (axis cs:0.9,0.415)
  {REVIEW};
\node[crot, font=\small\bfseries, anchor=south west] at (axis cs:1.05,0.0205)
  {DO NOT REVIEW};
\node[crot, font=\scriptsize, anchor=south west] at (axis cs:1.05,0.0085)
  {a check costs more than the expected loss};
\node[font=\scriptsize, anchor=west, fill=white, draw=cgrau!40, rounded corners=1pt,
      inner sep=2pt] at (axis cs:2.4,0.300) {2 \euro{} $\to p \ge 0.312$};
\node[font=\scriptsize, anchor=west, fill=white, draw=cgrau!40, rounded corners=1pt,
      inner sep=2pt] at (axis cs:60,0.240) {50 \euro{} $\to p \ge 0.219$};
\node[font=\scriptsize, anchor=west, fill=white, draw=cgrau!40, rounded corners=1pt,
      inner sep=2pt] at (axis cs:640,0.108) {500 \euro{} $\to p \ge 0.057$};
\node[font=\scriptsize, anchor=east, fill=white, draw=cgrau!40, rounded corners=1pt,
      inner sep=2pt] at (axis cs:3800,0.032) {4{,}000 \euro{} $\to p \ge 0.009$};
\end{axis}
\end{tikzpicture}
"""))

# =====================================================================
# 5) Walk-forward — LightGBM wins 5 of 5 folds
# =====================================================================
CHARTS.append(("05_walkforward_folds", r"""
\begin{tikzpicture}[x=1.6cm, y=7.0cm, font=\small]
  \draw[->, thick] (-0.6,0) -- (5.6,0);
  \draw[->, thick] (0,0) -- (0,0.80);
  \node[anchor=south, font=\small\bfseries] at (2.5,0.805)
    {LightGBM wins 5 of 5 folds (walk-forward, 7-day buffer)};
  \foreach \y in {0.1,0.2,0.3,0.4,0.5,0.6,0.7}{
    \draw[cgrau!40, densely dotted] (0,\y) -- (5.55,\y);
    \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,\y) {\y};
  }
  \node[anchor=east, font=\scriptsize, cgrau] at (-0.07,0) {0};
  \node[anchor=east, font=\scriptsize, cgrau, rotate=90] at (-0.45,0.35) {PR-AUC};
  \foreach \i/\lr/\gb/\d/\lab in {
      0/0.0920/0.3487/$+0.2567$/{Fold 1},
      1/0.1311/0.4727/$+0.3415$/{Fold 2},
      2/0.1325/0.5026/$+0.3701$/{Fold 3},
      3/0.1223/0.4470/$+0.3247$/{Fold 4},
      4/0.2040/0.5422/$+0.3382$/{Fold 5}}{
    \fill[cgrau] (\i-0.34,0) rectangle (\i-0.02,\lr);
    \fill[cgruen] (\i+0.02,0) rectangle (\i+0.34,\gb);
    \node[anchor=south, font=\tiny, cgrau] at (\i-0.18,\lr) {\lr};
    \node[anchor=south, font=\tiny, cgruen] at (\i+0.18,\gb) {\gb};
    \ifnum\i=0
      \node[crot, font=\scriptsize\bfseries, anchor=west] at (0.05,\gb+0.075) {\d};
    \else
      \node[crot, font=\scriptsize\bfseries] at (\i,\gb+0.075) {\d};
    \fi
    \node[anchor=north, font=\scriptsize] at (\i,-0.010) {\lab};
  }
  \fill[cgrau] (0.85,0.740) rectangle (1.08,0.768);
  \node[anchor=west, font=\scriptsize] at (1.13,0.754) {LogReg (baseline)};
  \fill[cgruen] (3.05,0.740) rectangle (3.28,0.768);
  \node[anchor=west, font=\scriptsize] at (3.33,0.754) {LightGBM};
\end{tikzpicture}
"""))

# =====================================================================
# 6) SHAP — which feature groups drive the decision (horizontal bars)
# =====================================================================
CHARTS.append(("06_shap_gruppen", r"""
\begin{tikzpicture}[x=0.30cm, y=0.80cm, font=\small]
  \draw[->, thick] (-0.5,-7.30) -- (32,-7.30);
  \draw[thick] (0,0.6) -- (0,-7.30);
  \foreach \x in {0,10,20,30}{
    \draw[cgrau!40, densely dotted] (\x,0.6) -- (\x,-7.30);
    \node[anchor=north, font=\scriptsize, cgrau] at (\x,-7.33) {\x};
  }
  \foreach \i/\v/\lab/\c in {
      0/25.4/{Device / card}/cgruen,
      1/16.6/{Distance / D-fields}/cgruen,
      2/14.6/{Counters (past)}/cgruen,
      3/14.2/{Product / e-mail}/cgruen,
      4/6.9/{Amount}/cgelb,
      5/3.1/{Missing values}/cgrau,
      6/1.7/{Time}/cgrau}{
    \fill[\c] (0,-\i-0.31) rectangle (\v,-\i+0.31);
    \node[anchor=east, font=\small] at (-0.8,-\i) {\lab};
    \node[anchor=west, font=\small\bfseries] at (\v+0.5,-\i) {\v\%};
  }
  \node[anchor=south, font=\small\bfseries] at (13,1.15)
    {What the model actually uses (12{,}000 test cases)};
  \node[anchor=north, font=\scriptsize, cgrau] at (16,-7.95)
    {share of mean $|$SHAP$|$ effect (\%)};
\end{tikzpicture}
"""))

# =====================================================================
# 7) Drift — PSI per feature. Manual TikZ with exact log-scaled positions
#    (pgfplots xbar+log axis mislabels coordinates, so we place bars by hand).
# =====================================================================
_XMIN, _XMAX = 0.004, 8.0
_XW = 11.0
_l0, _l1 = math.log10(_XMIN), math.log10(_XMAX)


def _lx(v):
    return (math.log10(v) - _l0) / (_l1 - _l0) * _XW


_PSI = [
    ("log\\_amount", 0.0057, "cgruen"),
    ("C1", 0.0141, "cgruen"),
    ("ProductCD", 0.0582, "cgruen"),
    ("card1\\_addr\\_span", 0.1363, "cgruen"),
    ("M3", 0.2202, "cgelb"),
    ("M1", 0.2203, "cgelb"),
    ("M2", 0.2229, "cgelb"),
    ("card1\\_count", 0.6703, "crot"),
    ("addr1\\_card\\_span", 2.4725, "crot"),
    ("addr1\\_count", 3.8496, "crot"),
]
_bars = []
for i, (name, val, col) in enumerate(_PSI):
    x = _lx(val)
    _bars.append(
        f"  \\fill[{col}] (0,{-i - 0.30}) rectangle ({x:.3f},{-i + 0.30});\n"
        f"  \\node[anchor=east, font=\\small] at (-0.30,{-i}) {{{name}}};\n"
        f"  \\node[anchor=west, font=\\scriptsize] at ({x + 0.18:.3f},{-i}) "
        f"{{{val:.3f}}};"
    )
_grid = []
for v in (0.01, 0.1, 1.0):
    x = _lx(v)
    lab = "10^{-2}" if v == 0.01 else ("10^{-1}" if v == 0.1 else "10^{0}")
    _grid.append(f"  \\draw[cgrau!35, densely dotted] ({x:.3f},0.55) -- ({x:.3f},-9.75);")
    _grid.append(f"  \\node[anchor=north, font=\\scriptsize, cgrau] at ({x:.3f},-9.78) "
                 f"{{${lab}$}};")
_x10, _x25 = _lx(0.10), _lx(0.25)
CHARTS.append(("07_psi_drift", r"""
\begin{tikzpicture}[x=1cm, y=0.72cm, font=\small]
  \draw[->, thick] (-0.3,0) -- (12.4,0);
  \draw[thick] (0,0.55) -- (0,-9.75);
  \node[anchor=south, font=\small\bfseries] at (6.0,0.90)
    {Drift sits in the counter features --- not in the amount};
  \node[anchor=north, font=\small, cgrau] at (6.0,-10.35)
    {PSI (training period $\to$ test set, log scale)};
""" + "\n".join(_grid) + "\n" + "\n".join(_bars) + r"""
  \draw[cgelb, dashed, thick] (""" + f"{_x10:.3f}" + r""",0.55) -- (""" + f"{_x10:.3f}" + r""",-9.75);
  \draw[crot, dashed, thick] (""" + f"{_x25:.3f}" + r""",0.55) -- (""" + f"{_x25:.3f}" + r""",-9.75);
  \node[cgelb, font=\scriptsize, anchor=south] at (""" + f"{_x10:.3f}" + r""",0.55) {0.10};
  \node[crot, font=\scriptsize, anchor=south] at (""" + f"{_x25:.3f}" + r""",0.55) {0.25};
\end{tikzpicture}
"""))

# =====================================================================
# 8) Calibration — why it is mandatory
# =====================================================================
CHARTS.append(("08_kalibrierung", r"""
\begin{tikzpicture}[x=1.9cm, y=13.0cm, font=\small]
  \draw[->, thick] (-0.6,0) -- (3.05,0);
  \draw[->, thick] (0,0) -- (0,0.34);
  \node[anchor=south, font=\small\bfseries] at (1.2,0.335)
    {Calibration first --- only then may the cost rule run};
  \foreach \y in {0.05,0.10,0.15,0.20,0.25}{
    \draw[cgrau!40, densely dotted] (0,\y) -- (3.0,\y);
    \node[anchor=east, font=\scriptsize, cgrau] at (-0.06,\y) {\y};
  }
  \node[anchor=east, font=\scriptsize, cgrau] at (-0.06,0) {0};
  \fill[crot] (0.20,0) rectangle (0.80,0.2274);
  \node[anchor=south, font=\scriptsize\bfseries] at (0.5,0.2274) {0.2274};
  \fill[cgruen] (1.20,0) rectangle (1.80,0.0332);
  \node[anchor=south, font=\scriptsize\bfseries] at (1.5,0.0332) {0.0332};
  \fill[cgrau] (2.20,0) rectangle (2.80,0.0330);
  \node[anchor=south, font=\scriptsize\bfseries] at (2.5,0.0330) {0.0330};
  \node[anchor=north, font=\scriptsize, align=center] at (0.5,-0.008) {Raw score};
  \node[anchor=north, font=\scriptsize, align=center] at (1.5,-0.008) {Calibrated};
  \node[anchor=north, font=\scriptsize, align=center] at (2.5,-0.008) {True rate\\(reference)};
  \draw[<->, crot, thick] (0.95,0.0330) -- (0.95,0.2274);
  \node[crot, font=\scriptsize\bfseries, anchor=west, align=left] at (1.12,0.245)
    {raw score is $6.9\times$ too high\\$\to$ the cost rule would be WRONG};
\end{tikzpicture}
"""))


def compile_and_render(name, body):
    tex = PREAMBLE.replace("<<<BODY>>>", body)
    texpath = os.path.join(BUILD, name + ".tex")
    with open(texpath, "w", encoding="utf-8") as fh:
        fh.write(tex)
    res = subprocess.run(
        [TECTONIC, "-X", "compile", name + ".tex", "--outdir", "."],
        cwd=BUILD, capture_output=True, text=True, timeout=900,
    )
    pdf = os.path.join(BUILD, name + ".pdf")
    if not os.path.exists(pdf):
        print(f"  FAIL {name}")
        print(res.stdout[-4000:])
        print(res.stderr[-2000:])
        return False
    doc = pymupdf.open(pdf)
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(3.2, 3.2), alpha=False)
    png = os.path.join(OUT, name + ".png")
    pix.save(png)
    doc.close()
    print(f"  OK  {name:<24} {pix.width}x{pix.height}  {os.path.getsize(png)//1024} KB")
    return True


def main():
    ok = 0
    for name, body in CHARTS:
        if compile_and_render(name, body):
            ok += 1
    print(f"\n{ok}/{len(CHARTS)} Grafiken erzeugt in {OUT}")
    return 0 if ok == len(CHARTS) else 1


if __name__ == "__main__":
    sys.exit(main())
