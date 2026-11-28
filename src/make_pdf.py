#!/usr/bin/env python3
"""Notebook -> PDF: Code + Outputs + Erklaerung pro Zelle.

Rendert Markdown, hebt Code via Pygments hervor, bettet Outputs (Text + Bilder)
ein und setzt vor jede Code-Zelle eine Box "Was passiert hier?".
"""
import base64, html, json, re, subprocess, sys, pathlib

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

# ---------------------------------------------------------------- Erklaerungen
# Schluessel = (Notebook-Dateiname, laufende Nummer der Code-Zelle ab 1)
EXPL = {
 ("01_datenqualitaet.ipynb", 1): """
<b>Worum es geht:</b> Verbindung aufbauen — noch keine Datenanalyse.<br>
<b>Was hier passiert:</b> DuckDB liest die CSV <i>direkt</i> aus der Datei, ohne Import in eine
Datenbank. <code>sample_size=20000</code> bedeutet: Für die Typ-Erkennung liest DuckDB nur die
ersten 20.000 Zeilen — das spart massiv Zeit. <code>memory_limit</code> deckelt den RAM, damit
die Analyse auch auf kleinen Maschinen läuft.<br>
<b>Warum kein pandas.read_csv:</b> <code>train_transaction.csv</code> hat 590.540 × 394 Zellen.
Ein voller pandas-Import würde den Speicher sprengen. DuckDB verarbeitet die Datei spaltenweise
und streamt nur, was es braucht.
""",
 ("01_datenqualitaet.ipynb", 2): """
<b>Worum es geht:</b> Erst die Struktur verstehen, dann rechnen.<br>
<b>Was hier passiert:</b> <code>count(*)</code> liefert die Zeilenzahl. Über
<code>LIMIT 0</code> holt DuckDB nur die <i>Spaltenköpfe</i> — null Zeilen Daten — und
<code>.description</code> liefert Name und Typ jeder Spalte. Die Spalten werden anschließend
nach Namensmustern gruppiert (card1–6, addr/dist, C1–C14, D1–D15 …).<br>
<b>Nutzen:</b> Ein Blick auf die Gruppen zeigt sofort, wie der Datensatz aufgebaut ist —
Kartenstammdaten, Adressen, Zähler, Zeit-Deltas — ohne eine einzige Zeile zu laden.
""",
 ("01_datenqualitaet.ipynb", 3): """
<b>Worum es geht:</b> Die Zielvariable <code>isFraud</code> — das Wichtigste zuerst.<br>
<b>Was hier passiert:</b> Gruppierung nach <code>isFraud</code> mit absoluter Zahl und
Prozentanteil. <code>OVER ()</code> ist ein Fenster-Ausdruck über das <i>ganze</i> Ergebnis —
damit lässt sich der Anteil berechnen, ohne eine zweite Abfrage.<br>
<b>Warum das zuerst:</b> Betrug ist ein <b>seltenes Ereignis</b> (3,5 %). Das entscheidet über
die ganze Methodik: <b>Accuracy ist wertlos</b> (ein Modell, das immer „kein Betrug" sagt, ist
zu 96,5 % „richtig"). Gebraucht werden <b>PR-AUC</b> und eine <b>Kostenmatrix</b>.
""",
 ("01_datenqualitaet.ipynb", 4): """
<b>Worum es geht:</b> Fehlende Werte systematisch erfassen.<br>
<b>Was hier passiert:</b> Statt 394 Spalten einzeln zu prüfen, wird per List-Comprehension
<i>eine</i> SQL-Abfrage gebaut, die für jede Spalte den Missing-Anteil berechnet. Das Ergebnis
wird transponiert, sortiert und als Balkendiagramm gezeichnet.<br>
<b>Warum nicht einfach löschen:</b> Bei Fraud ist „fehlt" oft <b>selbst ein Signal</b> (z. B.
fehlende Geräteinfo). Spalten mit &gt;50 % Missing blind zu entfernen, würde Information
vernichten. Die Entscheidung fällt später modellabhängig.
""",
 ("01_datenqualitaet.ipynb", 5): """
<b>Worum es geht:</b> Datenintegrität — darf ich den Daten trauen?<br>
<b>Was hier passiert:</b> Drei Prüfungen in einem: (1) Ist <code>TransactionID</code>
eindeutig? (2) Gibt es Zeilen mit identischem Zeitpunkt, Betrag und Karte (= mögliche
Duplikate)? (3) Wie viele Transaktionen haben überhaupt Geräteinformationen?<br>
<b>Warum wichtig:</b> Doppelte Zeilen zwischen Train und Test wären <b>Leakage</b> — das Modell
würde die Antwort auswendig lernen. Und die Identity-Abdeckung entscheidet, ob sich ein Join
überhaupt lohnt.
""",
 ("01_datenqualitaet.ipynb", 6): """
<b>Worum es geht:</b> Die Zeitdimension — der Grund für den zeitbasierten Split.<br>
<b>Was hier passiert:</b> <code>TransactionDT</code> ist ein Sekunden-Offset. Division durch
86.400 macht Tage daraus. Mit <code>ntile(6)</code> wird der Zeitraum in sechs gleich große
Blöcke geteilt; pro Block wird die Betrugsrate berechnet.<br>
<b>Die Konsequenz:</b> Schwankt die Betrugsrate über die Zeit (<b>Drift</b>), dann würde ein
<b>zufälliger Split</b> Training und Test denselben Drift-Mix geben — das Modell würde sich
selbst betrügen. Deshalb: Training auf der Vergangenheit, Test auf der Zukunft.
""",
 ("01_datenqualitaet.ipynb", 7): """
<b>Worum es geht:</b> Betrugsrate nach Kategorie — erste inhaltliche Muster.<br>
<b>Was hier passiert:</b> Eine wiederverwendbare Funktion filtert je Kategorie auf
Ausprägungen mit mindestens 200 Fällen (sonst sind Prozentsätze Zufall) und zeigt die
Top-Ausprägungen nach Betrugsrate. Aufgerufen für Produktcode, Kartentyp und E-Mail-Domain.<br>
<b>Wichtig:</b> Die Mindestfallzahl ist kein Kosmetik-Detail — ohne sie würde eine Kategorie
mit 3 Fällen und 1 Betrug als „33 % Betrugsrate" erscheinen und falsche Schlüsse erzeugen.
""",
 ("01_datenqualitaet.ipynb", 8): """
<b>Worum es geht:</b> Der Befund in vier Zeilen — die Grundlage für alle weiteren Schritte.<br>
<b>Was hier passiert:</b> Alle Kennzahlen aus den vorherigen Zellen werden zusammengefasst
und <b>interpretiert</b>: Imbalance ⇒ PR-AUC statt Accuracy. Drift ⇒ zeitbasierter Split.
Missing ⇒ Strategie nötig. Identity-Abdeckung ⇒ Flag statt Join.<br>
<b>Warum als Text und nicht als Tabelle:</b> Ein Befund, der die Konsequenz schon mitliefert,
ist die Grundlage für jede spätere Entscheidung — und der Anfang des Projektberichts.
""",
 ("02_split_und_bereinigung.ipynb", 1): """
<b>Worum es geht:</b> Anschluss an die dbt-Pipeline — ab hier arbeiten wir auf dem
modellfertigen Mart.<br>
<b>Was hier passiert:</b> Verbindung auf <code>fraud.duckdb</code>, Speicherlimit auf 700 MB.
Aus <code>fct_fraud_features</code> werden die minimalen und maximalen Zeitstempel gelesen und
in Tage umgerechnet — die Bezugsgröße für alle Split-Grenzen.<br>
<b>Warum kein CSV-Parsing mehr:</b> Die Bereinigung und Anreicherung ist bereits in dbt
passiert (5 Modelle, 15 Tests). Hier wird nur noch modelliert — sauber getrennt.
""",
 ("02_split_und_bereinigung.ipynb", 2): """
<b>Worum es geht:</b> Der Split — die wichtigste Entscheidung vor dem Modell.<br>
<b>Was hier passiert:</b> Die Grenzen werden als <b>Zeitpunkte</b> berechnet, nicht als
Zeilenzahlen: 70 % der Spanne für Training, dann 7 Tage Puffer, 15 % Validierung, wieder
7 Tage Puffer, der Rest ist Test. <code>split_sql()</code> erzeugt die Zuordnung per
<code>CASE</code>.<br>
<b>Warum ein Puffer (Gap):</b> Betrugs-Labels sind <b>verzögert</b> (Chargebacks). Ohne Puffer
könnte eine Transaktion am Trainingsrand mit einer Rückbuchungswelle im Test zusammenhängen —
Information würde über die Grenze schimmert. Preis: ~6,5 % der Daten.<br>
<b>Wichtig:</b> Die Aggregation läuft <i>in DuckDB</i>. Würde man die ganze Tabelle nach
pandas laden (<code>.df()</code>), wäre der RAM sofort voll.
""",
 ("02_split_und_bereinigung.ipynb", 3): """
<b>Worum es geht:</b> Der Leakage-Audit — der kritischste Teil von Schritt 2.<br>
<b>Was hier passiert:</b> Es werden <b>zwei</b> Versionen von <code>card1_count</code>
verglichen: die globale (über den ganzen Datensatz gezählte, in der dbt-Pipeline) und die
korrekte <b>Vergangenheits-Version</b>. Das Fenster
<code>ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING</code> zählt kumulativ bis zur
jeweiligen Zeile — die aktuelle ausgeschlossen. Dann werden Mittelwerte und Korrelationen
mit <code>isFraud</code> gegenübergestellt.<br>
<b>Der Befund:</b> Die globale Version ist <b>Look-ahead Bias</b> — eine Trainings-Transaktion
„weiß", wie viele Transaktionen derselben Karte <i>in der Zukunft</i> folgen. In 97,7 % der
Zeilen unterscheiden sich die Werte. Der Effekt auf die Korrelation ist hier klein, aber
strukturell falsch — bei Summen- oder Velocity-Features wäre er groß.
""",
 ("02_split_und_bereinigung.ipynb", 4): """
<b>Worum es geht:</b> Missing-Entscheidung dokumentieren statt improvisieren.<br>
<b>Was hier passiert:</b> Die Missing-Quoten der auffälligsten Spalten werden ausgegeben.
Gefüllt wird <b>nichts</b>.<br>
<b>Warum:</b> LightGBM behandelt fehlende Werte <b>nativ</b> — es lernt, in welche Richtung
fehlende Werte weisen. Eine Imputation würde dieses Signal zerstören. Bei einem neuronalen
Netz wäre es anders; dann würde man <i>in der Pipeline</i> imputieren, nicht in den Daten.
""",
 ("02_split_und_bereinigung.ipynb", 5): """
<b>Worum es geht:</b> Die Identity-Tabelle — einbauen oder nicht?<br>
<b>Was hier passiert:</b> Ein <code>EXISTS</code>-Test zählt, für wie viele Transaktionen
überhaupt Geräteinformationen vorliegen.<br>
<b>Die Entscheidung:</b> Nur <b>24,4 %</b> Abdeckung. Ein normaler Join würde 75,6 % der
Zeilen mit NULL füllen — das Modell könnte „keine Geräteinfo" nicht von „Gerät unbekannt"
unterscheiden. Lösung: ein explizites <code>has_identity</code>-Flag (1/0), die Gerätefelder
kommen später gezielt dazu.
""",
 ("02_split_und_bereinigung.ipynb", 6): """
<b>Worum es geht:</b> Kontrolle — ist der Split wirklich sauber?<br>
<b>Was hier passiert:</b> Für jede <code>TransactionID</code> wird gezählt, in wie vielen
Teilen sie vorkommt. Das Maximum <b>muss 1</b> sein, sonst gibt es Überlappung und damit
Leakage. Zusätzlich werden die Kennzahlen aller Teile und die tatsächlichen Gap-Größen
ausgegeben.<br>
<b>Warum das Pflicht ist:</b> Ein Split, der nicht überprüft wird, ist eine Behauptung. Hier
wird sie zur belegten Tatsache — 0 Mehrfachzuordnungen, Gap exakt 7,0 Tage.
""",
 ("03_metrikgeruest.ipynb", 1): """
<b>Worum es geht:</b> Das selbstgebaute Metrikmodul einbinden.<br>
<b>Was hier passiert:</b> <code>sys.path.insert(0, "src")</code> macht das eigene Modul
importierbar. Danach werden 15 Funktionen importiert — PR-AUC, MCC, Kostenmatrix,
Schwellwert-Optimierung und so weiter.<br>
<b>Warum ein eigenes Modul:</b> Dieselben Funktionen werden in Schritt 4–10 für
<i>jedes</i> Modell benutzt. Ein zentrales Modul verhindert, dass sich die Bewertung
zwischen den Modellen schleichend unterscheidet — ein häufiger, schwer zu findender Fehler.
""",
 ("03_metrikgeruest.ipynb", 2): """
<b>Worum es geht:</b> Die echten Labels holen — und drei künstliche Modelle bauen.<br>
<b>Was hier passiert:</b> Aus <code>fct_fraud_features</code> wird die
<b>Validierungsmenge</b> gezogen (56.669 Zeilen, 3,3 % Betrug) — <b>nicht</b> das Testset,
das bleibt bis Schritt 8 versiegelt. Dann entstehen drei Modelle: A sagt immer „kein
Betrug", B würfelt, C bekommt ein schwaches Signal.<br>
<b>Wichtig bei Modell C:</b> Es ist bewusst so gebaut, dass sich die Score-Verteilungen
von Betrug und Nicht-Betrug <b>stark überlappen</b> — wie im echten Betrieb. Ein künstlich
leicht trennbares Modell würde einen unrealistisch hohen PR-AUC liefern und den
Lerneffekt zerstören.
""",
 ("03_metrikgeruest.ipynb", 3): """
<b>Worum es geht:</b> Der Beweis, dass Accuracy im Fraud-Bereich täuscht.<br>
<b>Was hier passiert:</b> Für alle drei Modelle werden Accuracy, PR-AUC, ROC-AUC, MCC und
Recall berechnet und nebeneinandergestellt.<br>
<b>Das Ergebnis:</b> Modell A hat die <b>höchste Accuracy (96,7 %)</b> — und findet
<b>keinen einzigen</b> Betrug. MCC deckt das schonungslos auf: <b>0,00</b>. Das ist der
Grund, warum MCC und PR-AUC die Leitmetriken sind und Accuracy hier gar nicht erst
auftaucht.
""",
 ("03_metrikgeruest.ipynb", 4): """
<b>Worum es geht:</b> Der kostenoptimale Schwellwert — und warum er nicht 0,5 ist.<br>
<b>Was hier passiert:</b> <code>optimal_threshold()</code> probiert hunderte
Schwellwerte durch und berechnet für jeden die erwarteten Kosten:
<code>Fehlalarme × 5 € + übersehene Betrugsfälle × 200 €</code>. Ausgegeben wird der
billigste.<br>
<b>Das Verhältnis 40:1 ist der Kern:</b> Ein übersehener Betrug kostet 40× so viel wie
ein Fehlalarm. Deshalb ist es rational, viele Fehlalarme in Kauf zu nehmen. Die
Kostenannahmen sind ausdrücklich eine <b>Setzung</b>, keine Messung — das steht auch
so im Notebook.
""",
 ("03_metrikgeruest.ipynb", 5): """
<b>Worum es geht:</b> Die Kostenkurve sichtbar machen.<br>
<b>Was hier passiert:</b> Links die Kosten über den Schwellwert — sie fallen erst, erreichen
ein Minimum und steigen dann wieder (zu viele Fehlalarme). Rechts die
Precision-Recall-Kurve, mit dem Kostenoptimum als grünem Punkt.<br>
<b>Die Kernaussage:</b> Der grüne Punkt liegt <b>nicht</b> dort, wo Precision und Recall
maximal sind. Das Kostenoptimum ist eine <b>geschäftliche</b> Entscheidung, keine
technische — genau dieser Unterschied wird hier sichtbar.
""",
 ("03_metrikgeruest.ipynb", 6): """
<b>Worum es geht:</b> Wie stabil ist der Schwellwert, wenn meine Kostenannahme falsch ist?<br>
<b>Was hier passiert:</b> Die Optimierung läuft über ein <b>Raster</b> von
Kostenverhältnissen (5:1 bis 320:1) und zeigt, wie Schwellwert, Recall und Precision
wandern.<br>
<b>Warum das wichtiger ist als ein einzelner „optimaler" Wert:</b> Ein Schwellwert, der
bei 10:1 und bei 100:1 völlig anders liegt, ist <b>keine belastbare Empfehlung</b>. Die
Tabelle zeigt: Der Wert wandert <b>systematisch und monoton</b> — das Ergebnis ist
verlässlich, auch wenn die Kostenannahme unsicher ist.
""",
 ("03_metrikgeruest.ipynb", 7): """
<b>Worum es geht:</b> Alle Kennzahlen in einem Aufruf — die Vorlage für Schritt 4–8.<br>
<b>Was hier passiert:</b> <code>summary()</code> liefert PR-AUC, ROC-AUC, KS, Lift, MCC,
Precision, Recall, F1, Konfusionsmatrix und erwartete Kosten auf einmal. Dazu
<code>lift_at()</code>: der Lift im obersten 5-%-Anteil der Scores — direkt übersetzbar
in Prüfaufwand („Lift 7 heißt: In den Top 5 % steckt 7× so viel Betrug wie im Schnitt").<br>
<b>Nutzen:</b> Ab jetzt wird jedes Modell mit exakt diesem Bericht dokumentiert — die
Modelle werden damit vergleichbar.
""",
 ("04_baseline.ipynb", 1): """
<b>Worum es geht:</b> Werkzeuge laden — das Metrikgerüst aus Schritt 3 wird wiederverwendet.<br>
<b>Was hier passiert:</b> Import von <code>metrics</code> (dieselben Funktionen wie in Schritt 3)
plus DuckDB, scipy.sparse und scikit-learn.<br>
<b>Warum das wichtig ist:</b> Alle Modelle werden mit <b>identischen</b> Funktionen bewertet.
Würde man die Metriken pro Notebook neu schreiben, würden sich die Bewertungen schleichend
unterscheiden — und der Modellvergleich wäre wertlos.
""",
 ("04_baseline.ipynb", 2): """
<b>Worum es geht:</b> Die Feature-Matrix aufbauen — speicherschonend.<br>
<b>Was hier passiert:</b> Verbindung auf die dbt-Datenbank, Split-Grenzen neu berechnen
(identisch zu Schritt 2), dann <code>lade()</code>: numerische Spalten als <code>float32</code>,
kategoriale Spalten über <code>factorize</code> in <b>Integer-Codes</b>.<br>
<b>Warum dieser Aufwand:</b> Ein naiver Weg (<code>SELECT *</code> + <code>.df()</code> +
sklearn-Pipeline) sprengt das 1-GB-Speicherlimit. Drei Ursachen: die <b>Breite</b> des
Datensatzes kostet mehr als die Höhe, <code>StandardScaler</code> würde die dünnbesetzte
Matrix wieder <b>dicht</b> machen, und pandas-<code>object</code>-Spalten für Text sind
extrem teuer. <code>fetchnumpy()</code> spart gegenüber <code>.df()</code> rund 450 MB.
""",
 ("04_baseline.ipynb", 3): """
<b>Worum es geht:</b> Vorverarbeitung — und eine Falle, in die man leicht tappt.<br>
<b>Was hier passiert:</b> Median-Imputation, Fehl-Flags, MaxAbs-Skalierung und One-Hot.
Alles wird <b>nur auf Train</b> gefittet.<br>
<b>Die Falle:</b> Das Fehl-Muster muss aus den <b>rohen</b> Werten entstehen — <b>vor</b> dem
Füllen. Wer zuerst füllt und danach <code>np.isnan()</code> aufruft, bekommt eine Matrix aus
lauter <code>False</code>: Train hätte Null-Flag-Spalten, die Validierung echte Flags.
<b>Train und Validierung bekämen unterschiedliche Features</b> — und das Modell würde still
schlechter. Genau dieser Fehler steckte in meiner ersten Version; er ist nur durch Nachrechnen
zu finden.<br>
<b>Kein Leakage:</b> Median und Skalierung entstehen aus Train und werden auf Validierung
angewendet — nicht umgekehrt.
""",
 ("04_baseline.ipynb", 4): """
<b>Worum es geht:</b> Das eine Modell trainieren — in zwei Varianten.<br>
<b>Was hier passiert:</b> Zwei identische LogReg-Modelle, Unterschied nur
<code>class_weight</code>: einmal <code>None</code>, einmal <code>"balanced"</code>. Danach
wird die Validierungsmatrix <b>einmal</b> gebaut und für beide Modelle genutzt.<br>
<b>Warum kein Tuning:</b> Kein <code>C</code>, kein Penalty. Die Baseline soll der ehrliche
<b>Nullpunkt</b> sein — nicht ein optimiertes Modell. Sonst wäre später nicht mehr
unterscheidbar, was LightGBM leistet und was nur Tuning war.
""",
 ("04_baseline.ipynb", 5): """
<b>Worum es geht:</b> Der entscheidende Vergleich bei Schwellwert 0,50.<br>
<b>Was hier passiert:</b> Beide Modelle werden mit denselben fünf Kennzahlen gemessen.<br>
<b>Das Ergebnis:</b> <b>Ohne Gewichtung</b> findet das Modell praktisch nichts — der Recall
liegt bei <b>0,007</b> (0,7 % aller Betrugsfälle!). Es sagt fast immer „kein Betrug".
<b>Mit Class Weights</b> springt der Recall auf <b>0,641</b>. Der Preis: Die Precision sinkt.
Das ist die richtige Verschiebung — ein Fehlalarm kostet 5 €, ein übersehener Betrug 200 €.
""",
 ("04_baseline.ipynb", 6): """
<b>Worum es geht:</b> Der faire Vergleich — bei minimalen Kosten, nicht bei 0,50.<br>
<b>Was hier passiert:</b> Für beide Modelle wird der kostenoptimale Schwellwert gesucht und
mit den Referenzpunkten verglichen (kein Modell / naiver Schwellwert 0,50).<br>
<b>Warum das nötig ist:</b> Class Weights <b>verschieben die Score-Verteilung</b> — die
natürliche Schwelle liegt nicht mehr bei 0,50. Ein Vergleich bei 0,50 würde das gewichtete
Modell systematisch schlechter darstellen, als es ist. Deshalb ist der Kostenvergleich die
einzige faire Gegenüberstellung.
""",
 ("04_baseline.ipynb", 7): """
<b>Worum es geht:</b> ROC- und PR-Kurve nebeneinander.<br>
<b>Was hier passiert:</b> Beide Modelle werden in beiden Kurven gezeichnet, dazu die
Zufallslinie (ROC) und die Betrugsrate als Baseline (PR).<br>
<b>Die Lehre:</b> In der <b>ROC-Kurve</b> liegen die Modelle nah beieinander — der Unterschied
wirkt klein. In der <b>PR-Kurve</b> wird er deutlich. Genau das ist der Grund, warum ROC-AUC
bei seltenen Ereignissen <b>täuscht</b>: Sie ignoriert, wie viele Fehlalarme real entstehen.
""",
 ("04_baseline.ipynb", 8): """
<b>Worum es geht:</b> In das Modell hineinschauen — der Vorteil der LogReg.<br>
<b>Was hier passiert:</b> Die Koeffizienten werden den Feature-Namen zugeordnet und nach
Stärke sortiert. Ein <code>assert</code> stellt sicher, dass Namen und Koeffizienten
zusammenpassen.<br>
<b>Das Ergebnis ist plausibel:</b> <code>C1</code> (Zähler) und <code>log_amount</code> führen
— beides bekannte Betrugssignale. Man sieht außerdem, dass der Betrag <b>positiv</b> wirkt
(höherer Betrag → eher Betrug) und die Fehl-Flags eigene Spalten bekommen haben.<br>
<b>Warum das hier wichtig ist:</b> Bei einem Baumensemble ist diese direkte Lesbarkeit
verloren — das ist ein echter Nachteil, den man gegen die bessere Leistung abwägen muss.
""",
 ("04_baseline.ipynb", 9): """
<b>Worum es geht:</b> Wie viele Merkmale tragen überhaupt etwas bei?<br>
<b>Was hier passiert:</b> Zählung der Merkmale mit Gewicht ungleich null, aufgeteilt nach
Vorzeichen, plus der stärkste Einzelwert.<br>
<b>Nutzen:</b> Ein Modell, bei dem fast alle Gewichte null wären, hätte nichts gelernt. Hier
haben 166 von 182 Merkmalen ein Gewicht — das Modell nutzt die Information breit, statt sich
auf ein Merkmal zu verlassen.
""",
 ("04_baseline.ipynb", 10): """
<b>Worum es geht:</b> Die Zahl, die ein Teamleiter versteht — Lift.<br>
<b>Was hier passiert:</b> Für die obersten 1 %, 2 %, 5 %, 10 % und 20 % der Scores wird
berechnet, wie viel mehr Betrug dort steckt als im Durchschnitt.<br>
<b>Das Ergebnis:</b> Lift ≈ <b>2,6</b> in den Top 5 % — wer nur 5 % der Transaktionen prüft,
findet dort rund 2,6× so viel Betrug wie im Schnitt. Das ist ein <b>ehrlicher, schwacher</b>
Wert: Die Baseline ist eine einfache lineare Regression, kein Produktionsmodell. Aber sie
ist der <b>Anker</b>, an dem sich LightGBM in Schritt 6 messen lassen muss.
""",
 ("05_imbalance.ipynb", 1): """
<b>Worum es geht:</b> Werkzeuge für den Imbalance-Vergleich laden.<br>
<b>Was hier passiert:</b> Das Metrikgerüst aus Schritt 3, plus <code>imbalanced-learn</code>
für SMOTE und die Resampling-Verfahren.<br>
<b>Wichtig:</b> Dieselben Metrikfunktionen wie in Schritt 3 und 4 — sonst wäre der Vergleich
zwischen den Strategien wertlos.
""",
 ("05_imbalance.ipynb", 2): """
<b>Worum es geht:</b> Den numerischen Block laden.<br>
<b>Was hier passiert:</b> Dieselbe speicherschonende Lade-Logik wie in Schritt 4
(<code>fetchnumpy()</code>), aber nur die 16 numerischen Spalten. Das Trainingsverhältnis
ist <b>1:27</b> — auf einen Betrugsfall kommen 27 normale.<br>
<b>Warum nur numerisch:</b> Der eigentliche Vergleich läuft auf diesem Block, damit die
Resampling-Strategie isoliert geprüft werden kann — ohne dass der Speicher die Analyse
bestimmt.
""",
 ("05_imbalance.ipynb", 3): """
<b>Worum es geht:</b> Vorverarbeitung — Median und Fehl-Flags.<br>
<b>Was hier passiert:</b> Das Fehl-Muster wird <b>vor</b> dem Füllen gesichert (die Lehre
aus Schritt 4!), Median und Skalierung kommen ausschließlich aus Train. Die 16 Fehl-Flags
werden als eigene 0/1-Spalten mitgegeben — insgesamt 32 Merkmale.<br>
<b>Bewusste Entscheidung:</b> SMOTE interpoliert die Fehl-Flags später zu Zwischenwerten.
Für ein lineares Modell ist das unproblematisch, aber es ist eine Entscheidung, die im
Code steht — nicht ein Versehen.
""",
 ("05_imbalance.ipynb", 4): """
<b>Worum es geht:</b> Alle sieben Strategien trainieren.<br>
<b>Was hier passiert:</b> Für jede Strategie werden die Trainingsdaten aufbereitet, dann
wird <b>dasselbe</b> Modell (LogReg, kein Tuning) gefittet. Ausgegeben wird, wie stark
jede Strategie in die Daten eingreift.<br>
<b>Was die Tabelle verrät:</b> RUS wirft 93 % der Daten weg (46.092 statt 438.125 Zeilen).
SMOTE (100 %) verdoppelt sie (845.522). Class Weights lässt die Daten <b>unberührt</b>.
Je stärker der Eingriff, desto mehr Nebeneffekte — das ist der erste Hinweis.
""",
 ("05_imbalance.ipynb", 5): """
<b>Worum es geht:</b> Alle Strategien bewerten — beim kostenoptimalen Schwellwert.<br>
<b>Was hier passiert:</b> Für jede Strategie werden PR-AUC, ROC-AUC, MCC und die Kosten
beim optimalen Schwellwert berechnet.<br>
<b>Der wichtigste Blick gilt zwei Spalten gleichzeitig:</b> <code>Schwelle*</code> und
<code>Kosten*</code>. Die Schwellen wandern extrem — von 0,034 (keine Behandlung) bis
0,486 (SMOTE 100 %). Ein Vergleich bei 0,50 wäre völlig irreführend gewesen.<br>
<b>Warum MCC@0,5 bei einigen Strategien ~0 ist:</b> Weil 0,5 für sie eine völlig falsche
Schwelle ist — nicht, weil das Modell schlecht wäre.
""",
 ("05_imbalance.ipynb", 6): """
<b>Worum es geht:</b> PR-Kurven und Score-Verteilungen nebeneinander.<br>
<b>Was hier passiert:</b> Links alle PR-Kurven (die Trennschärfe), rechts die
Score-Verteilung der Nicht-Betrugsfälle (die Skala).<br>
<b>Die Kernbeobachtung:</b> In der <b>PR-Kurve</b> unterscheiden sich die Strategien
sichtbar. In der <b>Score-Verteilung</b> sieht man, warum: Die Resampling-Modelle
produzieren grundsätzlich höhere Scores — sie haben „gelernt", dass Betrug häufig ist.
Das ist <b>kein Fehler</b>, macht aber den Schwellwert 0,5 bedeutungslos.
""",
 ("05_imbalance.ipynb", 7): """
<b>Worum es geht:</b> Stimmen die Rangfolgen nach Kosten und nach Trennschärfe überein?<br>
<b>Was hier passiert:</b> Die Strategien werden einmal nach Kosten und einmal nach PR-AUC
sortiert, dann verglichen.<br>
<b>Das Ergebnis:</b> Beide Rangfolgen stimmen überein — SMOTE (100 %) führt in beiden. Das
ist ein <b>ehrliches</b> Ergebnis: Es gibt hier keinen Widerspruch zwischen technischer und
geschäftlicher Sicht. Aber siehe die nächste Zelle — die Abstände sind winzig.
""",
 ("05_imbalance.ipynb", 8): """
<b>Worum es geht:</b> Der ehrliche Test — wie groß ist der Unterschied wirklich?<br>
<b>Was hier passiert:</b> Die Differenz jeder Strategie gegenüber Class Weights, in PR-AUC
und in Euro.<br>
<b>Das Ergebnis ist ernüchternd:</b> Der <b>gesamte</b> Kostenunterschied aller sieben
Strategien beträgt ~1.400 € auf 215.000 € — also <b>0,6 %</b>. Der Unterschied zwischen
„keine Behandlung" und der besten Strategie ist noch kleiner.<br>
<b>Aber:</b> Die PR-AUC steigt von 0,0735 auf 0,1043 — das sind <b>+42 % Trennschärfe</b>.
Das Modell <b>sortiert besser</b>, es verschiebt nur die Skala. Genau darum sieht man den
Effekt an den Kosten kaum und an der PR-Kurve deutlich.<br>
<b>Fazit:</b> Die Churn-Hypothese bestätigt sich — SMOTE verbessert das Fehlerprofil, aber
der Business-Effekt bleibt klein, weil die Kostenkurve flach ist.
""",
 ("06_lightgbm.ipynb", 1): """
<b>Worum es geht:</b> Werkzeuge laden — LightGBM plus das Metrikgerüst.<br>
<b>Was hier passiert:</b> Import von <code>lightgbm</code>, der Metrikfunktionen aus Schritt 3
und der LogReg für die Referenz.<br>
<b>Warum das wichtig ist:</b> Die LogReg wird hier <b>unter denselben Bedingungen</b> neu
trainiert — auf demselben Feature-Satz, derselben Zeitaufteilung. Nur so ist der Vergleich
zwischen den Modellfamilien fair.
""",
 ("06_lightgbm.ipynb", 2): """
<b>Worum es geht:</b> Daten laden — mit nativen kategorialen Merkmalen.<br>
<b>Was hier passiert:</b> Die kategorialen Spalten werden als <code>pandas.Categorical</code>
übergeben, LightGBM erkennt sie selbst. Fehlende Werte bleiben NaN.<br>
<b>Der Unterschied zu Schritt 4:</b> Kein One-Hot (150 Dummy-Spalten), keine
Median-Imputation. Das ist schneller, sparsamer und fachlich besser — ein Baum kann
„<code>P_emaildomain</code> ist eine von drei Werten" als <b>eine</b> Bedingung prüfen,
One-Hot braucht drei getrennte Schwellen.
""",
 ("06_lightgbm.ipynb", 3): """
<b>Worum es geht:</b> Der innere Split für Early Stopping.<br>
<b>Was hier passiert:</b> Innerhalb von Train werden die letzten 15 % der Zeit als
Kontrollmenge abgetrennt. Fit: 377.669 Zeilen, Early-Stopping: 60.456 Zeilen.<br>
<b>Warum das nötig ist:</b> Early Stopping braucht eine Kontrollmenge. Nimmt man dafür die
<b>Validierung</b>, optimiert man auf sie — und sie ist als unabhängiger Test verbraucht.
<b>Warum zeitlich und nicht zufällig:</b> Bei einem zufälligen Split kämen Kontrollzeilen aus
derselben Zeit wie die Trainingszeilen — das Modell „sieht" die Zeitstruktur und die
Abbruch-Entscheidung wäre zu optimistisch.
""",
 ("06_lightgbm.ipynb", 4): """
<b>Worum es geht:</b> Drei Stufen trainieren — Default, Early Stopping, leichtes Tuning.<br>
<b>Was hier passiert:</b> Dasselbe Modell mit drei Konfigurationen. Ausgegeben wird auch die
Trainingsdauer.<br>
<b>Warum <code>scale_pos_weight</code>:</b> Es dreht das Klassenverhältnis im Lernprozess um
(28,3 : 1). <b>Achtung:</b> Das verschiebt die Score-Skala — dieselbe Lehre wie in Schritt 5.
Der Vergleich läuft deshalb wieder bei minimalen Kosten, nicht bei 0,50.<br>
<b>Das überraschende Ergebnis:</b> Mehr Runden und mehr Blätter machen das Modell
<b>schlechter</b> (0,4110 → 0,4013). Alle drei liegen innerhalb von 0,01 — das ist Rauschen.
Ehrliche Aussage: <b>Tuning hat hier keinen messbaren Effekt.</b>
""",
 ("06_lightgbm.ipynb", 5): """
<b>Worum es geht:</b> Der Modellvergleich — mit der LogReg als Referenz.<br>
<b>Was hier passiert:</b> Die LogReg wird unter <b>identischen</b> Bedingungen neu trainiert
(gleicher Feature-Satz, gleiche Zeitaufteilung), dann alle Modelle gegen die Betrugsrate
gemessen.<br>
<b>Das Ergebnis:</b> LogReg 0,1122, LightGBM 0,4110 — das ist <b>3,7×</b>. Und gegenüber dem
besten Ergebnis aus dem ganzen Schritt 5 (0,1043) ist es <b>3,9×</b>.<br>
<b>Die Einordnung:</b> Die Verbesserung ist <b>nicht</b> „LightGBM ist immer besser". Sie heißt:
Für tabellarische Daten mit <b>Wechselwirkungen</b> (Betrag × Kartenhistorie × Zeitmuster) ist
Boosting die passende Familie.
""",
 ("06_lightgbm.ipynb", 6): """
<b>Worum es geht:</b> PR- und ROC-Kurven aller Modelle.<br>
<b>Was hier passiert:</b> Beide Kurvenarten werden für LogReg und die drei LightGBM-Varianten
gezeichnet, dazu die Betrugsrate als Baseline.<br>
<b>Was man sieht:</b> Die LightGBM-Kurven liegen in der PR-Kurve <b>deutlich</b> über der
LogReg — in der ROC-Kurve ist der Unterschied kleiner. Das ist dieselbe Lehre wie in
Schritt 4: Bei seltenen Ereignissen ist die PR-Kurve der ehrlichere Maßstab.
""",
 ("06_lightgbm.ipynb", 7): """
<b>Worum es geht:</b> Welche Merkmale tragen — und wie stark?<br>
<b>Was hier passiert:</b> Die Feature-Importance nach <b>Gain</b> (Fehlerreduktion) und
<b>Splits</b> (Häufigkeit der Nutzung).<br>
<b>Das Ergebnis ist interessant:</b> Ganz oben stehen <code>R_emaildomain</code> und
<code>C1</code> — also <b>eine kategoriale und eine numerische</b> Variable. Die kategoriale
Nutzung funktioniert also: LightGBM zieht echten Nutzen aus den E-Mail-Domains, die als
One-Hot in Schritt 4 noch mühsam waren.<br>
<b>Wichtig:</b> <code>P_emaildomain</code> hat 1.633 Splits, aber nur 6,7 % Gain — ein
„Vielbeschäftigter". Deshalb lohnt der Blick auf <b>beide</b> Spalten.
""",
 ("06_lightgbm.ipynb", 8): """
<b>Worum es geht:</b> Die Importance als Balkendiagramm.<br>
<b>Was hier passiert:</b> Die Top 15 Merkmale nach Gain, farblich getrennt nach numerisch
(blau) und kategorial (orange).<br>
<b>Was das zeigt:</b> Die kategorialen Merkmale sind <b>keine Nebensache</b> — sie belegen
mehrere der obersten Plätze. Und es sind <b>andere</b> Merkmale als bei der LogReg, die
<code>C1</code> und <code>log_amount</code> oben hatte. LightGBM nutzt die Information breiter.
""",
 ("06_lightgbm.ipynb", 9): """
<b>Worum es geht:</b> Kostenmatrix mit <b>recherchierten</b> statt geratenen Werten.<br>
<b>Was hier passiert:</b> Der Vergleich zwischen dem alten Pauschalmodell (5 € / 200 €) und
einem <b>betragsabhängigen</b> Modell mit belegten Zahlen: 35 $ pro manueller Prüfung
(PwC-Benchmark), 110 $ Chargeback all-in (Mastercard 2025).<br>
<b>Der Unterschied im Modell:</b> Ein <b>richtig erkannter</b> Betrug ist nicht kostenlos —
er kostet eine Prüfung und rettet den Betrag. Ein <b>übersehener</b> kostet den vollen Betrag
<b>plus</b> Chargeback-Gebühr. Und die Kosten hängen am <b>Betrag</b>: Ein 2-€-Fall ist etwas
anderes als ein 3.800-€-Fall.<br>
<b>Das Ergebnis:</b> Mit realistischen Kosten liegt der optimale Schwellwert <b>höher</b>
(0,684 statt 0,251). Prüfen ist teuer — also prüft man weniger.
""",
 ("06_lightgbm.ipynb", 10): """
<b>Worum es geht:</b> Wie wandert der Schwellwert mit den Prüfkosten?<br>
<b>Was hier passiert:</b> Die Optimierung läuft über Prüfkosten von 2 € bis 75 € pro Alarm.<br>
<b>Die Kernaussage:</b> Bei 2 € pro Prüfung lohnt es, 26.159 Alarme zu erzeugen (Recall 0,901).
Bei 35 € lohnen nur noch 3.030 Alarme (Recall 0,509). <b>Der Recall ist eine
Kostenentscheidung</b>, keine technische Größe.<br>
<b>Und das ist der eigentliche Punkt:</b> Genau deshalb ist <b>Modellqualität</b> eine
Kostenfrage. Ein schlechtes Modell braucht für denselben Recall viel mehr Alarme — bei 35 $
pro Alarm wird das unbezahlbar.
""",
 ("06_lightgbm.ipynb", 11): """
<b>Worum es geht:</b> Lift — die Zahl für das Gespräch mit dem Team.<br>
<b>Was hier passiert:</b> Für die obersten 0,5 % bis 20 % der Scores wird berechnet, wie viel
mehr Betrug dort steckt.<br>
<b>Das Ergebnis ist stark:</b> In den <b>Top 0,5 %</b> liegt die Betrugsrate bei <b>87,6 %</b>
(Lift 26,6). In den <b>Top 5 %</b> bei 32,4 % (Lift 9,8).<br>
<b>Die praktische Übersetzung:</b> Wer 5 % der Transaktionen prüft, findet dort <b>jeden
dritten</b> Fall als Betrug — statt einem von 30. Zum Vergleich die LogReg aus Schritt 4:
Lift 2,6 in den Top 5 %.
""",
 ("10_betrieb.ipynb", 1): """
<b>Worum es geht:</b> Werkzeuge für Betrieb und Monitoring laden.<br>
<b>Was hier passiert:</b> Neben den bekannten Paketen kommt <code>subprocess</code>,
<code>socket</code> und <code>urllib</code> dazu — sie starten den Server und rufen ihn per
HTTP auf. Das eigene <code>psi</code>-Modul liefert den Drift-Check.<br>
<b>Warum echter HTTP-Aufruf und kein Mock:</b> Ein Mock würde nicht zeigen, was im Betrieb
schiefgeht — z. B. eine abweichende Feature-Reihenfolge. Der Test ist nur dann etwas wert,
wenn der Server wirklich antwortet.
""",
 ("10_betrieb.ipynb", 2): """
<b>Worum es geht:</b> Daten laden und Kategorien-Zuordnung aufbauen — wie in den Schritten
davor.<br>
<b>Was hier passiert:</b> Kategorien werden als <b>int-Codes</b> geladen (nicht als
Python-Strings). Das spart massiv Speicher und ist für das Modell identisch.<br>
<b>Warum int statt Strings:</b> 438.000 × 11 String-Objekte sind ~290 MB pro Kopie — genug,
um das 1-GB-Limit zu sprengen. Codes sind ein Bruchteil davon.
""",
 ("10_betrieb.ipynb", 3): """
<b>Worum es geht:</b> Teil A — Modell und Konfiguration speichern.<br>
<b>Was hier passiert:</b> Das Modell wird trainiert und als <code>model.txt</code>
geschrieben. Dazu eine JSON mit Feature-Listen, Kategorien-Zuordnung und Schwelle.<br>
<b>Warum die JSON dazugehört:</b> Ohne sie kennt der Server die Feature-<b>Reihenfolge</b> und
die Kategorien-Codes nicht. Ein Modell ohne Konfiguration ist unbrauchbar — das ist die
häufigste Ursache für „im Notebook läuft es, im Betrieb nicht".
""",
 ("10_betrieb.ipynb", 4): """
<b>Worum es geht:</b> Teil B — den FastAPI-Server wirklich starten.<br>
<b>Was hier passiert:</b> Der Server läuft als Unterprozess. Sein Output geht in eine
<b>Datei</b> (nicht in eine Pipe — eine volle Pipe würde ihn blockieren und das Notebook
hängen). Thread-Limits verhindern, dass BLAS/OpenMP hunderte Threads startet.<br>
<b>Warum freier Port:</b> Damit der Test nicht mit einem laufenden Dienst kollidiert.
""",
 ("10_betrieb.ipynb", 5): """
<b>Worum es geht:</b> Echte Testzeilen über HTTP schicken.<br>
<b>Was hier passiert:</b> Ein geflaggter Betrugsfall und ein legitimer Fall werden aus dem
Testset geholt, in JSON verwandelt und per <code>POST /predict</code> geschickt. Danach
dieselben Zeilen <b>direkt im Notebook</b> gerechnet.<br>
<b>Warum der Gegencheck:</b> Server- und Notebook-Score müssen identisch sein. Weichen sie ab,
ist die Feature-Ableitung im Server falsch — genau der stille Fehler, den dieser Test fängt.
""",
 ("10_betrieb.ipynb", 6): """
<b>Worum es geht:</b> Batch-Endpunkt und Fehlerfall.<br>
<b>Was hier passiert:</b> Vier Transaktionen mit identischen Merkmalen, nur der Betrag
variiert — und eine leere Liste, die sauber HTTP 400 liefern muss.<br>
<b>Warum der Fehlerfall:</b> Ein Endpunkt, der bei ungültiger Eingabe abstürzt, ist im
Betrieb ein Ausfall. Fehlerbehandlung ist Teil der Funktion, nicht ein Extra.
""",
 ("10_betrieb.ipynb", 7): """
<b>Worum es geht:</b> Server stoppen.<br>
<b>Was hier passiert:</b> <code>terminate()</code>, dann <code>wait()</code> mit Timeout,
notfalls <code>kill()</code>. Die Logdatei wird geschlossen.<br>
<b>Warum das wichtig ist:</b> Ein nicht gestoppter Serverprozess blockiert den Port und
verbraucht Speicher — beim nächsten Lauf scheitert dann der Start.
""",
 ("10_betrieb.ipynb", 8): """
<b>Worum es geht:</b> Teil C — PSI-Drift je Merkmal.<br>
<b>Was hier passiert:</b> Referenz = Trainingszeitraum, aktuell = Testset. Für jedes Merkmal
wird der PSI berechnet und mit Ampel ausgegeben (stabil / beobachten / verschoben).<br>
<b>Warum Stichproben:</b> PSI braucht keine 438.000 Zeilen — 40.000 genügen für stabile
Anteile und sparen Speicher.
""",
 ("10_betrieb.ipynb", 9): """
<b>Worum es geht:</b> Der Drift-Befund als Balkendiagramm.<br>
<b>Was hier passiert:</b> PSI je Merkmal, sortiert, mit den Schwellen 0,10 und 0,25 als
Linien.<br>
<b>Warum visuell:</b> Man sieht sofort, <i>welche</i> Merkmale driften — hier die Zähler
(<code>addr1_count</code>, <code>card1_count</code>), nicht der Betrag. Das ist ein
inhaltlicher Hinweis, nicht nur eine Zahl.
""",
 ("10_betrieb.ipynb", 10): """
<b>Worum es geht:</b> Die Modellgüte über die Zeit — PSI allein genügt nicht.<br>
<b>Was hier passiert:</b> PR-AUC und Lift werden für Trainings-, Validierungs- und Testblock
gerechnet.<br>
<b>Warum beides:</b> PSI misst die <i>Eingangsverteilung</i>, nicht die <i>Güte</i>. Erst der
Vergleich zeigt, ob eine Verschiebung auch die Vorhersagequalität trifft.
""",
 ("09_shap.ipynb", 1): """
<b>Worum es geht:</b> SHAP laden — das Werkzeug für die Erklärbarkeit.<br>
<b>Was hier passiert:</b> <code>import shap</code> kommt zu den bekannten Paketen. Seed global
gesetzt, damit die Stichprobe reproduzierbar ist.<br>
<b>Warum SHAP und nicht die eingebaute Importance:</b> Die Trainings-Importance sagt, wie oft
ein Merkmal zum Split genutzt wurde — nicht, wie stark es den Score verschiebt. SHAP misst den
<i>echten Beitrag</i> pro Fall.
""",
 ("09_shap.ipynb", 2): """
<b>Worum es geht:</b> Daten laden, Modell exakt wie in Schritt 8 nachbauen.<br>
<b>Was hier passiert:</b> Dieselben Feature-Listen, dieselben Parameter, <code>seed=0</code> —
das Modell ist <b>deterministisch</b>, also identisch zu Schritt 8.<br>
<b>Warum das wichtig ist:</b> Die Erklärungen sollen das <i>Modell aus Schritt 8</i> erklären,
nicht ein neu gewürfeltes. Gleicher Seed ⇒ gleiche Bäume.
""",
 ("09_shap.ipynb", 3): """
<b>Worum es geht:</b> Eine Stichprobe von 12.000 Testfällen ziehen.<br>
<b>Was hier passiert:</b> <code>rng.choice</code> zieht 12.000 Zeilen ohne Zurücklegen.
Dann wird der <code>TreeExplainer</code> gebaut und auf die Stichprobe angewandt.<br>
<b>Warum eine Stichprobe:</b> Die mittlere Merkmalsbedeutung ist ab einigen Tausend Fällen
stabil. Alle 57.000 Zeilen zu rechnen kostet nur Zeit, keine Genauigkeit. Die <i>Einzelfälle</i>
in Abschnitt 3 werden dagegen <b>exakt</b> gerechnet.
""",
 ("09_shap.ipynb", 4): """
<b>Worum es geht:</b> Die globale Bedeutung als Balkendiagramm.<br>
<b>Was hier passiert:</b> <code>shap.plots.bar</code> zeigt den Mittelwert der <b>absoluten</b>
SHAP-Werte je Merkmal.<br>
<b>Warum absolute Werte:</b> Ein Merkmal kann den Score nach oben <i>und</i> unten ziehen. Für
die <b>Bedeutung</b> zählt die Stärke, nicht die Richtung — deshalb der Betrag.
""",
 ("09_shap.ipynb", 5): """
<b>Worum es geht:</b> Der Beeswarm — Verteilung und Richtung in einem Bild.<br>
<b>Was hier passiert:</b> Ein Punkt je Fall. x = SHAP-Wert, Farbe = Merkmalswert (rot hoch,
blau niedrig).<br>
<b>Warum genau dieses Bild:</b> Es ist die dichteste Darstellung, die es gibt — man sieht
gleichzeitig, <i>wie stark</i> und <i>in welche Richtung</i> ein Merkmal wirkt.
""",
 ("09_shap.ipynb", 6): """
<b>Worum es geht:</b> Die globale Bedeutung in Zahlen und nach Gruppen.<br>
<b>Was hier passiert:</b> Die Merkmale werden nach Mean |SHAP| sortiert, dann in
Fachgruppen (Betrag, Zeit, Distanz, Zähler …) zusammengefasst.<br>
<b>Warum die Gruppierung:</b> Ein Fachbereich denkt nicht in Einzelmerkmalen. „Zähler-Features
tragen 15 %" ist eine Aussage, mit der man arbeiten kann.
""",
 ("09_shap.ipynb", 7): """
<b>Worum es geht:</b> Die drei Einzelfälle auswählen und die Schwelle setzen.<br>
<b>Was hier passiert:</b> „Geflaggt" heißt hier: oberste 2 % der Scores
(<code>quantile(0.98)</code>). Gewählt werden der größte Treffer, der höchste Fehlalarm und der
größte übersehene Fall.<br>
<b>Warum kein fester 0,5-Wert:</b> Das Modell ist mit <code>scale_pos_weight</code> trainiert —
seine Rohscores sind um ~7× verschoben. 0,5 wäre eine falsche Schwelle.
""",
 ("09_shap.ipynb", 8): """
<b>Worum es geht:</b> Die drei Fälle exakt erklären — Merkmal für Merkmal.<br>
<b>Was hier passiert:</b> Für jeden Fall werden die SHAP-Werte berechnet und nach Wirkung
sortiert ausgegeben: Merkmal, Wert, SHAP-Beitrag, Richtung.<br>
<b>Warum exakt und nicht aus der Stichprobe:</b> Bei Einzelfällen zählt jeder Wert. Eine
Stichprobe könnte den Fall gar nicht enthalten.
""",
 ("09_shap.ipynb", 9): """
<b>Worum es geht:</b> Die drei Erklärungen als Balken nebeneinander.<br>
<b>Was hier passiert:</b> Die acht stärksten Merkmale je Fall, rot = Richtung Betrug,
blau = Richtung legitim.<br>
<b>Warum nebeneinander:</b> Treffer, Fehlalarm und übersehener Fall direkt vergleichbar — man
sieht sofort, dass der Fehlalarm <i>wie</i> Betrug aussieht, nicht zufällig falsch liegt.
""",
 ("09_shap.ipynb", 10): """
<b>Worum es geht:</b> Eine automatische Begründung in ganzen Sätzen.<br>
<b>Was hier passiert:</b> Aus den stärksten SHAP-Beiträgen eines Falls wird ein lesbarer Text
gebaut — genau das, was ein System als „Grund der Flagge" ausgeben würde.<br>
<b>Warum das hier steht:</b> Zahlen sind für Analysten, Sätze für den Bericht. Die Brücke
zwischen Modell und Fachbereich ist der eigentliche Zweck von Erklärbarkeit.
""",
 ("09_shap.ipynb", 11): """
<b>Worum es geht:</b> SHAP gegen die Trainings-Importance prüfen.<br>
<b>Was hier passiert:</b> Beide Rangfolgen werden gegenübergestellt, plus ein Scatter
(gain vs. Mean |SHAP|).<br>
<b>Warum der Gegencheck:</b> Ein Merkmal kann beim Training oft genutzt worden sein und
trotzdem wenig zum Score beitragen. Wo beide übereinstimmen, ist die Aussage doppelt belegt;
wo sie abweichen, gilt SHAP.
""",
 ("08_signifikanz.ipynb", 1): """
<b>Worum es geht:</b> Werkzeuge für den Signifikanztest laden.<br>
<b>Was hier passiert:</b> Neben den üblichen Paketen kommt <code>scipy.stats</code> dazu — es
liefert <code>ttest_rel</code> (gepaarter t-Test) und <code>wilcoxon</code>. Der Seed wird
global gesetzt, damit der Bootstrap reproduzierbar ist.<br>
<b>Warum scipy und nicht sklearn:</b> Der Signifikanztest ist ein <i>statistischer</i> Test, kein
Modell-Werkzeug. Er gehört zu scipy.
""",
 ("08_signifikanz.ipynb", 2): """
<b>Worum es geht:</b> Verbindung und Feature-Listen — dieselben wie in Schritt 4 und 6.<br>
<b>Was hier passiert:</b> Die Kategorien bekommen <b>eine globale Zuordnung</b> über den ganzen
Datensatz (<code>CATMAP</code>).<br>
<b>Warum global und nicht pro Fold:</b> Würde ich pro Fold neu kodieren, bedeutete „Code 3" in
Fold 1 etwas anderes als in Fold 3. Die Modelle wären über die Folds nicht vergleichbar — und
der gepaarte Test würde die Differenzen falsch bilden.
""",
 ("08_signifikanz.ipynb", 3): """
<b>Worum es geht:</b> Die fünf Walk-Forward-Folds definieren.<br>
<b>Was hier passiert:</b> Der Trainingszeitraum wird in <b>K+1 = 6 gleich große Blöcke</b>
geteilt. Fold k trainiert auf den Blöcken 1..k und testet auf Block k+1. Vor jedem Testblock
liegt ein 7-Tage-Puffer.<br>
<b>Warum wachsendes Trainingsfenster:</b> Im Betrieb kennt das Modell auch nur die
Vergangenheit. Ein zufälliger Split würde Zukunft in die Übung mischen — der klassische
Backtesting-Fehler.
""",
 ("08_signifikanz.ipynb", 4): """
<b>Worum es geht:</b> Beide Modelle auf jedem Fold trainieren und bewerten.<br>
<b>Was hier passiert:</b> Pro Fold laufen LogReg (sparse One-Hot, Median nur aus Train) und
LightGBM (nativ, <code>scale_pos_weight</code>) — beide <b>ungetunt</b>, feste Runden.<br>
<b>Warum ungetunt und ohne Early Stopping:</b> Ein getuntes LightGBM gegen eine ungetunte
LogReg wäre ein unfairer Vergleich. Early Stopping auf dem Testblock wäre Leakage — der
Testblock muss unberührt bleiben.
""",
 ("08_signifikanz.ipynb", 5): """
<b>Worum es geht:</b> Die Wertepaare je Fold übersichtlich zeigen.<br>
<b>Was hier passiert:</b> Für jeden Fold stehen LogReg- und LightGBM-PR-AUC nebeneinander, dazu
die Differenz. Erst diese <b>paarweise</b> Struktur erlaubt den gepaarten Test.<br>
<b>Warum die Streuung wichtig ist:</b> Die PR-AUC schwankt zwischen den Folds deutlich. Genau
diese Streuung macht eine einzelne Zahl aussagelos — und den Signifikanztest nötig.
""",
 ("08_signifikanz.ipynb", 6): """
<b>Worum es geht:</b> Der gepaarte Test über die fünf Fold-Differenzen.<br>
<b>Was hier passiert:</b> <code>ttest_rel</code> (parametrisch) und <code>wilcoxon</code>
(rangbasiert) prüfen, ob die mittlere Differenz von null verschieden ist. Dazu Cohen's <i>d</i>
als Effektstärke und ein 95%-Konfidenzintervall.<br>
<b>Warum gepaart:</b> Beide Modelle laufen auf <i>denselben</i> Zeilen — die
Fold-Schwierigkeit hebt sich in der Differenz heraus. Das macht den Test empfindlicher als der
Vergleich zweier absoluter Werte.
""",
 ("08_signifikanz.ipynb", 7): """
<b>Worum es geht:</b> Die Fold-Ergebnisse und die Differenzen sichtbar machen.<br>
<b>Was hier passiert:</b> Links die PR-AUC beider Modelle über die Folds, rechts die Differenz
je Fold mit Mittelwertlinie.<br>
<b>Warum beide Plots:</b> Der linke zeigt die <i>Streuung</i>, der rechte die <i>Differenz</i>.
Man sieht sofort: LightGBM liegt in <b>jedem</b> Fold vorn — die Balken zeigen alle nach oben.
""",
 ("08_signifikanz.ipynb", 8): """
<b>Worum es geht:</b> Das versiegelte Testset öffnen — und beide Modelle final trainieren.<br>
<b>Was hier passiert:</b> Beide Modelle laufen auf dem <b>vollen</b> Trainingszeitraum
(TransactionDT &lt;= TRAIN_END) und werden auf dem Testset (nach VAL_END + Puffer) bewertet.<br>
<b>Warum genau einmal:</b> Jede Entscheidung — Schwelle, Kalibrierung, Modellwahl — ist auf
Train/Validierung gefallen. Das Testset ist ein <i>ehrlicher</i> Schätzer, solange es nur zur
Bewertung dient, nicht zur Auswahl.
""",
 ("08_signifikanz.ipynb", 9): """
<b>Worum es geht:</b> Bootstrap-Konfidenzintervalle auf dem Testset.<br>
<b>Was hier passiert:</b> 400 Wiederholungen mit Zurücklegen. <b>Beide Modelle ziehen dieselben
Zeilen</b> (gepaart). Aus den 400 Differenzen entstehen Konfidenzintervall und p-Wert.<br>
<b>Warum gepaarter Bootstrap:</b> Zöge jedes Modell eigene Stichproben, mischte sich die
Fold-Schwierigkeit ein. Dieselben Zeilen für beide — dann misst die Differenz wirklich den
Modellunterschied.
""",
 ("08_signifikanz.ipynb", 10): """
<b>Worum es geht:</b> Die praktische Übersetzung — Lift auf dem Testset.<br>
<b>Was hier passiert:</b> Lift in den Top 1/2/5/10 % für beide Modelle, als Balken und Tabelle.<br>
<b>Warum Lift:</b> PR-AUC ist eine abstrakte Zahl. Lift übersetzt sie in Prüfaufwand: „In den
Top 5 % steckt 10,8× so viel Betrug wie im Durchschnitt" ist eine Aussage, mit der ein
Fachbereich arbeiten kann.
""",
 ("07_kostenmatrix.ipynb", 1): """
<b>Worum es geht:</b> Kostenmatrix und Werkzeuge — die Werte aus der Recherche in Schritt 6.<br>
<b>Was hier passiert:</b> <code>C_REVIEW = 35.0</code> (manuelle Prüfung, PwC-Benchmark) und
<code>C_CHARGEBACK = 110.0</code> (all-in, Mastercard 2025) werden als <b>benannte Konstanten</b>
gesetzt.<br>
<b>Warum als Konstanten:</b> Weil die ganze Entscheidung von ihnen abhängt — und weil sie in
Abschnitt 6 <b>variiert</b> werden. Wer sie im Code verstreut, kann keine Sensitivitätsanalyse
rechnen.
""",
 ("07_kostenmatrix.ipynb", 2): """
<b>Worum es geht:</b> Daten laden, Modell trainieren, Score <b>kalibrieren</b>.<br>
<b>Was hier passiert:</b> Dasselbe LightGBM wie in Schritt 6 (kein Tuning — es hat dort nichts
gebracht). Neu: eine <b>Isotonic Regression</b> lernt auf der Early-Stopping-Menge die
Abbildung vom rohen Score auf die echte Betrugsrate.<br>
<b>Die Kernzahl:</b> Roher Score im Mittel <b>0,2274</b> bei echter Rate <b>0,0330</b> — der
Score ist <b>6,9× zu hoch</b>.<br>
<b>Warum das gefährlich wäre:</b> Die Entscheidungsregel dieses Schritts vergleicht eine
<b>Wahrscheinlichkeit</b> mit einem Kostenverhältnis. Mit einem 7× zu hohen Score würde sie
<b>viel zu viele</b> Alarme erzeugen. Die Kalibrierung ist deshalb keine Kosmetik, sondern die
<b>Voraussetzung</b>.<br>
<b>Warum auf ESI und nicht auf der Validierung:</b> Dieselbe Falle wie in Schritt 6 — sonst ist
die Validierung als unabhängiger Test verbraucht. Das <b>Testset bleibt versiegelt</b>.
""",
 ("07_kostenmatrix.ipynb", 3): """
<b>Worum es geht:</b> Prüfen, ob die Kalibrierung stimmt.<br>
<b>Was hier passiert:</b> Ein <b>Kalibrierungsdiagramm</b> — vorhergesagte Wahrscheinlichkeit
gegen tatsächliche Betrugsrate. Bei perfekter Kalibrierung liegen die Punkte auf der
Winkelhalbierenden.<br>
<b>Das Ergebnis:</b> Mittlerer Fehler über 12 Bins <b>0,0048</b>, Maximum 0,023. Das Modell
sagt also nach der Kalibrierung die <b>echten</b> Raten.<br>
<b>Warum man das prüfen muss:</b> Ohne diesen Check würde die Kostenrechnung mit Zahlen
arbeiten, von denen man nur <b>hofft</b>, dass sie stimmen. Das Diagramm ist der Beweis.
""",
 ("07_kostenmatrix.ipynb", 4): """
<b>Worum es geht:</b> Die Ausgangslage — <b>ein</b> globaler Schwellwert.<br>
<b>Was hier passiert:</b> Die Kostenfunktion wird zweimal optimiert, auf rohen und auf
kalibrierten Scores. Die Kostenfunktion zählt <b>alle</b> Alarme (richtige <b>und</b> falsche)
mit 35 € Prüfzeit.<br>
<b>Das Ergebnis:</b> 353.137 € (roh, Schwelle 0,685) gegen 355.749 € (kalibriert, Schwelle
0,128). Praktisch identisch — <b>gemeint ist dieselbe Entscheidung</b>.<br>
<b>Warum beide Varianten gezeigt werden:</b> Um zu belegen, dass die Kalibrierung das
Ergebnis nicht verschlechtert. Der Unterschied ist nur, dass 0,128 eine <b>interpretierbare</b>
Wahrscheinlichkeit ist — 0,685 ist eine Zahl ohne Bedeutung.
""",
 ("07_kostenmatrix.ipynb", 5): """
<b>Worum es geht:</b> Die <b>betragsabhängige</b> Entscheidungsregel.<br>
<b>Was hier passiert:</b> Umsetzung von <code>p ≥ c_R/(a+c_C)</code> — alarmiere, wenn die
erwarteten Kosten eines Durchrutschens größer sind als die Prüfkosten.<br>
<b>Das Ergebnis:</b> <b>332.584 €</b> gegen 355.749 € des besten globalen Schwellwerts — das
sind <b>6,5 % günstiger</b> und <b>31,9 %</b> unter „kein Modell".<br>
<b>Der entscheidende Satz:</b> Bei einem 4.000-€-Fall reicht ein Score von <b>0,85 %</b>; bei
einem 2-€-Fall braucht es <b>31 %</b>. Ein globaler Schwellwert kann das nicht abbilden.<br>
<b>Wichtig:</b> Die Regel setzt <b>kalibrierte</b> Scores voraus. Mit rohen Scores wäre sie
schlicht falsch.
""",
 ("07_kostenmatrix.ipynb", 6): """
<b>Worum es geht:</b> Der Mechanismus — <b>warum</b> die Regel funktioniert.<br>
<b>Was hier passiert:</b> Vergleich, <b>wohin</b> die Prüfkapazität fließt: Betragsverteilung
der Alarme bei beiden Regeln.<br>
<b>Das Ergebnis:</b> Die globale Regel schickt <b>33,1 %</b> ihrer Alarme auf Beträge unter
50 € — die betragsabhängige nur <b>18,2 %</b>. Dafür steigt der Anteil über 500 € von 6,8 %
auf <b>24,3 %</b>. Der Ø Betrag pro Alarm steigt von 168 € auf <b>406 €</b>.<br>
<b>Der Trade-off, ehrlich benannt:</b> Die betragsabhängige Regel hat einen <b>niedrigeren
Recall</b> (0,463 statt 0,495) — sie lässt <b>121 Betrugsfälle</b> mehr durch. Aber diese
Fälle sind zusammen nur <b>6.742 €</b> wert. Dafür spart sie 28.525 € Prüfkosten und rettet
zusätzlich 40.713 € an großen Beträgen.<br>
<b>Die Lehre:</b> Bei betragsabhängigen Kosten ist <b>Recall die falsche Kennzahl</b>. Ein
Recall von 0,46 kann besser sein als 0,51.
""",
 ("07_kostenmatrix.ipynb", 7): """
<b>Worum es geht:</b> Wie stabil ist die Entscheidung gegenüber den Kostenannahmen?<br>
<b>Was hier passiert:</b> Die Prüfkosten werden von 2 € bis 75 € variiert, die
Chargeback-Gebühr bleibt bei 110 €.<br>
<b>Das Ergebnis:</b> Die betragsabhängige Regel ist in <b>8 von 8 Szenarien</b> günstiger —
Vorteil zwischen 6,1 % und <b>14,0 %</b>.<br>
<b>Warum das wichtig ist:</b> Die Kostenwerte sind <b>Benchmarks</b>, keine Messungen aus
diesem Betrieb. Wenn das Ergebnis nur bei genau 35 € funktionierte, wäre es wertlos. Dass es
in <b>allen</b> Szenarien hält, macht die Empfehlung belastbar.
""",
 ("07_kostenmatrix.ipynb", 8): """
<b>Worum es geht:</b> Was, wenn die Prüfkapazität begrenzt ist?<br>
<b>Was hier passiert:</b> Statt einer Schwelle wird eine <b>Rangfolge</b> gebildet — nach
<code>Erwartungswert = p·(a+c_C) − c_R</code> statt nach Modell-Score. Verglichen bei 100 bis
3.000 verfügbaren Prüfplätzen.<br>
<b>Das Ergebnis:</b> Der Erwartungswert-Rang ist <b>immer</b> günstiger — 5,2 % bis 8,2 %.<br>
<b>Das Beispiel, das es greifbar macht:</b> Der <b>höchste Score</b> im Datensatz gehört zu
einem Betrag von <b>17,21 €</b> — Erwartungswert nur 92 €. Der <b>höchste Erwartungswert</b>
kommt von einem 944-€-Fall mit p=0,78 — Erwartungswert <b>787 €</b>.<br>
<b>Warum das praxisnah ist:</b> Ein Team hat keine unbegrenzte Kapazität. Die richtige Frage
ist nicht „welche Schwelle", sondern „<b>was mache ich mit meinen 500 Plätzen?</b>"
""",
 ("07_kostenmatrix.ipynb", 9): """
<b>Worum es geht:</b> Die Entscheidung — und die Zahlen, die ins Dokument gehören.<br>
<b>Was hier passiert:</b> Zusammenfassung aller Varianten plus eine <b>Lookup-Tabelle</b> für
die Umsetzung: Betragsbereich → Schwellwert.<br>
<b>Das Ergebnis:</b> Empfehlung <b>332.584 €</b> (betragsabhängig) — <b>31,9 %</b> unter „kein
Modell" und <b>6,5 %</b> unter dem besten globalen Schwellwert.<br>
<b>Die Tabelle für die Produktion:</b> 0–25 € → p ≥ 0,286 · 25–100 € → 0,203 · 100–500 € →
0,085 · 500–2.000 € → 0,026 · über 2.000 € → 0,011.<br>
<b>Und die unbequeme Zahl:</b> Selbst mit dem guten Modell bleiben <b>68 %</b> der Kosten
übrig. Das liegt an den Prüfkosten (35 $ pro Alarm), nicht am Modell. Bei seltenen,
kleinbetragigen Fällen ist <b>Automatisierung wirtschaftlich kaum zu rechtfertigen</b> — das
muss man einem Auftraggeber ehrlich sagen.
""",
}

CSS_EXTRA = """
body{font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
     font-size:11pt;line-height:1.55;color:#1a1a1a;margin:0}
.page{max-width:900px;margin:0 auto;padding:28px 34px}
h1{font-size:20pt;border-bottom:3px solid #c0392b;padding-bottom:8px;margin:0 0 6px}
h2{font-size:14pt;margin-top:26px;color:#c0392b;border-bottom:1px solid #e0e0e0;padding-bottom:4px}
h3{font-size:12pt;margin-top:18px;color:#2c3e50}
p,li{font-size:10.5pt}
code{background:#f2f2f2;padding:1px 4px;border-radius:3px;font-size:9.5pt}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:9.5pt}
th,td{border:1px solid #ccc;padding:5px 8px;text-align:left}
th{background:#f7f7f7}
pre{background:#fbfbfb;border:1px solid #e0e0e0;border-left:3px solid #3498db;
    padding:9px 11px;border-radius:3px;overflow-x:auto;font-size:9pt;line-height:1.42;
    white-space:pre-wrap;word-break:break-word}
pre code{background:none;padding:0;font-size:9pt}
.out{background:#f4f8f4;border:1px solid #d5e3d5;border-left:3px solid #27ae60;
     padding:8px 11px;margin:6px 0 16px;border-radius:3px;font-size:9pt;
     white-space:pre-wrap;font-family:ui-monospace,Menlo,Consolas,monospace}
.out img{max-width:100%;height:auto}
.expl{background:#fff8e6;border:1px solid #f0d9a0;border-left:3px solid #e8a33d;
      padding:9px 12px;margin:0 0 8px;border-radius:3px;font-size:9.8pt}
.cellhead{font-size:8.5pt;text-transform:uppercase;letter-spacing:.09em;
          color:#888;margin:18px 0 5px;font-weight:700}
.md h2{border-bottom:none}
.hr{height:1px;background:#e8e8e8;margin:22px 0}
.foot{margin-top:34px;padding-top:12px;border-top:1px solid #ddd;
      font-size:8.5pt;color:#888;text-align:center}
@page{margin:14mm 12mm}
pre,.expl,.out,table,.cellhead{page-break-inside:avoid;break-inside:avoid}
h1,h2,h3{page-break-after:avoid;break-after:avoid}
.md img{max-width:100%}
"""


def render_outputs(cell):
    """Outputs einer Zelle -> HTML."""
    out = []
    for o in cell.get("outputs", []):
        t = o.get("output_type")
        if t == "stream":
            txt = o.get("text", "")
            if isinstance(txt, list):
                txt = "".join(txt)
            if txt.strip():
                out.append(f'<div class="out">{html.escape(txt.rstrip())}</div>')
        elif t in ("execute_result", "display_data"):
            d = o.get("data", {})
            if "image/png" in d:
                img = d["image/png"]
                if isinstance(img, list):
                    img = "".join(img)
                out.append(f'<div class="out"><img src="data:image/png;base64,{img}"></div>')
            elif "text/plain" in d:
                txt = d["text/plain"]
                if isinstance(txt, list):
                    txt = "".join(txt)
                if txt.strip():
                    out.append(f'<div class="out">{html.escape(txt.rstrip())}</div>')
        elif t == "error":
            tb = "\n".join(o.get("traceback", []))
            tb = re.sub(r"\x1b\[[0-9;]*m", "", tb)
            out.append(f'<div class="out" style="background:#fdf0f0;border-color:#e8b4b4;'
                       f'border-left-color:#c0392b">{html.escape(tb)}</div>')
    return "\n".join(out)


def notebook_to_html(nb_path):
    nb = json.loads(pathlib.Path(nb_path).read_text(encoding="utf-8"))
    name = pathlib.Path(nb_path).name
    parts, ci = [], 0

    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            src = "".join(cell["source"])
            if not src.strip():
                continue
            body = markdown.markdown(src, extensions=["fenced_code", "tables", "sane_lists"])
            parts.append(f'<div class="md">{body}</div>')
        else:
            ci += 1
            src = "".join(cell["source"]).rstrip()
            if not src.strip():
                continue
            parts.append(f'<div class="cellhead">Code-Zelle {ci}</div>')
            ex = EXPL.get((name, ci))
            if ex:
                parts.append(f'<div class="expl">{ex.strip()}</div>')
            hl = highlight(src, PythonLexer(), HtmlFormatter(nowrap=True))
            parts.append(f"<pre><code>{hl}</code></pre>")
            o = render_outputs(cell)
            if o:
                parts.append(o)
            parts.append('<div class="hr"></div>')

    title = name.replace(".ipynb", "").replace("_", " ")
    return f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{HtmlFormatter().get_style_defs('.highlight')}{CSS_EXTRA}</style>
</head><body><div class="page">
<h1>{html.escape(title)}</h1>
{''.join(parts)}
<div class="foot">IEEE-CIS Fraud Detection — Projekt-Dokumentation · Christopher Voizard</div>
</div></body></html>"""


def to_pdf(html_str, html_path, pdf_path):
    """HTML -> PDF. WeasyPrint zuerst (RAM-schonend), Chromium als Fallback."""
    pathlib.Path(html_path).write_text(html_str, encoding="utf-8")
    try:
        from weasyprint import HTML
        HTML(string=html_str, base_url=str(pathlib.Path(html_path).absolute().parent)).write_pdf(pdf_path)
        if pathlib.Path(pdf_path).exists():
            return pathlib.Path(pdf_path).stat().st_size
    except Exception as e:
        print("  weasyprint fehlgeschlagen:", type(e).__name__, str(e)[:200])
    cmd = ["chromium", "--headless=new", "--no-sandbox", "--disable-gpu",
           "--disable-dev-shm-usage", "--no-zygote",
           "--disable-extensions", "--disable-background-networking",
           "--js-flags=--max-old-space-size=180",
           "--no-pdf-header-footer", "--virtual-time-budget=20000",
           f"--print-to-pdf={pdf_path}", pathlib.Path(html_path).absolute().as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if not pathlib.Path(pdf_path).exists():
        print("STDERR:", r.stderr[-800:])
        raise SystemExit(f"PDF nicht erzeugt: {pdf_path}")
    return pathlib.Path(pdf_path).stat().st_size


if __name__ == "__main__":
    for nb in sys.argv[1:]:
        stem = pathlib.Path(nb).stem
        h = f"pdf/{stem}.html"
        p = f"pdf/{stem}.pdf"
        size = to_pdf(notebook_to_html(nb), h, p)
        print(f"OK {p}  {size/1024:.0f} KB")
