# Ziehen aus der Vergangenheit: eine Probe, die exakt π-verteilt ist – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-kopplung-vergangenheit-demo.streamlit.app/)** -->

Interaktive Demo zum Verfahren „coupling from the past“ von Propp und Wilson (hier: **Ziehen aus der Vergangenheit**) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Eine Markov-Kette liefert nach endlich vielen Schritten im Allgemeinen nicht genau die Zielverteilung π (in jedem hier gerechneten Fall bleibt ein Rest); startet man zwei Ketten **in der Vergangenheit** und gibt ihnen **dieselben Zufallszahlen**, ist die Ausgabe zur Zeit 0 exakt π-verteilt.
Die Demo zeigt das an einem ausgedachten Modell (Hard-Core-Ring), mit exakten Gegenproben, mit den **Kosten** und mit den **Fallen**, in die man beim Abwandeln des Verfahrens tappt.
Nachbar-Demos zum selben Thema: [`kopplung-ketten-demo`](https://github.com/sebastian-hanisch/kopplung-ketten-demo) (Kopplung als Messbegriff: zwei Ketten laufen vorwärts, ihre Treffzeit begrenzt den Abstand),
[`mischzeit-exakt-demo`](https://github.com/sebastian-hanisch/mischzeit-exakt-demo) (Mischzeit exakt), [`diagnose-taeuscht-demo`](https://github.com/sebastian-hanisch/diagnose-taeuscht-demo) (Diagnostik ohne Zertifikat),
[`gipfel-tempering-demo`](https://github.com/sebastian-hanisch/gipfel-tempering-demo) (mehrere Gipfel), [`sampler-verfahrenswahl-demo`](https://github.com/sebastian-hanisch/sampler-verfahrenswahl-demo) (Verfahrenswahl),
[`posterior-sampling-demo`](https://github.com/sebastian-hanisch/posterior-sampling-demo) (Metropolis, R̂ und ESS im stetigen Raum: hier nicht wiederholt),
[`markov-queue-demo`](https://github.com/sebastian-hanisch/markov-queue-demo) (Markov-Ketten für Warteschlangen), [`meinungsbildung-demo`](https://github.com/sebastian-hanisch/meinungsbildung-demo) (Mischzeit auf Graphen),
[`parallel-tempering-demo`](https://github.com/sebastian-hanisch/parallel-tempering-demo) (Optimierer) und [`gekoppelte-ziehungen-demo`](https://github.com/sebastian-hanisch/gekoppelte-ziehungen-demo) (in Monte Carlo heißt „Kopplung“ gemeinsame Zufallszahlen zur Varianzverringerung, etwas anderes).
[`random-spanning-tree-demo`](https://github.com/sebastian-hanisch/random-spanning-tree-demo) zieht ebenfalls exakt statt abzuwarten, mit einem anderen Verfahren (Zufallswege mit Schleifenlöschung, keine Ordnung); eine Verwandtschaft behauptet diese Demo nicht.
Der Begriff „Kopplung“ steht hier für das Ziehverfahren; **nichts davon ist inhaltlich neu** (Lehrbuch: Levin/Peres/Wilmer, Kapitel 25), neu ist nur die Vorführbarkeit mit Zähleinheit und exakten Orakeln.

## Warum dieses Problem

Wer eine Verteilung π nur über eine Markov-Kette erreicht, kennt die Frage „wie lange laufen lassen?“: nach jeder endlichen Schrittzahl bleibt im Allgemeinen ein Rest. Das Ziehen aus der Vergangenheit beantwortet sie mit einer Ausgabe **ohne Rest**, verlangt dafür aber eine **Ordnung** der Zustände
und **dieselben Zufallszahlen** in allen Runden. Die Seite stellt vier Fragen: Wie entsteht eine Probe aus der Vergangenheit? Ist sie wirklich π-verteilt? Was kostet sie? Was passiert, wenn man das Verfahren abwandelt?
Die Antworten sind teils unbequem: Exakt heißt hier **teuer, nicht schnell**, und die naheliegenden Abwandlungen sind falsch: die Abwandlung (b) **fällt in den üblichen Läufen nicht auf**, die Abwandlung (a) erst ab einigen tausend Läufen.

## Modell

* **Ausgedachtes Modell, keine Betriebsaussage.** Hard-Core-Ring: n Stellplätze im Kreis, keine zwei benachbarten belegt, Gewicht λ^|x| je Belegung x (|x| = Zahl der belegten Plätze). Als Kulisse lassen sich die Plätze als Andockstellen lesen, die ein Lkw nur belegen kann, wenn seine Stelle und beide Nachbarstellen frei sind;
  die Seite braucht davon nur die Verteilung π ∝ λ^|x|. In den gelesenen Quellen gibt es keine reale Datenquelle dafür.
* **Den Sampler braucht man auf dem Ring nicht:** seine Verteilung ist per Transfermatrix exakt lösbar (Lucas-Zahlen: der Ring mit n = 8 Plätzen hat 47 Belegungen); die Demo benutzt das als **Orakel**. Auch in der Ebene entscheidet die Breite, nicht die Zahl der Belegungen: der 8×8-Torus hat 213 256 442 503 Belegungen (Transfermatrix, `tests/test_claims.py`)
  und lässt sich dennoch exakt ziehen; ab welcher Breite man einen Sampler braucht, behandelt die Nachbar-Demo `sampler-verfahrenswahl-demo`.
* **Aktualisierung (Heat-bath, im Sinne von Gibbs-Sampler, nicht Gibbs-Maß):** Platz v gleichverteilt, Münze Kopf mit Wahrscheinlichkeit λ/(1+λ): belegen, wenn beide Nachbarn leer sind, sonst leer; Münze Zahl: leer. Die Aktualisierung ist eine **Funktion** φ(x; v, Münze) des Zustands und der Zufallszahlen; dieselben Zufallszahlen auf zwei Zustände angewandt, ergeben die gekoppelten Ketten.
* **Ordnung (nur gerades n):** x ≤ y, wenn die belegten geraden Plätze von x in denen von y liegen und die belegten ungeraden von y in denen von x. Oben: alle geraden Plätze belegt, unten: alle ungeraden; das sind genau die beiden Gipfel.
* **Zähleinheiten:** *Schritte* = eine Platzaktualisierung, die beiden Extremketten zählen gemeinsam einmal (als Platzaktualisierungen doppelt so viele); *Kosten* eines Laufs = Summe der Rundenlängen (bei T₀ = 1 und Verdoppeln 2T* − 1); *Läufe* = ein Aufruf des Verfahrens. Beide Mischzeiten stehen nebeneinander:
  t_mix(1/4) mit d(t) = max_x TV(P^t(x,·), π) (Levin/Peres/Wilmer) und T_mix(1/e) mit d̄(t) = max_{x,y} TV(P^t(x,·), P^t(y,·)) (Propp/Wilson).
* **Zweites Modell:** die Lehrbuch-Kette auf {0, 1, 2} (Kopf: hinauf, Zahl: hinunter, jeweils begrenzt), im Expander „Lehrbuch-Kette“ der App: jede Zahl lässt sich von Hand nachrechnen.
* Vollständige Formeln und Symboltabelle im 📐-Expander der App.

## Methodik

* **Das Verfahren selbst** (`kpv_cftp.py`): zeitindizierte Zufallsausgänge, Runden mit Rückschau T = 1, 2, 4, … (wählbar: Faktor 1,5 bis 4 oder +1, Start T₀ = 1 oder 8), Ausgabe, Kosten; skalar (mit Weg für das Raum-Zeit-Bild) und für viele Läufe zugleich (numpy, `uint64`).
* **Zufall nur über SplitMix64** (`kpv_rng.py`, Kopie der geprüften Vorlage; `kpv_stream.py`): SplitMix64 ist ein Zähler, die k-te Ausgabe ist `mix(Seed + k·γ)`; zur Zeit −j gehören die Ausgaben 2j − 1 (Platz) und 2j (Münze). So hängt der Zufallsausgang an der Zeit, nicht an der Reihenfolge der Abfragen; die Zufalls-Seeds der Läufe werden aus (Zufalls-Seed, Lauf) abgeleitet.
* **Exakte Rechnung** (`kpv_exact.py`): Übergangsmatrix aus der Aktualisierungsfunktion, Spektralzerlegung (Mischzeiten, Kosten je unabhängige Probe), **Paarkette** (oben und unten mit gleichen Zufallszahlen: Gesetz von T*, erwartete Kosten, exakte Ausgabe der Abwandlungen), **Abbildungskette** für n = 4 (alle 823 543 Abbildungen der 7 Zustände).
  **Vorgerechnet** in `kpv_exact.json` (Skript `tools/kpv_make_exact.py`, `--check` rechnet nach): alle exakten Größen für n = 4 bis 12 und λ aus dem Raster 0,5 / 1 / 2 / 5 / 10 / 20 (n = 10 und 12 ohne λ = 20). Die App rechnet **live** nur die Läufe, die Rauschgrenze, die Wege der gezeichneten Runde, die Zählung der Ordnungsverletzungen und die Kurve der gewöhnlichen Kette.
* **Rauschgrenze:** Mittel plus vier Standardabweichungen des TV-Abstands zwischen π und dem Anteil von ebenso vielen Ziehungen aus π (300 Wiederholungen, SplitMix64). „Sichtbar ab R“: kleinstes R der Stufen 100, 300, 1 000, 3 000, 10 000, 30 000, 100 000, bei dem diese Grenze (200 Wiederholungen) unter dem exakten Abstand liegt.
* **Rechenbudget:** höchstens 1 200 000 „Läufe mal erwartete Schritte“ je Rechnung (die erwarteten Kosten kommen aus der vorgerechneten Zeile), Rückschau höchstens 2¹⁵ = 32 768.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für den **Heat-bath auf dem Hard-Core-Ring mit gerader Platzzahl** und die genannte Einstellung; Zähleinheit Schritte beziehungsweise Läufe. Zufallsanteile sind Bänder (Zufalls-Seeds 7 und 8), Ganzzahlen und Brüche exakt. Belege: `tests/test_claims.py` (Tabelle „Zahl → Test“ unten), `kpv_exact.json`.

| Frage | Befund (mit Voraussetzung) |
|---|---|
| Ist die Ausgabe exakt π? | n = 4, Abbildungskette über alle 823 543 Abbildungen: TV(Ausgabe, π) unter 10⁻¹⁵ (Rundungsgrenze) bei λ = 1 und λ = 2, fehlende Masse unter 3·10⁻¹⁶. |
| Simulation gegen π | n = 8, λ = 2, 20 000 Läufe, Zufalls-Seeds 7 und 8: TV(Ausgabe, π) = 0,0214 und 0,0209 bei Rauschgrenze 0,0274, also von π nicht zu unterscheiden; n = 6, λ = 2: 0,0098 und 0,0106 bei 0,0205; n = 4, λ = 1: 0,0046 und 0,0057 bei 0,0163. Das beweist die Exaktheit nicht; der Beleg ist der Satz und die exakte Rechnung bei n = 4. |
| Kosten gegen Mischzeit | n = 8, λ = 2 (Start T₀ = 1, Verdoppeln): E[Kosten] = 265,8 Schritte = 5,02·t_mix(1/4) (t_mix(1/4) = 53, T_mix(1/e) = 68, E[τ] = 93,0, E[T*] = 133,4); simuliert 265,3 ± 1,3 und 266,0 ± 1,3 Schritte (20 000 Läufe, Zufalls-Seeds 7 und 8). |
| Kosten über alle Zeilen | In allen 28 vorgerechneten Zeilen (n = 4, 6, 8, 10, 12; λ = 0,5 bis 20, n = 10 und 12 bis λ = 10) liegt E[Kosten]/t_mix(1/4) zwischen 4,02 und 5,16 (T₀ = 1) und zwischen 3,27 und 5,14 (T₀ = 8). Das ist die Zahl dieser Zeilen, keine Konstante des Verfahrens (die Literatur nennt nur Schranken). |
| Wachstum der Rückschau | E[Kosten]/E[τ] bei n = 8, λ = 1: ×1,5: 3,55; ×2: 2,84; ×3: 2,69; ×4: 2,87; +1: 35,16. Bei n = 8, λ = 2: 3,61; 2,86; 2,71; 2,85; 65,39. Verdoppeln liegt nahe dem besten der fünf geprüften Faktoren; dass es optimal ist, ist nicht gemessen. |
| Gewöhnliche Kette | n = 8, λ = 2, vom oberen Gipfel gestartet, exakter TV(P^t(oben,·), π): 0,248 bei t = t_mix(1/4) = 53 (Definition), 4,8·10⁻³ bei t = 266 (so viel kostet ein Lauf im Mittel), 3,5·10⁻⁵ bei t = 532. Über alle 28 Zeilen liegt der Abstand bei t = E[Kosten] zwischen 7,5·10⁻⁴ und 2,7·10⁻²: nahe, aber nicht exakt. |
| Kosten je unabhängige Probe | n = 8, λ = 2: eine effektiv unabhängige Teilchenzahl-Probe kostet die gewöhnliche (stationär gestartete) Kette 13,4 Schritte, das Verfahren 265,8: 19,8-mal so viel; für die Gipfelkoordinate s = \|gerade\| − \|ungerade\| 106,9 Schritte, das Verfahren 2,49-mal so viel. Über alle 28 Zeilen: 7,5 bis 416 (Teilchenzahl) und 1,48 bis 3,66 (Gipfelkoordinate). Der gewöhnlichen Kette ist die Einschwingzeit hier nicht angerechnet. |
| Falle (a): vorwärts anhalten | Exakter Abstand der Ausgabe von π: n = 8, λ = 2: 0,0998; n = 4, λ = 1: 0,1667; über alle 28 Zeilen 0,017 bis 0,223. n = 8, λ = 2, 20 000 Läufe: 0,0955 und 0,1009 (Rauschgrenze 0,0274). Sichtbar ab R = 3 000 Läufen (n = 8, λ = 2). |
| Falle (b): neue Zufallszahlen je Runde | Exakter Abstand von π: n = 8, λ = 2: 0,0097; n = 4, λ = 1: 0,0310; über alle 28 Zeilen 0,0005 bis 0,060. n = 8, λ = 2, 20 000 Läufe: TV(sim, π) = 0,0217 und 0,0207 bei Rauschgrenze 0,0274: **nicht nachweisbar**; sichtbar erst über 100 000 Läufen (in 16 von 28 Zeilen auch dann nicht). |
| Lehrbuch-Kette {0, 1, 2} | Exakt mit Brüchen: d(1) = 1/3, d(2) = 1/6, d(3) = 1/12; d̄(t) = 2⁻ᵗ; P(τ > k) = 2·d̄(k) für k ≥ 2; E[τ] = 3. Richtige Variante 1/3 je Zustand; (b) 0,4272 / 0,1457 / 0,4272 (TV 0,1877); (a) 0,5 / 0 / 0,5 (TV 1/3). Handlauf: Kosten 1 + 2 + 4 = 7 Schritte. |
| Ring n = 4, λ = 1 (von Hand) | 7 Belegungen, π = 1/7; t_mix(1/4) = 12, T_mix(1/e) = 16; E[τ] = 135/7; P(T* = 4) = 1/64 (von 4 096 Ausgangsfolgen lassen genau 64 oben und unten nach 4 Schritten zusammenfallen); E[T*] = 27,10, E[Kosten] = 53,20. |
| Metropolis-Standardfunktion | Verletzt die Ordnung: 12 Verletzungen bei 26 Paaren (n = 4), 560 bei 650 (n = 8), Summe über alle Zufallsausgänge. n = 4, Abbildungskette: Ausgabe exakt um TV 1,8·10⁻³ (λ = 2) und 1,5·10⁻³ (λ = 3) von π entfernt. Bei λ = 1 fallen oben und unten nie zusammen (jeder Schritt ist eine Vertauschung der Zustände, siehe unten; für n = 4, 6, 8, 10, 12 auch aufgezählt). n = 4, λ = 2, 5 000 Läufe: TV 0,0220 und 0,0087 bei Rauschgrenze 0,0286: **nicht nachweisbar**. |
| Schranken | E[τ] < 2·T_mix(1 + ln n) in 23 von 23 Zeilen mit T_mix (n ≤ 10; die Schranke liegt 3,9- bis 5,5-mal über E[τ]); d(t) ≤ d̄(t) ≤ P(τ > t) ≤ n·d̄(t) auf der Zeitenreihe der vorgerechneten Tail-Werte (Orakel; die Schranken gehören der Nachbar-Demo `kopplung-ketten-demo`). |

### Tabelle „Zahl → Test“

| Zahl | Test (Datei::Funktion) | Art |
|---|---|---|
| TV unter 10⁻¹⁵, fehlende Masse unter 3·10⁻¹⁶ (n = 4) | `test_oracle_kopplung_vergangenheit.py::test_mapping_chain_frozen_heat_exact_metropolis_not` | vorgerechnet; `kpv_make_exact.py --check --maps` rechnet nach |
| 20 000 Läufe: TV und Rauschgrenze, Kosten ± Standardfehler | `test_claims.py::test_simulation_with_20000_runs` | Band (±5·10⁻⁴ beim TV, ±4 Standardfehler bei den Kosten) |
| n = 8, λ = 2: t_mix, T_mix, E[τ], E[T*], E[Kosten], Verhältnis | `test_claims.py::test_standard_case_numbers` | exakt vorgerechnet, relative Toleranz 10⁻³ |
| 28 Zeilen, Verhältnisse 4,02 bis 5,16 und 3,27 bis 5,14 | `test_claims.py::test_cost_ratio_over_all_rows` | vorgerechnet |
| Wachstum der Rückschau | `test_claims.py::test_growth_of_the_rueckschau` | vorgerechnet |
| gewöhnliche Kette, TV bei 53, 266, 532 Schritten; Spannweite | `test_claims.py::test_ordinary_chain` | vorgerechnet, aus der Spektralzerlegung der App neu berechnet für n = 8, λ = 2 |
| Kosten je unabhängige Probe | `test_claims.py::test_cost_per_independent_sample` | vorgerechnet; τ_int unabhängig in `test_oracle_kopplung_vergangenheit.py::test_tau_int_from_autocovariances` |
| Fallen (a) und (b): exakte Abstände, Läufe, sichtbar ab R | `test_claims.py::test_false_variants` | vorgerechnet und Band |
| Lehrbuch-Kette | `test_handbeispiele.py::test_textbook_chain_exact_fractions` und folgende | exakt (Brüche) |
| Ring n = 4 von Hand | `test_handbeispiele.py` (Matrix, Mischzeiten, Paarkette, 64 von 4 096, 135/7) | exakt (Brüche) |
| Metropolis: Verletzungen, exakter Abstand, λ = 1 | `test_claims.py::test_metropolis_numbers` | exakt und vorgerechnet |
| Schranken | `test_oracle_kopplung_vergangenheit.py::test_bounds_by_matrix_powers_on_the_frozen_tail_grid` und `test_propp_wilson_bound_in_every_frozen_row_with_t_bar` | Orakel |
| 8×8-Torus, 47 Belegungen | `test_claims.py::test_torus_and_lucas_numbers` | exakt (Ganzzahl) |
| Testzahl dieser README | `test_claims.py::test_the_test_count_in_the_readme_is_current` | exakt |

Messung dieser README, nicht im Test: die Rechenzeit der Seite (siehe unten).

### Befunde und Korrekturen gegenüber der ersten Rechnung

* **Zeilenzahl und Spannweite:** die erste Rechnung nannte 4,43 bis 5,16 über 19 Zeilen (n = 6 bis 12, λ = 0,5 bis 20). Mit dem Raster dieser Demo (28 Zeilen, n = 4 bis 12) sind es **4,02 bis 5,16**; die untere Grenze setzt der kleinste Ring (n = 4, λ = 0,5).
* **Metropolis mit λ = 1:** die Abbildungskette lief in der ersten Rechnung bis T = 2 048 nicht aus. Der Grund: bei λ = 1 wird der Vorschlag „umschalten“ immer angenommen, und zweimal Umschalten am selben Platz führt zum Ausgangszustand zurück. Jeder Schritt vertauscht also nur die Zustände (eine Bijektion); zwei verschiedene Zustände, auch oben und unten, bleiben deshalb für jedes n verschieden, und das Verfahren hielte nie an. Die Aufzählung aller erreichbaren Paare zeigt dasselbe (n = 4, 6, 8).
* **Falle (b):** in der ersten Rechnung war der Fehler bei n = 6, λ = 2 ab R = 100 000 zu sehen; die Neumessung mit SplitMix64 bestätigt das (n = 6, λ = 2: ab 100 000; n = 8, λ = 2: nicht innerhalb der Stufen bis 100 000). Die Definition der Rauschgrenze ist hier einheitlich Mittel plus vier Standardabweichungen (die erste Rechnung nahm für „sichtbar ab“ das 99-%-Quantil).
* **Zufalls-Seeds:** die Läufe der ersten Rechnung benutzten den numpy-Zufall; die Bänder dieser README sind mit SplitMix64 an zwei Zufalls-Seeds neu gemessen und liegen in derselben Größenordnung.
* **Abbildungskette:** Ausgabe-Abstand von π jetzt 2,8·10⁻¹⁷ (λ = 1) und 1,8·10⁻¹⁶ (λ = 2) gegenüber 4·10⁻¹⁷ und 1·10⁻¹⁶: Unterschiede der Rundung, beide an der Rechengenauigkeit.
* **Umsetzung:** λ stammt aus einem Raster (0,5 / 1 / 2 / 5 / 10), damit alle exakten Größen vorgerechnet vorliegen; die Seite rechnet die Paarkette nicht live. Die Lehrbuch-Kette steht als Expander mit eigenen Zahlen statt als Preset, weil ein Umschalter zwischen den Modellen n und λ zu wirkungslosen Reglern machen würde.

## Ehrliche Grenzen

Dieselbe Tabelle steht in der App unter „🚧 Wo die Annahmen enden“ (ein Test vergleicht beide Fassungen).

| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Ausgedachtes Modell:** Stellplätze im Ring, keine zwei benachbarten belegt | Es gibt keine reale Datenquelle und keine Aussage über einen Betrieb. Den Sampler braucht man auf dem Ring nicht: seine Verteilung ist per Transfermatrix exakt lösbar, die Seite benutzt das als Orakel. |
| **Gerade Platzzahl n** (die Ordnung braucht eine Zweifärbung des Rings) | Bei ungeradem n gibt es diese Ordnung nicht; das Sandwich aus oben und unten ginge dort nicht, man bräuchte eine andere Ordnung, eine andere Kette (Drei-Werte-Kette, Levin/Peres/Wilmer, Abschnitt 25.4) oder ein anderes Verfahren; das ist hier **nicht** umgesetzt. |
| **Heat-bath als Aktualisierungsfunktion** (erhält die Ordnung) | Die Metropolis-Standardfunktion erhält sie nicht; das Sandwich ist dann nicht exakt (Abschnitt „Wann geht das Sandwich?“, n = 4: exakt um TV 1,8·10⁻³ bei λ = 2 neben π). |
| **Zufallszahlen der älteren Runden wiederverwendet** | Vorwärts anhalten oder neue Zufallszahlen je Runde machen die Ausgabe nicht exakt (Experiment 4); der Fehler von (b) ist bei n = 8, λ = 2 in 5 000 Läufen nicht zu sehen (sichtbar erst über 100 000 Läufen). |
| **Zähleinheit Schritte, beide Extremketten gemeinsam einmal gezählt** | Als Platzaktualisierungen sind es doppelt so viele; Propp/Wilson setzen laut Quellenbericht 2T Operationen je Versuch an. Zahlen aus der Literatur sind nur nach Umrechnung vergleichbar. |
| **Exakt heißt nicht schnell** | Ein Lauf kostet im Mittel rund 4 bis 5 Mischzeiten; je effektiv unabhängige Probe einer bereits eingeschwungenen gewöhnlichen Kette ist die gewöhnliche Kette billiger (Experiment 3; Einschwingzeit nicht angerechnet). |
| **Rückschau höchstens 2¹⁵ = 32 768; n ≤ 12; λ aus dem Raster 0,5 / 1 / 2 / 5 / 10** | Darüber bricht die Seite ab (Rechenbudget) beziehungsweise rechnet nicht; die exakten Größen sind nur für dieses Raster vorgerechnet. |

Weitere Grenzen:

* **Keine Aussage über Entscheidungen im Betrieb:** in den gelesenen Quellen steht keine Messung, dass MCMC im Betrieb bessere Entscheidungen liefert.
* **Plattform:** die vorgerechneten Zahlen stammen aus Windows, Python 3.14.6, numpy 2.5.3, scipy 1.18.1; Fließkommaverteilungen sind Bänder (relativ 10⁻⁹), Ganzzahlen und Brüche plattformfest.
* **Rechenzeit der Seite:** Messung dieser README, nicht im Test (AppTest, Module geladen, Windows, Rechner unter Last, ein Lauf je Einstellung): Standardfall (n = 8, λ = 2, 2 000 Läufe) 0,2 Sekunden; von acht gemessenen Einstellungen mit 5 000 angefragten Läufen die langsamsten n = 12, λ = 2 mit 1,7 und n = 12, λ = 10 mit 1,4 Sekunden (das Rechenbudget kürzt die Läufe), alle übrigen unter 1 Sekunde; der erste Aufruf nach dem Start braucht durch das Laden von Streamlit, Plotly und scipy einige Sekunden länger (6 Sekunden im Test). Auf Streamlit Cloud nicht gemessen.
* **Quellenstand:** Levin/Peres/Wilmer (2. Aufl.), Kapitel 25 (von Propp und Wilson) und Beispiel 22.10 sind an den Stellen gelesen. Propp/Wilson 1996 (Vorabdruck) ist nur über die Wiedergabe in einem Quellenbericht gelesen (Lesestufe nicht abschließend geklärt); Satznummern und Seiten dieser Arbeit sind dort entnommen. Nicht gelesen: Norris, Robert/Casella, Wilson 1996 (Spannbäume), Häggström/Nelander, Huber.

## Verifikation

* **Kern:** Zufallsstrom gleich SplitMix64 (skalar gegen numpy auf 1 000 Paaren), Aktualisierungsfunktion gegen die Handregel, Verfahren skalar gegen viele Läufe zugleich, Handbeispiele (Ring n = 4, Lehrbuch-Kette) mit Brüchen und eigenem Code (`tests/test_handbeispiele.py`).
* **Orakel** (`tests/test_oracle_kopplung_vergangenheit.py`): das Verfahren gegen eine Referenz mit der Abbildung aller Zustände (600 Läufe, gleiche Ausgabe und gleiches T*), Läufe gegen die exakte Paarkette (4 Standardfehler), Ausgabe gegen exaktes π, falsche Abwandlungen gegen ihre exakte Verteilung, Schranken aus Matrixpotenzen, τ_int aus Autokovarianzen, E[τ] aus einem linearen Gleichungssystem, „trifft sich nie“ bei λ = 1 mit eigenem Mengencode.
* **Literaturwerte** (`tests/test_literatur_cftp.py`): nur Gelesenes (Lucas-Zahlen, Satz 5 und Folgerung nach Propp/Wilson an Lehrbuch-Kette und Ring, die Bemerkung zum Gegenbeispiel in Kapitel 25 qualitativ), Stufe im Docstring.
* **Eigenschaften** (`tests/test_eigenschaften_kopplung_vergangenheit.py`): der Bitstrom bestimmt die Ausgabe (andere Rundenfolge, dieselbe Ausgabe), neue Zufallszahlen ändern sie, T* ≥ n, Ordnung erhalten (Heat-bath) beziehungsweise verletzt (Metropolis), Drehinvarianz, Reihenfolge unabhängiger Läufe, Ausgabe ist eine unabhängige Menge.
* **Vorgerechnete Zahlen** (`tests/test_frozen.py`): kleine Zellen gleich der Neurechnung, Datei vollständig und in sich stimmig; große Zellen und Abbildungsketten mit `python tools/kpv_make_exact.py --check [--maps] [--lang]`.
* **Verdikte** als reine Funktionen (`tests/test_verdicts.py`), Randfälle (`tests/test_edge_cases.py`), Claims (`tests/test_claims.py`), Presets, Layout (Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben, jeder Regler hebt die Markierung auf; die Regler der Experimente stehen im Hauptbereich), AppTest-Rauchtest, Footer, Laufzeit-Importe.
* **Testzahl:** 173 Tests (`pytest tests`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (vier Experimente, Abschnitt zum Sandwich, Lehrbuch-Kette, Formeln) |
| `kpv_cftp.py` | das Verfahren: Runden, Ausgabe, Kosten, Abwandlungen; skalar und für viele Läufe |
| `kpv_constants.py` | Regler-Grenzen, Rechenbudget, Farben, Presets |
| `kpv_evaluation.py` | Simulation, Rauschgrenze, Wege der Runde, Verdikte |
| `kpv_exact.json` | vorgerechnete exakte Größen (Raster n = 4 bis 12, λ = 0,5 bis 20) und Abbildungsketten |
| `kpv_exact.py` | exakte Rechnung: Spektrum, Paarkette, Abbildungskette, Lehrbuch-Kette mit Brüchen |
| `kpv_layout.py` | Fester Kopf (Stylesheet) |
| `kpv_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `kpv_ring.py` | Hard-Core-Ring und Lehrbuch-Kette mit ihren Aktualisierungsfunktionen, Ordnung |
| `kpv_rng.py` | SplitMix64 (Kopie der geprüften Vorlage) |
| `kpv_stream.py` | zeitindizierte Zufallszahlen (skalar und numpy) |
| `kpv_texts.py` | feste Texte der Seite |
| `kpv_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/kpv_make_exact.py` | rechnet `kpv_exact.json` vor, `--check` rechnet nach |
| `tests/` | Handbeispiele, Orakel, Literaturwerte, Eigenschaften, Claims, Verdikte, Randfälle, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Ungerades n mit der Drei-Werte-Kette** (Levin/Peres/Wilmer, Abschnitt 25.4): würde eigenen Code und eigene Messungen verlangen; die App nennt es nur.
* **Eine monotone Aktualisierungsfunktion für Metropolis:** ob es eine gibt, ist nicht untersucht.
* **Große λ und n > 12:** die exakte Paarkette ist nur für das Raster gerechnet; eine Probe mit λ = 100 und n = 16 hätte nach der Rechnung „fünf Mischzeiten“ rund 3·10⁵ Schritte gekostet (nicht gemessen, nicht behauptet).
* **Offline-Fragen** (Kosten bei unbekannter Länge der längsten Kette): die Schranke O(t_mix log H) aus Levin/Peres/Wilmer wird nur zitiert, nicht gemessen.
* **Viele Gipfel:** das Verfahren erzwingt den Wechsel zwischen den Gipfeln (oben und unten müssen zusammenfallen) und zahlt dafür die Wechselzeit; Tempering ist Thema der Nachbar-Demo `gipfel-tempering-demo`.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Exakte Größen neu vorrechnen: `python tools/kpv_make_exact.py` (mehrere Minuten; `--lang` rechnet zusätzlich die Metropolis-Abbildungsketten), prüfen: `python tools/kpv_make_exact.py --check`.

Gebaut mit Streamlit, Plotly, NumPy, SciPy und pandas.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [MCMC: von der Kette zur Verfahrenswahl](https://sebastianhanisch.net/konzepte-mcmc.html).
