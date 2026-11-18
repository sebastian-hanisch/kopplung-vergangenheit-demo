"""Literaturwerte (ORACLE-PLAYBOOK §5.1): nur Gelesenes, Stufe W (Wiedergabe im Quellenbericht), Stand der Einsicht 2026-11-18.

* Zahl der unabhängigen Mengen im Kreis C_n ist die Lucas-Zahl L_n (OEIS A000032): L_4 = 7, L_8 = 47 (Quelle: frühere Messung am Ring, Lucas-Zahlen nach OEIS; hier gegen die Aufzählung gehalten).
* Propp/Wilson 1996 (Vorabdruck), Satz 5 (S. 21, nach dem Quellenbericht): P(T* > k)/ℓ <= d̄(k) <= P(T* > k), ℓ = Länge der längsten Kette der Halbordnung;
  Folgerung S. 22: E[T*] < 2·T_mix·(1 + ln ℓ) mit d̄(T_mix) <= 1/e. An der Lehrbuch-Kette {0, 1, 2} (ℓ = 2) und am Ring mit n = 4 (ℓ = 4) numerisch geprüft.
* Levin/Peres/Wilmer, Bemerkung 25.1 (Wiedergabe im Quellenbericht): die Variante mit neuen Zufallszahlen je Runde ist an der Lehrbuch-Kette nicht uniform (qualitativ);
  die Zahl 0,4272 ist **eigene Nachrechnung** in diesem Modell, kein Literaturwert.
Nicht gelesen, daher kein Test: Wilson 1996 (STOC), Häggström/Nelander, Huber, Robert/Casella, Norris."""

import math
from fractions import Fraction as F

import numpy as np

import kpv_exact as EX
import kpv_ring as RG


def test_lucas_numbers_count_the_independent_sets_of_the_cycle():
    lucas = [2, 1]
    while len(lucas) < 13:
        lucas.append(lucas[-1] + lucas[-2])
    assert lucas[4] == 7 and lucas[8] == 47
    for n in (4, 6, 8, 10, 12):
        assert RG.hard_core_ring(n, 1.0).N == lucas[n]


def test_propp_wilson_theorem_5_on_the_textbook_chain():
    ex = EX.lehrbuch_exact()
    ell = 2
    for k in range(1, 9):
        assert ex["tail"][k] / ell <= ex["dbar"][k] <= ex["tail"][k], k


def test_propp_wilson_corollary_on_the_textbook_chain():
    ex = EX.lehrbuch_exact()
    t_mix = min(t for t in ex["dbar"] if float(ex["dbar"][t]) <= 1 / math.e)
    assert t_mix == 2
    assert float(ex["e_tau"]) < 2 * t_mix * (1 + math.log(2))


def test_propp_wilson_theorem_5_on_the_four_ring_with_chain_length_four():
    s = RG.hard_core_ring(4, 1.0)
    P = EX.transition_matrix(s)
    tail = EX.pair_analysis(s)["tail"]
    ell = 4
    for t in range(1, 31):
        Pt = np.linalg.matrix_power(P, t)
        dbar = max(0.5 * np.abs(Pt[x] - Pt[y]).sum() for x in range(7) for y in range(x + 1, 7))
        assert tail[t] / ell <= dbar + 1e-12 and dbar <= tail[t] + 1e-12, t


def test_remark_25_1_the_fresh_variant_is_not_uniform_on_the_textbook_chain():
    ex = EX.lehrbuch_exact()
    assert ex["fresh"][1] < F(1, 3) < ex["fresh"][0]
