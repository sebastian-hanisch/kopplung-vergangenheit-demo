"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, keine Seeds. Der Standardfall der Seite (n = 8, λ = 2) liefert die erwarteten Zeilen."""

import pytest

import kpv_constants as C
import kpv_evaluation as ev

CELL = {"t_mix": 53, "e_tau": 92.9, "e_cost": {"1": {"1.5": 335.2, "2": 265.8, "3": 251.7, "4": 264.9, "lin": 6079.3}, "8": {"1.5": 324.2, "2": 258.8, "3": 248.1, "4": 265.7, "lin": 6051.3}},
        "tau_int_k": 13.44, "tau_int_s": 106.86, "tv_c": {"t_mix": 0.2482, "e_cost": 0.00477, "two_e_cost": 3.54e-05}}


def test_formatting_helpers_use_decimal_commas_and_superscripts():
    assert ev.de(3.14159, 2) == "3,14" and ev.de(0.5, 1) == "0,5"
    assert ev.de_int(20000) == "20 000" and ev.de_int(7) == "7"
    assert ev.sci(4.2e-17) == "4,2·10⁻¹⁷" and ev.sci(0.0018, 1) == "1,8·10⁻³"


def test_verdict_run_names_rueckschau_cost_and_the_exact_mean():
    kind, text = ev.verdict_run(8, 2.0, 64, 127, "·█····█·", CELL)
    assert kind == "info"
    for part in ("n = 8, λ = 2", "T = 64", "Ausgabe ·█····█·", "Kosten 127 Schritte", "2·64 − 1", "265,8 Schritte", "5,0·t_mix(1/4)", "t_mix(1/4) = 53", "mindestens 15 Schritte", "weil jeder der 8 Plätze"):
        assert part in text, part


def test_verdict_run_without_frozen_cell_skips_the_mean_and_a_non_integer_lambda_gets_a_comma():
    kind, text = ev.verdict_run(6, 0.5, 8, 15, "x", None)
    assert kind == "info" and "λ = 0,5" in text and "Im Mittel" not in text


def test_verdict_run_when_no_meeting_up_to_the_budget_is_a_warning():
    kind, text = ev.verdict_run(8, 2.0, -1, 65535, "–", CELL)
    assert kind == "warning" and "32 768" in text and "abgebrochen" in text


def test_verdict_output_threshold_is_inclusive_and_names_exact_and_ordinary_numbers():
    kind, text = ev.verdict_output(8, 2.0, 2000, 0.0576, 0.0876, CELL, None)
    assert kind == "success" and "TV(Ausgabe, π) = 0,0576, Rauschgrenze 0,0876" in text and "nicht zu unterscheiden" in text
    assert "nur für n = 4 (λ = 1 und 2)" in text
    assert "nach 53 Schritten" in text and "TV 0,248" in text and "nach 266 Schritten" in text and "4,8·10⁻³" in text and "nach 532 bei 3,5·10⁻⁵" in text
    assert ev.verdict_output(8, 2.0, 2000, 0.0876, 0.0876, CELL, None)[0] == "success"          # genau auf der Grenze: noch nicht darüber
    kind, text = ev.verdict_output(8, 2.0, 2000, 0.0877, 0.0876, CELL, None)
    assert kind == "error" and "**über** der Rauschgrenze" in text
    kind, text = ev.verdict_output(4, 1.0, 5000, 0.01, 0.02, CELL, 2.8e-17)
    assert "Exakt (n = 4, alle Abbildungen, vorgerechnet) beträgt die Abweichung 2,8·10⁻¹⁷" in text and "nur für n = 4" not in text


def test_verdict_cost_gives_ratio_range_cost_per_independent_sample_and_growth():
    kind, text = ev.verdict_cost(8, 2.0, CELL, 1, "×2", 263.4, 3.2, 2000, 4.02, 5.16, 28)
    assert kind == "info"
    for part in ("E[Kosten] = 265,8 Schritte = 5,0·t_mix(1/4)", "alle 28 vorgerechneten Zeilen", "zwischen 4,02 und 5,16", "13,4 Schritte", "19,8-mal teurer", "106,9 Schritte", "2,5-mal",
                 "Wachstum ×2, T0 = 1", "2,86·E[τ]", "263,4 ± 3,2", "2 000 Läufe", "Exakt heißt hier teuer, nicht schnell"):
        assert part in text, part
    _, linear = ev.verdict_cost(8, 2.0, CELL, 8, "+1", 6000.0, 50.0, 100, 4.0, 5.0, 28)
    assert "Wachstum +1, T0 = 8" in linear and "65,14·E[τ]" in linear and "6051,3 Schritte" in linear


def test_verdict_variant_right_a_and_b_with_and_without_visibility():
    kind, text = ev.verdict_variant(C.VARIANT_RIGHT, 8, 2.0, 2000, 0.05, 0.08, 0.0, None)
    assert kind == "success" and "exakt TV 0" in text
    assert ev.verdict_variant(C.VARIANT_RIGHT, 8, 2.0, 2000, 0.09, 0.08, 0.0, None)[0] == "error"
    kind, text = ev.verdict_variant(C.VARIANT_A, 8, 2.0, 5000, 0.1016, 0.0282, 0.0998, 3000)
    assert kind == "warning" and "(a) Vorwärts bis zum ersten Treffen" in text and "0,0998" in text and "**über** der Rauschgrenze" in text and "ab R = 3 000 Läufen" in text
    kind, text = ev.verdict_variant(C.VARIANT_B, 8, 2.0, 5000, 0.0225, 0.0266, 0.0097, None)
    assert "(b) Rückschau mit neuen Zufallszahlen je Runde" in text and "0,0097" in text and "**nicht** über der Rauschgrenze" in text and "nicht nachweisbar" in text
    assert "sichtbar erst über 100 000 Läufen" in text and "heißt nicht „kein Unterschied“" in text
    assert "**über**" in ev.verdict_variant(C.VARIANT_B, 8, 2.0, 5000, 0.03, 0.0266, 0.0097, 100000)[1]


def test_verdict_metro_cases():
    kind, text = ev.verdict_metro(4, 2.0, 5000, 0.01, 0.012, 0.03, (0, 26), (12, 26), 1.78e-3, True)
    assert kind == "warning"
    for part in ("0 Verletzungen bei 26 Paaren", "12 Verletzungen", "TV(Heat-bath, π) = 0,0100", "TV(Metropolis, π) = 0,0120", "Rauschgrenze 0,0300", "1,8·10⁻³", "nicht nachweisbar"):
        assert part in text, part
    assert "zu sehen" in ev.verdict_metro(4, 2.0, 5000, 0.01, 0.05, 0.03, (0, 26), (12, 26), 1.78e-3, True)[1]
    assert "nur für n = 4 (λ = 2 und 3)" in ev.verdict_metro(8, 2.0, 5000, 0.01, 0.01, 0.03, (0, 650), (560, 650), None, True)[1]
    kind, text = ev.verdict_metro(4, 1.0, 5000, 0.0, 0.0, 0.0, (0, 26), (12, 26), None, False)
    assert kind == "warning" and "aus keinem Paar je zusammen" in text and "hielte nie" in text


def test_verdict_lehrbuch_lists_both_false_distributions():
    kind, text = ev.verdict_lehrbuch("1/3", "3", (0.4272, 0.1457, 0.4272), (0.5, 0.0, 0.5), 1 / 3, 0.1877)
    assert kind == "info"
    for part in ("E[τ] = 3", "d(1) = 1/3", "0,4272 / 0,1457 / 0,4272 (TV 0,1877)", "0,5000 / 0,0000 / 0,5000 (TV 0,3333)", "{0, 1, 2}"):
        assert part in text, part


def test_effective_runs_cut_by_the_budget_and_never_below_the_floor():
    assert ev.effective_runs(4, 1.0, 5000) == (5000, False)
    runs, capped = ev.effective_runs(12, 10.0, 5000)
    assert capped and C.RUNS_MIN_FLOOR <= runs < 5000 and runs == C.RUN_STEP_BUDGET // int(ev.frozen_cell(12, 10.0)["e_cost"]["1"]["2"])
    assert ev.effective_runs(8, 2.0, 100) == (100, False)
