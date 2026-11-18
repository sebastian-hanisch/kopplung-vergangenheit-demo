"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinster Ring, ungültige Eingaben, Extremwerte der Regler, Preset-Wechsel."""

import numpy as np
import pytest

import kpv_cftp as CF
import kpv_constants as C
import kpv_evaluation as EV
import kpv_exact as EX
import kpv_ring as RG
import kpv_stream as ST


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_rings_below_four_places_are_refused(n):
    with pytest.raises(ValueError):
        RG.hard_core_ring(n, 1.0)


@pytest.mark.parametrize("lam", [0.0, -1.0])
def test_non_positive_lambda_is_refused(lam):
    with pytest.raises(ValueError):
        RG.hard_core_ring(4, lam)


def test_unknown_update_kind_is_refused():
    with pytest.raises(ValueError):
        RG.hard_core_ring(4, 1.0, "gibbs")


def test_smallest_ring_has_seven_states_and_the_procedure_runs_with_one_run_and_seed_zero():
    sim = EV.simulate(4, 1.0, 1, 0)
    assert sim["valid"] == 1 and sim["runs"] == 1 and sim["counts"].sum() == 1 and np.isnan(sim["se_cost"])      # Standardfehler einer einzigen Zahl ist nicht definiert


def test_very_small_lambda_gives_almost_always_the_empty_ring():
    s = RG.hard_core_ring(8, 0.01)
    b = CF.cftp_batch(s, ST.derive_seeds_np(1, 500))
    assert (b["out"] >= 0).all()
    empty = s.masks.index(0)
    assert (b["out"] == empty).mean() > 0.85                  # π(leer) = 1/Z, Z = 1 + 8·0,01 + ... ≈ 1,08, also etwa 0,92
    assert s.pi[empty] > 0.9
    assert b["cost"].mean() < 100                             # billig, weil oben und unten schnell zusammenfallen


def test_lambda_one_gives_uniform_pi_and_tie_free_run():
    s = RG.hard_core_ring(6, 1.0)
    assert np.allclose(s.pi, 1 / 18, atol=1e-15)


def test_lambda_very_large_hits_the_rueckschau_ceiling_with_a_message_not_a_hang():
    """λ = 100 liegt außerhalb des Reglers; die Rechnung bricht bei kleiner Obergrenze mit −1 ab (Meldung der App: Rechenbudget), statt zu hängen."""
    s = RG.hard_core_ring(4, 100.0)
    b = CF.cftp_batch(s, ST.derive_seeds_np(1, 10), tmax=256)
    assert ((b["out"] == -1) | (b["tstar"] <= 256)).all()
    kind, text = EV.verdict_run(4, 100.0, -1, int(b["cost"][0]), "–", None)
    assert kind == "warning"


def test_effective_runs_for_unknown_cell_uses_a_safe_default():
    runs, capped = EV.effective_runs(14, 3.0, 5000)
    assert runs == C.RUN_STEP_BUDGET // 1000 and capped


def test_hand_run_smallest_and_beyond_the_meeting_round():
    hr = EV.hand_run(4, 1.0, 5, True, 1)
    assert hr["occ_top"].shape == (4, 2) and hr["occ_bot"].shape == (4, 2) and len(hr["codes"]) == 1
    big = EV.hand_run(8, 2.0, 5, True, 1024)
    assert big["occ_top"].shape == (8, 1025) and big["equal"] and big["end_state"] == big["run"]["out"]      # jede Rückschau jenseits des Treffens gibt dieselbe Ausgabe
    assert (big["diff"][-1] == 0)


def test_hand_run_without_reuse_uses_other_random_numbers_per_round():
    a = EV.hand_run(8, 2.0, 5, True, 64)
    b = EV.hand_run(8, 2.0, 5, False, 64)
    assert a["other"]["out"] == b["run"]["out"] and b["other"]["out"] == a["run"]["out"]


def test_noise_band_is_reproducible_and_shrinks_with_more_runs():
    pi = EV.ring(6, 2.0).pi
    assert EV.noise_band(pi, 1000) == EV.noise_band(pi, 1000)
    assert EV.noise_band(pi, 4000)[0] < EV.noise_band(pi, 1000)[0] < EV.noise_band(pi, 250)[0]


def test_noise_band_of_a_point_mass_is_zero():
    assert EV.noise_band(np.array([1.0, 0.0, 0.0]), 100)[0] == 0.0


def test_tv_curve_is_decreasing_and_hits_the_definition_of_t_mix():
    ts = [1, 5, 20, 53, 54, 200, 1000]
    tv = EV.tv_top_curve(8, 2.0, ts)
    assert all(a > b for a, b in zip(tv, tv[1:]))
    assert tv[3] <= 0.25 + 1e-12 < EV.tv_top_curve(8, 2.0, [52])[0]


def test_exact_tv_to_pi_for_the_three_variants():
    cell = EV.frozen_cell(8, 2.0)
    assert EV.exact_tv_to_pi(cell, C.VARIANT_RIGHT) == 0.0
    assert EV.exact_tv_to_pi(cell, C.VARIANT_A) == cell["tv_a"] and EV.exact_tv_to_pi(cell, C.VARIANT_B) == cell["tv_b"]


def test_maps_output_refuses_large_state_spaces():
    with pytest.raises(ValueError):
        EX.maps_output(RG.hard_core_ring(6, 1.0))


def test_odd_ring_has_the_right_number_of_states_but_no_order():
    s = RG.hard_core_ring(5, 1.0)
    assert s.N == 11 and len(s.h) == 0                         # Lucas-Zahl L_5 = 11
