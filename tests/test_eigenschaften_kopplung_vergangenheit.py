"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2): Aussagen, die für das Verfahren gelten müssen, ohne dass man das richtige Ergebnis kennt.

Jede Eigenschaft ist eine belegte Aussage über das Verfahren auf dem Heat-bath des Rings mit gerader Platzzahl, kein bloßes Verhalten des Codes."""

import numpy as np
import pytest

import kpv_cftp as CF
import kpv_evaluation as EV
import kpv_ring as RG
import kpv_stream as ST
from kpv_rng import SplitMix64


def test_the_bit_stream_decides_the_output_not_the_round_schedule():
    """Ausgabe = Grenzwert F_{−∞}^0: andere Rundenfolge (T0 = 1, 3, 8; Faktor 2 und 3), dieselben zeitindizierten Zufallszahlen ⇒ dieselbe Ausgabe (T* darf abweichen)."""
    s = RG.hard_core_ring(6, 2.0)
    seeds = ST.derive_seeds_np(9, 200)
    base = CF.cftp_batch(s, seeds)
    for t0, growth in ((3, 2.0), (8, 2.0), (1, 3.0), (8, 3.0)):
        other = CF.cftp_batch(s, seeds, t0, growth)
        assert (other["out"] == base["out"]).all(), (t0, growth)
    assert (CF.cftp_batch(s, seeds, 1, 3.0)["tstar"] != base["tstar"]).any()      # die Rundenfolge ist wirklich eine andere (1, 3, 9, … gegen 1, 2, 4, …)


def test_fresh_random_numbers_change_the_output_in_some_runs():
    """Die Abwandlung (b) ist wirklich eine andere Variante: in mindestens einem von 200 Läufen weicht die Ausgabe ab."""
    s = RG.hard_core_ring(6, 2.0)
    seeds = ST.derive_seeds_np(12, 200)
    a = CF.cftp_batch(s, seeds)["out"]
    b = CF.cftp_batch(s, seeds, reuse=False)["out"]
    assert (a != b).sum() >= 1


def test_tstar_and_cost_lower_bounds_for_20_to_200_instances():
    for n in (4, 6, 8, 10):
        for lam in (0.5, 2.0):
            b = CF.cftp_batch(RG.hard_core_ring(n, lam), ST.derive_seeds_np(n, 100))
            assert (b["tstar"] >= n).all() and (b["cost"] >= 2 * n - 1).all()


@pytest.mark.parametrize("n", [4, 6, 8, 10])
def test_heat_bath_preserves_the_order_for_all_pairs_and_outcomes(n):
    for lam in (0.5, 1.0, 5.0):
        assert RG.order_violations(RG.hard_core_ring(n, lam, "heat"))[0] == 0


def test_metropolis_default_function_violates_the_order_counts():
    assert RG.order_violations(RG.hard_core_ring(4, 2.0, "metro")) == (12, 26)
    assert RG.order_violations(RG.hard_core_ring(8, 2.0, "metro")) == (560, 650)


def test_metropolis_lambda_1_every_step_is_a_permutation_of_the_states():
    """Bei λ = 1 ist jeder Schritt eine Vertauschung der Zustände: zwei verschiedene Zustände (auch oben und unten) fallen deshalb nie zusammen."""
    for n in (4, 6, 8, 10, 12):
        s = RG.hard_core_ring(n, 1.0, "metro")
        assert s.p == 1.0                                    # die Münze „Zahl“ kommt nie vor
        for v in range(n):
            assert sorted(s.PHI[2 * v + 1].tolist()) == list(range(s.N)), (n, v)


def test_rotation_by_two_sites_leaves_the_exact_variant_a_distribution_invariant():
    """Drehung des Rings um 2 Plätze lässt die Verteilung der Abwandlung (a) und π unverändert; die beiden Gipfel treten gleich oft auf."""
    for n, lam in ((6, 2.0), (8, 2.0), (8, 0.5)):
        s = EV.ring(n, lam)
        full = (1 << n) - 1

        def rot2(m):
            return ((m << 2) | (m >> (n - 2))) & full

        idx = {m: i for i, m in enumerate(s.masks)}
        perm = [idx[rot2(m)] for m in s.masks]
        dist = np.array(EV.frozen_cell(n, lam)["dist_a"])
        assert np.allclose(dist[perm], dist, atol=1e-12)
        assert np.allclose(s.pi[perm], s.pi, atol=1e-15)
        assert dist[s.top] == pytest.approx(dist[s.bot], abs=1e-12)


def test_same_seed_same_output_and_order_of_independent_runs_does_not_matter():
    s = RG.hard_core_ring(8, 2.0)
    seeds = ST.derive_seeds_np(1, 100)
    a = CF.cftp_batch(s, seeds)
    again = CF.cftp_batch(s, seeds)
    assert (a["out"] == again["out"]).all() and (a["cost"] == again["cost"]).all()
    idx = list(range(100))
    SplitMix64(0).shuffle(idx)
    perm = np.array(idx)
    shuffled = CF.cftp_batch(s, seeds[perm])
    assert (shuffled["out"] == a["out"][perm]).all() and (shuffled["tstar"] == a["tstar"][perm]).all()


def test_expected_cost_grows_with_lambda_and_with_n_for_lambda_at_least_one():
    ring = EV.frozen()["ring"]
    for n in (6, 8, 10):
        costs = [ring[f"{n}|{lam:g}"]["e_cost"]["1"]["2"] for lam in (0.5, 1.0, 2.0, 5.0, 10.0)]
        assert costs == sorted(costs) and len(set(costs)) == 5
    for lam in (1.0, 2.0, 5.0, 10.0):
        costs = [ring[f"{n}|{lam:g}"]["e_cost"]["1"]["2"] for n in (4, 6, 8, 10, 12)]
        assert costs == sorted(costs) and len(set(costs)) == 5


def test_every_output_is_an_independent_set_of_the_ring():
    for n in (4, 8, 12):
        s = RG.hard_core_ring(n, 3.0 if n > 4 else 2.0)
        b = CF.cftp_batch(s, ST.derive_seeds_np(2, 300))
        full = (1 << n) - 1
        for i in b["out"]:
            m = s.masks[int(i)]
            assert m & (((m << 1) | (m >> (n - 1))) & full) == 0


def test_larger_rueckschau_never_changes_the_output_once_met():
    """Hat eine Runde T zusammengefallen, ändert jede größere Rückschau die Ausgabe nicht (die Abbildung ist dann konstant)."""
    s = RG.hard_core_ring(6, 2.0)
    for seed in range(30):
        fn = CF.stream_code_fn(s, seed)
        res = CF.cftp_scalar(s, fn)
        for extra in (1, 2, 4):
            top, bot = CF.run_round(s, fn, 0, res["tstar"] * extra)
            assert top == bot == res["out"]
