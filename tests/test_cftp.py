"""Das Verfahren selbst (kpv_cftp): skalar gegen viele Läufe zugleich, Rundenfolge, Kosten, Wächter und Randfälle der Zweige."""

import numpy as np
import pytest

import kpv_cftp as CF
import kpv_ring as RG
import kpv_stream as ST


def test_round_lengths_doubling_factors_and_linear():
    assert CF.round_lengths(1, 2.0, 40) == [1, 2, 4, 8, 16, 32]
    assert CF.round_lengths(8, 2.0, 100) == [8, 16, 32, 64]
    assert CF.round_lengths(1, 3.0, 100) == [1, 3, 9, 27, 81]
    assert CF.round_lengths(1, 1.5, 30) == [1, 2, 3, 5, 8, 12, 18, 27]      # aufgerundet, mindestens +1
    assert CF.round_lengths(1, "lin", 5) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        CF.round_lengths(0)


def test_batch_equals_scalar_for_correct_and_fresh_variant():
    s = RG.hard_core_ring(6, 2.0)
    seeds = ST.derive_seeds_np(11, 40)
    for reuse in (True, False):
        b = CF.cftp_batch(s, seeds, reuse=reuse)
        for i in range(40):
            r = CF.cftp_scalar(s, CF.stream_code_fn(s, int(seeds[i]), reuse))
            assert (r["out"], r["tstar"], r["cost"]) == (b["out"][i], b["tstar"][i], b["cost"][i]), (reuse, i)


def test_batch_equals_scalar_for_other_growth_rules_and_start():
    s = RG.hard_core_ring(4, 1.0)
    seeds = ST.derive_seeds_np(5, 30)
    for t0, growth in ((8, 2.0), (1, 3.0), (1, "lin"), (2, 1.5)):
        b = CF.cftp_batch(s, seeds, t0, growth)
        for i in range(30):
            r = CF.cftp_scalar(s, CF.stream_code_fn(s, int(seeds[i])), t0, growth)
            assert (r["out"], r["tstar"], r["cost"]) == (b["out"][i], b["tstar"][i], b["cost"][i]), (t0, growth, i)


def test_forward_batch_equals_scalar():
    s = RG.hard_core_ring(6, 2.0)
    seeds = ST.derive_seeds_np(3, 40)
    b = CF.forward_batch(s, seeds)
    for i in range(40):
        r = CF.forward_scalar(s, int(seeds[i]))
        assert (r["out"], r["tau"]) == (b["out"][i], b["tau"][i])


def test_cost_is_the_sum_of_round_lengths():
    s = RG.hard_core_ring(8, 2.0)
    seeds = ST.derive_seeds_np(21, 60)
    for t0, growth in ((1, 2.0), (1, 3.0), (8, 2.0)):
        b = CF.cftp_batch(s, seeds, t0, growth)
        for c, t in zip(b["cost"], b["tstar"]):
            rounds = CF.round_lengths(t0, growth)
            assert c == sum(rounds[: rounds.index(t) + 1])


def test_doubling_from_one_costs_two_tstar_minus_one_and_tstar_at_least_n():
    for n in (4, 6, 8, 10):
        s = RG.hard_core_ring(n, 1.0)
        b = CF.cftp_batch(s, ST.derive_seeds_np(2, 200))
        assert (b["cost"] == 2 * b["tstar"] - 1).all()
        assert (b["tstar"] >= n).all()                      # jeder Platz muss einmal gezogen werden
        assert (b["cost"] >= 2 * n - 1).all()


def test_each_round_starts_from_the_extreme_states_and_ends_inside_the_order():
    s = RG.hard_core_ring(6, 2.0)
    fn = CF.stream_code_fn(s, 77)
    top, bot, pt, pb, codes = CF.run_round(s, fn, 0, 16, True)
    assert pt[0] == s.top and pb[0] == s.bot and len(pt) == 17 and len(codes) == 16
    A = RG.leq_matrix(s)
    assert all(A[pb[i], pt[i]] for i in range(17))          # unten <= oben zu jeder Zeit


def test_unreachable_meeting_is_flagged_not_hung():
    """Metropolis mit λ = 1 trifft sich nie: bei kleiner Obergrenze meldet das Verfahren −1 statt zu hängen."""
    s = RG.hard_core_ring(4, 1.0, "metro")
    b = CF.cftp_batch(s, ST.derive_seeds_np(1, 20), tmax=64)
    assert (b["out"] == -1).all() and (b["tstar"] == -1).all() and (b["cost"] == 1 + 2 + 4 + 8 + 16 + 32 + 64).all()
    r = CF.cftp_scalar(s, CF.stream_code_fn(s, 5), tmax=64)
    assert r["out"] == -1 and r["tstar"] == -1 and len(r["rounds"]) == 7
    f = CF.forward_batch(s, ST.derive_seeds_np(1, 5), tcap=300)
    assert (f["out"] == -1).all() and (f["tau"] == -1).all()


def test_odd_ring_has_no_extreme_states_and_the_procedure_refuses():
    s = RG.hard_core_ring(5, 1.0)
    assert s.top == -1 and s.bot == -1
    with pytest.raises(ValueError):
        CF.cftp_batch(s, ST.derive_seeds_np(1, 3))
    with pytest.raises(ValueError):
        CF.cftp_scalar(s, CF.stream_code_fn(s, 1))
    with pytest.raises(ValueError):
        CF.forward_batch(s, ST.derive_seeds_np(1, 3))
    with pytest.raises(ValueError):
        CF.forward_scalar(s, 1)


def test_full_map_reference_is_the_identity_at_time_zero_rounds():
    s = RG.hard_core_ring(4, 2.0)
    fn = CF.stream_code_fn(s, 4)
    assert list(CF.full_map_scalar(s, fn, 0, 0)) == list(range(s.N))
    g = CF.full_map_scalar(s, fn, 0, 1)
    assert list(g) == list(s.PHI[fn(0, 1)])
