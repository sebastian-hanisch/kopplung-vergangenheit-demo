"""Zeitindizierte Zufallszahlen: gleich dem SplitMix64 der Vorlage, skalar gleich numpy, Verteilung der Plätze und Münzen."""

import warnings

import numpy as np

import kpv_stream as ST
from kpv_rng import SplitMix64


def test_kth_output_equals_splitmix64_calls():
    g = SplitMix64(123456789)
    for k in range(1, 40):
        assert g.next_u64() == ST.u64(123456789, k)


def test_numpy_codes_equal_scalar_codes_on_1000_pairs():
    seeds = ST.derive_seeds_np(42, 25)
    js = np.arange(1, 41)
    for n_sites, p in ((8, 2 / 3), (4, 0.5), (1, 0.5), (12, 10 / 11)):
        codes = ST.codes_np(seeds, js, n_sites, p)
        assert codes.shape == (40, 25)
        for a in range(25):
            for j in js:
                assert codes[j - 1, a] == ST.code_at(int(seeds[a]), int(j), n_sites, p)


def test_derived_seeds_numpy_equal_scalar():
    ds = ST.derive_seeds_np(7, 50)
    assert [int(x) for x in ds] == [ST.derive_seed(7, i) for i in range(50)]
    d2 = ST.derive_seeds_of(ds, 5)
    assert [int(x) for x in d2] == [ST.derive_seed(int(s), 5) for s in ds]


def test_uniform_numpy_equals_random_of_the_template():
    g = SplitMix64(99)
    u = ST.uniform_np(99, 30)
    assert [g.random() for _ in range(30)] == list(u)


def test_code_depends_on_time_not_on_order_of_queries():
    seed = 31
    forward = [ST.code_at(seed, j, 8, 0.7) for j in range(1, 30)]
    backward = [ST.code_at(seed, j, 8, 0.7) for j in range(29, 0, -1)][::-1]
    assert forward == backward


def test_sites_and_coins_have_the_right_frequencies():
    seeds = ST.derive_seeds_np(5, 4000)
    codes = ST.codes_np(seeds, np.arange(1, 6), 8, 0.7)
    site = codes // 2
    heads = codes % 2
    freq = np.bincount(site.ravel(), minlength=8) / site.size
    assert np.abs(freq - 1 / 8).max() < 4 * np.sqrt(0.125 * 0.875 / site.size)     # 4 Standardfehler
    assert abs(heads.mean() - 0.7) < 4 * np.sqrt(0.7 * 0.3 / heads.size)


def test_site_and_coin_of_one_time_are_independent():
    seeds = ST.derive_seeds_np(8, 20000)
    codes = ST.codes_np(seeds, np.array([3]), 2, 0.5)[0]
    joint = np.bincount(codes, minlength=4) / len(codes)
    assert np.abs(joint - 0.25).max() < 4 * np.sqrt(0.25 * 0.75 / len(codes))


def test_numpy_mix_does_not_warn_on_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ST.codes_np(ST.derive_seeds_np(1, 10), np.arange(1, 5), 6, 0.5)
