"""Orakel-Tests: das Verfahren und seine Kennzahlen gegen **andere Rechenwege** (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §5).

(a) Das Verfahren (obere und untere Kette) gegen eine langsame Referenz, die die Abbildung **aller** Zustände mitführt: bei gleichen Zufallszahlen gleiche Ausgabe
    und gleiche Rückschau, in 600 Läufen. Das prüft die Monotonie-Annahme: wenn oben = unten, ist die Abbildung konstant.
(b) Verteilung von T*, E[T*] und E[Kosten] der Läufe gegen die exakte Paarkette (vorgerechnet in `kpv_exact.json`, Band: 4 Standardfehler).
(c) Ausgabeverteilung der Läufe gegen das exakte π aus der Aufzählung (TV gegen Rauschgrenze, Mittel + 4 Standardabweichungen).
(d) Die falschen Abwandlungen: Simulation gegen die exakt berechnete falsche Verteilung.
(e) Abbildungskette (n = 4, vorgerechnet): Heat-bath exakt π (TV unter 10⁻¹⁵), Metropolis nicht; „trifft sich nie“ bei λ = 1 mit unabhängigem Mengencode.
(f) Schranken d(t) <= d̄(t) <= P(τ > t) <= n·d̄(t) und E[τ] < 2·T_mix(1 + ln n) aus **Matrixpotenzen** (nicht aus der Spektralzerlegung der Demo).
(g) Kosten je unabhängige Probe τ_int: aus der Summe der Autokovarianzen (nicht aus der Spektralzerlegung).
(h) E[τ] aus einem linearen Gleichungssystem über die nicht zusammengefallenen Paare (nicht aus der Summe der Tail-Werte)."""

import math

import numpy as np
import pytest

import kpv_cftp as CF
import kpv_evaluation as EV
import kpv_exact as EX
import kpv_ring as RG
import kpv_stream as ST


# (a) ----------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,lams,seeds", [(4, (0.5, 2.0, 10.0), 100), (6, (0.5, 2.0, 10.0), 60), (8, (0.5, 2.0), 60)])
def test_procedure_equals_full_map_reference(n, lams, seeds):
    for lam in lams:
        s = RG.hard_core_ring(n, lam)
        for seed in range(seeds):
            fn = CF.stream_code_fn(s, seed)
            res = CF.cftp_scalar(s, fn)
            ref_out, ref_T = None, None
            for T in CF.round_lengths(1, 2.0):
                g = CF.full_map_scalar(s, fn, 0, T)
                if (g == g[0]).all():
                    ref_out, ref_T = int(g[0]), T
                    break
            assert (res["out"], res["tstar"]) == (ref_out, ref_T), (n, lam, seed)


# (b), (c), (d) -----------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,lam,runs", [(4, 2.0, 4000), (6, 2.0, 4000), (8, 2.0, 3000)])
def test_costs_and_rueckschau_distribution_against_the_pair_chain(n, lam, runs):
    cell = EV.frozen_cell(n, lam)
    sim = EV.simulate(n, lam, runs, 101)
    ec, ec2 = 0.0, 0.0
    for T, p in cell["tstar_dist"]:
        ec += max(p, 0.0) * (2 * T - 1)
        ec2 += max(p, 0.0) * (2 * T - 1) ** 2
    se = math.sqrt((ec2 - ec * ec) / runs)
    assert ec == pytest.approx(cell["e_cost"]["1"]["2"], rel=1e-9)
    assert abs(sim["mean_cost"] - ec) <= 4 * se, (sim["mean_cost"], ec, se)
    assert abs(sim["tstar"].mean() - cell["e_tstar"]) <= 4 * sim["tstar"].std() / math.sqrt(runs)
    for T, p in cell["tstar_dist"]:
        if p > 1e-6:
            assert abs(float((sim["tstar"] == T).mean()) - p) <= 4 * 0.5 / math.sqrt(runs), T


@pytest.mark.parametrize("n,lam", [(4, 1.0), (4, 2.0), (6, 2.0)])
def test_output_distribution_against_exact_pi(n, lam):
    runs = 5000
    sim = EV.simulate(n, lam, runs, 3)
    s = EV.ring(n, lam)
    assert sim["valid"] == runs
    assert sim["tv_pi"] <= EV.noise_band(s.pi, runs)[0]
    # eine zweite, unabhängige Rechnung des exakten π: Gewicht λ^|x| durch Aufzählen aller Teilmengen
    ws = {}
    for m in range(1 << n):
        if m & (((m << 1) | (m >> (n - 1))) & ((1 << n) - 1)) == 0:
            ws[m] = lam ** bin(m).count("1")
    Z = sum(ws.values())
    pi_enum = np.array([ws[m] / Z for m in s.masks])
    assert np.allclose(pi_enum, s.pi, atol=1e-14, rtol=0)


@pytest.mark.parametrize("n,lam,key,variant", [(6, 2.0, "dist_a", EV.C.VARIANT_A), (6, 2.0, "dist_b", EV.C.VARIANT_B), (8, 2.0, "dist_a", EV.C.VARIANT_A), (8, 2.0, "dist_b", EV.C.VARIANT_B)])
def test_false_variants_match_their_exact_distribution_and_leave_pi(n, lam, key, variant):
    runs = 5000
    sim = EV.simulate(n, lam, runs, 4, variant)
    cell = EV.frozen_cell(n, lam)
    exact = np.array(cell[key])
    s = EV.ring(n, lam)
    assert EX.tv(sim["emp"], exact) <= EV.noise_band(exact, runs)[0]
    tv_exact = EX.tv(exact, s.pi)
    assert tv_exact > 1e-3
    if variant == EV.C.VARIANT_A:
        assert sim["tv_pi"] > EV.noise_band(s.pi, runs)[0]            # (a) ist in 5 000 Läufen zu sehen
        assert sim["tv_pi"] > tv_exact - EV.noise_band(s.pi, runs)[0]
    else:
        assert sim["tv_pi"] <= EV.noise_band(s.pi, runs)[0]           # (b) ist in 5 000 Läufen nicht zu sehen (exakter Abstand unter 0,02)


# (e) ----------------------------------------------------------------------------------------------------------------------------------------

def test_mapping_chain_frozen_heat_exact_metropolis_not():
    fz = EV.frozen()["abbildung"]
    for lam in (1, 2):
        e = fz[f"heat|4|{lam}"]
        assert e["tv"] < 1e-15 and e["missing"] < 1e-15
    assert fz["metro|4|2"]["tv"] == pytest.approx(1.782e-3, abs=1e-6)
    assert fz["metro|4|3"]["tv"] == pytest.approx(1.540e-3, abs=1e-6)
    assert fz["heat|4|1"]["e_cost"] == pytest.approx(53.2022, abs=1e-3)


def metro_phi(x, v, n):
    """Metropolis mit λ = 1 von Hand: umschalten (belegen, wenn frei; leeren, wenn belegt), immer angenommen."""
    bit = 1 << v
    nb = (1 << ((v + 1) % n)) | (1 << ((v - 1) % n))
    if x & bit:
        return x & ~bit
    return x | bit if (x & nb) == 0 else x


@pytest.mark.parametrize("n", [4, 6])
def test_metropolis_lambda_1_never_meets_independent_reachability(n):
    even = sum(1 << v for v in range(0, n, 2))
    odd = sum(1 << v for v in range(1, n, 2))
    reach, frontier = {(even, odd)}, [(even, odd)]
    while frontier:
        new = []
        for a, b in frontier:
            for v in range(n):
                q = (metro_phi(a, v, n), metro_phi(b, v, n))
                if q not in reach:
                    reach.add(q)
                    new.append(q)
        frontier = new
    assert not any(a == b for a, b in reach)
    assert not EX.can_meet(RG.hard_core_ring(n, 1.0, "metro"))
    assert EX.can_meet(RG.hard_core_ring(n, 2.0, "metro")) and EX.can_meet(RG.hard_core_ring(n, 1.0, "heat"))


# (f), (g), (h) --------------------------------------------------------------------------------------------------------------------------------

def tv_rows(a, b):
    return 0.5 * np.abs(a - b).sum(-1)


@pytest.mark.parametrize("n,lam", [(4, 1.0), (6, 2.0), (6, 10.0), (8, 0.5), (8, 2.0), (8, 10.0)])
def test_bounds_by_matrix_powers_on_the_frozen_tail_grid(n, lam):
    cell = EV.frozen_cell(n, lam)
    s = EV.ring(n, lam)
    P = EX.transition_matrix(s)
    tail = dict((t, v) for t, v in cell["tail_grid"])
    checked = 0
    for t, pt in tail.items():
        Pt = np.linalg.matrix_power(P, t)
        d = tv_rows(Pt, s.pi[None, :]).max()
        dbar = max(tv_rows(Pt[x][None, :], Pt).max() for x in range(s.N))
        assert d <= dbar + 1e-12 <= pt + 1e-9, (t, d, dbar, pt)
        assert pt <= n * dbar + 1e-9, (t, pt, dbar)
        checked += 1
    assert checked >= 40
    if cell["t_bar"]:
        assert cell["e_tau"] < 2 * cell["t_bar"] * (1 + math.log(n))


def test_propp_wilson_bound_in_every_frozen_row_with_t_bar():
    rows = [c for c in EV.frozen()["ring"].values() if c["t_bar"]]
    assert len(rows) >= 20
    for c in rows:
        assert c["e_tau"] < 2 * c["t_bar"] * (1 + math.log(c["n"])), (c["n"], c["lam"])


def autocovariance_time(P, pi, f):
    """σ²/Var_π(f) = 1 + 2 Σ_{t>=1} ρ_t aus der Summe der Autokovarianzen (Vektor mal Matrix, bis die Terme unter 1e-14 liegen)."""
    fc = f - pi @ f
    var = pi @ (fc * fc)
    vec = fc.copy()
    total = 0.0
    for t in range(1, 200000):
        vec = P @ vec
        c = pi @ (fc * vec)
        total += c
        if abs(c) < 1e-14 * var and t > 10:
            break
    return 1 + 2 * total / var


@pytest.mark.parametrize("n,lam", [(4, 1.0), (6, 2.0), (6, 5.0), (8, 1.0), (8, 5.0)])
def test_tau_int_from_autocovariances(n, lam):
    cell = EV.frozen_cell(n, lam)
    s = EV.ring(n, lam)
    P = EX.transition_matrix(s)
    k = np.array([bin(m).count("1") for m in s.masks], dtype=float)
    even = sum(1 << v for v in range(0, n, 2))
    odd = sum(1 << v for v in range(1, n, 2))
    sv = np.array([bin(m & even).count("1") - bin(m & odd).count("1") for m in s.masks], dtype=float)
    assert autocovariance_time(P, s.pi, k) == pytest.approx(cell["tau_int_k"], rel=1e-6)
    assert autocovariance_time(P, s.pi, sv) == pytest.approx(cell["tau_int_s"], rel=1e-6)


@pytest.mark.parametrize("n,lam", [(4, 2.0), (6, 2.0), (6, 0.5)])
def test_expected_meeting_time_from_a_linear_system(n, lam):
    s = EV.ring(n, lam)
    codes, M, diag, a, i0 = EX.pair_chain(s)
    trans = np.flatnonzero(~diag)
    Q = M.toarray()[np.ix_(trans, trans)]
    h = np.linalg.solve(np.eye(len(trans)) - Q, np.ones(len(trans)))
    e_tau = float(h[list(trans).index(i0)])
    assert e_tau == pytest.approx(EV.frozen_cell(n, lam)["e_tau"], rel=1e-8)
