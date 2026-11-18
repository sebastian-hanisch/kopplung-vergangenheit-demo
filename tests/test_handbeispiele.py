"""Mini-Instanzen von Hand (DEMO-PLAYBOOK §1b): Ring mit 4 Plätzen (7 Belegungen) und Lehrbuch-Kette {0, 1, 2}, alles mit Brüchen.

Die Handrechnung steht hier mit eigenem Code (Mengen und `fractions`), ohne `kpv_exact`; die Einheiten der Demo werden dagegen gehalten.
Quelle der Handrechnung: Auszählen der 4 Plätze und 2 Münzen von Hand (8 Ausgänge je 1/8 bei λ = 1)."""

import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest

import kpv_cftp as CF
import kpv_exact as EX
import kpv_ring as RG

EVEN, ODD = 0b0101, 0b1010


def phi_hand(x, v, heads):
    """Heat-bath von Hand auf Bitmasken (Platz v = Bit v)."""
    bit = 1 << v
    nb = (1 << ((v + 1) % 4)) | (1 << ((v - 1) % 4))
    if heads and (x & nb) == 0:
        return x | bit
    return x & ~bit


def outcomes_hand(lam):
    p = lam / (1 + lam)
    return [(F(1, 4) * (p if h else 1 - p), v, h) for v in range(4) for h in (True, False)]


STATES = [0, 1, 2, 4, 5, 8, 10]    # leer, {0}, {1}, {2}, {0,2}, {3}, {1,3}


def test_the_seven_states_of_the_four_ring(ring4):
    assert list(ring4.masks) == STATES and ring4.N == 7
    assert ring4.masks[ring4.top] == EVEN and ring4.masks[ring4.bot] == ODD
    assert list(ring4.h) == [2, 3, 1, 3, 4, 1, 0]            # Rangfunktion |gerade| + 2 − |ungerade| für leer, {0}, {1}, {2}, {0,2}, {3}, {1,3}
    assert ring4.h[ring4.top] == 4 and ring4.h[ring4.bot] == 0


def test_pi_for_lambda_1_and_2(ring4, ring4_lam2):
    assert np.allclose(ring4.pi, 1 / 7, atol=1e-15)
    pi2 = np.array([1, 2, 2, 2, 2, 4, 4]) / 17            # Z = 1 + 4·2 + 2·4 = 17
    assert np.allclose(sorted(ring4_lam2.pi), sorted(pi2), atol=1e-15)
    assert ring4_lam2.pi[ring4_lam2.top] == pytest.approx(4 / 17) and ring4_lam2.pi[ring4_lam2.bot] == pytest.approx(4 / 17)


def test_update_function_table_equals_hand_rule():
    for lam in (0.5, 1.0, 2.0, 10.0):
        s = RG.hard_core_ring(4, lam)
        for v in range(4):
            for h in (0, 1):
                for i, x in enumerate(STATES):
                    assert STATES[s.PHI[2 * v + h, i]] == phi_hand(x, v, bool(h)), (lam, v, h, x)


def test_transition_matrix_from_hand_rows_lambda_1(ring4):
    P = EX.transition_matrix(ring4)
    idx = {m: i for i, m in enumerate(STATES)}
    assert P[idx[0], idx[1]] == pytest.approx(1 / 8)            # leer → {0}: Platz 0, Münze Kopf
    assert P[idx[0], idx[0]] == pytest.approx(1 / 2)            # leer bleibt leer: alle vier Münzen Zahl
    assert P[idx[EVEN], idx[4]] == pytest.approx(1 / 8)         # {0,2} → {2}: Platz 0, Münze Zahl
    assert P[idx[EVEN], idx[EVEN]] == pytest.approx(3 / 4)      # Bleiben: Platz 0 oder 2 mit Kopf (2/8) oder Platz 1 oder 3 (4/8)
    assert np.allclose(P.sum(1), 1)
    assert np.allclose(ring4.pi @ P, ring4.pi, atol=1e-15)


def test_mixing_times_of_the_four_ring_by_matrix_powers(ring4):
    """t_mix(1/4) = 12 (d) und T_mix(1/e) = 16 (d̄): Matrixpotenzen mit Brüchen, nicht die Spektralzerlegung der Demo."""
    outs = outcomes_hand(F(1))
    idx = {m: i for i, m in enumerate(STATES)}
    P = [[F(0)] * 7 for _ in range(7)]
    for pr, v, h in outs:
        for x in STATES:
            P[idx[x]][idx[phi_hand(x, v, h)]] += pr
    cur = [[F(int(i == j)) for j in range(7)] for i in range(7)]
    d, dbar = {}, {}
    for t in range(1, 41):
        cur = [[sum(cur[i][k] * P[k][j] for k in range(7)) for j in range(7)] for i in range(7)]
        d[t] = max(sum(abs(cur[x][y] - F(1, 7)) for y in range(7)) / 2 for x in range(7))
        dbar[t] = max(sum(abs(cur[x][z] - cur[y][z]) for z in range(7)) / 2 for x in range(7) for y in range(x + 1, 7))
    assert min(t for t in d if d[t] <= F(1, 4)) == 12
    assert min(t for t in dbar if float(dbar[t]) <= 1 / math.e) == 16
    assert all(d[t] <= dbar[t] <= 2 * d[t] for t in d)
    s = RG.hard_core_ring(4, 1.0)
    ev, U, sq = EX.eig_sym(EX.transition_matrix(s), s.pi)
    assert EX.first_t(lambda t: EX.d_of_t(ev, U, sq, s.pi, t), 0.25) == 12
    assert EX.first_t(lambda t: EX.dbar_of_t(ev, U, sq, t), 1 / math.e) == 16


def test_pair_chain_by_hand_tail_and_the_64_of_4096(ring4):
    """P(τ > t) = 1, 1, 1, 1, 63/64, 977/1024, 1871/2048; von 8^4 = 4096 Ausgangsfolgen lassen genau 64 oben und unten nach 4 Schritten zusammenfallen."""
    outs = outcomes_hand(F(1))
    dist = {(EVEN, ODD): F(1)}
    tail = [F(1)]
    for _ in range(6):
        nd = {}
        for (a, b), m in dist.items():
            for pr, v, h in outs:
                key = (phi_hand(a, v, h), phi_hand(b, v, h))
                nd[key] = nd.get(key, F(0)) + m * pr
        dist = nd
        tail.append(1 - sum(m for (a, b), m in dist.items() if a == b))
    assert tail == [F(1), F(1), F(1), F(1), F(63, 64), F(977, 1024), F(1871, 2048)]
    meet = 0
    for seq in itertools.product([(v, h) for v in range(4) for h in (True, False)], repeat=4):
        a, b = EVEN, ODD
        for v, h in seq:
            a, b = phi_hand(a, v, h), phi_hand(b, v, h)
        meet += a == b
    assert meet == 64 and F(meet, 8 ** 4) == F(1, 64)
    an = EX.pair_analysis(ring4)
    assert np.allclose(an["tail"][:7], [float(x) for x in tail], atol=1e-15)
    assert an["pairs"] == 26


def test_expected_meeting_time_135_over_7_by_linear_system(ring4):
    """E[τ] = 135/7 (λ = 1): Gleichungssystem über die nicht zusammengefallenen Paare mit Brüchen gelöst; die Demo summiert dagegen Tail-Werte."""
    outs = outcomes_hand(F(1))
    reach, frontier = {(EVEN, ODD)}, [(EVEN, ODD)]
    while frontier:
        new = []
        for a, b in frontier:
            for pr, v, h in outs:
                q = (phi_hand(a, v, h), phi_hand(b, v, h))
                if q not in reach:
                    reach.add(q)
                    new.append(q)
        frontier = new
    assert len(reach) == 26
    trans = sorted(q for q in reach if q[0] != q[1])
    ti = {q: i for i, q in enumerate(trans)}
    m = len(trans)
    A = [[F(int(i == j)) for j in range(m)] + [F(1)] for i in range(m)]
    for q in trans:
        for pr, v, h in outs:
            r = (phi_hand(q[0], v, h), phi_hand(q[1], v, h))
            if r in ti:
                A[ti[q]][ti[r]] -= pr
    for i in range(m):
        piv = next(r for r in range(i, m) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        d = A[i][i]
        A[i] = [x / d for x in A[i]]
        for r in range(m):
            if r != i and A[r][i] != 0:
                f = A[r][i]
                A[r] = [x - f * y for x, y in zip(A[r], A[i])]
    e_tau = A[ti[(EVEN, ODD)]][m]
    assert e_tau == F(135, 7)
    assert EX.e_tau(EX.pair_analysis(ring4)["tail"]) == pytest.approx(135 / 7, rel=1e-9)


HAND_SEQUENCE = [(2, False), (3, False), (2, True), (0, False), (2, True), (1, False), (1, False), (1, True)]   # Zeiten −1 bis −8: (Platz, Münze)


def test_hand_run_four_ring_needs_rückschau_8_and_costs_15(ring4):
    """Handlauf n = 4, λ = 1: T = 1, 2, 4 nicht zusammengefallen, bei T = 8 beide leer; Kosten 1 + 2 + 4 + 8 = 15 Schritte."""
    def fn(r, j):
        v, h = HAND_SEQUENCE[j - 1]
        return 2 * v + int(h)

    res = CF.cftp_scalar(ring4, fn)
    assert [r["T"] for r in res["rounds"]] == [1, 2, 4, 8]
    assert [r["equal"] for r in res["rounds"]] == [False, False, False, True]
    tops = [ring4.masks[r["top"]] for r in res["rounds"]]
    bots = [ring4.masks[r["bot"]] for r in res["rounds"]]
    # T = 1: oben {0}, unten {1, 3} bleibt; T = 2: oben {0}, unten {1}; T = 4: oben leer, unten {1}; T = 8: beide leer
    assert tops == [0b0001, 0b0001, 0, 0] and bots == [ODD, 0b0010, 0b0010, 0]
    assert ring4.masks[res["out"]] == 0 and res["tstar"] == 8 and res["cost"] == 15


# --- Lehrbuch-Kette ---------------------------------------------------------------------------------------------------------------------------

def test_textbook_chain_exact_fractions():
    ex = EX.lehrbuch_exact()
    assert [ex["d"][t] for t in (1, 2, 3)] == [F(1, 3), F(1, 6), F(1, 12)]
    assert all(ex["dbar"][t] == F(1, 2 ** t) for t in range(1, 9))
    assert ex["tail"][:6] == [F(1), F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16)]
    assert abs(float(ex["e_tau"]) - 3) < 1e-30
    assert all(ex["tail"][k] == 2 * ex["dbar"][k] for k in range(2, 9))      # P(τ > k) = 2·d̄(k) für k >= 2
    assert ex["first"][0] == ex["first"][2] and abs(ex["first"][0] - F(1, 2)) < F(1, 10 ** 30) and ex["first"][1] == 0     # Rest nach 128 Schritten 2^-127
    assert [round(float(x), 4) for x in ex["fresh"]] == [0.4272, 0.1457, 0.4272]
    assert float(ex["fresh_missing"]) < 1e-30


def test_textbook_chain_correct_variant_is_uniform_exactly():
    assert np.allclose(EX.lehrbuch_correct_exact(), 1 / 3, atol=1e-12)


def test_textbook_hand_run():
    """Münzen der Zeiten −1, −2, −3, −4: Zahl, Kopf, Kopf, Kopf; T = 1: oben 2→1, unten 0→0; T = 2: 2→2→1 und 0→1→0; T = 4: beide enden in 1; Kosten 1 + 2 + 4 = 7."""
    s = RG.lehrbuch()
    coins = {1: 0, 2: 1, 3: 1, 4: 1}
    res = CF.cftp_scalar(s, lambda r, j: coins[j])
    paths = {r["T"]: (r["top"], r["bot"]) for r in res["rounds"]}
    assert paths == {1: (1, 0), 2: (1, 0), 4: (1, 1)}
    assert res["out"] == 1 and res["tstar"] == 4 and res["cost"] == 7
    t = CF.run_round(s, lambda r, j: coins[j], 0, 4, True)
    assert t[2] == [2, 2, 2, 2, 1] and t[3] == [0, 1, 2, 2, 1]


def test_hand_values_of_the_false_variants_four_ring(ring4):
    """n = 4, λ = 1: vorwärts bis zum ersten Treffen TV 1/6 (0,1667), frische Zufallszahlen je Runde TV 0,0310."""
    an = EX.pair_analysis(ring4)
    fa = an["first"] / an["first"].sum()
    fb, miss = EX.fresh_distribution(an["snaps"], ring4.N)
    assert EX.tv(fa, ring4.pi) == pytest.approx(0.1667, abs=5e-5)
    assert EX.tv(fb / fb.sum(), ring4.pi) == pytest.approx(0.0310, abs=5e-5)
    assert fa[ring4.top] == pytest.approx(fa[ring4.bot], abs=1e-12)        # die beiden Gipfel treten gleich oft auf
