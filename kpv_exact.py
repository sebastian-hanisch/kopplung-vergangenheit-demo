"""Exakte Rechnung zum Ziehen aus der Vergangenheit (zweiter Rechenweg neben der Simulation).

Alles hier ist eine Rechnung mit Matrizen und Wahrscheinlichkeitsvektoren, keine Simulation:

* Übergangsmatrix aus der Aktualisierungsfunktion, Spektralzerlegung (für d(t), d̄(t), t_mix(1/4), T_mix(1/e), Integrierte Autokorrelationszeit);
* **Paarkette**: oberer und unterer Extremzustand mit denselben Zufallszahlen; ihr Tail P(τ > t) ist zugleich das Gesetz der Rückschau
  (P(T* <= T) = P(τ <= T) für jede Rundenlänge T, eigene Nachrechnung in diesem Modell, gegen die Abbildungskette geprüft), daraus E[τ], E[T*] und die erwarteten Kosten;
* die exakten Ausgabeverteilungen der beiden falschen Abwandlungen (a) vorwärts am ersten Treffen, (b) frische Zufallszahlen je Runde;
* **Abbildungskette** (nur n = 4, 7 Zustände): der Zustand der Kette ist die Abbildung G = F_{−T}^0 **aller** Zustände; die Masse wird zu T = 1, 2, 4, ...
  entnommen, sobald G(oben) = G(unten). Das ist das Verfahren selbst, nicht seine Simulation.

Eigener Code dieser Demo. Zähleinheiten: Schritte (die beiden Extremketten gemeinsam einmal), Läufe. d(t) = max_x TV(P^t(x,·), π) (Levin/Peres/Wilmer),
d̄(t) = max_{x,y} TV(P^t(x,·), P^t(y,·)) (Propp/Wilson); beide Mischzeiten stehen nebeneinander."""

import math
from fractions import Fraction

import numpy as np
import scipy.sparse as sp

from kpv_ring import System, hard_core_ring, lehrbuch


def tv(a, b) -> float:
    return 0.5 * float(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).sum())


# --- Übergangsmatrix und Spektrum -------------------------------------------------------------------------------------------------------------

def outcomes(system: System) -> list[tuple[float, np.ndarray]]:
    """(Wahrscheinlichkeit, Abbildung Zustandsindex → Zustandsindex) je Zufallsausgang mit positiver Wahrscheinlichkeit."""
    pr = system.outcome_probs()
    return [(float(pr[c]), system.PHI[c]) for c in range(len(pr)) if pr[c] > 0]


def transition_matrix(system: System) -> np.ndarray:
    N = system.N
    P = np.zeros((N, N))
    for pr, phi in outcomes(system):
        np.add.at(P, (np.arange(N), phi), pr)
    return P


def eig_sym(P: np.ndarray, pi: np.ndarray):
    """Eigenwerte (absteigend) und Eigenvektoren der symmetrisierten Matrix D^{1/2} P D^{-1/2} (Umkehrbarkeit zu π vorausgesetzt, im Test geprüft)."""
    s = np.sqrt(pi)
    S = (s[:, None] * P) / s[None, :]
    ev, U = np.linalg.eigh(0.5 * (S + S.T))
    return ev[::-1], U[:, ::-1], s


def p_power(ev, U, s, t: int) -> np.ndarray:
    lt = np.sign(ev) ** (t % 2) * np.abs(ev) ** t
    return (U * lt) @ U.T * (s[None, :] / s[:, None])


def d_of_t(ev, U, s, pi, t: int) -> float:
    return float(0.5 * np.abs(p_power(ev, U, s, t) - pi[None, :]).sum(1).max())


def dbar_of_t(ev, U, s, t: int) -> float:
    Pt = p_power(ev, U, s, t)
    return max(float(0.5 * np.abs(Pt[x][None, :] - Pt).sum(1).max()) for x in range(Pt.shape[0]))


def first_t(fun, eps: float):
    t = 1
    while fun(t) > eps:
        t *= 2
        if t > 1 << 40:
            return None
    a, b = t // 2, t
    while b - a > 1:
        m = (a + b) // 2
        if fun(m) > eps:
            a = m
        else:
            b = m
    return b


def tau_int(P_ev, U, s, pi, f: np.ndarray) -> float:
    """Schritte je effektiv unabhängige Probe einer gewöhnlichen, stationär gestarteten Kette für f: σ²/Var_π(f) mit σ² = Σ_j c_j² (1+λ_j)/(1−λ_j) (exakt aus der Spektralzerlegung)."""
    g = np.sqrt(pi) * (f - float(pi @ f))
    c = U.T @ g
    var = float(c[1:] @ c[1:])
    sig = float((c[1:] ** 2 * (1 + P_ev[1:]) / (1 - P_ev[1:])).sum())
    return sig / var


# --- Paarkette --------------------------------------------------------------------------------------------------------------------------------

def pair_chain(system: System):
    """Erreichbare Paare (oben, unten) und ihre Übergangsmatrix (gleiche Zufallszahlen für beide)."""
    N = system.N
    outs = outcomes(system)
    start = system.top * N + system.bot
    reach = np.zeros(N * N, dtype=bool)
    reach[start] = True
    while True:
        cur = np.flatnonzero(reach)
        a, b = cur // N, cur % N
        new = reach.copy()
        for _, phi in outs:
            new[phi[a] * N + phi[b]] = True
        if int(new.sum()) == int(reach.sum()):
            break
        reach = new
    codes = np.flatnonzero(reach)
    m = len(codes)
    lookup = -np.ones(N * N, dtype=np.int64)
    lookup[codes] = np.arange(m)
    a, b = codes // N, codes % N
    rows, cols, vals = [], [], []
    for pr, phi in outs:
        rows.append(np.arange(m))
        cols.append(lookup[phi[a] * N + phi[b]])
        vals.append(np.full(m, pr))
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m))
    return codes, M, (a == b), a, int(lookup[start])


def can_meet(system: System) -> bool:
    """Gibt es unter den erreichbaren Paaren eines mit gleichem oberen und unteren Zustand? Wenn nicht, fallen oben und unten nie zusammen."""
    codes, _, diag, _, _ = pair_chain(system)
    return bool(diag.any())


def pair_analysis(system: System, tol: float = 1e-11, tcap: int = 400000, snap_max: int = 1 << 22) -> dict:
    """P(τ > t) für t = 0, 1, ...; Masse der gleichen Paare je Zustand zu den Zeiten 2^k (`snaps`); Verteilung des Zustands beim ersten Treffen (`first`)."""
    codes, M, diag, a, i0 = pair_chain(system)
    MT = M.T.tocsr()
    m = len(codes)
    x = np.zeros(m)
    x[i0] = 1.0
    x2 = x.copy()
    tail = [1.0]
    snaps = {}
    first = np.zeros(system.N)
    t = 0
    diag_idx = np.flatnonzero(diag)
    offdiag_idx = np.flatnonzero(~diag)
    diag_state = a[diag_idx]
    while True:
        x = MT @ x
        x2 = MT @ x2
        t += 1
        first += np.bincount(diag_state, weights=x2[diag_idx], minlength=system.N)
        x2[diag_idx] = 0.0
        tail.append(float(x[offdiag_idx].sum()))
        if t & (t - 1) == 0 and t <= snap_max:
            snaps[t] = np.bincount(diag_state, weights=x[diag_idx], minlength=system.N)
        if (tail[-1] < tol and x2.sum() < tol) or t >= tcap:
            break
    return {"tail": np.array(tail), "snaps": snaps, "first": first, "pairs": m, "t_end": t, "first_rest": float(x2.sum())}


def e_tau(tail: np.ndarray) -> float:
    """E[τ] = Σ_{t>=0} P(τ > t) plus die geometrisch fortgesetzte Restsumme."""
    r = tail[-1] / tail[-2] if tail[-2] > 0 else 0.0
    rest = tail[-1] * r / (1 - r) if r < 1 else 0.0
    return float(tail.sum() + rest)


def p_le(tail: np.ndarray, t: int) -> float:
    """P(τ <= t); jenseits des Horizonts geometrisch fortgesetzt."""
    if t < len(tail):
        return 1.0 - float(tail[t])
    r = tail[-1] / tail[-2] if tail[-2] > 0 else 0.0
    return 1.0 - float(tail[-1]) * r ** (t - len(tail) + 1)


def cost_dist(tail: np.ndarray, t0: int = 1, growth=2.0, tmax: int = 1 << 40) -> list[tuple[int, float, int]]:
    """Rückschau-Länge T* hat P(T* = T_j) = P(τ <= T_j) − P(τ <= T_{j−1}) (Rundenlängen T_j wie in `kpv_cftp.round_lengths`).
    Ergebnis: Liste (T_j, P(T* = T_j), Kosten bis einschließlich Runde j) bis die Restmasse unter 1e-13 liegt."""
    res, prev, cum, T = [], 0.0, 0, t0
    while T <= tmax:
        cum += T
        pl = p_le(tail, T)
        res.append((T, pl - prev, cum))
        prev = pl
        if 1.0 - pl < 1e-13:
            break
        T = T + 1 if growth == "lin" else max(T + 1, math.ceil(growth * T))
    return res


def expected_cost(tail: np.ndarray, t0: int = 1, growth=2.0) -> float:
    return float(sum(c * pt for _, pt, c in cost_dist(tail, t0, growth)))


def expected_tstar(tail: np.ndarray, t0: int = 1, growth=2.0) -> float:
    return float(sum(T * pt for T, pt, _ in cost_dist(tail, t0, growth)))


def fresh_distribution(snaps: dict, N: int, t0: int = 1, kmax: int = 40):
    """Abwandlung (b): Rückschau t0, 2·t0, ... mit je Runde neuen Zufallszahlen. Ausgabeverteilung und fehlende Masse."""
    out = np.zeros(N)
    surv = 1.0
    T = t0
    for _ in range(kmax):
        if T not in snaps:
            break
        q = snaps[T]
        out += surv * q
        surv *= 1.0 - float(q.sum())
        T *= 2
        if surv < 1e-14:
            break
    return out, surv


# --- Abbildungskette (Verfahren selbst, exakt; nur kleine Räume) ---------------------------------------------------------------------------------

def maps_output(system: System, t0: int = 1, tol: float = 1e-12, tcap: int = 2048) -> dict:
    """Exakte Ausgabeverteilung des Verfahrens (Verdoppeln, Zufallszahlen wiederverwendet) über **alle** N^N Abbildungen; praktikabel für N = 7 (n = 4).
    Ergebnis: `out` (Verteilung), `tdist` ({T: P(T* = T)}), `missing` (Restmasse) oder `None` bei Überschreitung von `tcap`."""
    N = system.N
    if N > 7:
        raise ValueError("Die Abbildungskette über alle Abbildungen ist nur für N <= 7 gedacht.")
    M = N ** N
    codes = np.arange(M, dtype=np.int64)
    digits = np.empty((M, N), dtype=np.int8)
    for i in range(N):
        digits[:, i] = (codes // (N ** i)) % N
    pw = (N ** np.arange(N)).astype(np.int64)
    comp = [(pr, (digits[:, phi].astype(np.int64) * pw[None, :]).sum(1)) for pr, phi in outcomes(system)]
    ident = int((np.arange(N) * pw).sum())
    mask = digits[:, system.top] == digits[:, system.bot]
    outstate = digits[:, system.top].astype(np.int64)
    w = np.zeros(M)
    w[ident] = 1.0
    out = np.zeros(N)
    tdist = {}
    t, nxt = 0, t0
    while True:
        nz = np.flatnonzero(w)
        if len(nz) < 60000:
            cc_all = np.concatenate([cc[nz] for _, cc in comp])
            ww_all = np.concatenate([w[nz] * pr for pr, _ in comp])
            u, inv = np.unique(cc_all, return_inverse=True)
            nw = np.zeros(M)
            nw[u] = np.bincount(inv.ravel(), weights=ww_all)
        else:
            nw = np.zeros(M)
            for pr, cc in comp:
                nw += pr * np.bincount(cc, weights=w, minlength=M)
        w = nw
        t += 1
        if t == nxt:
            m = w * mask
            out += np.bincount(outstate, weights=m, minlength=N)
            tdist[t] = float(m.sum())
            w = w - m
            nxt *= 2
            if w.sum() < tol:
                break
            if t >= tcap:
                return {"out": None, "tdist": None, "missing": float(w.sum())}
    return {"out": out, "tdist": tdist, "missing": float(1.0 - out.sum())}


# --- ganze Zelle (n, λ) -------------------------------------------------------------------------------------------------------------------------

GROWTH_KEYS = ("1.5", "2", "3", "4", "lin")
GROWTH_VALUES = (1.5, 2.0, 3.0, 4.0, "lin")
TAIL_GRID = tuple(list(range(1, 41)) + [48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768])


def analyse_cell(n: int, lam: float, with_tbar: bool = True) -> dict:
    """Alle vorgerechneten Größen des Heat-bath auf dem Ring (n gerade, λ): Mischzeiten, Rückschau, Kosten, falsche Abwandlungen, Kosten je unabhängige Probe."""
    system = hard_core_ring(n, lam, "heat")
    P = transition_matrix(system)
    pi = system.pi
    ev, U, s = eig_sym(P, pi)
    t_mix = first_t(lambda t: d_of_t(ev, U, s, pi, t), 0.25)
    t_bar = first_t(lambda t: dbar_of_t(ev, U, s, t), 1 / math.e) if (with_tbar and n <= 10) else None
    an = pair_analysis(system)
    tail = an["tail"]
    etau = e_tau(tail)
    cd1 = cost_dist(tail, 1, 2.0)
    cost = {}
    for t0 in (1, 8):
        cost[str(t0)] = {key: expected_cost(tail, t0, g) for key, g in zip(GROWTH_KEYS, GROWTH_VALUES)}
    fa = an["first"] / an["first"].sum()
    fb, _ = fresh_distribution(an["snaps"], system.N)
    fb = fb / fb.sum()

    def tv_c(t):
        return float(0.5 * np.abs(p_power(ev, U, s, int(t))[system.top] - pi).sum())

    k_count = np.array([bin(m).count("1") for m in system.masks], dtype=float)
    e = np.array([bin(m & sum(1 << v for v in range(0, n, 2))).count("1") for m in system.masks], dtype=float)
    o = np.array([bin(m & sum(1 << v for v in range(1, n, 2))).count("1") for m in system.masks], dtype=float)
    ec1 = cost["1"]["2"]
    tg = [t for t in TAIL_GRID if t < len(tail)]
    return {
        "n": n, "lam": lam, "N": system.N, "pairs": an["pairs"],
        "t_mix": int(t_mix), "t_bar": None if t_bar is None else int(t_bar),
        "e_tau": etau, "e_tstar": expected_tstar(tail, 1, 2.0), "e_cost": cost,
        "tstar_dist": [[int(T), float(pt)] for T, pt, _ in cd1],
        "tail_grid": [[int(t), float(tail[t])] for t in tg],
        "tv_a": tv(fa, pi), "tv_b": tv(fb, pi), "dist_a": [float(x) for x in fa], "dist_b": [float(x) for x in fb],
        "tv_c": {"t_mix": tv_c(t_mix), "e_cost": tv_c(round(ec1)), "two_e_cost": tv_c(round(2 * ec1))},
        "tau_int_k": tau_int(ev, U, s, pi, k_count), "tau_int_s": tau_int(ev, U, s, pi, e - o),
        "t_rel": float(1.0 / (1.0 - ev[1])),
    }


# --- Lehrbuch-Kette mit Brüchen -----------------------------------------------------------------------------------------------------------------

def lehrbuch_exact(kmax: int = 128) -> dict:
    """Die Lehrbuch-Kette {0, 1, 2} mit Brüchen: d, d̄, P(τ > k), E[τ], die richtige Ausgabe und die beiden falschen Verteilungen (a), (b)."""
    heads = lambda x: min(x + 1, 2)
    tails = lambda x: max(x - 1, 0)
    half = Fraction(1, 2)
    P = [[half, half, Fraction(0)], [half, Fraction(0), half], [Fraction(0), half, half]]
    pi = [Fraction(1, 3)] * 3

    def mm(A, B):
        return [[sum(A[i][l] * B[l][j] for l in range(3)) for j in range(3)] for i in range(3)]

    Pt = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
    d, dbar = {}, {}
    for t in range(1, 9):
        Pt = mm(Pt, P)
        d[t] = max(sum(abs(Pt[x][y] - pi[y]) for y in range(3)) / 2 for x in range(3))
        dbar[t] = max(sum(abs(Pt[x][z] - Pt[y][z]) for z in range(3)) / 2 for x in range(3) for y in range(x + 1, 3))
    dist = {(2, 0): Fraction(1)}
    dist2 = {(2, 0): Fraction(1)}
    tail = [Fraction(1)]
    snaps, first = {}, [Fraction(0)] * 3
    for t in range(1, kmax + 1):
        nd, nd2 = {}, {}
        for (a, b), m in dist.items():
            for f in (heads, tails):
                key = (f(a), f(b))
                nd[key] = nd.get(key, Fraction(0)) + m / 2
        for (a, b), m in dist2.items():
            for f in (heads, tails):
                q = (f(a), f(b))
                if q[0] == q[1]:
                    first[q[0]] += m / 2
                else:
                    nd2[q] = nd2.get(q, Fraction(0)) + m / 2
        dist, dist2 = nd, nd2
        tail.append(1 - sum(m for (a, b), m in dist.items() if a == b))
        if t & (t - 1) == 0:
            snaps[t] = [sum(m for (a, b), m in dist.items() if a == b == s_) for s_ in range(3)]
    out_b = [Fraction(0)] * 3
    surv = Fraction(1)
    T = 1
    while T in snaps:
        for s_ in range(3):
            out_b[s_] += surv * snaps[T][s_]
        surv *= 1 - sum(snaps[T])
        T *= 2
    e_tau_ = sum(tail) + tail[-1]
    return {"d": d, "dbar": dbar, "tail": tail, "e_tau": e_tau_, "first": first, "fresh": out_b, "fresh_missing": surv}


def lehrbuch_correct_exact(kmax_rounds: int = 60) -> list[float]:
    """Richtige Variante der Lehrbuch-Kette über die Abbildungen aller 3 Zustände (27 mögliche Abbildungen), Verteilung der Ausgabe."""
    sysm = lehrbuch()
    outs = outcomes(sysm)
    maps = {(0, 1, 2): 1.0}
    res = [0.0] * 3
    t, nxt = 0, 1
    while True:
        nm = {}
        for g, wt in maps.items():
            for pr, phi in outs:
                key = tuple(g[int(phi[x])] for x in range(3))
                nm[key] = nm.get(key, 0.0) + wt * pr
        maps = nm
        t += 1
        if t == nxt:
            for g in list(maps):
                if g[2] == g[0]:
                    res[g[2]] += maps.pop(g)
            nxt *= 2
            if sum(maps.values()) < 1e-15 or t > 1 << kmax_rounds:
                break
    return res
