"""Ziehen aus der Vergangenheit („coupling from the past“, monotone Kopplung): das Verfahren selbst, skalar (mit Weg für die Anzeige) und für viele Läufe zugleich.

Verfahren (Levin/Peres/Wilmer, Kapitel 25, und Propp/Wilson 1996, beide nach dem Quellenbericht): Zu jeder **Zeit −j** gehört **ein** Zufallsausgang
(Platz, Münze), der für alle Runden gilt. Runde mit Rückschau T: oberer und unterer Extremzustand starten zur Zeit −T und werden mit denselben Zufallsausgängen
der Zeiten −T, ..., −1 bis zur Zeit 0 aktualisiert. Sind beide gleich, ist der gemeinsame Zustand die **Ausgabe**. Sonst wird die Rückschau vergrößert
(Standard: verdoppelt, T → 2T): die Zeiten −T−1, ..., −2T bekommen **neue** Zufallsausgänge am älteren Ende, die Zeiten −1, ..., −T **behalten** ihre.
Weil die Aktualisierung die Ordnung erhält (Heat-bath auf dem Ring mit gerader Platzzahl), schließt das Zusammenfallen von oben und unten alle anderen Zustände ein.

Zähleinheiten: *Schritte* = eine Platzaktualisierung (die beiden Extremketten werden gemeinsam einmal gezählt); *Kosten* eines Laufs = Summe der Rundenlängen
(jede Runde wird ab der Zeit −T neu gerechnet; bei T0 = 1 und Verdoppeln: 2T* − 1, T* = Rückschau der letzten Runde); *Läufe* = ein Aufruf des Verfahrens.

Zwei **Abwandlungen**, die die Seite als Falle zeigt (nicht exakt): (a) vorwärts rechnen und beim ersten Treffen von oben und unten anhalten;
(b) Rückschau, aber in jeder Runde **neue** Zufallsausgänge für alle Zeiten (`reuse=False`).

Zufall: nur die zeitindizierten SplitMix64-Ströme aus `kpv_stream.py` (kein `hash()`, kein numpy-Zufall)."""

import math

import numpy as np

import kpv_stream as ST
from kpv_ring import System

TMAX = 1 << 15          # Obergrenze der Rückschau (Rechenbudget); darüber meldet das Verfahren „nicht zusammengefallen“
GROWTHS = (1.5, 2.0, 3.0, 4.0, "lin")


def require_order(system: System) -> None:
    """Das Verfahren braucht obere und untere Extremzustände: nur der Ring mit gerader Platzzahl und die Lehrbuch-Kette haben sie."""
    if system.top < 0 or system.bot < 0:
        raise ValueError("Das Verfahren braucht eine geordnete Kette: der Ring muss eine gerade Platzzahl haben.")


def round_lengths(t0: int = 1, growth=2.0, tmax: int = TMAX) -> list[int]:
    """Rückschau-Längen T_0 = t0, T_{j+1} = max(T_j + 1, ceil(growth·T_j)) bzw. T_j + 1 (growth = "lin"), bis einschließlich der ersten Länge über `tmax` ausgelassen."""
    if t0 < 1:
        raise ValueError("Die erste Rückschau muss mindestens 1 sein.")
    out, t = [], t0
    while t <= tmax:
        out.append(t)
        t = t + 1 if growth == "lin" else max(t + 1, math.ceil(growth * t))
    return out


# --- skalar ---------------------------------------------------------------------------------------------------------------------------------

def stream_code_fn(system: System, seed: int, reuse: bool = True):
    """`code_fn(r, j)`: Zufallsausgang zur Zeit −j in Runde r. Mit `reuse` hängt er nur von j ab (richtig), sonst auch von r (Abwandlung b)."""
    def fn(r: int, j: int) -> int:
        s = seed if reuse else ST.derive_seed(seed, r)
        return ST.code_at(s, j, system.n_sites, system.p)
    return fn


def run_round(system: System, code_fn, r: int, T: int, with_trace: bool = False):
    """Eine Runde mit Rückschau T: (oben, unten) zur Zeit 0, optional die Wege (Zustandsindizes zu den Zeiten −T..0) und die Ausgänge der Zeiten −T..−1."""
    top, bot = system.top, system.bot
    tt, tb, codes = [top], [bot], []
    for j in range(T, 0, -1):
        c = code_fn(r, j)
        top, bot = int(system.PHI[c, top]), int(system.PHI[c, bot])
        if with_trace:
            tt.append(top)
            tb.append(bot)
            codes.append(c)
    return (top, bot, tt, tb, codes) if with_trace else (top, bot)


def cftp_scalar(system: System, code_fn, t0: int = 1, growth=2.0, tmax: int = TMAX, with_trace: bool = False) -> dict:
    """Ein Lauf des Verfahrens. Ergebnis: `out` (Zustandsindex oder −1, wenn bis `tmax` keine Rückschau reichte), `tstar`, `cost`, `rounds`
    (je Runde: T, Zustand oben, Zustand unten, gleich?) und mit `with_trace` je Runde die Wege."""
    require_order(system)
    rounds, cost = [], 0
    for r, T in enumerate(round_lengths(t0, growth, tmax)):
        res = run_round(system, code_fn, r, T, with_trace)
        top, bot = res[0], res[1]
        cost += T
        entry = {"T": T, "top": top, "bot": bot, "equal": top == bot}
        if with_trace:
            entry.update(path_top=res[2], path_bot=res[3], codes=res[4])
        rounds.append(entry)
        if top == bot:
            return {"out": top, "tstar": T, "cost": cost, "rounds": rounds}
    return {"out": -1, "tstar": -1, "cost": cost, "rounds": rounds}


def forward_scalar(system: System, seed: int, tcap: int = 1 << 20) -> dict:
    """Abwandlung (a): vorwärts rechnen (Zeiten 1, 2, ...), beim ersten Treffen den gemeinsamen Zustand ausgeben."""
    require_order(system)
    top, bot = system.top, system.bot
    for t in range(1, tcap + 1):
        c = ST.code_at(seed, t, system.n_sites, system.p)
        top, bot = int(system.PHI[c, top]), int(system.PHI[c, bot])
        if top == bot:
            return {"out": top, "tau": t}
    return {"out": -1, "tau": -1}


def full_map_scalar(system: System, code_fn, r: int, T: int) -> np.ndarray:
    """Langsame Referenz: dieselbe Runde, aber mit **allen** Zuständen als Start (Abbildung G = F_{−T}^0). Konstant ⇒ gemeinsamer Ausgang."""
    g = np.arange(system.N)
    for j in range(T, 0, -1):
        g = system.PHI[code_fn(r, j)][g]
    return g


# --- viele Läufe zugleich ---------------------------------------------------------------------------------------------------------------------

def _chunk(active: int) -> int:
    return int(max(16, min(512, 1_500_000 // max(active, 1))))


def cftp_batch(system: System, seeds: np.ndarray, t0: int = 1, growth=2.0, reuse: bool = True, tmax: int = TMAX) -> dict:
    """Das Verfahren für alle Läufe (`seeds`, uint64) zugleich. Ergebnis: `out` (Zustandsindex, −1 bei Überschreitung von `tmax`), `tstar`, `cost` (Felder)."""
    require_order(system)
    R = len(seeds)
    out = np.full(R, -1, dtype=np.int64)
    tstar = np.full(R, -1, dtype=np.int64)
    cost = np.zeros(R, dtype=np.int64)
    active = np.arange(R)
    PHI = system.PHI
    for r, T in enumerate(round_lengths(t0, growth, tmax)):
        if len(active) == 0:
            break
        s = seeds[active] if reuse else ST.derive_seeds_of(seeds[active], r)
        A = len(active)
        top = np.full(A, system.top, dtype=np.int64)
        bot = np.full(A, system.bot, dtype=np.int64)
        chunk = _chunk(A)
        t = T
        while t >= 1:
            lo = max(1, t - chunk + 1)
            codes = ST.codes_np(s, np.arange(t, lo - 1, -1), system.n_sites, system.p)
            for row in codes:
                top = PHI[row, top]
                bot = PHI[row, bot]
            t = lo - 1
        cost[active] += T
        done = top == bot
        out[active[done]] = top[done]
        tstar[active[done]] = T
        active = active[~done]
    return {"out": out, "tstar": tstar, "cost": cost}


def forward_batch(system: System, seeds: np.ndarray, tcap: int = 1 << 18) -> dict:
    """Abwandlung (a) für alle Läufe: vorwärts bis zum ersten Treffen. Ergebnis: `out` (Zustandsindex, −1 bei Überschreitung von `tcap`), `tau`."""
    require_order(system)
    R = len(seeds)
    out = np.full(R, -1, dtype=np.int64)
    tau = np.full(R, -1, dtype=np.int64)
    active = np.arange(R)
    top = np.full(R, system.top, dtype=np.int64)
    bot = np.full(R, system.bot, dtype=np.int64)
    PHI = system.PHI
    t = 0
    while len(active) > 0 and t < tcap:
        chunk = min(_chunk(len(active)), tcap - t)
        js = np.arange(t + 1, t + chunk + 1)
        codes = ST.codes_np(seeds[active], js, system.n_sites, system.p)
        hist_t = np.empty((chunk, len(active)), dtype=np.int64)
        hist_b = np.empty((chunk, len(active)), dtype=np.int64)
        for i, row in enumerate(codes):
            top = PHI[row, top]
            bot = PHI[row, bot]
            hist_t[i] = top
            hist_b[i] = bot
        eq = hist_t == hist_b
        met = eq.any(axis=0)
        first = eq.argmax(axis=0)
        idx = np.where(met)[0]
        out[active[idx]] = hist_t[first[idx], idx]
        tau[active[idx]] = t + first[idx] + 1
        keep = ~met
        active = active[keep]
        top, bot = top[keep], bot[keep]
        t += chunk
    return {"out": out, "tau": tau}
