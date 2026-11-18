"""Kennzahlen, Simulation der Läufe, Rauschgrenze und die Verdikte der Seite (reine Funktionen: `verdict_*(...) -> (Art, Text)`).

Quellen der Zahlen: die exakten Größen stehen vorgerechnet in `kpv_exact.json` (Skript `tools/kpv_make_exact.py`, `--check` rechnet nach); die Läufe
rechnet die App live mit den zeitindizierten SplitMix64-Strömen. Texte nennen Zahl, Einstellung und Zähleinheit (Schritte, Läufe)."""

import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import kpv_cftp as CF
import kpv_constants as C
import kpv_exact as EX
import kpv_stream as ST
from kpv_ring import hard_core_ring, lehrbuch, order_violations

FROZEN_PATH = Path(__file__).with_name("kpv_exact.json")
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    lam: float = C.DEFAULT_LAM
    seed: int = C.DEFAULT_SEED
    runs: int = C.DEFAULT_RUNS
    variant: str = C.VARIANT_RIGHT
    t_look: int = C.DEFAULT_T_LOOK
    reuse: bool = True
    growth: str = C.DEFAULT_GROWTH
    t0: int = C.DEFAULT_T0


# --- Formatierung (deutsche Dezimalkommas) ------------------------------------------------------------------------------------------------------

def de(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def de_int(x) -> str:
    """Ganzzahl mit geschütztem Leerzeichen als Tausendertrenner."""
    return f"{int(round(x)):,}".replace(",", " ")


def sci(x: float, nd: int = 1) -> str:
    """4,2·10⁻¹⁷"""
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m.replace('.', ',')}·10{str(int(e)).translate(SUP)}"


# --- vorgerechnete Daten -------------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def frozen() -> dict:
    return json.loads(FROZEN_PATH.read_text(encoding="utf-8"))


def cell_key(n: int, lam: float) -> str:
    return f"{n}|{lam:g}"


def frozen_cell(n: int, lam: float):
    return frozen()["ring"].get(cell_key(n, lam))


def frozen_maps(kind: str, n: int, lam: float):
    return frozen()["abbildung"].get(f"{kind}|{n}|{lam:g}")


@functools.lru_cache(maxsize=128)
def ring(n: int, lam: float, kind: str = "heat"):
    return hard_core_ring(n, lam, kind)


def cost_ratio_range(t0: int = 1, growth_key: str = "2") -> tuple[float, float, int]:
    """Kleinstes und größtes E[Kosten]/t_mix(1/4) über alle vorgerechneten Zeilen (n = 4 bis 12, λ aus dem Raster) und ihre Zahl."""
    vals = [c["e_cost"][str(t0)][growth_key] / c["t_mix"] for c in frozen()["ring"].values()]
    return min(vals), max(vals), len(vals)


# --- Rechenbudget, Simulation, Rauschgrenze -------------------------------------------------------------------------------------------------------

def effective_runs(n: int, lam: float, runs: int) -> tuple[int, bool]:
    """Läufe nach Rechenbudget (Läufe mal erwartete Kosten, aus der vorgerechneten Zeile); zweiter Wert: wurde gekürzt?"""
    cell = frozen_cell(n, lam)
    ec = cell["e_cost"]["1"]["2"] if cell else 1000.0
    cap = int(max(C.RUNS_MIN_FLOOR, C.RUN_STEP_BUDGET // max(ec, 1.0)))
    return min(runs, cap), runs > cap


def noise_band(pi, runs: int, reps: int = C.NOISE_REPS, seed: int = C.NOISE_SEED) -> tuple[float, float, float]:
    """Rauschgrenze: Mittel + 4 Standardabweichungen des TV zwischen π und dem Anteil von `runs` Ziehungen aus π (`reps` Wiederholungen, SplitMix64).
    Ergebnis (Grenze, Mittel, Standardabweichung)."""
    pi = np.asarray(pi, dtype=float)
    N = len(pi)
    cdf = np.cumsum(pi)
    cdf[-1] = 1.0
    vals = np.empty(reps)
    step = max(1, int(4_000_000 // max(runs, 1)))
    done = 0
    while done < reps:
        k = min(step, reps - done)
        u = ST.uniform_np(ST.derive_seed(seed, done), k * runs)
        idx = np.minimum(np.searchsorted(cdf, u, side="right"), N - 1).reshape(k, runs)
        counts = np.bincount((idx + N * np.arange(k)[:, None]).ravel(), minlength=k * N).reshape(k, N) / runs
        vals[done:done + k] = 0.5 * np.abs(counts - pi[None, :]).sum(1)
        done += k
    mean, sd = float(vals.mean()), float(vals.std())
    return mean + 4 * sd, mean, sd


R_GRID = (100, 300, 1000, 3000, 10000, 30000, 100000)


def visible_from(pi, exact_tv: float, reps: int = 200):
    """Kleinstes R der Stufen `R_GRID`, bei dem die Rauschgrenze (Mittel + 4 Standardabweichungen) unter dem exakten Abstand `exact_tv` liegt; sonst None."""
    for r in R_GRID:
        if noise_band(pi, r, reps)[0] < exact_tv:
            return r
    return None


def simulate(n: int, lam: float, runs: int, seed: int, variant: str = C.VARIANT_RIGHT, kind: str = "heat", t0: int = 1, growth=2.0, tmax: int = CF.TMAX) -> dict:
    """`runs` Läufe des Verfahrens (oder einer Abwandlung) mit den Läufen-Seeds `derive_seed(Zufalls-Seed, Lauf)`."""
    system = ring(n, lam, kind)
    master = seed if kind == "heat" else ST.derive_seed(seed, C.SIM_SEED_METRO)
    seeds = ST.derive_seeds_np(master, runs)
    if variant == C.VARIANT_A:
        r = CF.forward_batch(system, seeds)
        cost = r["tau"]
        tstar = None
    else:
        r = CF.cftp_batch(system, seeds, t0, growth, reuse=(variant != C.VARIANT_B), tmax=tmax)
        cost = r["cost"]
        tstar = r["tstar"]
    out = r["out"]
    valid = out >= 0
    m = int(valid.sum())
    counts = np.bincount(out[valid], minlength=system.N)
    emp = counts / m if m else np.zeros(system.N)
    cv = cost[valid].astype(float)
    return {
        "runs": runs, "valid": m, "counts": counts, "emp": emp, "tv_pi": EX.tv(emp, system.pi) if m else float("nan"),
        "mean_cost": float(cv.mean()) if m else float("nan"), "se_cost": float(cv.std() / math.sqrt(m)) if m > 1 else float("nan"),
        "tstar": tstar, "cost": cost, "out": out, "tau": r.get("tau"),
    }


def exact_tv_to_pi(cell: dict, variant: str):
    """Exakter Abstand der Ausgabe von π (vorgerechnet): richtige Variante 0, (a) und (b) aus der Paarkette."""
    if variant == C.VARIANT_RIGHT:
        return 0.0
    return cell["tv_a"] if variant == C.VARIANT_A else cell["tv_b"]


# --- Lauf von Hand (Raum-Zeit-Bild) --------------------------------------------------------------------------------------------------------------

def hand_run(n: int, lam: float, seed: int, reuse: bool, t_look: int) -> dict:
    """Ein Lauf des Verfahrens (T0 = 1, Verdoppeln) und die Wege von oben und unten für die Rückschau `t_look`. Der Lauf-Seed ist der Zufalls-Seed selbst."""
    system = ring(n, lam, "heat")
    fn = CF.stream_code_fn(system, seed, reuse)
    run = CF.cftp_scalar(system, fn, 1, 2.0)
    r = int(round(math.log2(t_look)))
    top, bot, pt, pb, codes = CF.run_round(system, fn, r, t_look, True)
    masks = np.array(system.masks, dtype=np.int64)
    sites = np.arange(n)
    occ_top = ((masks[np.array(pt)][None, :] >> sites[:, None]) & 1).astype(int)
    occ_bot = ((masks[np.array(pb)][None, :] >> sites[:, None]) & 1).astype(int)
    other = CF.cftp_scalar(system, CF.stream_code_fn(system, seed, not reuse), 1, 2.0)
    return {
        "system": system, "run": run, "other": other, "t_look": t_look, "occ_top": occ_top, "occ_bot": occ_bot, "codes": codes,
        "diff": (occ_top != occ_bot).sum(0), "equal": top == bot, "end_state": top if top == bot else None,
    }


def label_of_state(system, idx: int) -> str:
    return system.labels[idx] if idx is not None and idx >= 0 else "–"


def tv_top_curve(n: int, lam: float, ts) -> list[float]:
    """Exakter TV(P^t(oben, ·), π) der gewöhnlichen Kette nach t Schritten (Spektralzerlegung)."""
    system = ring(n, lam, "heat")
    P = EX.transition_matrix(system)
    ev, U, s = EX.eig_sym(P, system.pi)
    out = []
    for t in ts:
        lt = np.sign(ev) ** (int(t) % 2) * np.abs(ev) ** int(t)
        row = (U[system.top] * lt) @ U.T * (s / s[system.top])
        out.append(float(0.5 * np.abs(row - system.pi).sum()))
    return out


# --- Verdikte ---------------------------------------------------------------------------------------------------------------------------------

def verdict_run(n: int, lam: float, tstar: int, cost: int, label: str, cell) -> tuple[str, str]:
    """Verdikt zu Experiment 1 (ein Lauf)."""
    if tstar < 0:
        return "warning", (f"Bis zur Rückschau T = {de_int(CF.TMAX)} sind oben und unten nicht zusammengefallen: die Rechnung wird hier abgebrochen (Rechenbudget). "
                           "Das Verfahren selbst hätte keine Obergrenze.")
    text = (f"n = {n}, λ = {de(lam, 1 if lam != int(lam) else 0)}: Oben und unten fallen erst bei der Rückschau T = {de_int(tstar)} zusammen; Ausgabe {label}, "
            f"Kosten {de_int(cost)} Schritte (1 + 2 + … + {de_int(tstar)} = 2·{de_int(tstar)} − 1).")
    if cell:
        ec = cell["e_cost"]["1"]["2"]
        text += (f" Im Mittel über viele Läufe (exakt, vorgerechnet) kostet ein Lauf {de(ec, 1)} Schritte = {de(ec / cell['t_mix'], 1)}·t_mix(1/4) "
                 f"(t_mix(1/4) = {cell['t_mix']} Schritte); mindestens {2 * n - 1} Schritte, weil jeder der {n} Plätze einmal gezogen werden muss.")
    text += " Ein einzelner Lauf sagt nichts über die Verteilung der Ausgabe."
    return "info", text


def verdict_output(n: int, lam: float, runs: int, tv_sim: float, band: float, cell, exact_tv) -> tuple[str, str]:
    """Verdikt zu Experiment 2: Ausgabe gegen π, exakt wo vorgerechnet, daneben die gewöhnliche Kette. `exact_tv`: exakter Abstand der Abbildungskette (n = 4) oder None."""
    lam_s = de(lam, 1 if lam != int(lam) else 0)
    ok = tv_sim <= band
    text = (f"n = {n}, λ = {lam_s}, {de_int(runs)} Läufe: TV(Ausgabe, π) = {de(tv_sim, 4)}, Rauschgrenze {de(band, 4)}: "
            + ("von π nicht zu unterscheiden." if ok else "**über** der Rauschgrenze (bei richtiger Rechnung nicht zu erwarten)."))
    if exact_tv is not None:
        text += f" Exakt (n = 4, alle Abbildungen, vorgerechnet) beträgt die Abweichung {sci(exact_tv)} (Rundungsgrenze)."
    else:
        text += " Die exakte Rechnung über alle Abbildungen gibt es nur für n = 4 (λ = 1 und 2); sonst bleibt der Satz des Verfahrens und die Simulation als Band."
    if cell:
        ec = cell["e_cost"]["1"]["2"]
        tc = cell["tv_c"]
        text += (f" Die gewöhnliche Kette liegt nach {cell['t_mix']} Schritten (t_mix(1/4)) bei TV {de(tc['t_mix'], 3)}, nach {de_int(round(ec))} Schritten "
                 f"(so viel kostet ein Lauf des Verfahrens im Mittel) bei {sci(tc['e_cost'])}, nach {de_int(round(2 * ec))} bei {sci(tc['two_e_cost'])}: nahe, aber nicht exakt.")
    return ("success" if ok else "error"), text


def verdict_cost(n: int, lam: float, cell, t0: int, growth_label: str, sim_mean: float, sim_se: float, runs: int, rng_lo: float, rng_hi: float, rows: int) -> tuple[str, str]:
    """Verdikt zu Experiment 3: Kosten gegen Mischzeit, Kosten je unabhängige Probe, Wachstum der Rückschau."""
    lam_s = de(lam, 1 if lam != int(lam) else 0)
    ec = cell["e_cost"]["1"]["2"]
    tm = cell["t_mix"]
    ek, es = cell["tau_int_k"], cell["tau_int_s"]
    g = cell["e_cost"][str(t0)][C.GROWTH_KEY[growth_label]]
    lines = [
        f"n = {n}, λ = {lam_s}: E[Kosten] = {de(ec, 1)} Schritte = {de(ec / tm, 1)}·t_mix(1/4) (t_mix(1/4) = {tm}); über alle {rows} vorgerechneten Zeilen (n = 4 bis 12) "
        f"liegt E[Kosten]/t_mix(1/4) zwischen {de(rng_lo, 2)} und {de(rng_hi, 2)} (Start T0 = 1, Verdoppeln).",
        f"Je effektiv unabhängige Teilchenzahl-Probe braucht die gewöhnliche Kette {de(ek, 1)} Schritte: das Verfahren ist {de(ec / ek, 1)}-mal teurer; für die "
        f"Gipfelkoordinate s = |gerade| − |ungerade| sind es {de(es, 1)} Schritte: {de(ec / es, 1)}-mal (der gewöhnlichen Kette ist die Einschwingzeit nicht angerechnet). Exakt heißt hier teuer, nicht schnell.",
        f"Wachstum {growth_label}, T0 = {t0}: E[Kosten] = {de(g, 1)} Schritte = {de(g / cell['e_tau'], 2)}·E[τ] (E[τ] = {de(cell['e_tau'], 1)}); simuliert ({de_int(runs)} Läufe): "
        f"{de(sim_mean, 1)} ± {de(sim_se, 1)} (Standardfehler).",
    ]
    return "info", "\n\n".join(lines)


def verdict_variant(variant: str, n: int, lam: float, runs: int, tv_sim: float, band: float, exact_tv: float, visible) -> tuple[str, str]:
    """Verdikt zu Experiment 4: richtige Variante und die beiden Abwandlungen, jeweils mit dem exakten Abstand und dem R, ab dem man ihn sieht."""
    lam_s = de(lam, 1 if lam != int(lam) else 0)
    head = f"n = {n}, λ = {lam_s}, {de_int(runs)} Läufe: TV(Ausgabe, π) = {de(tv_sim, 4)}, Rauschgrenze {de(band, 4)}."
    vis = f"ab R = {de_int(visible)} Läufen" if visible else "über 100 000 Läufen"
    if variant == C.VARIANT_RIGHT:
        return ("success" if tv_sim <= band else "error"), head + " Richtige Variante: exakt TV 0; die Läufe sind von π nicht zu unterscheiden."
    seen = tv_sim > band
    if variant == C.VARIANT_A:
        name = "(a) Vorwärts bis zum ersten Treffen"
    else:
        name = "(b) Rückschau mit neuen Zufallszahlen je Runde"
    text = f"{head} {name}: der exakte Abstand von π beträgt {de(exact_tv, 4)}. "
    if seen:
        text += f"In diesen Läufen liegt der Abstand **über** der Rauschgrenze: der Fehler ist zu sehen (sichtbar {vis})."
        return "warning", text
    text += (f"In diesen Läufen liegt der Abstand **nicht** über der Rauschgrenze: der Fehler ist **nicht nachweisbar** (sichtbar erst {vis}). "
             "„Kein Unterschied gesehen“ heißt nicht „kein Unterschied“.")
    return "warning", text


def verdict_metro(n: int, lam: float, runs: int, tv_heat: float, tv_metro: float, band: float, viol_heat, viol_metro, exact_tv, can_meet: bool) -> tuple[str, str]:
    """Verdikt zum Abschnitt „Wann geht das Sandwich?“: Heat-bath gegen Metropolis-Standardfunktion."""
    lam_s = de(lam, 1 if lam != int(lam) else 0)
    if not can_meet:
        return "warning", (f"Metropolis-Standardfunktion, n = {n}, λ = {lam_s}: oben und unten fallen aus keinem Paar je zusammen (die Münze schaltet immer um): "
                           "das Verfahren hielte nie an. Dieser Fall ist hier nicht simuliert.")
    text = (f"n = {n}, λ = {lam_s}: Die Heat-bath-Aktualisierung erhält die Ordnung ({viol_heat[0]} Verletzungen bei {viol_heat[1]} Paaren x ≤ y, Summe über alle Zufallsausgänge), "
            f"die Metropolis-Standardfunktion nicht ({viol_metro[0]} Verletzungen). In {de_int(runs)} Läufen: TV(Heat-bath, π) = {de(tv_heat, 4)}, TV(Metropolis, π) = {de(tv_metro, 4)}, Rauschgrenze {de(band, 4)}.")
    if exact_tv is not None:
        text += (f" Exakt (n = 4, alle Abbildungen, vorgerechnet) liegt die Metropolis-Ausgabe um TV {sci(exact_tv)} neben π; "
                 + ("das ist in diesen Läufen nicht nachweisbar." if tv_metro <= band else "das ist in diesen Läufen zu sehen."))
    else:
        text += " Eine exakte Abbildungskette gibt es nur für n = 4 (λ = 2 und 3); ohne Ordnung beweist das Zusammenfallen von oben und unten die Exaktheit nicht, auch wenn man in den Läufen keinen Fehler sieht."
    return "warning", text


def verdict_lehrbuch(d1: str, e_tau: str, b: tuple[float, float, float], a: tuple[float, float, float], tv_a: float, tv_b: float) -> tuple[str, str]:
    """Kurzfassung der Lehrbuch-Kette: exakte Brüche und beide Abwandlungen."""
    return "info", (f"Lehrbuch-Kette {{0, 1, 2}}: E[τ] = {e_tau}, d(1) = {d1}. Richtige Variante: 1/3 je Zustand. (b) neue Zufallszahlen je Runde: "
                    f"{de(b[0], 4)} / {de(b[1], 4)} / {de(b[2], 4)} (TV {de(tv_b, 4)}); (a) vorwärts am ersten Treffen: {de(a[0], 4)} / {de(a[1], 4)} / {de(a[2], 4)} (TV {de(tv_a, 4)}).")


# --- Lehrbuch-Kette ------------------------------------------------------------------------------------------------------------------------------

LEHRBUCH_COINS = {1: "Z", 2: "K", 3: "K", 4: "K"}      # Münzen zu den Zeiten −1 bis −4 (Z = Zahl, K = Kopf): Handlauf des Lehrbuch-Beispiels


def lehrbuch_report() -> dict:
    sysm = lehrbuch()
    ex = EX.lehrbuch_exact()
    pi = np.full(3, 1.0 / 3.0)
    fa = [float(x) for x in ex["first"]]
    fb = [float(x) for x in ex["fresh"]]

    def fn(r, j):
        return 1 if LEHRBUCH_COINS[j] == "K" else 0

    rows = []
    for T in (1, 2, 4):
        top, bot, pt, pb, _ = CF.run_round(sysm, fn, 0, T, True)
        rows.append({"T": T, "top": pt, "bot": pb, "equal": top == bot})
    return {"exact": ex, "a": fa, "b": fb, "tv_a": EX.tv(fa, pi), "tv_b": EX.tv(fb, pi), "rows": rows, "correct": EX.lehrbuch_correct_exact()}
