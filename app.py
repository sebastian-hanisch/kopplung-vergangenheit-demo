"""Ziehen aus der Vergangenheit: eine Probe, die exakt π-verteilt ist - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ausgedachtes Modell (Hard-Core-Ring), exakte Gegenproben, Kosten und Fallen des Verfahrens „coupling from the past“. Aufbau nach DEMO-PLAYBOOK §2.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

import kpv_cftp as CF
import kpv_constants as C
import kpv_evaluation as EV
import kpv_texts as TX
import kpv_visualization as V
from kpv_layout import dunkles_design, kopf_css
from kpv_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Ziehen aus der Vergangenheit – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _simulate(n, lam, runs, seed, variant, kind, t0, growth_label):
    tmax = 1 << 13 if kind == "metro" else CF.TMAX
    return EV.simulate(n, lam, runs, seed, variant, kind, t0, C.GROWTH_VALUE[growth_label], tmax)


@st.cache_data(show_spinner=False)
def _band(n, lam, runs):
    return EV.noise_band(EV.ring(n, lam).pi, runs)


@st.cache_data(show_spinner=False)
def _tv_curve(n, lam, ts):
    return EV.tv_top_curve(n, lam, ts)


@st.cache_data(show_spinner=False)
def _violations(n, lam, kind):
    from kpv_ring import order_violations
    return order_violations(EV.ring(n, lam, kind))


@st.cache_data(show_spinner=False)
def _lehrbuch():
    return EV.lehrbuch_report()


def _lam_text(lam):
    return EV.de(lam, 1 if lam != int(lam) else 0)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kpv_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⏪ Ziehen aus der Vergangenheit: eine Probe, die exakt π-verteilt ist")
st.markdown(TX.INTRO)
st.info(TX.KOPPLUNG_HINWEIS)

with st.expander("So funktioniert Ziehen aus der Vergangenheit", expanded=True):
    st.markdown(TX.SO_FUNKTIONIERT)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Ring (ausgedachtes Modell)**")
    n = st.slider("Plätze n (gerade)", *bounds("n_slider"), step=C.N_STEP, key="n_slider", help="Zahl der Stellplätze im Ring. Gerade, weil die Ordnung der Zustände eine Zweifärbung des Rings braucht.")
    lam = st.select_slider("Angebot λ je Platz", options=C.LAM_OPTIONS, key="lam_select", help="Gewicht λ je belegtem Platz: π(x) ∝ λ^|x|. Nur Werte des Rasters, für die die exakten Größen vorgerechnet sind.")
    st.markdown("**Läufe**")
    runs = st.slider("Läufe R", *bounds("runs_slider"), step=C.RUNS_STEP, key="runs_slider", help="Wie oft das Verfahren aufgerufen wird (Experimente 2 bis 4 und der Abschnitt zum Sandwich). Bei großen n und λ kürzt das Rechenbudget die Zahl.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Aus ihm werden die Zufallszahlen aller Läufe abgeleitet (SplitMix64, zeitindiziert).")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

n, lam, runs, seed = int(n), float(lam), int(runs), int(seed)
cell = EV.frozen_cell(n, lam)
runs_eff, runs_capped = EV.effective_runs(n, lam, runs)
system = EV.ring(n, lam, "heat")
if runs_capped:
    st.info(f"Rechenbudget: bei n = {n} und λ = {_lam_text(lam)} kostet ein Lauf im Mittel {EV.de(cell['e_cost']['1']['2'], 0)} Schritte; die Seite rechnet deshalb höchstens {EV.de_int(runs_eff)} statt {EV.de_int(runs)} Läufe.")

# Regler der Experimente im Hauptbereich: sie stehen vorab im Session State (Preset, Permalink), hier werden ihre Werte gelesen.
t_look = int(st.session_state["t_look_select"])
reuse = bool(st.session_state["reuse_check"])
growth_label = st.session_state["growth_radio"]
t0 = int(st.session_state["t0_radio"])
variant = st.session_state["variant_radio"]

sync_query_params({
    "n_slider": n, "lam_select": lam, "runs_slider": runs, "seed_input": seed, "t_look_select": t_look, "reuse_check": reuse,
    "growth_radio": growth_label, "t0_radio": t0, "variant_radio": variant,
})

# --- Rechnungen (zwischengespeichert) ----------------------------------------------------------------------------------------------------------

with st.spinner(f"Rechne {EV.de_int(runs_eff)} Läufe …"):
    sim_right = _simulate(n, lam, runs_eff, seed, C.VARIANT_RIGHT, "heat", 1, "×2")
    sim_a = _simulate(n, lam, runs_eff, seed, C.VARIANT_A, "heat", 1, "×2")
    sim_b = _simulate(n, lam, runs_eff, seed, C.VARIANT_B, "heat", 1, "×2")
band = _band(n, lam, max(sim_right["valid"], 1))
band_a = _band(n, lam, max(sim_a["valid"], 1))
band_b = _band(n, lam, max(sim_b["valid"], 1))
hr = EV.hand_run(n, lam, seed, reuse, t_look)
maps_heat = EV.frozen_maps("heat", n, lam) if n == 4 else None
exact4 = maps_heat["tv"] if (maps_heat and "tv" in maps_heat) else None
run = hr["run"]
run_label = EV.label_of_state(system, run["out"])

# --- Kernfragen ---------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Vier Kernfragen")
kind1, text1 = EV.verdict_run(n, lam, run["tstar"], run["cost"], run_label, cell)
kind2, text2 = EV.verdict_output(n, lam, sim_right["valid"], sim_right["tv_pi"], band[0], cell, exact4)
rng_lo, rng_hi, rng_rows = EV.cost_ratio_range()
sim_cost = _simulate(n, lam, runs_eff, seed, C.VARIANT_RIGHT, "heat", t0, growth_label)
variant_sims = {C.VARIANT_RIGHT: (sim_right, band), C.VARIANT_A: (sim_a, band_a), C.VARIANT_B: (sim_b, band_b)}
sim_v, band_v = variant_sims[variant]
exact_v = EV.exact_tv_to_pi(cell, variant)
visible = cell["visible_r"]["a"] if variant == C.VARIANT_A else cell["visible_r"]["b"] if variant == C.VARIANT_B else None
kind4, text4 = EV.verdict_variant(variant, n, lam, sim_v["valid"], sim_v["tv_pi"], band_v[0], exact_v, visible)
st.markdown(
    "1. **Wie entsteht eine Probe aus der Vergangenheit?** Experiment 1: ein Lauf mit seinem Raum-Zeit-Bild.\n"
    "2. **Ist sie wirklich π-verteilt?** Experiment 2: Ausgabe gegen das exakte π und gegen die gewöhnliche Kette.\n"
    "3. **Was kostet sie?** Experiment 3: Schritte je Probe gegen Mischzeit und gegen die gewöhnliche Kette.\n"
    "4. **Was passiert, wenn man das Verfahren abwandelt?** Experiment 4: vorwärts anhalten, neue Zufallszahlen je Runde."
)
st.markdown(f"**Kurz:** Ein Lauf kostete hier {EV.de_int(run['cost'])} Schritte (T* = {EV.de_int(run['tstar'])}); "
            f"TV(Ausgabe, π) = {EV.de(sim_right['tv_pi'], 4)} bei Rauschgrenze {EV.de(band[0], 4)} in {EV.de_int(sim_right['valid'])} Läufen; "
            f"E[Kosten] = {EV.de(cell['e_cost']['1']['2'], 1)} Schritte = {EV.de(cell['e_cost']['1']['2'] / cell['t_mix'], 1)}·t_mix(1/4); "
            f"die Abwandlung (a) liegt exakt {EV.de(cell['tv_a'], 4)}, die Abwandlung (b) exakt {EV.de(cell['tv_b'], 4)} neben π.")
st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Ein Lauf von Hand")
st.caption("Kernfrage 1. Der Lauf nutzt den Zufalls-Seed der Seitenleiste als Lauf-Seed; die Rückschau unten wählt nur, welche Runde gezeichnet wird.")
c1, c2 = st.columns([2, 1])
with c1:
    st.select_slider("Rückschau T der gezeichneten Runde", options=C.T_LOOK_OPTIONS, key="t_look_select",
                     help="Zeit −T bis 0. Das Verfahren selbst nimmt T = 1, 2, 4, … und hält an, sobald oben und unten übereinstimmen; hier lässt sich jede Runde ansehen, auch eine über das Treffen hinaus (die Ausgabe ändert sich dann nicht).")
with c2:
    st.checkbox("Zufallszahlen wiederverwenden", key="reuse_check", help="Zufallszahlen der älteren Runden wiederverwenden: richtig ist ja. Ohne Häkchen bekommt jede Runde neue Zufallszahlen für alle Zeiten (Abwandlung (b), siehe Experiment 4).")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Ausgabe", run_label)
m2.metric("Rückschau T*", EV.de_int(run["tstar"]) if run["tstar"] > 0 else "–")
m3.metric("Kosten (Schritte)", EV.de_int(run["cost"]))
m4.metric("E[Kosten], exakt", EV.de(cell["e_cost"]["1"]["2"], 1), delta="vorgerechnet", delta_color="off")
st.plotly_chart(V.build_spacetime(hr), width="stretch", key="spacetime_chart")
st.caption(
    f"Gezeichnet: Rückschau T = {EV.de_int(t_look)}. Orange die obere, blau die untere Kette; ein ausgefülltes Feld ist ein belegter Platz. Grau unterlegt: die Zeiten, deren Zufallszahlen die nächste Runde "
    f"{'wiederverwendet' if reuse else 'bei ausgeschaltetem Häkchen nicht wiederverwendet, sondern neu zieht'}. "
    + ("Oben und unten stimmen am Ende **überein**." if hr["equal"] else "Oben und unten stimmen am Ende **nicht** überein: die Rückschau reicht nicht.")
)
rounds = pd.DataFrame([{"Runde": i + 1, "Rückschau T": r["T"], "oben zur Zeit 0": EV.label_of_state(system, r["top"]), "unten zur Zeit 0": EV.label_of_state(system, r["bot"]), "gleich?": "ja" if r["equal"] else "nein"} for i, r in enumerate(run["rounds"])])
st.dataframe(rounds, hide_index=True, width="stretch")
if not reuse:
    st.caption(f"Mit Wiederverwendung dieselbe Zufalls-Seed: Ausgabe {EV.label_of_state(system, hr['other']['out'])}, T* = {EV.de_int(hr['other']['tstar'])}; ohne Wiederverwendung: Ausgabe {run_label}, T* = {EV.de_int(run['tstar'])}. Im Allgemeinen sind das verschiedene Zustände.")
getattr(st, kind1)(text1)
st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Ist die Ausgabe π-verteilt?")
st.caption(f"Kernfrage 2. {EV.de_int(sim_right['valid'])} Läufe des Verfahrens (Zufalls-Seed {seed}), Heat-bath. Das exakte π kommt aus der Aufzählung aller {system.N} Belegungen. "
           "Die Rauschgrenze ist das Mittel plus vier Standardabweichungen des TV-Abstands von ebenso vielen Ziehungen aus π.")
st.plotly_chart(V.build_distribution(system.labels, sim_right["emp"], system.pi), width="stretch", key="dist_right")
ec = cell["e_cost"]["1"]["2"]
ts = sorted({int(x) for x in np.geomspace(1, max(4 * ec, 16), 40)} | {cell["t_mix"], int(round(ec)), int(round(2 * ec))})
curve = _tv_curve(n, lam, tuple(ts))
marks = {f"t_mix(1/4) = {cell['t_mix']}": (cell["t_mix"], cell["tv_c"]["t_mix"]), f"E[Kosten] = {int(round(ec))}": (int(round(ec)), cell["tv_c"]["e_cost"]), f"2·E[Kosten] = {int(round(2 * ec))}": (int(round(2 * ec)), cell["tv_c"]["two_e_cost"])}
st.plotly_chart(V.build_tv_curve(ts, curve, marks), width="stretch", key="tv_curve")
st.caption("Die gewöhnliche Kette, vom oberen Extremzustand gestartet, nähert sich π, ist aber bei keiner hier gerechneten Schrittzahl am Ziel (der Abstand bleibt positiv); das Verfahren liefert dagegen nach im Mittel E[Kosten] Schritten eine Ausgabe ohne Rest.")
getattr(st, kind2)(text2)
st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Was kostet es? (unverzerrt heißt nicht schnell)")
st.caption("Kernfrage 3. Erwartete Kosten, Mischzeiten und Kosten je unabhängige Probe sind exakt aus der Paarkette und der Spektralzerlegung vorgerechnet; die Läufe daneben prüfen sie.")
g1, g2 = st.columns(2)
with g1:
    st.radio("Wachstum der Rückschau", options=C.GROWTH_OPTIONS, horizontal=True, key="growth_radio", help="T → faktor·T (aufgerundet) oder +1. Verdoppeln ist hier nahe dem besten der fünf, aber nicht als bester bewiesen.")
with g2:
    st.radio("Erste Rückschau T₀", options=C.T0_OPTIONS, horizontal=True, key="t0_radio", help="Mit T₀ = 8 entfallen die Runden 1, 2 und 4.")
all_cells = sorted(EV.frozen()["ring"].values(), key=lambda c: (c["n"], c["lam"]))
st.plotly_chart(V.build_cost_scatter(all_cells, cell, rng_lo, rng_hi), width="stretch", key="cost_scatter")
gk = C.GROWTH_KEY[growth_label]
cg1, cg2 = st.columns(2)
with cg1:
    st.plotly_chart(V.build_growth_bars(cell, t0, gk), width="stretch", key="growth_bars")
with cg2:
    st.plotly_chart(V.build_tstar(sim_right["tstar"], cell["tstar_dist"]), width="stretch", key="tstar_hist")
rows3 = []
for c in all_cells:
    e1 = c["e_cost"][str(t0)][gk]
    rows3.append({"n": c["n"], "λ": c["lam"], "t_mix(1/4)": c["t_mix"], "T_mix(1/e)": str(c["t_bar"]) if c["t_bar"] is not None else "–", "E[τ]": round(c["e_tau"], 1),
                  "E[Kosten]": round(e1, 1), "E[Kosten]/t_mix": round(e1 / c["t_mix"], 2), "τ_int (Teilchenzahl)": round(c["tau_int_k"], 1), "Kosten/τ_int (Teilchenzahl)": round(c["e_cost"]["1"]["2"] / c["tau_int_k"], 1),
                  "τ_int (Gipfelkoordinate)": round(c["tau_int_s"], 1), "Kosten/τ_int (Gipfelkoordinate)": round(c["e_cost"]["1"]["2"] / c["tau_int_s"], 1)})
st.dataframe(pd.DataFrame(rows3), hide_index=True, width="stretch")
st.caption("E[Kosten] und sein Verhältnis zu t_mix(1/4) gelten für das gewählte Wachstum und T₀; die Spalten zu τ_int (Kosten je unabhängige Probe) sind immer für T₀ = 1 und Verdoppeln gerechnet. "
           "T_mix(1/e) fehlt für n = 12 (nicht vorgerechnet). Zähleinheit Schritte; die beiden Extremketten zählen gemeinsam einmal, als Platzaktualisierungen wären es doppelt so viele.")
kind3, text3 = EV.verdict_cost(n, lam, cell, t0, growth_label, sim_cost["mean_cost"], sim_cost["se_cost"], sim_cost["valid"], rng_lo, rng_hi, rng_rows)
getattr(st, kind3)(text3)
st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Das Verfahren abwandeln")
st.caption("Kernfrage 4. Zwei naheliegende Abwandlungen sind nicht exakt. Der exakte Abstand von π ist aus der Paarkette gerechnet; die Läufe zeigen, ab wann man ihn sieht.")
st.radio("Variante", options=C.VARIANTS, key="variant_radio", help="Richtig: dieselben Zufallszahlen in jeder Runde. (a) und (b) sind die beiden Abwandlungen.")
dist_ref = cell["dist_a"] if variant == C.VARIANT_A else cell["dist_b"] if variant == C.VARIANT_B else None
ref_name = "exakt (a)" if variant == C.VARIANT_A else "exakt (b)"
st.plotly_chart(V.build_distribution(system.labels, sim_v["emp"], system.pi, ref=dist_ref, ref_name=ref_name, emp_name="Ausgabe der Läufe"), width="stretch", key=f"dist_variant")
tab = pd.DataFrame([
    {"Variante": "Richtig", "exakter Abstand von π": 0.0, "simuliert": round(sim_right["tv_pi"], 4), "Rauschgrenze": round(band[0], 4), "sichtbar ab R": "nie (Abstand 0)", "mittlere Kosten (Schritte)": round(sim_right["mean_cost"], 1)},
    {"Variante": "(a) vorwärts anhalten", "exakter Abstand von π": round(cell["tv_a"], 4), "simuliert": round(sim_a["tv_pi"], 4), "Rauschgrenze": round(band_a[0], 4),
     "sichtbar ab R": EV.de_int(cell["visible_r"]["a"]) if cell["visible_r"]["a"] else "> 100 000", "mittlere Kosten (Schritte)": round(sim_a["mean_cost"], 1)},
    {"Variante": "(b) neue Zufallszahlen je Runde", "exakter Abstand von π": round(cell["tv_b"], 4), "simuliert": round(sim_b["tv_pi"], 4), "Rauschgrenze": round(band_b[0], 4),
     "sichtbar ab R": EV.de_int(cell["visible_r"]["b"]) if cell["visible_r"]["b"] else "> 100 000", "mittlere Kosten (Schritte)": round(sim_b["mean_cost"], 1)},
])
st.dataframe(tab, hide_index=True, width="stretch")
st.caption("„Sichtbar ab R“: kleinstes R der Stufen 100, 300, 1 000, 3 000, 10 000, 30 000, 100 000, bei dem die Rauschgrenze unter dem exakten Abstand liegt (Mittel + 4 Standardabweichungen, 200 Wiederholungen). "
           "Kosten von (a): Schritte bis zum ersten Treffen.")
getattr(st, kind4)(text4)
st.markdown("---")

# --- Wann geht das Sandwich? --------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wann geht das Sandwich? Heat-bath gegen Metropolis")
st.caption("Das Zusammenfallen von oben und unten beweist die Exaktheit nur, wenn die Aktualisierung die Ordnung erhält. Die Metropolis-Standardfunktion (gleicher Platz, gleiche Zahl u für alle Zustände) tut das nicht.")
viol_h = _violations(n, lam, "heat")
viol_m = _violations(n, lam, "metro")
metro_frozen = EV.frozen_maps("metro", n, lam)
can_meet = not (metro_frozen and metro_frozen.get("never"))        # λ = 1: oben und unten fallen aus keinem Paar zusammen (aufgezählt, vorgerechnet)
tab5 = pd.DataFrame([
    {"Aktualisierung": "Heat-bath", "Verletzungen der Ordnung": viol_h[0], "Paare x ≤ y": viol_h[1], "Folge": "Sandwich exakt (Satz); n = 4: Ausgabe TV 10⁻¹⁶ von π"},
    {"Aktualisierung": "Metropolis-Standardfunktion", "Verletzungen der Ordnung": viol_m[0], "Paare x ≤ y": viol_m[1], "Folge": "Sandwich nicht exakt; n = 4, λ = 2: TV 1,8·10⁻³ von π"},
])
st.dataframe(tab5, hide_index=True, width="stretch")
if can_meet:
    sim_m = _simulate(n, lam, runs_eff, seed, C.VARIANT_RIGHT, "metro", 1, "×2")
    exact_m_tv = metro_frozen["tv"] if (metro_frozen and "tv" in metro_frozen) else None
    if sim_m["valid"] == 0:
        kind5, text5 = EV.verdict_metro(n, lam, runs_eff, 0.0, 0.0, 0.0, viol_h, viol_m, None, False)
    else:
        kind5, text5 = EV.verdict_metro(n, lam, sim_m["valid"], sim_right["tv_pi"], sim_m["tv_pi"], band[0], viol_h, viol_m, exact_m_tv, True)
        st.plotly_chart(V.build_distribution(system.labels, sim_m["emp"], system.pi, emp_name="Ausgabe, Metropolis-Sandwich"), width="stretch", key="dist_metro")
else:
    kind5, text5 = EV.verdict_metro(n, lam, runs_eff, 0.0, 0.0, 0.0, viol_h, viol_m, None, False)
getattr(st, kind5)(text5)
st.caption("Ungerades n: der Ring hat keine Zweifärbung, die Ordnung ist nicht definiert; das Sandwich aus oben und unten ginge dort nicht, man bräuchte eine andere Ordnung, eine andere Kette (Drei-Werte-Kette) oder ein anderes Verfahren; das ist hier nicht umgesetzt.")
st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(TX.ANNAHMEN_MARKDOWN)
st.markdown("---")

# --- Lehrbuch-Kette -------------------------------------------------------------------------------------------------------------------------

with st.expander("📘 Lehrbuch-Kette mit drei Zuständen: von Hand nachrechenbar"):
    lb = _lehrbuch()
    ex = lb["exact"]
    st.markdown(TX.LEHRBUCH_INTRO)
    lb_rows = pd.DataFrame([{"t": t, "d(t)": str(ex["d"][t]), "d̄(t)": str(ex["dbar"][t]), "P(τ > t)": str(ex["tail"][t])} for t in range(1, 7)])
    st.dataframe(lb_rows, hide_index=True, width="stretch")
    hand = pd.DataFrame([{"Rückschau T": r["T"], "oben (Start 2)": " → ".join(map(str, r["top"])), "unten (Start 0)": " → ".join(map(str, r["bot"])), "gleich?": "ja" if r["equal"] else "nein"} for r in lb["rows"]])
    st.markdown("**Handlauf** (Münzen der Zeiten −1, −2, −3, −4: Zahl, Kopf, Kopf, Kopf): bei T = 1 und T = 2 verschieden, bei T = 4 beide in 1, Ausgabe 1, Kosten 1 + 2 + 4 = 7 Schritte.")
    st.dataframe(hand, hide_index=True, width="stretch")
    vk, vt = EV.verdict_lehrbuch(str(ex["d"][1]), str(ex["e_tau"].limit_denominator(10 ** 6)), tuple(lb["b"]), tuple(lb["a"]), lb["tv_a"], lb["tv_b"])
    getattr(st, vk)(vt)

# --- Formeln --------------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(TX.MATH_MARKDOWN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [MCMC: von der Kette zur Verfahrenswahl](https://sebastianhanisch.net/konzepte-mcmc.html)."
)
