"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler der Seite stehen in SETTING_SPECS (auch die im Hauptbereich bei ihrem Experiment): so hebt jede Änderung die Markierung des aktiven Presets auf."""

import time
from dataclasses import dataclass

import streamlit as st

import kpv_constants as C
from kpv_rng import SplitMix64


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    options: tuple | None = None       # bei Auswahlreglern: die erlaubten Werte


def _to_bool(text) -> bool:
    return str(text).lower() in ("1", "true", "ja", "yes")


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "lam_select": SettingSpec("lam", float, C.DEFAULT_LAM, C.LAM_OPTIONS[0], C.LAM_OPTIONS[-1], C.LAM_OPTIONS),
    "runs_slider": SettingSpec("runs", int, C.DEFAULT_RUNS, C.RUNS_MIN, C.RUNS_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "t_look_select": SettingSpec("t", int, C.DEFAULT_T_LOOK, C.T_LOOK_OPTIONS[0], C.T_LOOK_OPTIONS[-1], C.T_LOOK_OPTIONS),
    "reuse_check": SettingSpec("reuse", bool, True, False, True, (False, True)),
    "growth_radio": SettingSpec("growth", str, C.DEFAULT_GROWTH, C.GROWTH_OPTIONS[0], C.GROWTH_OPTIONS[-1], C.GROWTH_OPTIONS),
    "t0_radio": SettingSpec("t0", int, C.DEFAULT_T0, C.T0_OPTIONS[0], C.T0_OPTIONS[-1], C.T0_OPTIONS),
    "variant_radio": SettingSpec("variant", str, C.VARIANT_RIGHT, C.VARIANTS[0], C.VARIANTS[-1], C.VARIANTS),
}
PRESET_KEYS = {"n": "n_slider", "lam": "lam_select", "runs": "runs_slider", "seed": "seed_input", "t_look": "t_look_select", "reuse": "reuse_check",
               "growth": "growth_radio", "t0": "t0_radio", "variant": "variant_radio"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clean_value(spec: SettingSpec, raw):
    """Wert aus der Adresszeile auf den erlaubten Bereich bringen; None, wenn er nicht brauchbar ist."""
    try:
        value = _to_bool(raw) if spec.caster is bool else spec.caster(raw)
    except (ValueError, TypeError):
        return None
    if spec.options is not None:
        if spec.caster is float:
            return min(spec.options, key=lambda o: abs(o - value))
        return value if value in spec.options else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt (n auf gerade Werte)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = clean_value(spec, qp[spec.url_param])
            if value is None:
                continue
            if state_key == "n_slider":
                value -= value % C.N_STEP
                value = max(C.N_MIN, value)
            if state_key == "runs_slider":
                value = max(C.RUNS_MIN, round(value / C.RUNS_STEP) * C.RUNS_STEP)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Alle Regler setzen: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (so bleibt `aktives_preset` nach dem Anklicken wahr)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    """Neuer Zufalls-Seed der Läufe, gezogen aus SplitMix64 (gestartet mit der Uhrzeit); der Wert steht danach sichtbar im Regler."""
    st.session_state["seed_input"] = SplitMix64(time.time_ns()).below(C.SEED_MAX + 1)
