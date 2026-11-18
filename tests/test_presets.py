"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink begrenzt auf erlaubte Werte."""

import kpv_constants as C
import kpv_evaluation as ev
import kpv_presets as P


def test_every_preset_has_help_and_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert {"n", "lam", "runs", "seed", "variant"} <= set(preset), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds_and_options():
    for name, preset in C.PRESETS.items():
        assert C.N_MIN <= preset["n"] <= C.N_MAX and preset["n"] % C.N_STEP == 0, name
        assert preset["lam"] in C.LAM_OPTIONS, name
        assert C.RUNS_MIN <= preset["runs"] <= C.RUNS_MAX and preset["runs"] % C.RUNS_STEP == 0, name
        assert 0 <= preset["seed"] <= C.SEED_MAX and preset["variant"] in C.VARIANTS, name
        assert preset.get("t_look", C.DEFAULT_T_LOOK) in C.T_LOOK_OPTIONS, name


def test_every_preset_cell_is_precomputed():
    for preset in C.PRESETS.values():
        assert ev.frozen_cell(preset["n"], preset["lam"]) is not None


def test_default_preset_equals_the_default_settings():
    p = C.PRESETS["Standardfall (n = 8, λ = 2)"]
    s = ev.Settings(n=p["n"], lam=p["lam"], seed=p["seed"], runs=p["runs"], variant=p["variant"], t_look=p["t_look"])
    assert s == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_the_three_trap_presets_select_the_variants_they_name():
    assert C.PRESETS["Falle: vorwärts anhalten"]["variant"] == C.VARIANT_A
    assert C.PRESETS["Falle: Zufallszahlen neu ziehen"]["variant"] == C.VARIANT_B
    assert C.PRESETS["Standardfall (n = 8, λ = 2)"]["variant"] == C.VARIANT_RIGHT


def test_permalink_values_are_cleaned_to_allowed_values():
    spec = P.SETTING_SPECS
    assert P.clean_value(spec["lam_select"], "3") == 2.0           # nächster Wert des Rasters
    assert P.clean_value(spec["lam_select"], "7.4") == 5.0          # 7,4 liegt 2,4 von 5 und 2,6 von 10 entfernt
    assert P.clean_value(spec["lam_select"], "abc") is None
    assert P.clean_value(spec["n_slider"], "99") == C.N_MAX and P.clean_value(spec["n_slider"], "-3") == C.N_MIN
    assert P.clean_value(spec["t_look_select"], "100") is None and P.clean_value(spec["t_look_select"], "64") == 64
    assert P.clean_value(spec["variant_radio"], "irgendwas") is None and P.clean_value(spec["variant_radio"], C.VARIANT_A) == C.VARIANT_A
    assert P.clean_value(spec["reuse_check"], "false") is False and P.clean_value(spec["reuse_check"], "true") is True
    assert P.clean_value(spec["runs_slider"], "999999") == C.RUNS_MAX
