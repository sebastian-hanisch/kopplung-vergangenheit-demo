"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

import kpv_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_choice_widget_at_its_first_and_last_option_does_not_raise():
    """Auswahlregler (Rückschau, Wachstum, T₀, Variante, λ) an beiden Enden ihrer Optionen, dazu das Häkchen und die Zahleneingabe."""
    choices = {
        "lam_select": ("select_slider", C.LAM_OPTIONS), "t_look_select": ("select_slider", C.T_LOOK_OPTIONS), "growth_radio": ("radio", C.GROWTH_OPTIONS),
        "t0_radio": ("radio", C.T0_OPTIONS), "variant_radio": ("radio", C.VARIANTS),
    }
    probe = _fresh_app()
    keys = {w.key for w in probe.select_slider} | {w.key for w in probe.radio}
    assert keys == set(choices)
    for key, (kind, options) in choices.items():
        for option in (options[0], options[-1]):
            at = _fresh_app()
            getattr(at, kind)(key=key).set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (key, option, [str(e) for e in at.exception])
    at = _fresh_app()
    at.checkbox(key="reuse_check").uncheck().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    at = _fresh_app()
    at.number_input(key="seed_input").set_value(0).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])
