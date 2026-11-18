"""Vorgerechnete Zahlen (`kpv_exact.json`): die kleinen Zellen stimmen mit der Neurechnung überein, die Datei ist vollständig und in sich stimmig.

Die großen Zellen (n = 10, 12, λ = 20) und die Abbildungsketten rechnet `python tools/kpv_make_exact.py --check [--maps] [--lang]` nach (Minuten, nicht Teil der Suite)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

import kpv_evaluation as EV
import kpv_exact as EX

ROOT = Path(__file__).resolve().parent.parent


def _tool():
    spec = importlib.util.spec_from_file_location("kpv_make_exact", ROOT / "tools" / "kpv_make_exact.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kpv_make_exact"] = mod
    spec.loader.exec_module(mod)
    return mod


CHECK = [(4, 0.5), (4, 1.0), (4, 2.0), (6, 0.5), (6, 1.0), (8, 0.5), (8, 2.0)]


@pytest.mark.parametrize("n,lam", CHECK)
def test_small_cells_equal_recomputation(n, lam):
    tool = _tool()
    stored = {k: v for k, v in EV.frozen_cell(n, lam).items() if k != "visible_r"}
    assert tool.compare(EX.analyse_cell(n, lam), stored, f"{n}|{lam:g}") == []


def test_grid_is_complete_and_the_selectable_values_are_covered():
    ring = EV.frozen()["ring"]
    tool = _tool()
    for n, lams in tool.GRID.items():
        for lam in lams:
            assert f"{n}|{lam:g}" in ring, (n, lam)
    import kpv_constants as C
    for n in range(C.N_MIN, C.N_MAX + 1, C.N_STEP):
        for lam in C.LAM_OPTIONS:
            assert EV.frozen_cell(n, lam) is not None, (n, lam)


def test_every_cell_is_consistent_in_itself():
    for key, c in EV.frozen()["ring"].items():
        assert c["n"] >= 4 and key == f"{c['n']}|{c['lam']:g}"
        assert sum(max(p, 0.0) for _, p in c["tstar_dist"]) == pytest.approx(1.0, abs=1e-9)
        assert sum(c["dist_a"]) == pytest.approx(1.0, abs=1e-9) and sum(c["dist_b"]) == pytest.approx(1.0, abs=1e-9)
        assert len(c["dist_a"]) == c["N"] == len(c["dist_b"])
        ec = c["e_cost"]["1"]["2"]
        assert ec == pytest.approx(sum(max(p, 0.0) * (2 * T - 1) for T, p in c["tstar_dist"]), rel=1e-9)
        assert c["e_tau"] <= c["e_tstar"] <= 2 * c["e_tau"]                    # E[τ] liegt zwischen E[T*]/2 und E[T*]
        assert min(c["e_cost"]["1"].values()) >= c["e_tau"]                    # jede Wachstumsregel kostet mindestens E[τ]
        assert c["tv_c"]["t_mix"] <= 0.25 + 1e-12                              # Definition von t_mix(1/4)
        assert c["tv_c"]["t_mix"] > c["tv_c"]["e_cost"] > c["tv_c"]["two_e_cost"]
        assert c["tv_a"] > 1e-3 and c["tv_b"] > 1e-4
        assert c["visible_r"].keys() == {"a", "b"}


def test_the_json_is_valid_and_carries_its_provenance():
    data = json.loads((ROOT / "kpv_exact.json").read_text(encoding="utf-8"))
    assert data["meta"]["platform"] and data["meta"]["python"] and data["meta"]["numpy"] and data["meta"]["scipy"]
    assert set(data["abbildung"]) >= {"heat|4|1", "heat|4|2", "metro|4|2", "metro|4|3", "metro|4|1"}


def test_visible_r_of_one_cell_is_reproduced_with_the_same_noise_definition():
    """Das kleinste R der Stufen, bei dem die Rauschgrenze (Mittel + 4 Standardabweichungen, 200 Wiederholungen) unter dem exakten Abstand liegt."""
    c = EV.frozen_cell(4, 1.0)
    s = EV.ring(4, 1.0)
    assert EV.visible_from(s.pi, c["tv_a"]) == c["visible_r"]["a"]


def test_the_comparison_of_the_tool_finds_differences():
    tool = _tool()
    base = {"a": 1, "b": [1.0, 2.0], "c": {"d": "x", "e": None, "f": True}}
    assert tool.compare(base, base) == []
    assert tool.compare({"a": 2, "b": [1.0, 2.0], "c": base["c"]}, base) != []                      # Ganzzahl genau
    assert tool.compare({"a": 1, "b": [1.0, 2.0 * (1 + 1e-7)], "c": base["c"]}, base) != []          # relativ 1e-9
    assert tool.compare({"a": 1, "b": [1.0, 2.0 * (1 + 1e-12)], "c": base["c"]}, base) == []
    assert tool.compare({"a": 1, "b": [1.0], "c": base["c"]}, base) != []                            # Länge
    assert tool.compare({"a": 1, "b": [1.0, 2.0], "c": {"d": "y", "e": None, "f": True}}, base) != []
