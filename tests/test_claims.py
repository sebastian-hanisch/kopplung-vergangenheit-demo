"""Jede Zahl der README (Tabelle „Zahl → Test“ dort): vorgerechnete Größen aus `kpv_exact.json`, Läufe an den festen Zufalls-Seeds 7 und 8 als Band.

Läufe: ±5·10⁻⁴ beim TV (die Läufe sind mit SplitMix64 ganzzahlig und bitgleich, das Band fängt nur die Rundung der Gleitkommaauswertung), ±4 Standardfehler bei den Kosten.
Vorgerechnete Größen: relative Toleranz 10⁻³ gegen die README-Rundung."""

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import kpv_constants as C
import kpv_evaluation as EV
import kpv_exact as EX
import kpv_ring as RG
import kpv_texts as TX

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def cell(n, lam):
    return EV.frozen_cell(n, lam)


def test_the_assumption_table_is_identical_in_app_and_readme():
    assert TX.ANNAHMEN_MARKDOWN.strip() in README


def test_the_test_count_in_the_readme_is_current():
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                         timeout=300, stdin=subprocess.DEVNULL, env=env).stdout or ""
    m = re.search(r"(\d+) tests? collected", out)
    assert m, out[-300:]
    assert f"**Testzahl:** {m.group(1)} Tests" in README or f"* **Testzahl:** {m.group(1)} Tests" in README


def test_standard_case_numbers():
    c = cell(8, 2.0)
    assert c["t_mix"] == 53 and c["t_bar"] == 68
    assert c["e_tau"] == pytest.approx(93.0, abs=0.05) and c["e_tstar"] == pytest.approx(133.4, abs=0.05)
    ec = c["e_cost"]["1"]["2"]
    assert ec == pytest.approx(265.8, abs=0.05) and ec / c["t_mix"] == pytest.approx(5.02, abs=0.005)
    assert "E[Kosten] = 265,8 Schritte = 5,02·t_mix(1/4)" in README


def test_four_ring_numbers_of_the_hand_example():
    c = cell(4, 1.0)
    assert (c["t_mix"], c["t_bar"]) == (12, 16)
    assert c["e_tau"] == pytest.approx(135 / 7, rel=1e-9)
    assert c["e_tstar"] == pytest.approx(27.10, abs=0.005) and c["e_cost"]["1"]["2"] == pytest.approx(53.20, abs=0.005)
    p4 = dict((T, p) for T, p in c["tstar_dist"])[4]
    assert p4 == pytest.approx(1 / 64, rel=1e-12)
    assert c["tv_a"] == pytest.approx(0.1667, abs=5e-5) and c["tv_b"] == pytest.approx(0.0310, abs=5e-5)
    assert c["tv_c"]["t_mix"] == pytest.approx(0.2435, abs=5e-5)


def test_cost_ratio_over_all_rows():
    lo, hi, rows = EV.cost_ratio_range(1)
    assert rows == 28 and round(lo, 2) == 4.02 and round(hi, 2) == 5.16
    lo8, hi8, _ = EV.cost_ratio_range(8)
    assert round(lo8, 2) == 3.27 and round(hi8, 2) == 5.14
    # die Zeile mit dem Minimum ist der kleinste Ring bei λ = 0,5 (README, „Befunde und Korrekturen“)
    ratios = {k: c["e_cost"]["1"]["2"] / c["t_mix"] for k, c in EV.frozen()["ring"].items()}
    assert min(ratios, key=ratios.get) == "4|0.5"
    assert "zwischen 4,02 und 5,16" in README and "zwischen 3,27 und 5,14" in README
    assert "rund 4 bis 5 Mischzeiten" in README and all(3.9 < r < 5.2 for k, r in ratios.items())


def test_growth_of_the_rueckschau():
    g1 = {k: v / cell(8, 1.0)["e_tau"] for k, v in cell(8, 1.0)["e_cost"]["1"].items()}
    assert [round(g1[k], 2) for k in ("1.5", "2", "3", "4", "lin")] == [3.55, 2.84, 2.69, 2.87, 35.16]
    g2 = {k: v / cell(8, 2.0)["e_tau"] for k, v in cell(8, 2.0)["e_cost"]["1"].items()}
    assert [round(g2[k], 2) for k in ("1.5", "2", "3", "4", "lin")] == [3.61, 2.86, 2.71, 2.85, 65.39]
    assert min(g1, key=g1.get) == "3" and min(g2, key=g2.get) == "3"              # Faktor 3 ist hier der billigste der geprüften: Verdoppeln nahe dem besten, nicht der beste


def test_ordinary_chain():
    c = cell(8, 2.0)
    tv = EV.tv_top_curve(8, 2.0, [53, 266, 532])                                   # aus der Spektralzerlegung der App neu berechnet
    assert tv[0] == pytest.approx(0.248, abs=5e-4) and tv[1] == pytest.approx(4.8e-3, abs=5e-5) and tv[2] == pytest.approx(3.5e-5, abs=5e-7)
    assert tv == pytest.approx([c["tv_c"]["t_mix"], c["tv_c"]["e_cost"], c["tv_c"]["two_e_cost"]], rel=1e-9)
    e = [x["tv_c"]["e_cost"] for x in EV.frozen()["ring"].values()]
    assert round(min(e) * 1e4, 1) == 7.5 and round(max(e) * 1e2, 1) == 2.7


def test_cost_per_independent_sample():
    c = cell(8, 2.0)
    ec = c["e_cost"]["1"]["2"]
    assert c["tau_int_k"] == pytest.approx(13.4, abs=0.05) and ec / c["tau_int_k"] == pytest.approx(19.8, abs=0.05)
    assert c["tau_int_s"] == pytest.approx(106.9, abs=0.05) and ec / c["tau_int_s"] == pytest.approx(2.49, abs=0.005)
    ks = [x["e_cost"]["1"]["2"] / x["tau_int_k"] for x in EV.frozen()["ring"].values()]
    ss = [x["e_cost"]["1"]["2"] / x["tau_int_s"] for x in EV.frozen()["ring"].values()]
    assert (round(min(ks), 1), round(max(ks))) == (7.5, 416) and (round(min(ss), 2), round(max(ss), 2)) == (1.48, 3.66)
    assert min(ks) > 1 and min(ss) > 1                                              # in allen 28 Zeilen ist das Verfahren je unabhängige Probe teurer


def test_simulation_with_20000_runs():
    runs = 20000
    for (n, lam, tvs, band_expected) in ((8, 2.0, {7: 0.0214, 8: 0.0209}, 0.0274), (6, 2.0, {7: 0.0098, 8: 0.0106}, 0.0205), (4, 1.0, {7: 0.0046, 8: 0.0057}, 0.0163)):
        s = EV.ring(n, lam)
        band = EV.noise_band(s.pi, runs)[0]
        assert band == pytest.approx(band_expected, abs=5e-5)
        for seed, tv_expected in tvs.items():
            sim = EV.simulate(n, lam, runs, seed)
            assert sim["valid"] == runs
            assert sim["tv_pi"] == pytest.approx(tv_expected, abs=5e-4) and sim["tv_pi"] <= band
    exact = cell(8, 2.0)["e_cost"]["1"]["2"]
    for seed, mean in ((7, 265.3), (8, 266.0)):
        sim = EV.simulate(8, 2.0, runs, seed)
        assert sim["mean_cost"] == pytest.approx(mean, abs=0.06) and sim["se_cost"] == pytest.approx(1.3, abs=0.05)
        assert abs(sim["mean_cost"] - exact) <= 4 * sim["se_cost"]


def test_false_variants():
    c = cell(8, 2.0)
    assert round(c["tv_a"], 4) == 0.0998 and round(c["tv_b"], 4) == 0.0097
    assert c["visible_r"] == {"a": 3000, "b": None}
    assert cell(6, 2.0)["visible_r"]["b"] == 100000
    ring = EV.frozen()["ring"]
    ta, tb = [x["tv_a"] for x in ring.values()], [x["tv_b"] for x in ring.values()]
    assert (round(min(ta), 3), round(max(ta), 3)) == (0.017, 0.223) and (round(min(tb), 4), round(max(tb), 3)) == (0.0005, 0.060)
    assert sum(x["visible_r"]["b"] is None for x in ring.values()) == 16 and len(ring) == 28
    s = EV.ring(8, 2.0)
    band = EV.noise_band(s.pi, 20000)[0]
    for seed, ta_, tb_ in ((7, 0.0955, 0.0217), (8, 0.1009, 0.0207)):
        a = EV.simulate(8, 2.0, 20000, seed, C.VARIANT_A)
        b = EV.simulate(8, 2.0, 20000, seed, C.VARIANT_B)
        assert a["tv_pi"] == pytest.approx(ta_, abs=5e-4) and a["tv_pi"] > band
        assert b["tv_pi"] == pytest.approx(tb_, abs=5e-4) and b["tv_pi"] <= band          # (b) ist in 20 000 Läufen nicht nachweisbar


def test_metropolis_numbers():
    assert RG.order_violations(RG.hard_core_ring(4, 2.0, "metro")) == (12, 26)
    assert RG.order_violations(RG.hard_core_ring(8, 2.0, "metro")) == (560, 650)
    fz = EV.frozen()["abbildung"]
    assert round(fz["metro|4|2"]["tv"] * 1e3, 1) == 1.8 and round(fz["metro|4|3"]["tv"] * 1e3, 1) == 1.5
    assert fz["heat|4|1"]["tv"] < 1e-15 and fz["heat|4|2"]["tv"] < 1e-15 and fz["heat|4|1"]["missing"] < 3e-16 and fz["heat|4|2"]["missing"] < 3e-16
    for n in (4, 6, 8, 10, 12):
        assert fz[f"metro|{n}|1"] == {"never": True}
    s = EV.ring(4, 2.0)
    for seed, tv_expected in ((7, 0.0220), (8, 0.0087)):
        m = EV.simulate(4, 2.0, 5000, seed, C.VARIANT_RIGHT, "metro", 1, 2.0, 1 << 13)
        assert m["tv_pi"] == pytest.approx(tv_expected, abs=5e-4)
        assert m["tv_pi"] <= EV.noise_band(s.pi, 5000)[0] == pytest.approx(0.0286, abs=5e-5)     # in 5 000 Läufen nicht nachweisbar


def test_torus_and_lucas_numbers():
    rows = [m for m in range(1 << 8) if m & (((m << 1) | (m >> 7)) & 255) == 0]
    assert len(rows) == 47
    T = [[1 if a & b == 0 else 0 for b in rows] for a in rows]
    cur = [[int(i == j) for j in range(47)] for i in range(47)]
    for _ in range(8):
        cur = [[sum(cur[i][k] * T[k][j] for k in range(47)) for j in range(47)] for i in range(47)]
    assert sum(cur[i][i] for i in range(47)) == 213256442503                       # Spur von T^8: 8×8-Torus, Ganzzahl
    assert "213 256 442 503" in README and "47 Belegungen" in README


def test_the_textbook_numbers_of_the_readme():
    ex = EX.lehrbuch_exact()
    assert (str(ex["d"][1]), str(ex["d"][2]), str(ex["d"][3])) == ("1/3", "1/6", "1/12")
    assert [round(float(x), 4) for x in ex["fresh"]] == [0.4272, 0.1457, 0.4272]
    assert round(EX.tv([float(x) for x in ex["fresh"]], [1 / 3] * 3), 4) == 0.1877
    assert round(EX.tv([float(x) for x in ex["first"]], [1 / 3] * 3), 4) == 0.3333


def test_the_bounds_row_of_the_readme():
    rows = [c for c in EV.frozen()["ring"].values() if c["t_bar"]]
    ratios = [2 * c["t_bar"] * (1 + np.log(c["n"])) / c["e_tau"] for c in rows]
    assert len(rows) == 23 and (round(min(ratios), 1), round(max(ratios), 1)) == (3.9, 5.5)


def test_every_preset_reports_what_it_names():
    """Kein Preset ohne Wirkung meldet eine Wirkung: je Preset die erwartete Verdikt-Zeile an den Einstellungen des Presets."""
    for name, p in C.PRESETS.items():
        n, lam = p["n"], p["lam"]
        runs, _ = EV.effective_runs(n, lam, p["runs"])
        cell_ = EV.frozen_cell(n, lam)
        right = EV.simulate(n, lam, runs, p["seed"])
        band_right = EV.noise_band(EV.ring(n, lam).pi, right["valid"])[0]
        kind, text = EV.verdict_output(n, lam, right["valid"], right["tv_pi"], band_right, cell_, None)
        assert kind == "success" and "nicht zu unterscheiden" in text, name         # die richtige Variante ist in jedem Preset von π nicht zu unterscheiden
        if p["variant"] == C.VARIANT_A:
            a = EV.simulate(n, lam, runs, p["seed"], C.VARIANT_A)
            kind, text = EV.verdict_variant(p["variant"], n, lam, a["valid"], a["tv_pi"], EV.noise_band(EV.ring(n, lam).pi, a["valid"])[0], cell_["tv_a"], cell_["visible_r"]["a"])
            assert "**über** der Rauschgrenze" in text and "sichtbar ab R = 3 000" in text, name
        if p["variant"] == C.VARIANT_B:
            b = EV.simulate(n, lam, runs, p["seed"], C.VARIANT_B)
            kind, text = EV.verdict_variant(p["variant"], n, lam, b["valid"], b["tv_pi"], EV.noise_band(EV.ring(n, lam).pi, b["valid"])[0], cell_["tv_b"], cell_["visible_r"]["b"])
            assert "**nicht** über der Rauschgrenze" in text and "nicht nachweisbar" in text, name
        if "Metropolis" in name:
            m = EV.simulate(n, lam, runs, p["seed"], C.VARIANT_RIGHT, "metro", 1, 2.0, 1 << 13)
            ex = EV.frozen_maps("metro", n, lam)["tv"]
            kind, text = EV.verdict_metro(n, lam, m["valid"], right["tv_pi"], m["tv_pi"], band_right, RG.order_violations(EV.ring(n, lam)), RG.order_violations(EV.ring(n, lam, "metro")), ex, True)
            assert "1,8·10⁻³" in text and "nicht nachweisbar" in text and "12 Verletzungen" in text, name


def test_every_test_named_in_the_readme_exists():
    names = re.findall(r"`(test_[a-z_0-9]+\.py)::(test_[a-z_0-9]+)`", README)
    assert len(names) >= 10
    for f, fn in names:
        assert re.search(rf"^def {fn}\(", (ROOT / "tests" / f).read_text(encoding="utf-8"), re.M), (f, fn)


def test_preset_help_numbers_are_the_precomputed_ones():
    assert round(cell(8, 10.0)["e_cost"]["1"]["2"]) == 2066 and "2 066" in C.PRESET_HELP["Zähe Kette (n = 8, λ = 10)"]
    assert len(RG.hard_core_ring(8, 2.0).masks) == 47 and "47 Belegungen" in C.PRESET_HELP["Standardfall (n = 8, λ = 2)"]
