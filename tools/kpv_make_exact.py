"""Rechnet die exakten Größen der Demo vor und friert sie in `kpv_exact.json` ein (Paarkette, Spektralzerlegung, Abbildungskette).

    python tools/kpv_make_exact.py              alles neu rechnen und schreiben (Raster unten; mehrere Minuten, ohne Metropolis)
    python tools/kpv_make_exact.py --lang       zusätzlich die Abbildungskette n = 4 für Heat-bath und Metropolis (mehrere Minuten)
    python tools/kpv_make_exact.py --check      Zellen mit n <= 6 und (8, 2) neu rechnen und mit der Datei vergleichen (relativ 1e-9, ganze Zahlen genau)
    python tools/kpv_make_exact.py --check --maps   dazu die Abbildungskette n = 4 (Heat-bath, λ = 1 und 2)
    python tools/kpv_make_exact.py --check --lang   dazu auch die Metropolis-Abbildungskette (λ = 2 und 3)

Vorgerechnet heißt in App und README: Zahlen aus dieser Datei, nicht live gerechnet. Die Datei hängt an Python 3.14, numpy, scipy unter Windows (Fließkommaverteilungen
sind Bänder, Ganzzahlen und Brüche plattformfest); der Test `tests/test_frozen.py` vergleicht die kleinen Zellen mit der Neurechnung."""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import kpv_evaluation as EV  # noqa: E402
import kpv_exact as EX  # noqa: E402
from kpv_ring import hard_core_ring  # noqa: E402

OUT = ROOT / "kpv_exact.json"
GRID = {4: (0.5, 1.0, 2.0, 5.0, 10.0, 20.0), 6: (0.5, 1.0, 2.0, 5.0, 10.0, 20.0), 8: (0.5, 1.0, 2.0, 5.0, 10.0, 20.0), 10: (0.5, 1.0, 2.0, 5.0, 10.0), 12: (0.5, 1.0, 2.0, 5.0, 10.0)}
NEVER_N = (4, 6, 8, 10, 12)       # Ringgrößen, für die „Metropolis mit λ = 1 trifft sich nie“ aufgezählt ist
MAPS = (("heat", 4, 1.0), ("heat", 4, 2.0), ("metro", 4, 2.0), ("metro", 4, 3.0))
CHECK_CELLS = [(4, lam) for lam in GRID[4]] + [(6, lam) for lam in GRID[6]] + [(8, 2.0)]


def cell(n: int, lam: float, with_visible: bool) -> dict:
    c = EX.analyse_cell(n, lam)
    if with_visible:
        system = hard_core_ring(n, lam)
        c["visible_r"] = {"a": EV.visible_from(system.pi, c["tv_a"]), "b": EV.visible_from(system.pi, c["tv_b"])}
    return c


def maps_entry(kind: str, n: int, lam: float) -> dict:
    system = hard_core_ring(n, lam, kind)
    if not EX.can_meet(system):
        return {"never": True}
    r = EX.maps_output(system)
    if r["out"] is None:
        return {"never": False, "not_finished": True, "missing": r["missing"]}
    tdist = r["tdist"]
    return {"never": False, "tv": EX.tv(r["out"], system.pi), "missing": r["missing"], "e_tstar": sum(T * p for T, p in tdist.items()),
            "e_cost": sum((2 * T - 1) * p for T, p in tdist.items()), "tstar_dist": [[int(T), float(p)] for T, p in tdist.items()]}


def write(data: dict) -> None:
    lines = ["{", f'"meta":{json.dumps(data["meta"], ensure_ascii=False)},', '"ring":{']
    items = list(data["ring"].items())
    for i, (k, v) in enumerate(items):
        lines.append(f'{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(",", ":"))}' + ("," if i < len(items) - 1 else ""))
    lines += ["},", '"abbildung":{']
    items = list(data["abbildung"].items())
    for i, (k, v) in enumerate(items):
        lines.append(f'{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(",", ":"))}' + ("," if i < len(items) - 1 else ""))
    lines += ["}", "}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(a, b, path="") -> list[str]:
    """Unterschiede zwischen frisch gerechnetem `a` und gespeichertem `b`: Ganzzahlen genau, Fließkommazahlen relativ 1e-9 (absolut 1e-12 für Werte nahe 0)."""
    bad = []
    if isinstance(b, dict):
        for k in b:
            if k not in a:
                bad.append(f"{path}/{k}: fehlt")
            else:
                bad += compare(a[k], b[k], f"{path}/{k}")
    elif isinstance(b, list):
        if len(a) != len(b):
            bad.append(f"{path}: Länge {len(a)} gegen {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                bad += compare(x, y, f"{path}[{i}]")
    elif isinstance(b, bool) or b is None or isinstance(b, str):
        if a != b:
            bad.append(f"{path}: {a} gegen {b}")
    elif isinstance(b, int) and isinstance(a, int):
        if a != b:
            bad.append(f"{path}: {a} gegen {b}")
    else:
        if abs(a - b) > 1e-9 * max(abs(b), 1e-3) and abs(a - b) > 1e-12:
            bad.append(f"{path}: {a} gegen {b}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lang", action="store_true")
    ap.add_argument("--maps", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    if args.check:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        bad = []
        for n, lam in CHECK_CELLS:
            c = EX.analyse_cell(n, lam)
            stored = {k: v for k, v in data["ring"][f"{n}|{lam:g}"].items() if k != "visible_r"}
            bad += compare(c, stored, f"ring/{n}|{lam:g}")
        todo = [m for m in MAPS if m[0] == "heat"] if args.maps else []
        if args.lang:
            todo = list(MAPS)
        for kind, n, lam in todo:
            e = maps_entry(kind, n, lam)
            bad += compare(e, data["abbildung"][f"{kind}|{n}|{lam:g}"], f"abbildung/{kind}|{n}|{lam:g}")
        print(f"Prüfung: {len(CHECK_CELLS)} Zellen und {len(todo)} Abbildungsketten, {len(bad)} Abweichungen, {time.time() - t_start:.0f} s")
        for b in bad:
            print("  ", b)
        return 1 if bad else 0
    data = {"meta": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.system(),
                     "hinweis": "Heat-bath auf dem Hard-Core-Ring, gerades n; Zahlen siehe tools/kpv_make_exact.py"},
            "ring": {}, "abbildung": {}}
    if OUT.exists():
        old = json.loads(OUT.read_text(encoding="utf-8"))
        data["abbildung"] = old.get("abbildung", {})
    for n, lams in GRID.items():
        for lam in lams:
            t = time.time()
            data["ring"][f"{n}|{lam:g}"] = cell(n, lam, with_visible=True)
            print(f"n = {n}, λ = {lam:g}: {time.time() - t:.1f} s", flush=True)
            write(data)
    for kind, n, lam in MAPS:
        if kind == "metro" and not args.lang and f"{kind}|{n}|{lam:g}" in data["abbildung"]:
            continue
        if kind == "metro" and not args.lang:
            continue
        t = time.time()
        data["abbildung"][f"{kind}|{n}|{lam:g}"] = maps_entry(kind, n, lam)
        print(f"Abbildungskette {kind} n = {n}, λ = {lam:g}: {time.time() - t:.0f} s", flush=True)
        write(data)
    # Metropolis mit λ = 1: trifft sich nie; hier nur festgestellt (alle erreichbaren Paare aufgezählt), nicht bewiesen
    for n in NEVER_N:
        data["abbildung"][f"metro|{n}|1"] = {"never": not EX.can_meet(hard_core_ring(n, 1.0, "metro"))}
    write(data)
    print(f"fertig: {OUT} ({time.time() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
