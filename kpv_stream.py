"""Zeitindizierte Zufallszahlen aus SplitMix64 (`kpv_rng.py`, Kopie der geprüften Vorlage).

Das Ziehen aus der Vergangenheit braucht Zufallszahlen, die an die **Zeit** gebunden sind und nicht an die Reihenfolge der Abfragen: die Zahl für die
Zeit −j muss in jeder Runde dieselbe sein. SplitMix64 ist ein Zähler: die k-te Ausgabe (k = 1, 2, ...) der Folge mit dem Zufalls-Seed s ist
`mix(s + k·GAMMA)`. Das lässt sich ohne Zustand für jedes k direkt berechnen, skalar und (mit numpy-uint64, Überlauf ist dort definiert) für viele Läufe zugleich.

Belegung: zur Zeit j (j = 1, 2, ...) gehören die Ausgaben 2j − 1 (Platz: Rest der Division durch die Zahl der Plätze) und 2j (Münze: die oberen 53 Bit
als Zahl in [0, 1), „Kopf“, wenn sie unter p liegt). Der Lauf i eines Zufalls-Seeds s hat den Seed `derive_seed(s, i)`, die Runde r eines Laufs für die
abgewandelte Variante mit frischen Zufallszahlen `derive_seed(Lauf-Seed, r)`. Python-`hash()` kommt nirgends vor."""

import numpy as np

from kpv_rng import MASK

GAMMA = 0x9E3779B97F4A7C15
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB
TWO53 = float(1 << 53)

_U = np.uint64


def mix(z: int) -> int:
    z &= MASK
    z = ((z ^ (z >> 30)) * C1) & MASK
    z = ((z ^ (z >> 27)) * C2) & MASK
    return z ^ (z >> 31)


def u64(seed: int, k: int) -> int:
    """k-te Ausgabe (k >= 1) von SplitMix64(seed): `SplitMix64(seed)` ruft k-mal `next_u64()` und liefert dasselbe."""
    return mix((seed + k * GAMMA) & MASK)


def derive_seed(seed: int, index: int) -> int:
    """Seed des Teilstroms `index` (>= 0) des Zufalls-Seeds `seed`."""
    return u64(mix(seed & MASK), index + 1)


def code_at(seed: int, j: int, n_sites: int, p: float) -> int:
    """Zufallsausgang zur Zeit j (>= 1): 2·Platz + Münze (Münze 1 = Kopf, Wkt. p)."""
    site = u64(seed, 2 * j - 1) % n_sites
    heads = (u64(seed, 2 * j) >> 11) / TWO53 < p
    return 2 * site + int(heads)


# --- numpy-Fassung (viele Läufe zugleich) ---------------------------------------------------------------------------------------------------

def mix_np(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z ^ (z >> _U(30))
        z = z * _U(C1)
        z = z ^ (z >> _U(27))
        z = z * _U(C2)
        return z ^ (z >> _U(31))


def derive_seeds_np(seed: int, count: int) -> np.ndarray:
    """`derive_seed(seed, i)` für i = 0 .. count−1."""
    idx = (np.arange(count, dtype=np.uint64) + _U(1)) * _U(GAMMA)
    return mix_np(_U(mix(seed & MASK)) + idx)


def derive_seeds_of(seeds: np.ndarray, index: int) -> np.ndarray:
    """`derive_seed(s, index)` für jedes s in `seeds` (uint64)."""
    with np.errstate(over="ignore"):
        return mix_np(mix_np(seeds) + _U(((index + 1) * GAMMA) & MASK))


def codes_np(seeds: np.ndarray, js: np.ndarray, n_sites: int, p: float) -> np.ndarray:
    """`code_at(seeds[a], js[t], n_sites, p)` als Feld der Form (len(js), len(seeds)); `seeds` uint64, `js` ganze Zahlen >= 1."""
    k = js.astype(np.uint64)
    k1 = (_U(2) * k - _U(1))[:, None]
    k2 = (_U(2) * k)[:, None]
    with np.errstate(over="ignore"):
        u1 = mix_np(seeds[None, :] + k1 * _U(GAMMA))
        u2 = mix_np(seeds[None, :] + k2 * _U(GAMMA))
    site = (u1 % _U(n_sites)).astype(np.int64)
    heads = ((u2 >> _U(11)).astype(np.float64) / TWO53) < p
    return 2 * site + heads.astype(np.int64)


def uniform_np(seed: int, count: int) -> np.ndarray:
    """`count` Zahlen in [0, 1) (53 Bit) aus der Folge SplitMix64(seed), wie `SplitMix64.random()`."""
    k = np.arange(1, count + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        u = mix_np(_U(seed & MASK) + k * _U(GAMMA))
    return (u >> _U(11)).astype(np.float64) / TWO53
