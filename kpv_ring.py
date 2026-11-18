"""Die Modelle: Hard-Core-Ring (ausgedacht) und Lehrbuch-Kette auf {0, 1, 2}, jeweils mit ihrer **Aktualisierungsfunktion**.

Ausgedachtes Modell, keine Betriebsaussage: n Stellplätze im Kreis, keine zwei benachbarten belegt, Gewicht λ^|x| (|x| = Zahl der belegten Plätze).
Eine Aktualisierungsfunktion φ(x; Zufallsausgang) macht aus dem Zustand und den Zufallszahlen den nächsten Zustand; **dieselben** Zufallszahlen auf
verschiedene Zustände angewandt ergeben die gekoppelten Ketten. Ein Zufallsausgang ist ein Paar (Platz v, Münze h) und wird als Zahl `2·v + h` geführt;
`System.PHI[code, x]` ist der Zustandsindex nach der Aktualisierung (Zustände sind Indizes in der sortierten Liste der Belegungen).

* Heat-bath (im Sinne von Gibbs-Sampler, nicht Gibbs-Maß): Münze Kopf (Wkt. λ/(1+λ)): Platz v belegen, wenn beide Nachbarn leer sind, sonst leer; Zahl: leer.
* Metropolis-Standardfunktion (gleicher Platz, gleiche Zahl u für alle Zustände): Vorschlag „umschalten“, angenommen mit min(1, π(y)/π(x)); die Zahl u
  wird zu einer Münze mit der Wkt. c = min(1, λ, 1/λ): Kopf = umschalten (belegen oder leeren), Zahl = nur der Schritt mit der größeren Annahmewkt. (für λ >= 1:
  nur belegen, für λ < 1: nur leeren). Das ist die Funktion aus der früheren Messung; sie erhält die unten definierte Ordnung **nicht**.
* Ordnung (nur gerades n; Levin/Peres/Wilmer, Beispiel 22.10, nach dem Quellenbericht): x <= y, wenn die belegten geraden Plätze von x in denen von y
  liegen und die belegten ungeraden Plätze von y in denen von x. Größtes Element „oben“: alle geraden Plätze belegt; kleinstes „unten“: alle ungeraden.
  Rangfunktion h(x) = |gerade| + (n/2 − |ungerade|), Werte 0 bis n.

Eigener Code dieser Demo (nichts aus anderen Demos importiert); die Rechnung ist in `kpv_exact.py` gegen eine zweite Matrixdarstellung geprüft."""

from dataclasses import dataclass, field

import numpy as np

N_RING_MIN = 4


@dataclass(frozen=True, eq=False)
class System:
    name: str
    kind: str                 # "heat", "metro" oder "lehrbuch"
    n_sites: int              # Zahl der Plätze, die eine Aktualisierung wählen kann
    PHI: np.ndarray           # (2·n_sites, N): Zustandsindex nach dem Zufallsausgang `code`
    p: float                  # Wkt. der Münze „Kopf“ (Ausgang h = 1)
    top: int                  # Index des oberen Extremzustands
    bot: int                  # Index des unteren Extremzustands
    pi: np.ndarray            # stationäre Verteilung (exakt aus der Aufzählung)
    labels: tuple             # Beschriftung der Zustände
    masks: tuple = ()         # Belegungen als Bitmasken (Ring), sonst leer
    n: int = 0
    lam: float = 0.0
    h: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # Rangfunktion

    @property
    def N(self) -> int:
        return self.PHI.shape[1]

    def outcome_probs(self) -> np.ndarray:
        """Wahrscheinlichkeit je Zufallsausgang `code` (Platz gleichverteilt, Münze mit p)."""
        pr = np.empty(2 * self.n_sites)
        pr[0::2] = (1.0 - self.p) / self.n_sites
        pr[1::2] = self.p / self.n_sites
        return pr


def independent_sets(n: int) -> list[int]:
    """Belegungen des Rings als Bitmasken, aufsteigend; keine zwei benachbarten (auch Platz n−1 und 0) belegt."""
    full = (1 << n) - 1
    return [m for m in range(1 << n) if m & (((m << 1) | (m >> (n - 1))) & full) == 0]


def label_of(mask: int, n: int) -> str:
    return "".join("█" if (mask >> v) & 1 else "·" for v in range(n))


def hard_core_ring(n: int, lam: float, kind: str = "heat") -> System:
    """Hard-Core-Ring mit n >= 4 Plätzen; `kind` "heat" oder "metro". Für die Ordnung (Extremzustände) ist gerades n nötig."""
    if n < N_RING_MIN:
        raise ValueError("Der Ring braucht mindestens 4 Plätze.")
    if lam <= 0:
        raise ValueError("λ muss positiv sein.")
    if kind not in ("heat", "metro"):
        raise ValueError("kind: 'heat' oder 'metro'")
    S = np.array(independent_sets(n), dtype=np.int64)
    N = len(S)
    nb = [(1 << ((v + 1) % n)) | (1 << ((v - 1) % n)) for v in range(n)]
    PHI = np.empty((2 * n, N), dtype=np.int64)
    for v in range(n):
        bit = 1 << v
        occ = (S & bit) != 0
        free = (S & nb[v]) == 0
        addable = (~occ) & free
        if kind == "heat":
            y0 = S & ~bit                                              # Münze Zahl: leer
            y1 = np.where(free, S | bit, S & ~bit)                     # Münze Kopf: belegen, wenn frei, sonst leer
        else:
            y1 = np.where(occ, S & ~bit, np.where(addable, S | bit, S))    # umschalten
            y0 = np.where(occ, S & ~bit, S) if lam < 1 else np.where(addable, S | bit, S)
        PHI[2 * v] = np.searchsorted(S, y0)
        PHI[2 * v + 1] = np.searchsorted(S, y1)
    if kind == "heat":
        p = lam / (1.0 + lam)
    else:
        p = min(1.0, lam, 1.0 / lam)
    k = np.array([bin(int(m)).count("1") for m in S])
    w = np.exp(k * np.log(lam) - (k * np.log(lam)).max())
    pi = w / w.sum()
    even = sum(1 << v for v in range(0, n, 2))
    odd = sum(1 << v for v in range(1, n, 2))
    top = int(np.searchsorted(S, even)) if n % 2 == 0 else -1
    bot = int(np.searchsorted(S, odd)) if n % 2 == 0 else -1
    if n % 2 == 0:
        e = np.array([bin(int(m) & even).count("1") for m in S])
        o = np.array([bin(int(m) & odd).count("1") for m in S])
        hr = e + (n // 2 - o)
    else:
        hr = np.zeros(0, dtype=np.int64)
    return System(
        name=f"Hard-Core-Ring n = {n}, λ = {lam:g}", kind=kind, n_sites=n, PHI=PHI, p=p, top=top, bot=bot, pi=pi,
        labels=tuple(label_of(int(m), n) for m in S), masks=tuple(int(m) for m in S), n=n, lam=float(lam), h=hr,
    )


def lehrbuch() -> System:
    """Lehrbuch-Kette auf {0, 1, 2} (Levin/Peres/Wilmer, Bemerkung 25.1; Propp/Wilson 1996, S. 5 f., nach dem Quellenbericht): Kopf: min(x+1, 2), Zahl: max(x−1, 0)."""
    PHI = np.array([[0, 0, 1], [1, 2, 2]], dtype=np.int64)        # Zeile 0: Zahl, Zeile 1: Kopf
    return System(
        name="Lehrbuch-Kette {0, 1, 2}", kind="lehrbuch", n_sites=1, PHI=PHI, p=0.5, top=2, bot=0, pi=np.full(3, 1.0 / 3.0),
        labels=("0", "1", "2"), n=0, lam=1.0, h=np.array([0, 1, 2]),
    )


def leq_matrix(sys: System) -> np.ndarray:
    """Ordnung des Rings: A[i, j] = True, wenn Zustand i <= Zustand j (gerade Plätze von i in j, ungerade von j in i)."""
    S = np.array(sys.masks, dtype=np.int64)
    n = sys.n
    even = sum(1 << v for v in range(0, n, 2))
    odd = sum(1 << v for v in range(1, n, 2))
    e, o = S & even, S & odd
    return ((e[:, None] & ~e[None, :]) == 0) & ((o[None, :] & ~o[:, None]) == 0)


def order_violations(sys: System) -> tuple[int, int]:
    """(Zahl der Verletzungen, Zahl der Paare x <= y): Summe über alle Zufallsausgänge; Verletzung heißt φ(x) nicht <= φ(y). Ohne Ausgänge der Wkt. 0 gezählt."""
    A = leq_matrix(sys)
    ix, iy = np.where(A)
    bad = 0
    for code in range(sys.PHI.shape[0]):
        if sys.outcome_probs()[code] <= 0:
            continue
        phi = sys.PHI[code]
        bad += int((~A[phi[ix], phi[iy]]).sum())
    return bad, len(ix)
