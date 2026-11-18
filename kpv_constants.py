"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

N_MIN, N_MAX, N_STEP, DEFAULT_N = 4, 12, 2, 8                  # Ring mit gerader Platzzahl (die Ordnung braucht gerades n)
LAM_OPTIONS = (0.5, 1.0, 2.0, 5.0, 10.0)                       # λ aus dem Raster, für das die exakten Größen vorgerechnet sind
DEFAULT_LAM = 2.0
RUNS_MIN, RUNS_MAX, RUNS_STEP, DEFAULT_RUNS = 100, 5000, 100, 2000
SEED_MAX, DEFAULT_SEED = 999999, 7
T_LOOK_OPTIONS = tuple(1 << k for k in range(0, 11))           # Rückschau zum Anschauen (1, 2, 4, ..., 1024)
DEFAULT_T_LOOK = 128
GROWTH_OPTIONS = ("×1,5", "×2", "×3", "×4", "+1")
GROWTH_VALUE = {"×1,5": 1.5, "×2": 2.0, "×3": 3.0, "×4": 4.0, "+1": "lin"}
GROWTH_KEY = {"×1,5": "1.5", "×2": "2", "×3": "3", "×4": "4", "+1": "lin"}
DEFAULT_GROWTH = "×2"
T0_OPTIONS = (1, 8)
DEFAULT_T0 = 1

VARIANT_RIGHT = "Richtig: Rückschau, Zufallszahlen wiederverwendet"
VARIANT_A = "(a) vorwärts, beim ersten Treffen anhalten"
VARIANT_B = "(b) Rückschau, aber neue Zufallszahlen je Runde"
VARIANTS = (VARIANT_RIGHT, VARIANT_A, VARIANT_B)

# Rechenbudget der Live-Simulation: höchstens so viele „Läufe mal erwartete Schritte“ (Heat-bath: exakt vorgerechnet), sonst weniger Läufe
RUN_STEP_BUDGET = 1_200_000
RUNS_MIN_FLOOR = 50
NOISE_REPS = 300                                               # Wiederholungen für die Rauschgrenze (Mittel + 4 Standardabweichungen)
NOISE_SEED = 20261118
SIM_SEED_METRO = 31                                            # Teilstrom für die Metropolis-Läufe (getrennt von den Heat-bath-Läufen)

COLOR_PI = "#2F6B65"
COLOR_SIM = "rgba(76,120,168,0.75)"
COLOR_BAD = "#c44e52"
COLOR_TOP = "#d98c2b"
COLOR_BOT = "#4c78a8"
COLOR_LINE = "#4c78a8"

PRESETS = {
    "Standardfall (n = 8, λ = 2)": {"n": DEFAULT_N, "lam": DEFAULT_LAM, "seed": DEFAULT_SEED, "runs": DEFAULT_RUNS, "variant": VARIANT_RIGHT, "t_look": DEFAULT_T_LOOK},
    "Ring n = 4 (7 Belegungen)": {"n": 4, "lam": 1.0, "seed": DEFAULT_SEED, "runs": 5000, "variant": VARIANT_RIGHT, "t_look": 16},
    "Zähe Kette (n = 8, λ = 10)": {"n": 8, "lam": 10.0, "seed": DEFAULT_SEED, "runs": 1000, "variant": VARIANT_RIGHT, "t_look": 1024},
    "Falle: vorwärts anhalten": {"n": 8, "lam": DEFAULT_LAM, "seed": DEFAULT_SEED, "runs": 5000, "variant": VARIANT_A, "t_look": DEFAULT_T_LOOK},
    "Falle: Zufallszahlen neu ziehen": {"n": 8, "lam": DEFAULT_LAM, "seed": DEFAULT_SEED, "runs": 5000, "variant": VARIANT_B, "t_look": DEFAULT_T_LOOK},
    "Metropolis ohne Ordnung (n = 4)": {"n": 4, "lam": DEFAULT_LAM, "seed": DEFAULT_SEED, "runs": 5000, "variant": VARIANT_RIGHT, "t_look": 16},
}
PRESET_HELP = {
    "Ring n = 4 (7 Belegungen)": "Kleinster Ring: 7 Belegungen, jede Zahl von Hand nachrechenbar. Die exakte Ausgabeverteilung ist über alle Abbildungen berechnet.",
    "Standardfall (n = 8, λ = 2)": "Ring mit 8 Plätzen und 47 Belegungen, Angebot λ = 2: der Fall, auf den sich die meisten Zahlen der Seite beziehen.",
    "Zähe Kette (n = 8, λ = 10)": "Hohes Angebot: die gewöhnliche Kette mischt langsam, das Verfahren braucht im Mittel 2 066 Schritte je Probe (exakt vorgerechnet).",
    "Falle: vorwärts anhalten": "Abwandlung (a): vorwärts rechnen und beim ersten Treffen anhalten. Die Ausgabe ist deutlich nicht π-verteilt.",
    "Falle: Zufallszahlen neu ziehen": "Abwandlung (b): Rückschau mit neuen Zufallszahlen je Runde. Der Fehler ist exakt vorhanden, bei n = 8 und λ = 2 in 5 000 Läufen aber nicht zu sehen.",
    "Metropolis ohne Ordnung (n = 4)": "Metropolis-Standardfunktion statt Heat-bath, n = 4, λ = 2: die Aktualisierung erhält die Ordnung nicht (Abschnitt „Wann geht das Sandwich?“).",
}
