"""Feste Texte der Seite (App und README führen die Annahmentabelle wörtlich gleich; `tests/test_claims.py` vergleicht beide)."""

INTRO = """
Eine Markov-Kette liefert Proben im Allgemeinen nur **näherungsweise**: nach endlich vielen Schritten bleibt ihr Abstand von der Zielverteilung π größer als null (in jedem hier gerechneten Fall). Das **Ziehen aus der Vergangenheit**
(Propp und Wilson, „coupling from the past“) macht daraus eine Ausgabe, die **exakt π-verteilt** ist: zwei Ketten starten **in der Vergangenheit**, laufen mit **denselben Zufallszahlen**,
und erst wenn sie zur Zeit 0 im selben Zustand ankommen, wird dieser Zustand ausgegeben. Die Seite zeigt das an einem ausgedachten Modell, dem **Hard-Core-Ring** (Stellplätze im Kreis,
keine zwei benachbarten belegt), mit **exakten Gegenproben** und mit den **Kosten**: exakt heißt hier teuer, nicht schnell. Zähleinheiten sind *Schritte* (eine Platzaktualisierung) und *Läufe*.
Der Stoff ist Lehrbuch (Levin/Peres/Wilmer, Kapitel 25); neu ist nur die Vorführbarkeit mit Zähleinheit und exakten Orakeln.

Weiter unten: **vier Experimente** (ein Lauf von Hand, Ist die Ausgabe π-verteilt?, Was kostet das?, Was geht schief, wenn man das Verfahren abwandelt?), der Abschnitt
**Wann geht das Sandwich?**, **🚧 Wo die Annahmen enden**, die **Lehrbuch-Kette** zum Nachrechnen von Hand und der Expander **📐 Mathematische Formulierung**.
"""

KOPPLUNG_HINWEIS = """
**„Kopplung“ heißt in diesen Demos zweierlei.** (1) In der Nachbar-Demo `kopplung-ketten-demo` ist Kopplung ein *Messbegriff*: zwei Ketten laufen vorwärts, ihre Treffzeit τ begrenzt den Abstand,
und jede Ausgabe nach endlich vielen Schritten bleibt eine Näherung. (2) Hier ist Kopplung ein *Ziehverfahren*: dieselben zwei Ketten starten **in der Vergangenheit**, und die Ausgabe zur Zeit 0 ist exakt π-verteilt.
In Monte Carlo (`gekoppelte-ziehungen-demo`) heißt „Kopplung“ etwas Drittes, nämlich gemeinsame Zufallszahlen zur Varianzverringerung; das kommt hier nicht vor.
"""

SO_FUNKTIONIERT = """
1. **Ein Zufallsausgang je Zeitpunkt.** Zu jedem Zeitpunkt −1, −2, −3, … in der Vergangenheit gehört genau ein Paar aus Platz und Münze. Dieses Paar gilt für **alle** Zustände und in **jeder** Runde.
2. **Eine Runde mit Rückschau T.** Der obere Extremzustand (alle geraden Plätze belegt) und der untere (alle ungeraden Plätze belegt) starten zur Zeit −T und werden mit den Paaren der Zeiten −T, …, −1 bis zur Zeit 0 aktualisiert.
3. **Treffen sich beide, ist ihr gemeinsamer Zustand die Ausgabe.** Sonst wird T verdoppelt: die Zeiten −T−1, …, −2T bekommen **neue** Paare am älteren Ende, die Zeiten −T, …, −1 **behalten** ihre.
4. **Warum das funktioniert:** Die Heat-bath-Aktualisierung erhält eine Ordnung der Zustände; liegt jeder Zustand zwischen oben und unten, haben alle Zustände zur Zeit 0 denselben Zustand erreicht, sobald oben und unten übereinstimmen. Dieser Zustand ist der Grenzwert einer Kette, die seit unendlich langer Zeit läuft, also π-verteilt (Satz nach Propp/Wilson und Levin/Peres/Wilmer, Kapitel 25; hier nicht neu bewiesen, aber an einem kleinen Ring exakt nachgerechnet).
5. **Was es kostet:** Jede Runde wird ab der Zeit −T neu gerechnet; die Kosten eines Laufs sind die Summe der Rundenlängen (bei T₀ = 1 und Verdoppeln 2T* − 1, T* = Rückschau der letzten Runde), gezählt in Schritten, wobei die beiden Extremketten gemeinsam einmal zählen.
"""

ANNAHMEN_MARKDOWN = """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Ausgedachtes Modell:** Stellplätze im Ring, keine zwei benachbarten belegt | Es gibt keine reale Datenquelle und keine Aussage über einen Betrieb. Den Sampler braucht man auf dem Ring nicht: seine Verteilung ist per Transfermatrix exakt lösbar, die Seite benutzt das als Orakel. |
| **Gerade Platzzahl n** (die Ordnung braucht eine Zweifärbung des Rings) | Bei ungeradem n gibt es diese Ordnung nicht; das Sandwich aus oben und unten ginge dort nicht, man bräuchte eine andere Ordnung, eine andere Kette (Drei-Werte-Kette, Levin/Peres/Wilmer, Kapitel 25, nach dem Quellenbericht) oder ein anderes Verfahren; das ist hier **nicht** umgesetzt. |
| **Heat-bath als Aktualisierungsfunktion** (erhält die Ordnung) | Die Metropolis-Standardfunktion erhält sie nicht; das Sandwich ist dann nicht exakt (Abschnitt „Wann geht das Sandwich?“, n = 4: exakt um TV 1,8·10⁻³ bei λ = 2 neben π). |
| **Zufallszahlen der älteren Runden wiederverwendet** | Vorwärts anhalten oder neue Zufallszahlen je Runde machen die Ausgabe nicht exakt (Experiment 4); der Fehler von (b) ist bei n = 8, λ = 2 in 5 000 Läufen nicht zu sehen (sichtbar erst über 100 000 Läufen). |
| **Zähleinheit Schritte, beide Extremketten gemeinsam einmal gezählt** | Als Platzaktualisierungen sind es doppelt so viele; Propp/Wilson setzen laut Quellenbericht 2T Operationen je Versuch an. Zahlen aus der Literatur sind nur nach Umrechnung vergleichbar. |
| **Exakt heißt nicht schnell** | Ein Lauf kostet im Mittel rund 4 bis 5 Mischzeiten; je effektiv unabhängige Probe einer bereits eingeschwungenen gewöhnlichen Kette ist die gewöhnliche Kette billiger (Experiment 3; Einschwingzeit nicht angerechnet). |
| **Rückschau höchstens 2¹⁵ = 32 768; n ≤ 12; λ aus dem Raster 0,5 / 1 / 2 / 5 / 10** | Darüber bricht die Seite ab (Rechenbudget) beziehungsweise rechnet nicht; die exakten Größen sind nur für dieses Raster vorgerechnet. |
"""

LEHRBUCH_INTRO = """
Die Lehrbuch-Kette (Levin/Peres/Wilmer, Kapitel 25, Bemerkung zum Gegenbeispiel, und Propp/Wilson 1996, nach dem Quellenbericht) hat nur drei Zustände {0, 1, 2}: bei Kopf geht es um eins hinauf (höchstens bis 2), bei Zahl um eins hinunter
(höchstens bis 0), jede Münze mit Wahrscheinlichkeit 1/2. Die stationäre Verteilung ist 1/3 je Zustand. Sie hat keine Kulisse; ihr Zweck ist, dass sich **jede** Zahl von Hand nachrechnen lässt.
"""

MATH_MARKDOWN = r"""
**Lesehilfe.** Gegeben ist ein Ring mit $n$ Plätzen und ein Angebot $\lambda > 0$ je Platz; gesucht ist eine Ausgabe, deren Verteilung **genau** $\pi$ ist. Das Verfahren braucht dafür eine Aktualisierungsfunktion
$\varphi$, die aus einem Zustand und einem Zufallsausgang den nächsten Zustand macht.

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Plätze, gerade, 4 bis 12 |
| $\lambda$ | Angebot je Platz, aus dem Raster 0,5 / 1 / 2 / 5 / 10 |
| $x$ | Belegung: Menge der belegten Plätze, keine zwei benachbarten (auch Platz $n-1$ und $0$) |
| $\lvert x \rvert$ | Zahl der belegten Plätze von $x$ |
| $\pi(x)$ | Zielverteilung, $\pi(x) = \lambda^{\lvert x \rvert} / Z$ mit $Z = \sum_y \lambda^{\lvert y \rvert}$ |
| $v, h$ | Zufallsausgang: Platz $v \in \{0, \dots, n-1\}$ (gleichverteilt) und Münze $h \in \{\text{Kopf}, \text{Zahl}\}$ (Kopf mit Wahrscheinlichkeit $\lambda/(1+\lambda)$) |
| $\varphi(x; v, h)$ | Zustand nach der Aktualisierung |
| $x \preceq y$ | Ordnung: gerade Plätze von $x$ in denen von $y$, ungerade von $y$ in denen von $x$ |
| $T$, $T^*$ | Rückschau einer Runde, Rückschau der letzten Runde (Verdoppeln: $T = 1, 2, 4, \dots$) |
| $K$ | Kosten eines Laufs: Summe der Rundenlängen, in Schritten |
| $\tau$ | Treffzeit zweier vorwärts laufender Ketten (oben und unten, gleiche Zufallszahlen) |
| $d(t)$, $\bar d(t)$ | $\max_x \mathrm{TV}(P^t(x,\cdot), \pi)$ und $\max_{x,y} \mathrm{TV}(P^t(x,\cdot), P^t(y,\cdot))$ |
| $t_{\mathrm{mix}}(1/4)$, $T_{\mathrm{mix}}(1/e)$ | kleinstes $t$ mit $d(t) \le 1/4$ beziehungsweise $\bar d(t) \le 1/e$ |

**Heat-bath (Gibbs-Sampler, nicht Gibbs-Maß).** Platz $v$ gleichverteilt, Münze $h$ unabhängig:

$$\varphi(x; v, \text{Kopf}) = \begin{cases} x \cup \{v\} & \text{wenn beide Nachbarn von } v \text{ in } x \text{ leer sind,} \\ x \setminus \{v\} & \text{sonst,} \end{cases} \qquad \varphi(x; v, \text{Zahl}) = x \setminus \{v\}.$$

Das ist eine Funktion von $x$ **und** den Zufallszahlen, nicht nur eine Übergangsmatrix: dieselben Zufallszahlen auf zwei Zustände angewandt, ergeben zwei gekoppelte Ketten. $\pi$ ist stationär und die Kette umkehrbar (im Test geprüft).

**Ordnung und Extremzustände (nur gerades $n$).** Der obere Zustand $\hat 1$ hat alle geraden Plätze belegt, der untere $\hat 0$ alle ungeraden. Die Heat-bath-Aktualisierung erhält die Ordnung: $x \preceq y \Rightarrow \varphi(x; v, h) \preceq \varphi(y; v, h)$ für alle $v, h$
(im Test für alle Paare und Ausgänge geprüft, $n \le 10$).

**Verfahren.** Zu jeder Zeit $-j$ gehört ein Ausgang $(v_j, h_j)$. Mit $F_{-T}^{0} = \varphi_{-1} \circ \cdots \circ \varphi_{-T}$ ist die Ausgabe

$$X = F_{-T^*}^{0}(\hat 0) = F_{-T^*}^{0}(\hat 1), \qquad T^* = \min\{T \in \{1, 2, 4, \dots\} : F_{-T}^{0}(\hat 0) = F_{-T}^{0}(\hat 1)\}.$$

Wegen der Monotonie ist $F_{-T}^{0}(\hat 0) \preceq F_{-T}^{0}(x) \preceq F_{-T}^{0}(\hat 1)$ für jeden Zustand $x$; sind beide Ränder gleich, ist $F_{-T}^{0}$ konstant. Dann gilt $X \sim \pi$ (Beweisidee: $X$ ist der Grenzwert $F_{-\infty}^{0}$ der seit unendlich langer Zeit laufenden Kette; Satz nach Propp/Wilson, Levin/Peres/Wilmer Kapitel 25, nach dem Quellenbericht; hier nicht neu bewiesen).
Die Zufallsausgänge der Zeiten $-1, \dots, -T^*/2$ müssen in allen Runden dieselben sein.

**Kosten.** Mit den Rundenlängen $T_1 < T_2 < \cdots < T_J = T^*$ ist $K = \sum_{j=1}^{J} T_j$; bei $T_1 = 1$ und Verdoppeln ist $K = 2T^* - 1$. Es gilt $T^* \ge n$, weil jeder Platz einmal gezogen werden muss (oben und unten unterscheiden sich an jedem Platz).
Eigene Nachrechnung in diesem Modell: $P(T^* \le T) = P(\tau \le T)$ (die Aktualisierungen sind unabhängig und gleich verteilt); daraus folgt $E[K] = \sum_j T_j \, P(T^* = T_j)$ aus der Paarkette (Matrix über die Paare (oben, unten)).
Orakel der Seite: $d(t) \le \bar d(t) \le P(\tau > t) \le n \, \bar d(t)$ (Propp/Wilson Satz 5 mit Kettenlänge $\ell = n$, nach dem Quellenbericht, hier numerisch geprüft).

**Gewöhnliche Kette gegen Verfahren.** Je effektiv unabhängige Probe einer stationär gestarteten Kette braucht man $\tau_{\mathrm{int}} = \sigma^2 / \mathrm{Var}_\pi(f)$ Schritte mit $\sigma^2 = \sum_{j \ge 2} c_j^2 \, (1+\lambda_j)/(1-\lambda_j)$ (exakt aus der Spektralzerlegung; $\lambda_j$ Eigenwerte der Übergangsmatrix, $c_j$ die Anteile von $f$);
das Verfahren liefert je Lauf eine unabhängige Probe für $E[K]$ Schritte.

**Abwandlungen (beide nicht exakt).** (a) vorwärts rechnen und beim ersten Treffen anhalten: die Ausgabe ist der Zustand beim ersten Treffen und nicht $\pi$-verteilt (der exakte Abstand steht in Experiment 4). (b) Rückschau, aber in jeder Runde neue Zufallsausgänge:
die Ausgabe ist $\sum_j P(\text{Runde } j \text{ trifft zuerst, im Zustand } s)$ mit unabhängigen Runden, ebenfalls nicht $\pi$ (Levin/Peres/Wilmer, Kapitel 25, Bemerkung zum Gegenbeispiel, nach dem Quellenbericht). Beide Verteilungen sind hier aus der Paarkette exakt gerechnet.

**Zeigt die Formel alles?** Sie beschreibt das Verfahren für den Heat-bath auf dem Ring vollständig (alle Bereiche genannt). Nicht gezeigt sind der vollständige Beweis der Exaktheit (nur skizziert, Quelle genannt), die Spektralzerlegung selbst und die Paarkette (Matrizen über alle Belegungen beziehungsweise alle erreichbaren Paare (oben, unten), siehe `kpv_exact.py`).

**Literatur** (nur so zitiert, wie sie gelesen wurden): Levin, Peres, Wilmer, *Markov Chains and Mixing Times*, 2. Aufl., Kapitel 25 (Wiedergabe im Quellenbericht); Propp, Wilson, *Exact sampling with coupled Markov chains and applications to statistical mechanics*,
Random Structures & Algorithms 9 (1996), Vorabdruck (Wiedergabe im Quellenbericht, Lesestufe nicht abschließend geklärt); Jacob, O'Leary, Atchadé 2020, Abschnitt 6 (gekoppelte Ketten verbessern das Mischen der Einzelketten nicht).
"""
