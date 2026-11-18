"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import kpv_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.14, x=0), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_spacetime(hr: dict):
    """Raum-Zeit-Bild einer Runde: oben (obere Kette), Mitte (untere Kette), unten die Zahl der Plätze, an denen beide verschieden sind.
    Zeit −T bis 0 nach rechts, Plätze nach oben. Die Zeiten −T/2 bis −1 behalten in der nächsten Runde ihre Zufallszahlen (grau unterlegt)."""
    T = hr["t_look"]
    n = hr["occ_top"].shape[0]
    times = list(range(-T, 1))
    sites = list(range(n))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.4, 0.4, 0.2], vertical_spacing=0.06,
                        subplot_titles=("obere Kette (alle geraden Plätze belegt am Start)", "untere Kette (alle ungeraden Plätze belegt am Start)", "Plätze mit Unterschied"))
    for row, (key, color) in enumerate((("occ_top", C.COLOR_TOP), ("occ_bot", C.COLOR_BOT)), start=1):
        fig.add_trace(go.Heatmap(z=hr[key], x=times, y=sites, colorscale=[[0, "rgba(200,200,200,0.25)"], [1, color]], showscale=False, xgap=0 if T > 64 else 1, ygap=1,
                                 hovertemplate="Zeit %{x}, Platz %{y}: %{z}<extra></extra>"), row=row, col=1)
    fig.add_trace(go.Scatter(x=times, y=hr["diff"], mode="lines", line=dict(color=C.COLOR_BAD, width=2, shape="hv"), hovertemplate="Zeit %{x}: %{y} Plätze<extra></extra>", showlegend=False), row=3, col=1)
    if T >= 2:
        fig.add_vrect(x0=-T / 2 - 0.5, x1=0.5, fillcolor="rgba(120,120,120,0.10)", line_width=0, layer="below", row="all", col=1)
    fig.update_yaxes(title_text="Platz", row=1, col=1, autorange=True)
    fig.update_yaxes(title_text="Platz", row=2, col=1, autorange=True)
    fig.update_yaxes(title_text="Zahl", row=3, col=1, rangemode="tozero")
    fig.update_xaxes(title_text="Zeit (Schritte vor der Ausgabe)", row=3, col=1)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_distribution(labels, emp, pi, ref=None, ref_name="Referenz", emp_name="Ausgabe der Läufe"):
    """Häufigkeit der Ausgabe je Belegung (Balken) neben der exakten Verteilung π (Punkte) und optional einer zweiten exakten Verteilung (Raute).
    Die Belegungen sind nach π absteigend sortiert."""
    order = np.lexsort((np.arange(len(pi)), -np.asarray(pi)))
    x = list(range(len(order)))
    names = [labels[i] for i in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[float(emp[i]) for i in order], name=emp_name, marker_color=C.COLOR_SIM, customdata=names, hovertemplate="%{customdata}: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[float(pi[i]) for i in order], mode="markers", name="exaktes π", marker=dict(color=C.COLOR_PI, size=7, symbol="circle"),
                             customdata=names, hovertemplate="%{customdata}: π = %{y:.4f}<extra></extra>"))
    if ref is not None:
        fig.add_trace(go.Scatter(x=x, y=[float(ref[i]) for i in order], mode="markers", name=ref_name, marker=dict(color=C.COLOR_BAD, size=7, symbol="diamond"),
                                 customdata=names, hovertemplate="%{customdata}: %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Belegung (nach π sortiert)", showticklabels=False)
    fig.update_yaxes(title_text="Anteil")
    return _base(fig, 340)


def build_tv_curve(ts, tvs, marks: dict):
    """Exakter Abstand der gewöhnlichen Kette von π nach t Schritten (Log-Achsen) mit den Marken t_mix(1/4), E[Kosten], 2·E[Kosten]."""
    fig = go.Figure(go.Scatter(x=list(ts), y=list(tvs), mode="lines", line=dict(color=C.COLOR_LINE, width=3), name="gewöhnliche Kette, exakt", hovertemplate="t = %{x}: TV %{y:.2e}<extra></extra>"))
    for name, (t, v) in marks.items():
        fig.add_trace(go.Scatter(x=[t], y=[v], mode="markers+text", text=[name], textposition="top left", marker=dict(size=10, color=C.COLOR_PI), name=name, showlegend=False,
                                 hovertemplate=f"{name}: t = %{{x}}, TV %{{y:.2e}}<extra></extra>"))
    fig.update_xaxes(title_text="Schritte t", type="log")
    fig.update_yaxes(title_text="TV-Abstand von π", type="log")
    return _base(fig, 330)


def build_cost_scatter(cells, selected, lo, hi):
    """E[Kosten] gegen t_mix(1/4) für alle vorgerechneten Zeilen (n >= 6, T0 = 1, Verdoppeln), Farbe nach n; Gerade bei lo und hi mal t_mix."""
    fig = go.Figure()
    xs_all = [c["t_mix"] for c in cells]
    xa, xb = min(xs_all), max(xs_all)
    xs = np.array([xa, xb])
    fig.add_trace(go.Scatter(x=xs, y=lo * xs, mode="lines", line=dict(color="rgba(120,120,120,0.6)", dash="dot"), name=f"{lo:.2f}·t_mix".replace(".", ","), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=hi * xs, mode="lines", line=dict(color="rgba(120,120,120,0.6)", dash="dash"), name=f"{hi:.2f}·t_mix".replace(".", ","), hoverinfo="skip"))
    palette = {6: "#4c78a8", 8: "#59a14f", 10: "#e15759", 12: "#b07aa1", 4: "#9d9d9d"}
    for n in sorted({c["n"] for c in cells}):
        sub = [c for c in cells if c["n"] == n]
        fig.add_trace(go.Scatter(x=[c["t_mix"] for c in sub], y=[c["e_cost"]["1"]["2"] for c in sub], mode="markers", name=f"n = {n}", marker=dict(size=8, color=palette.get(n, "#888")),
                                 customdata=[[c["lam"]] for c in sub], hovertemplate=f"n = {n}, λ = %{{customdata[0]}}: t_mix = %{{x}}, E[Kosten] = %{{y:.1f}}<extra></extra>"))
    if selected:
        fig.add_trace(go.Scatter(x=[selected["t_mix"]], y=[selected["e_cost"]["1"]["2"]], mode="markers", name="gewählt", marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=C.COLOR_BAD, width=3))))
    fig.update_xaxes(title_text="t_mix(1/4) (Schritte)", type="log")
    fig.update_yaxes(title_text="E[Kosten] (Schritte)", type="log")
    return _base(fig, 360)


def build_growth_bars(cell, t0: int, highlight_key: str):
    """E[Kosten]/E[τ] für die fünf Wachstumsregeln der Rückschau (logarithmische Achse, weil lineares Wachstum weit darüber liegt)."""
    keys = ("1.5", "2", "3", "4", "lin")
    names = ("×1,5", "×2", "×3", "×4", "+1")
    vals = [cell["e_cost"][str(t0)][k] / cell["e_tau"] for k in keys]
    colors = [C.COLOR_BAD if k == highlight_key else C.COLOR_SIM for k in keys]
    fig = go.Figure(go.Bar(x=list(names), y=vals, marker_color=colors, text=[f"{v:.2f}".replace(".", ",") for v in vals], textposition="outside", hovertemplate="%{x}: %{y:.2f}·E[τ]<extra></extra>"))
    fig.update_yaxes(title_text="E[Kosten] / E[τ]", type="log")
    fig.update_xaxes(title_text="Wachstum der Rückschau")
    return _base(fig, 300)


def build_tstar(tstar, exact_dist):
    """Verteilung der Rückschau T* (Läufe) gegen die exakte Verteilung aus der Paarkette (Punkte); T* nimmt nur Werte 2^k an (T0 = 1, Verdoppeln)."""
    ks = sorted({int(t) for t, p in exact_dist if p > 1e-4} | {int(t) for t in np.unique(tstar) if t > 0})
    n_valid = max(int((tstar > 0).sum()), 1)
    sim = [float((tstar == k).sum()) / n_valid for k in ks]
    ex = {int(t): p for t, p in exact_dist}
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[str(k) for k in ks], y=sim, name="Läufe", marker_color=C.COLOR_SIM))
    fig.add_trace(go.Scatter(x=[str(k) for k in ks], y=[ex.get(k, 0.0) for k in ks], mode="markers", name="exakt (Paarkette)", marker=dict(color=C.COLOR_PI, size=9)))
    fig.update_xaxes(title_text="Rückschau T*", type="category")
    fig.update_yaxes(title_text="Anteil der Läufe")
    return _base(fig, 300)
