"""
The site plan: deal plots drawn in line ink directly on the sheet — no web
tiles. One large sheet for a chosen city; four small city sheets for "All
cities" so no city ever falls off-frame. Each sheet carries a frame, a scale
bar, a north arrow, the city centre, locality names, and plot-number pins.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import CITIES
from models.explain import _fmt_price
from app.components.plan import BELOW, FOCUS, FONT, INK, INK_SOFT, TEXT, TEXT_2, VERIFY

# Typical gross rental yields (%) — rough market rules of thumb, not sourced
# from this dataset.
CITY_YIELD_BENCHMARKS = {
    "Mumbai": 2.5,
    "Delhi NCR": 3.0,
    "Bangalore": 3.5,
    "Chennai": 3.5,
    "Hyderabad": 3.8,
    "Pune": 3.8,
}

KM_PER_DEG = 111.32


def _extent(pts: pd.DataFrame, city: str) -> tuple[float, float, float, float]:
    """lng/lat window: 2nd–98th percentile of plots plus the centre, padded,
    widened so the drawn sheet keeps a ~4:3 landscape proportion."""
    c = CITIES[city]
    lngs = np.append(pts["lng"].values, c["lng"]) if len(pts) else np.array([c["lng"]])
    lats = np.append(pts["lat"].values, c["lat"]) if len(pts) else np.array([c["lat"]])
    x0, x1 = np.percentile(lngs, [2, 98]) if len(lngs) > 4 else (lngs.min(), lngs.max())
    y0, y1 = np.percentile(lats, [2, 98]) if len(lats) > 4 else (lats.min(), lats.max())
    x0, x1 = min(x0, c["lng"]), max(x1, c["lng"])
    y0, y1 = min(y0, c["lat"]), max(y1, c["lat"])
    k = math.cos(math.radians(c["lat"]))
    w_km, h_km = max((x1 - x0) * k * KM_PER_DEG, 6), max((y1 - y0) * KM_PER_DEG, 6)
    w_km, h_km = max(w_km, h_km * 4 / 3), max(h_km, w_km * 3 / 4)
    w_km, h_km = w_km * 1.12, h_km * 1.12
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = w_km / (k * KM_PER_DEG) / 2, h_km / KM_PER_DEG / 2
    return cx - dx, cx + dx, cy - dy, cy + dy


def _nice_km(span_km: float) -> int:
    for v in (1, 2, 5, 10, 20, 50):
        if v >= span_km / 6:
            return v
    return 100


def _edge(x, y, x0, x1, y0, y1, frac) -> bool:
    """True when a point sits within `frac` of the sheet edge (labels would cross the frame)."""
    return min(x - x0, x1 - x) / (x1 - x0) < frac or min(y - y0, y1 - y) / (y1 - y0) < frac


def _near(ax_, ay_, bx, by, x0, x1, y0, y1, frac) -> bool:
    """True when two points sit within `frac` of the sheet's size of each other."""
    return abs(ax_ - bx) / (x1 - x0) < frac and abs(ay_ - by) / (y1 - y0) < frac * 1.4


def _label_localities(fig, pts, occupied, xr, yr, x0, x1, y0, y1, big):
    """Name the localities with the most deals, skipping any that would land
    on a pin, the focus plot, or another name."""
    if not len(pts):
        return
    top = pts.groupby("locality").agg(lat=("lat", "median"), lng=("lng", "median"), n=("lat", "size"))
    taken = list(occupied)
    shown = 0
    for name, r in top.sort_values("n", ascending=False).head(14).iterrows():
        if shown >= (4 if big else 2):
            break
        if _edge(r["lng"], r["lat"], x0, x1, y0, y1, 0.1) or any(
                _near(r["lng"], r["lat"], ox, oy, x0, x1, y0, y1, 0.16) for ox, oy in taken):
            continue
        fig.add_annotation(x=r["lng"], y=r["lat"], xref=xr, yref=yr, text=name.upper(), showarrow=False,
                           yshift=-13, font=dict(family=FONT, size=10 if big else 9, color=INK_SOFT))
        taken.append((r["lng"], r["lat"]))
        shown += 1


def _spread(pts: pd.DataFrame, city: str) -> pd.DataFrame:
    """Listings only carry a locality, so every plot in a locality shares one
    coordinate. Spread them in a small deterministic ring (≤ ~0.7 km) around
    the locality centre — a dot-density convention — so stacked plots stay
    visible. Same listing, same position on every render."""
    if not len(pts):
        return pts
    k = math.cos(math.radians(CITIES[city]["lat"]))
    ids = pts["listing_id"].astype(int).values
    ang = (ids * 2.399963) % (2 * math.pi)            # golden-angle spiral
    rad_km = 0.7 * np.sqrt(((ids * 7919) % 97) / 97)
    out = pts.copy()
    out["lat"] = out["lat"] + rad_km * np.sin(ang) / KM_PER_DEG
    out["lng"] = out["lng"] + rad_km * np.cos(ang) / (k * KM_PER_DEG)
    return out


def _draw_sheet(fig, pts, city, selected_id, verify_gap, row, col, xref, yref, big):
    pts = _spread(pts, city)
    # Counts describe every plot in the city, including any kept off the drawn window.
    n_all = len(pts)
    n_verify = int((pts["gap_pct"] >= verify_gap).sum()) if n_all else 0
    x0, x1, y0, y1 = _extent(pts, city)
    # Keep every mark inside the frame: outliers beyond the drawn window
    # (outside the 2nd–98th percentile extent) would only show as cut dots.
    mx, my = (x1 - x0) * 0.025, (y1 - y0) * 0.03
    inside = pts["lng"].between(x0 + mx, x1 - mx) & pts["lat"].between(y0 + my, y1 - my)
    pts = pts[inside | (pts["listing_id"] == selected_id)]
    k = math.cos(math.radians(CITIES[city]["lat"]))
    # constrain="domain": keep the drawn window exactly the frame; the true
    # aspect ratio shrinks the sheet instead of widening the range past it.
    fig.update_xaxes(range=[x0, x1], visible=False, constrain="domain", row=row, col=col)
    fig.update_yaxes(range=[y0, y1], visible=False, constrain="domain", constraintoward="top",
                     scaleanchor=xref.replace("axis", ""), scaleratio=1 / k, row=row, col=col)
    line = dict(color=INK, width=1.5)
    # Sheet frame
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, xref=xref.replace("axis", ""),
                  yref=yref.replace("axis", ""), line=line, fillcolor="rgba(250,251,252,0.55)", layer="below")
    xr, yr = xref.replace("axis", ""), yref.replace("axis", "")

    # City centre crosshair
    c = CITIES[city]
    dx = (x1 - x0) * 0.012
    for (a, b, cc, d) in [(c["lng"] - dx, c["lng"] + dx, c["lat"], c["lat"]),
                          (c["lng"], c["lng"], c["lat"] - dx * k, c["lat"] + dx * k)]:
        fig.add_shape(type="line", x0=a, x1=b, y0=cc, y1=d, xref=xr, yref=yr, line=dict(color=INK, width=1.2))
    fig.add_annotation(x=c["lng"], y=c["lat"], xref=xr, yref=yr, text="CENTRE", showarrow=False,
                       xshift=26, yshift=8, font=dict(family=FONT, size=9, color=INK))

    # Plots
    if len(pts):
        hover = ("<b>%{customdata[0]}</b> · %{customdata[1]}<br>Listed %{customdata[2]} · fair %{customdata[3]}"
                 "<br>%{customdata[4]:.0f}% below<extra></extra>")
        custom = np.stack([pts["plot"], pts["title"], pts["price"].map(_fmt_price),
                           pts["predicted_price"].map(_fmt_price), np.floor(pts["gap_pct"])], axis=-1)
        size = np.interp(pts["gap_pct"], [0, 60], [6, 13]) * (1 if big else 0.8)
        ok = (pts["gap_pct"] < verify_gap).values
        fig.add_trace(go.Scatter(x=pts["lng"][ok], y=pts["lat"][ok], mode="markers",
                                 marker=dict(size=size[ok], color=BELOW, opacity=0.62, line=dict(width=0)),
                                 customdata=custom[ok], hovertemplate=hover), row=row, col=col)
        if (~ok).any():
            # Open symbols take their stroke colour from marker.color.
            # Thin and light, so dense clusters read as red-pencil hatching, not a solid mass.
            fig.add_trace(go.Scatter(x=pts["lng"][~ok], y=pts["lat"][~ok], mode="markers",
                                     marker=dict(size=size[~ok] + 3, color=VERIFY, symbol="circle-open",
                                                 opacity=0.55, line=dict(width=1)),
                                     customdata=custom[~ok], hovertemplate=hover), row=row, col=col)
        # Plot-number pins for top-ranked credible plots, spread so labels never overprint.
        # Reserve the centre mark and the sheet-title corner before placing labels.
        c0 = CITIES[city]
        occupied = [(c0["lng"], c0["lat"]),
                    (x0 + (x1 - x0) * 0.12, y1 - (y1 - y0) * 0.04),
                    (x0 + (x1 - x0) * 0.30, y1 - (y1 - y0) * 0.04)]
        sel = pts[pts["listing_id"] == selected_id]
        if len(sel):
            occupied.append((sel.iloc[0]["lng"], sel.iloc[0]["lat"]))
        offsets = [(26, -20), (-30, -20), (28, 22), (-32, 22), (0, -32)]
        placed = 0
        for _, p in pts[ok].head(12 if big else 6).iterrows():
            if placed >= (4 if big else 2) or p["listing_id"] == selected_id:
                continue
            if _edge(p["lng"], p["lat"], x0, x1, y0, y1, 0.1) or any(
                    _near(p["lng"], p["lat"], ox, oy, x0, x1, y0, y1, 0.1) for ox, oy in occupied):
                continue
            ax_, ay_ = offsets[placed % len(offsets)]
            fig.add_annotation(x=p["lng"], y=p["lat"], xref=xr, yref=yr, text=p["plot"], showarrow=True,
                               arrowhead=0, arrowwidth=1, arrowcolor=INK, ax=ax_, ay=ay_,
                               font=dict(family=FONT, size=10, color=INK), bgcolor="rgba(250,251,252,0.92)")
            occupied.append((p["lng"], p["lat"]))
            placed += 1
        _label_localities(fig, pts, occupied, xr, yr, x0, x1, y0, y1, big)
        if selected_id is not None and selected_id in set(pts["listing_id"]):
            s = pts[pts["listing_id"] == selected_id].iloc[0]
            # Paper knockout first, so the reserved focus ink always wins over the marks beneath.
            fig.add_trace(go.Scatter(x=[s["lng"]], y=[s["lat"]], mode="markers", hoverinfo="skip",
                                     marker=dict(size=30, color="#FAFBFC", opacity=1,
                                                 line=dict(width=0))), row=row, col=col)
            fig.add_trace(go.Scatter(x=[s["lng"]], y=[s["lat"]], mode="markers", hoverinfo="skip",
                                     marker=dict(size=22, color="rgba(91,62,150,0.16)",
                                                 line=dict(color=FOCUS, width=1.8))), row=row, col=col)
            fig.add_trace(go.Scatter(x=[s["lng"]], y=[s["lat"]], mode="markers", hoverinfo="skip",
                                     marker=dict(size=9, color=FOCUS)), row=row, col=col)
            fig.add_annotation(x=s["lng"], y=s["lat"], xref=xr, yref=yr, text=f"<b>{s['plot']}</b>",
                               showarrow=True, arrowhead=0, arrowwidth=1.4, arrowcolor=FOCUS, ax=30, ay=-26,
                               font=dict(family=FONT, size=11, color=FOCUS), bgcolor="rgba(250,251,252,0.95)",
                               bordercolor=FOCUS, borderpad=3)

    # Scale bar (bottom-left) as a dimension line with ticks
    span_km = (x1 - x0) * k * KM_PER_DEG
    km = _nice_km(span_km)
    sx0 = x0 + (x1 - x0) * 0.05
    sx1 = sx0 + km / (k * KM_PER_DEG)
    sy = y0 + (y1 - y0) * 0.06
    tick = (y1 - y0) * 0.018
    fig.add_shape(type="line", x0=sx0, x1=sx1, y0=sy, y1=sy, xref=xr, yref=yr, line=line)
    for xx in (sx0, sx1):
        fig.add_shape(type="line", x0=xx - tick / k * 0.6, x1=xx + tick / k * 0.6, y0=sy - tick, y1=sy + tick,
                      xref=xr, yref=yr, line=line)
    fig.add_annotation(x=(sx0 + sx1) / 2, y=sy, xref=xr, yref=yr, text=f"{km} km", showarrow=False, yshift=10,
                       font=dict(family=FONT, size=10, color=INK))

    # North arrow (top-right)
    nx = x1 - (x1 - x0) * 0.05
    ny0, ny1 = y1 - (y1 - y0) * 0.16, y1 - (y1 - y0) * 0.05
    fig.add_annotation(x=nx, y=ny1, ax=nx, ay=ny0, xref=xr, yref=yr, axref=xr, ayref=yr, text="",
                       showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.5, arrowcolor=INK)
    fig.add_annotation(x=nx, y=ny0, xref=xr, yref=yr, text="N", showarrow=False, yshift=-9,
                       font=dict(family=FONT, size=10, color=INK))

    # Sheet title (inside frame, top-left)
    fig.add_annotation(x=x0, y=y1, xref=xr, yref=yr, xanchor="left", yanchor="top", showarrow=False,
                       text=f"<b>{city.upper()}</b>  ·  {n_all:,} plots" + (f", {n_verify} to verify" if n_verify else ""),
                       xshift=6, yshift=-5, bgcolor="rgba(250,251,252,0.94)", borderpad=3,
                       font=dict(family=FONT, size=12 if big else 10, color=TEXT))


def site_plan(deals: pd.DataFrame, city: str | None, selected_id: int | None, verify_gap: float) -> go.Figure:
    d = deals.copy()
    d["plot"] = d["listing_id"].map(lambda i: f"P-{int(i):05d}")
    if city:
        fig = make_subplots(rows=1, cols=1)
        _draw_sheet(fig, d, city, selected_id, verify_gap, 1, 1, "xaxis", "yaxis", big=True)
        height = 520
    else:
        cities = [c for c in ["Delhi NCR", "Hyderabad", "Bangalore", "Chennai"] if c in CITIES]
        fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.03, vertical_spacing=0.04)
        for i, c in enumerate(cities):
            r, cc = i // 2 + 1, i % 2 + 1
            n = i + 1
            xref, yref = ("xaxis" if n == 1 else f"xaxis{n}"), ("yaxis" if n == 1 else f"yaxis{n}")
            _draw_sheet(fig, d[d["city"] == c], c, selected_id, verify_gap, r, cc, xref, yref, big=False)
        height = 560
    fig.update_layout(
        height=height, showlegend=False, dragmode="pan",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=2, r=2, t=2, b=2), font=dict(family=FONT, color=TEXT),
        hoverlabel=dict(bgcolor="#FAFBFC", bordercolor=INK, font=dict(family=FONT, color=TEXT, size=12)),
    )
    return fig
