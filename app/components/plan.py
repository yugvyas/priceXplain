"""
"Sanctioned Plan" drawing parts: title block, sheet heads, stamps, the
dimension-string explanation, range dimension, statement tables, and the
Plotly template. Everything returns HTML strings for st.markdown(...,
unsafe_allow_html=True) except the Plotly helpers.
"""

from __future__ import annotations

from html import escape

import numpy as np
import plotly.graph_objects as go

from models.explain import _fmt_price

INK = "#24358A"
INK_SOFT = "#5A6BA8"
FOCUS = "#5B3E96"
BELOW = "#1E7A4E"
VERIFY = "#B3261E"
TEXT = "#14181F"
TEXT_2 = "#3F4A5C"
RULE = "#C3CFDC"
GRID = "#DCE4EC"
PAPER = "#F3F6F8"
PAPER_RAISED = "#FAFBFC"
FONT = "Archivo, system-ui, sans-serif"

# ── Factor groups ───────────────────────────────────────────────────────
# The model has 49 inputs; SHAP values add in log-price space, so summing a
# group's values is exact. Seven groups read as a building's specification.
GROUPS = [
    ("locality", "Locality price level"),
    ("area", "Floor area"),
    ("bedrooms", "Bedrooms"),
    ("position", "Position in city"),
    ("city", "City"),
    ("amenities", "Amenities"),
    ("resale", "Listing type"),
]


def _group_of(name: str) -> str:
    if name == "locality_encoded":
        return "locality"
    if name == "area_sqft":
        return "area"
    if name == "bedrooms":
        return "bedrooms"
    if name in ("lat", "lng", "dist_to_cbd", "geo_known"):
        return "position"
    if name.startswith("city_"):
        return "city"
    if name.startswith("amen_") or name in ("amenities_known", "amenity_score"):
        return "amenities"
    if name == "resale":
        return "resale"
    return "other"


def group_index(feature_names: list[str]) -> dict[str, list[int]]:
    idx: dict[str, list[int]] = {}
    for i, n in enumerate(feature_names):
        idx.setdefault(_group_of(n), []).append(i)
    return idx


def _detail(key: str, x: dict, locality: str | None, city: str | None) -> str:
    if key == "locality":
        v = x.get("locality_encoded")
        where = f" in {locality}" if locality else ""
        return f"₹{v:,.0f}/sq ft{where}" if v is not None else ""
    if key == "area":
        return f"{x.get('area_sqft', 0):,.0f} sq ft"
    if key == "bedrooms":
        return f"{int(x.get('bedrooms', 0))} BHK"
    if key == "position":
        approx = "" if x.get("geo_known", 1) else " (approx.)"
        return f"{x.get('dist_to_cbd', 0):.1f} km from centre{approx}"
    if key == "city":
        return city or ""
    if key == "amenities":
        if not x.get("amenities_known", 0):
            return "not recorded"
        n = int(x.get("amenity_score", 0))
        return f"{n} recorded"
    if key == "resale":
        return "Resale" if x.get("resale", 0) else "New construction"
    return ""


def grouped_effects(sv: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Sum SHAP values (log-price units) per factor group for one row."""
    out = {}
    for key, ids in group_index(feature_names).items():
        out[key] = float(np.sum(sv[ids]))
    return out


def pct(log_effect: float) -> float:
    return (np.exp(log_effect) - 1) * 100


def fmt_pct(log_effect: float) -> str:
    """Whole percent, but one decimal under 1% so a row that moves the price never reads 0%."""
    v = pct(log_effect)
    if abs(v) < 0.05:
        return "0%"
    sign = "+" if v > 0 else "−"  # true minus, matching the gap row
    if abs(v) < 1:
        return f"{sign}{abs(v):.1f}%"
    return f"{sign}{abs(round(v))}%"


def top_factor(sv_row: np.ndarray, feature_names: list[str]) -> str:
    """'+12% locality' — the largest grouped effect, for the schedule."""
    g = grouped_effects(sv_row, feature_names)
    key = max(g, key=lambda k: abs(g[k]))
    label = dict(GROUPS).get(key, key).lower()
    return f"{fmt_pct(g[key])} {label}"


# ── HTML parts ──────────────────────────────────────────────────────────

def title_block(n_listings: int, cities: list[str], typical_error: float | None,
                github_url: str | None) -> str:
    err = f"±{typical_error:.0f}% typical error" if typical_error else "—"
    src = ('<a href="https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india" '
           'target="_blank" rel="noopener">2020 asking prices, CC0</a>')
    gh = (f'<a href="{escape(github_url)}" target="_blank" rel="noopener">Source code</a>'
          if github_url else "")
    return f"""
<div class="tb" role="banner">
  <div><div class="wordmark">PriceXplain</div>
       <div class="wordmark-sub">Fair-price survey of residential listings</div></div>
  <div><div class="tb-label">Cities</div><div class="tb-value">{escape(" · ".join(cities))}</div></div>
  <div><div class="tb-label">Listings surveyed</div><div class="tb-value num">{n_listings:,}</div></div>
  <div><div class="tb-label">Model accuracy</div><div class="tb-value">{err}</div></div>
  <div><div class="tb-label">Data</div><div class="tb-value">{src}{' · ' + gh if gh else ''}</div></div>
</div>"""


NORTH_SVG = (
    '<svg width="12" height="16" viewBox="0 0 12 16" aria-hidden="true">'
    '<path d="M6 0 L11 15 L6 11 L1 15 Z" fill="none" stroke="currentColor" stroke-width="1.4"/>'
    '<path d="M6 0 L6 11 L1 15 Z" fill="currentColor"/></svg>'
)


def plan_key(verify_gap: int) -> str:
    """Boxed drawing key for the site plan."""
    sw = lambda fill, stroke: (f'<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" '
                               f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/></svg>')
    items = [
        (sw(BELOW, BELOW), "Below fair value — larger dot, bigger gap"),
        (sw("none", VERIFY), f"{verify_gap}%+ below — likely data error, verify"),
        (sw(FOCUS, FOCUS), "Selected plot"),
        ('<span class="key-pin">P-00000</span>', "Plot number = row in the Area Statement"),
    ]
    body = "".join(f"<span>{icon}{escape(text)}</span>" for icon, text in items)
    return (f'<div class="key"><b>Key</b>{body}<span class="key-src">Listings record only their locality, '
            'so plots are spread in a small ring around its geocoded centre · © OpenStreetMap contributors'
            '</span></div>')


def sheet_head(title: str, aside: str = "", north: bool = False, cls: str = "") -> str:
    n = f'<span class="north">{NORTH_SVG} N</span>' if north else ""
    return f'<div class="sheet-head {cls}"><h3>{escape(title)}</h3><span class="aside">{aside}</span>{n}</div>'


def stamp(kind: str, small: str, big: str) -> str:
    return f'<div class="stamp {kind}"><small>{escape(small)}</small><span class="big num">{escape(big)}</span></div>'


def _pos(v: float, lo: float, hi: float) -> float:
    return float(np.clip((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) * 100, 0, 100))


def dimension_string(sv: np.ndarray, base: float, feature_names: list[str], x: dict,
                     locality: str | None = None, city: str | None = None,
                     listed: float | None = None) -> str:
    """
    The explanation as a chain of dimensions on a shared log-price axis: start
    at a typical listing, apply each factor in order of size, close exactly on
    the fair value. Optional listed price adds the gap dimension.
    """
    g = grouped_effects(sv, feature_names)
    order = [k for k, _ in sorted(((k, v) for k, v in g.items() if k != "other"),
                                  key=lambda kv: -abs(kv[1]))]
    if "other" in g and abs(g["other"]) > 1e-9:
        order.append("other")
    labels = dict(GROUPS) | {"other": "Other"}

    start = float(np.exp(base))
    running = [start]
    for k in order:
        running.append(running[-1] * float(np.exp(g[k])))
    fair = running[-1]
    pts = running + ([listed] if listed else [])
    lo, hi = min(pts) * 0.92, max(pts) * 1.08

    rows = ['<div class="dim-row dim-head"><span>Factor</span><span></span><span>Effect</span><span>Running</span></div>']
    rows.append(
        f'<div class="dim-row"><div class="lbl">Typical listing<br><em>average across the data</em></div>'
        f'<div class="track"><span class="pin" style="left:{_pos(start, lo, hi):.2f}%"></span></div>'
        f'<div class="pct"></div><div class="run num">{_fmt_price(start)}</div></div>'
    )
    for i, k in enumerate(order):
        a, b = running[i], running[i + 1]
        left, right = sorted((_pos(a, lo, hi), _pos(b, lo, hi)))
        up = b >= a
        detail = escape(_detail(k, x, locality, city))
        rows.append(
            f'<div class="dim-row"><div class="lbl">{escape(labels[k])}<br><em>{detail}</em></div>'
            f'<div class="track"><span class="seg {"up" if up else "down"}" '
            f'style="left:{left:.2f}%;width:{max(right - left, 0.4):.2f}%"></span></div>'
            f'<div class="pct num {"up" if up else "down"}">{fmt_pct(g[k])}</div>'
            f'<div class="run num">{_fmt_price(b)}</div></div>'
        )
    rows.append(
        f'<div class="dim-row total-row"><div class="lbl">Fair value</div>'
        f'<div class="track"><span class="seg focus total" style="left:0;width:{_pos(fair, lo, hi):.2f}%"></span>'
        f'<span class="pin focus" style="left:{_pos(fair, lo, hi):.2f}%"></span></div>'
        f'<div class="pct"></div><div class="run num">{_fmt_price(fair)}</div></div>'
    )
    if listed:
        gap = (fair - listed) / fair * 100
        left, right = sorted((_pos(listed, lo, hi), _pos(fair, lo, hi)))
        below = gap >= 0
        rows.append(
            f'<div class="dim-row gap-row {"" if below else "over"}"><div class="lbl">Listed price<br>'
            f'<em>{"below" if below else "above"} fair value</em></div>'
            f'<div class="track"><span class="seg gap" style="left:{left:.2f}%;width:{max(right - left, 0.4):.2f}%"></span>'
            f'<span class="pin" style="left:{_pos(listed, lo, hi):.2f}%"></span></div>'
            f'<div class="pct num">{"−" if below else "+"}{int(np.floor(abs(gap)))}%</div>'
            f'<div class="run num">{_fmt_price(listed)}</div></div>'
        )
    return f'<div class="dim">{"".join(rows)}</div>'


def explanation_sentence(sv: np.ndarray, feature_names: list[str]) -> str:
    g = {k: v for k, v in grouped_effects(sv, feature_names).items() if k != "other"}
    labels = dict(GROUPS)
    ranked = sorted(g, key=lambda k: -abs(g[k]))[:2]
    parts = [f"{labels[k].lower()} ({fmt_pct(g[k])})" for k in ranked]
    return "Mostly set by " + " and ".join(parts) + "."


def inr(n: float) -> str:
    """Indian digit grouping: 10000000 → ₹1,00,00,000."""
    s = str(int(round(n)))
    if len(s) <= 3:
        return "₹" + s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return "₹" + ",".join(groups + [tail])


def benchmark_dimensions(benchmarks: dict[str, float], city: str, yours: float) -> str:
    """Gross-yield benchmarks as tick-ended dimension lines on a shared scale;
    the benchmark city in ink, your property in focus violet."""
    rows = sorted(benchmarks.items(), key=lambda kv: kv[1])
    top = max([v for _, v in rows] + [yours]) * 1.15 or 1
    def row(label, v, cls):
        w = max(v / top * 100, 0.6)
        return (f'<div class="dim-row bench {cls}"><div class="lbl">{escape(label)}</div>'
                f'<div class="track"><span class="seg {cls}" style="left:0;width:{w:.2f}%"></span></div>'
                f'<div class="pct num"></div><div class="run num">{v:.1f}%</div></div>')
    body = "".join(row(c, v, "focus-city" if c == city else "muted") for c, v in rows)
    body += row("Your property", yours, "focus")
    return f'<div class="dim">{body}</div>'


def range_dimension(lo: float, mid: float, hi: float) -> str:
    return f"""
<div class="range">
  <div class="range-line"><span class="seg"></span><span class="mid"></span></div>
  <div class="range-labels num"><span>{_fmt_price(lo)}</span><b>{_fmt_price(mid)}</b><span>{_fmt_price(hi)}</span></div>
</div>"""


def statement(rows: list[tuple[str, str, str]], head: tuple[str, str] = ("Item", "Value"),
              emphasize: set[int] | None = None) -> str:
    """rows: (label, value, hint)."""
    emphasize = emphasize or set()
    body = "".join(
        f'<tr class="{"em" if i in emphasize else ""}"><td>{escape(a)}'
        f'{f"<span class=hint>{escape(h)}</span>" if h else ""}</td><td class="v num">{escape(b)}</td></tr>'
        for i, (a, b, h) in enumerate(rows)
    )
    return f'<table class="stmt"><thead><tr><th>{head[0]}</th><th style="text-align:right">{head[1]}</th></tr></thead><tbody>{body}</tbody></table>'


def empty(html: str) -> str:
    return f'<div class="empty">{html}</div>'


# ── Plotly ──────────────────────────────────────────────────────────────

def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        font=dict(family=FONT, color=TEXT, size=13),
        paper_bgcolor=PAPER_RAISED, plot_bgcolor=PAPER_RAISED,
        margin=dict(l=12, r=12, t=12, b=12),
        hoverlabel=dict(bgcolor=PAPER_RAISED, bordercolor=INK, font=dict(family=FONT, color=TEXT, size=13)),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=INK, zerolinecolor=RULE, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=INK, zerolinecolor=RULE, tickfont=dict(color=TEXT_2))
    return fig
