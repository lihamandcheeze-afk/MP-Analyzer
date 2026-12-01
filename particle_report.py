"""Shared result views for the particle GUIs (particle_app.py for Gradio, streamlit_app.py for Streamlit).

Turns the analyzer's per-particle records into tables and self-contained HTML/SVG: stat cards, a composition pie and a
size histogram. Styles use Gradio's theme variables with neutral fallbacks, so they render in either app and in dark mode.
"""

import numpy as np
import pandas as pd

from sem_live_analyzer import CATEGORY_COLORS, describe_detection

CATEGORIES = list(CATEGORY_COLORS)
TABLE_COLUMNS = [
    "particle_id",
    "class",
    "material_category",
    "shape_type",
    "confidence_pct",
    "length_um",
    "width_um",
    "area_um2",
    "aspect_ratio",
    "circularity",
    "est_mass_ug",
]

_BORDER = "var(--border-color-primary, rgba(128, 128, 128, 0.3))"
_FILL = "var(--block-background-fill, rgba(128, 128, 128, 0.05))"
_TEXT = "var(--body-text-color, inherit)"
_SUBDUED = "var(--body-text-color-subdued, rgba(128, 128, 128, 1))"
CSS = f"""
.stat-row {{display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin-bottom: 10px}}
.stat {{border: 1px solid {_BORDER}; border-radius: 10px; padding: 10px 14px; background: {_FILL}}}
.stat .value {{font-size: 1.7rem; font-weight: 600; color: {_TEXT}; line-height: 1.2}}
.stat .label {{font-size: 0.85rem; color: {_SUBDUED}; display: flex; align-items: center; gap: 6px}}
.swatch {{width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex: none}}
.verdict {{border: 1px solid {_BORDER}; border-radius: 10px; padding: 10px 14px; margin-bottom: 10px; background: {_FILL}; color: {_TEXT}}}
.verdict b {{font-size: 1.05rem}}
.verdict span {{color: {_SUBDUED}; font-size: 0.85rem}}
.legend {{display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.85rem; color: {_SUBDUED}; padding: 4px 2px}}
.legend div {{display: flex; align-items: center; gap: 6px}}
.size-chart {{width: 100%; height: auto; font-size: 10px}}
.size-chart text {{fill: {_SUBDUED}}}
.size-chart .grid {{stroke: {_BORDER}; stroke-width: 1}}
.size-chart rect:hover {{opacity: 0.8}}
.pie-grid {{display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px}}
.pie-card {{border: 1px solid {_BORDER}; border-radius: 10px; padding: 10px 14px; background: {_FILL}; margin-bottom: 10px}}
.pie-title {{font-size: 0.85rem; color: {_TEXT}; font-weight: 600; margin-bottom: 6px; overflow-wrap: anywhere}}
.pie-body {{display: flex; align-items: center; gap: 14px; min-width: 0}}
.pie {{width: 96px; height: 96px; flex: none}}
.pie path, .pie circle {{stroke: var(--block-background-fill, transparent); stroke-width: 2}}
.pie path:hover, .pie circle:hover {{opacity: 0.8}}
.pie-legend {{display: grid; gap: 4px; font-size: 0.85rem; color: {_SUBDUED}; flex: 1; min-width: 0}}
.pie-legend div {{display: grid; grid-template-columns: 11px minmax(0, 1fr) auto 2.6em; align-items: center; gap: 6px; white-space: nowrap}}
.pie-legend span:nth-child(2) {{overflow: hidden; text-overflow: ellipsis}}
.pie-legend b {{color: {_TEXT}; text-align: right}}
.pie-legend .pct {{text-align: right}}
.chart-empty {{color: {_SUBDUED}; font-size: 0.9rem; padding: 20px 0}}
"""

ABOUT = """
### What it detects
| Class | Category | Training data |
| --- | --- | --- |
| microplastic_fragment | Microplastic | Real: 2,010 stereo-microscope filter images ([Hugging Face](https://huggingface.co/datasets/andreusv/Microplastic-Fragments-WWTP-Dataset)) |
| microplastic_fiber, _film, _pellet | Microplastic | Synthetic particles drawn onto real images |
| mineral_silt | Mineral / Inorganic | Synthetic |
| organic_diatom | Organic Matter | Real: 429 light-microscope images ([Zenodo](https://doi.org/10.5281/zenodo.21295927)) |

### How accurate it is
Mask mAP50 on the held-out test set: **0.83** overall; fragment 0.74, fiber 0.94, film 0.98, pellet 0.96, silt 0.51, diatom 0.86.
Scores for the synthetic classes show the model learned their shapes, not how well it finds real particles of those kinds.
It has not yet been tested on a labeled set of real SEM scans.

### Limits
- **Not a safety rating.** Imaging misses particles below the microscope's resolution and cannot identify the polymer.
- **Sizes need calibration.** Set microns per pixel for your microscope and magnification; the default of 1.0 is a placeholder.
- **Concentration is an estimate**, assuming 1 L of water filtered through a 25 mm filter and that this image represents the whole filter.
- **Noisy images reduce accuracy sharply.** Use the cleanest scan or photo you can.
"""


def swatch(category):
    return f'<span class="swatch" style="background:{CATEGORY_COLORS[category]}"></span>'


LEGEND = '<div class="legend">' + "".join(f"<div>{swatch(c)}{c}</div>" for c in CATEGORIES) + "</div>"


def particle_frame(particles):
    df = pd.DataFrame(particles)
    if len(df):
        df["class"] = df["class_name"].where(
            df["class_name"] != "", df["class_name2"]
        )  # analyzer splits classes into two columns
    return df


def category_counts(df):
    return {c: int((df["material_category"] == c).sum()) if len(df) else 0 for c in CATEGORIES}


def image_summary(name, df):
    """One row of the batch results table."""
    counts = category_counts(df)
    return {
        "Image": name,
        "Result": describe_detection(counts["Microplastic"]),
        **counts,
        "All particles": len(df),
        "Est. microplastic mg/L": round(float(df["sample_est_ppm"].iloc[0]), 3) if len(df) else 0.0,
    }


def stats_html(df):
    counts = category_counts(df)
    mg_l = df["sample_est_ppm"].iloc[0] if len(df) else 0.0
    cards = [(f"{swatch(c)}{c}", counts[c]) for c in CATEGORIES] + [
        ("All particles", len(df)),
        ("Est. microplastic mg/L", f"{mg_l:.3f}"),
    ]
    return (
        f'<div class="verdict"><b>{describe_detection(counts["Microplastic"])}</b><br><span>Detection result only, not a '
        "drinking-water safety rating. Imaging cannot see particles below the microscope's resolution or identify polymers.</span></div>"
        '<div class="stat-row">'
        + "".join(
            f'<div class="stat"><div class="label">{label}</div><div class="value">{value}</div></div>'
            for label, value in cards
        )
        + "</div>"
    )


def pie_chart(counts, title):
    """SVG pie of particle counts per category, with a legend of counts and shares and a hover tooltip per slice."""
    total = sum(counts.values())
    if not total:
        return f'<div class="pie-card"><div class="pie-title">{title}</div><div class="chart-empty">No particles detected.</div></div>'
    r, c, slices, angle = 60, 64, [], -np.pi / 2  # start at 12 o'clock, go clockwise
    for category in CATEGORIES:
        n = counts[category]
        if not n:
            continue
        tip = f"<title>{category}: {n} ({n / total:.0%})</title>"
        if n == total:  # a single category fills the circle; an arc path cannot draw 360 degrees
            slices.append(f'<circle cx="{c}" cy="{c}" r="{r}" fill="{CATEGORY_COLORS[category]}">{tip}</circle>')
            continue
        end = angle + 2 * np.pi * n / total
        x1, y1, x2, y2 = c + r * np.cos(angle), c + r * np.sin(angle), c + r * np.cos(end), c + r * np.sin(end)
        large = int(end - angle > np.pi)
        slices.append(
            f'<path d="M{c},{c} L{x1:.2f},{y1:.2f} A{r},{r} 0 {large} 1 {x2:.2f},{y2:.2f} Z" fill="{CATEGORY_COLORS[category]}">{tip}</path>'
        )
        angle = end
    legend = "".join(
        f'<div>{swatch(cat)}<span>{cat}</span><b>{counts[cat]}</b><span class="pct">{counts[cat] / total:.0%}</span></div>'
        for cat in CATEGORIES
    )
    return (
        f'<div class="pie-card"><div class="pie-title">{title}</div><div class="pie-body">'
        f'<svg viewBox="0 0 {2 * c} {2 * c}" class="pie" role="img" aria-label="{title}: particle composition">{"".join(slices)}</svg>'
        f'<div class="pie-legend">{legend}</div></div></div>'
    )


def class_summary(df):
    if not len(df):
        return pd.DataFrame(columns=["Category", "Class", "Count", "Median length (µm)", "Total area (µm²)"])
    g = df.groupby(["material_category", "class"])
    out = pd.DataFrame(
        {
            "Count": g.size(),
            "Median length (µm)": g["length_um"].median().round(1),
            "Total area (µm²)": g["area_um2"].sum().round(0),
        }
    )
    return (
        out.reset_index()
        .rename(columns={"material_category": "Category", "class": "Class"})
        .sort_values("Count", ascending=False)
    )


def size_chart(df):
    """SVG histogram of particle length, bars stacked by category, with a hover tooltip on every segment."""
    if not len(df):
        return '<div class="chart-empty">No particles to chart.</div>'
    edges = np.unique(np.histogram_bin_edges(df["length_um"], bins=min(10, max(3, len(df) // 4))).round(0))
    if len(edges) < 2:
        edges = np.array([df["length_um"].min(), df["length_um"].max() + 1])
    labels = [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(edges[:-1], edges[1:])]
    bins = pd.cut(df["length_um"], edges, labels=labels, include_lowest=True)
    counts = pd.crosstab(bins, df["material_category"]).reindex(index=labels, columns=CATEGORIES, fill_value=0)

    w, h, left, bottom, top = 560, 230, 34, 30, 8
    plot_w, plot_h = w - left - 6, h - bottom - top
    step = max(1, int(np.ceil(counts.sum(1).max() / 4)))
    y_max = step * 4
    slot = plot_w / len(labels)
    bar = min(48, slot * 0.7)
    parts = []
    for i in range(5):  # recessive gridlines and y labels
        y = top + plot_h - plot_h * i / 4
        parts.append(f'<line x1="{left}" x2="{w - 6}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 3:.1f}" text-anchor="end">{step * i}</text>')
    for j, label in enumerate(labels):
        x = left + slot * j + (slot - bar) / 2
        base = top + plot_h
        for category in CATEGORIES:
            n = int(counts.loc[label, category])
            if not n:
                continue
            seg = plot_h * n / y_max
            parts.append(
                f'<rect x="{x:.1f}" y="{base - seg + 1:.1f}" width="{bar:.1f}" height="{max(seg - 2, 1):.1f}" rx="2" '
                f'fill="{CATEGORY_COLORS[category]}"><title>{category}, {label} µm: {n} particle{"s" * (n != 1)}</title></rect>'
            )
            base -= seg
        parts.append(f'<text x="{x + bar / 2:.1f}" y="{h - 12}" text-anchor="middle">{label}</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" class="size-chart" role="img" aria-label="Histogram of particle length by category">'
        + "".join(parts)
        + "</svg>"
    )
