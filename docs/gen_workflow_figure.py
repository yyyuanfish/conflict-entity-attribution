#!/usr/bin/env python3
"""Generate the README workflow diagram as a dependency-free SVG."""

from __future__ import annotations

from html import escape
from pathlib import Path


OUT = Path(__file__).resolve().parent / "workflow.svg"


def rect(x, y, w, h, fill, stroke="none", rx=18):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
    )


def text(x, y, body, size=22, weight=500, fill="#20303C", anchor="middle"):
    lines = str(body).split("\n")
    out = []
    for i, line in enumerate(lines):
        safe_line = escape(line)
        out.append(
            f'<text x="{x}" y="{y + i * size * 1.18}" text-anchor="{anchor}" '
            f'font-family="Inter, Avenir, Helvetica, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}">{safe_line}</text>'
        )
    return "\n".join(out)


def arrow(x1, y1, x2, y2, color="#20303C", dashed=False):
    dash = ' stroke-dasharray="9 8"' if dashed else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="4" stroke-linecap="round"{dash} '
        f'marker-end="url(#arrow-{color[1:]})"/>'
    )


def path_arrow(path_d, color="#20303C", dashed=False):
    dash = ' stroke-dasharray="9 8"' if dashed else ""
    return (
        f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="4" '
        f'stroke-linecap="round"{dash} marker-end="url(#arrow-{color[1:]})"/>'
    )


def box(x, y, w, h, fill, title, subtitle="", title_color="#20303C"):
    return "\n".join(
        [
            rect(x, y, w, h, fill, stroke="rgba(0,0,0,0.08)", rx=20),
            text(x + w / 2, y + 42, title, size=21, weight=750, fill=title_color),
            text(x + w / 2, y + 76, subtitle, size=14, weight=450, fill=title_color) if subtitle else "",
        ]
    )


def main():
    colors = {
        "ink": "#20303C",
        "muted": "#667085",
        "config": "#E9C46A",
        "harvest": "#2A9D8F",
        "merge": "#4D96FF",
        "model": "#E76F51",
        "output": "#7B61FF",
        "review": "#F4A261",
        "test": "#264653",
    }
    markers = "\n".join(
        f'''
        <marker id="arrow-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/>
        </marker>'''
        for c in colors.values()
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1040" viewBox="0 0 1800 1040">
  <defs>
    {markers}
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#20303C" flood-opacity="0.10"/>
    </filter>
  </defs>
  <rect width="1800" height="1040" fill="#FBFAF5"/>
  {text(80, 95, "Multilingual Pipeline for Conflict Entity Attribution", size=38, weight=800, anchor="start")}
  {text(80, 145, "Wikidata/Wikipedia entities → conflict-side labels → figures, reports, and human review.", size=22, weight=450, fill=colors["muted"], anchor="start")}

  <g opacity="0.85">
    {rect(60, 210, 250, 690, "#FFF4CC")}
    {rect(345, 210, 285, 690, "#E8F6F1")}
    {rect(665, 210, 285, 690, "#EAF2FF")}
    {rect(985, 210, 285, 690, "#F3EDFF")}
    {rect(1305, 210, 255, 690, "#FFF1DE")}
  </g>

  {text(90, 250, "CONFIGURE", size=16, weight=800, fill=colors["muted"], anchor="start")}
  {text(375, 250, "HARVEST", size=16, weight=800, fill=colors["muted"], anchor="start")}
  {text(695, 250, "CLASSIFY", size=16, weight=800, fill=colors["muted"], anchor="start")}
  {text(1015, 250, "REPORT", size=16, weight=800, fill=colors["muted"], anchor="start")}
  {text(1335, 250, "REVIEW", size=16, weight=800, fill=colors["muted"], anchor="start")}

  <g filter="url(#shadow)">
    {box(95, 360, 190, 140, colors["config"], "config.json", "parties\nlanguages\npaths")}
    {box(95, 590, 190, 140, "#F6D365", "Gold labels", "researcher\nexamples")}

    {box(390, 300, 215, 120, colors["harvest"], "Wikidata", "SPARQL entities", "white")}
    {box(390, 485, 215, 120, "#43B3AE", "Navboxes", "Wikipedia links", "white")}
    {box(390, 670, 215, 120, "#74C69D", "Categories", "category crawl", "white")}

    {box(710, 340, 225, 135, colors["merge"], "Merge + enrich", "shared schema\nplace → country", "white")}
    {box(710, 545, 225, 135, colors["model"], "Attribution", "rule baseline\nXLM-R hybrid", "white")}
    {box(710, 735, 225, 112, "#F28482", "Regression", "11 known gaps", "white")}

    {box(1030, 300, 205, 120, colors["output"], "JSONL data", "classified entities", "white")}
    {box(1030, 485, 205, 120, "#8E7CFF", "Figures", "heatmaps + Venn", "white")}
    {box(1030, 670, 205, 120, "#A389F4", "Reports", "scores + summaries", "white")}

    {box(1340, 370, 210, 135, colors["review"], "Manual review", "low-confidence\nCSV queue")}
    {box(1340, 575, 210, 135, "#F6BD60", "Evaluate", "accuracy + kappa")}
    {box(1340, 760, 210, 112, colors["test"], "Tests", "54 unit tests\n1 expected failure", "white")}
  </g>

  {arrow(275, 428, 390, 360, colors["config"])}
  {arrow(275, 428, 390, 545, colors["config"])}
  {arrow(275, 428, 390, 730, colors["config"])}
  {arrow(590, 360, 710, 405, colors["harvest"])}
  {arrow(590, 545, 710, 405, colors["harvest"])}
  {arrow(590, 730, 710, 405, colors["harvest"])}
  {arrow(810, 470, 810, 545, colors["merge"])}
  {arrow(810, 675, 810, 735, colors["model"])}
  {arrow(910, 610, 1030, 360, colors["model"])}
  {arrow(910, 610, 1030, 545, colors["model"])}
  {arrow(910, 610, 1030, 730, colors["model"])}
  {arrow(1220, 360, 1340, 435, colors["output"])}
  {arrow(1430, 500, 1430, 575, colors["review"])}
  {arrow(1430, 705, 1430, 760, colors["review"])}
  {path_arrow("M 1340 642 C 1180 955 510 965 285 660", colors["review"], dashed=True)}

  <g>
    {text(95, 960, "4,063", size=34, weight=800, anchor="start")}
    {text(205, 960, "classified entities", size=17, weight=450, fill=colors["muted"], anchor="start")}
    {text(460, 960, "3 sources", size=34, weight=800, anchor="start")}
    {text(625, 960, "Wikidata + Wikipedia", size=17, weight=450, fill=colors["muted"], anchor="start")}
    {text(890, 960, "11/11", size=34, weight=800, anchor="start")}
    {text(1015, 960, "known gaps fixed", size=17, weight=450, fill=colors["muted"], anchor="start")}
    {text(1265, 960, "80", size=34, weight=800, anchor="start")}
    {text(1325, 960, "manual review samples", size=17, weight=450, fill=colors["muted"], anchor="start")}
  </g>
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
