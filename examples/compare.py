"""Plot two aligned CARE traces as a standalone SVG. Requires only Python."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from xml.etree.ElementTree import Element, ElementTree, SubElement


def summarize(path: Path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line in source:
            r = json.loads(line)
            groups[(r["time"], r["split"])].append(
                (r["recall"], fmean(r["thresholds"]), r["size"])
            )
    return {
        key: tuple(fmean(col) for col in zip(*group, strict=True))
        for key, group in groups.items()
    }


def compare(online: Path, frozen: Path, output: Path):
    series = [summarize(online), summarize(frozen)]
    if not series[0] or list(series[0]) != list(series[1]):
        raise ValueError("use nonempty traces with matching times and splits")
    if output.suffix != ".svg":
        raise ValueError("choose an SVG output")
    keys = list(series[0])
    doc = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 960 702",
        **{"font-family": "system-ui, sans-serif", "font-size": "14"},
    )
    SubElement(doc, "title").text = "CARE | Online and frozen calibration"
    SubElement(doc, "rect", width="960", height="702", fill="white")
    ink = "#162842"

    def label(x, y, s, color=ink, size=14):
        SubElement(
            doc, "text", x=str(x), y=str(y), fill=color, **{"font-size": str(size)}
        ).text = str(s)

    def xpos(i):
        return 115 + 790 * i / max(1, len(keys) - 1)

    label(34, 45, "CARE  /  Recommendation sets over time", size=24)
    colors = ["#007866", "#bc4a21"]
    for i, name in enumerate(("Online", "Frozen")):
        label(720 + i * 105, 44, "● " + name, colors[i], 16)
    first_test = next((i for i, k in enumerate(keys) if k[1] == "test"), None)
    if first_test is not None:
        x = xpos(first_test)
        SubElement(
            doc, "rect", x=str(x), y="84", width=str(918 - x), height="541", fill="#eff5fa"
        )
        label(min(x + 5, 829), 77, "Test begins", size=12)
    for m, title in enumerate(("Recall", "Mean expert threshold", "Mean set size")):
        top = 115 + 189 * m
        label(34, top - 14, title, size=16)
        vals = [s[k][m] for s in series for k in keys]
        lo, hi = min(0, min(vals)), max(1, max(vals))

        def ypos(value, top=top, lo=lo, hi=hi):
            return top + 130 * (hi - value) / (hi - lo)

        for tick in (lo, (hi + lo) / 2, hi):
            y = ypos(tick)
            label(42, y + 4, f"{tick:.2f}", "#506780", 12)
            SubElement(doc, "path", d=f"M115 {y}h790", stroke="#dfe7ef")
        for j, s in enumerate(series):
            coords = [(xpos(i), ypos(s[k][m])) for i, k in enumerate(keys)]
            SubElement(
                doc,
                "polyline",
                points=" ".join(f"{x},{y}" for x, y in coords),
                fill="none",
                stroke=colors[j],
                **{"stroke-width": "2.4", "stroke-linejoin": "round"},
            )
            for key, (x, y) in zip(keys, coords, strict=True):
                dot = SubElement(doc, "circle", cx=str(x), cy=str(y), r="2.4", fill=colors[j])
                SubElement(dot, "title").text = f"t={key[0]}  {s[key][m]:.4f}"
    for i in sorted({round(n * (len(keys) - 1) / 5) for n in range(6)}):
        label(xpos(i) - 6, 654, keys[i][0], size=12)
    label(
        36,
        684,
        "One point per timestamp, equally spaced. Hover over a point for its value.",
        "#506780",
        13,
    )
    ElementTree(doc).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("online", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument("output", type=Path)
    compare(**vars(p.parse_args()))
