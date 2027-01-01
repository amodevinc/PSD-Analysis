"""Refresh the README figures and the data in the stand-alone HTML explorer."""

import argparse
import json
from html import escape
from pathlib import Path

from reliability import LOCATIONS, YEARS, read_curves

DOCS = Path(__file__).with_name("docs")
PAIR = ("Entry/Exit Sensor", "Obstacle Sensor")
INK, MUTED, PAPER = "#f5f7fa", "#b3c3d2", "#0c1724"
GOLD, AQUA = "#ffb650", "#54dbe6"


def label(x, y, text, size, color=INK, anchor="start", weight=400):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
    )


def figure(curves, mobile=False):
    """Display equal two-year intervals, so duration stays fixed as age changes."""
    w, h = (440, 455) if mobile else (960, 470)
    left, right = (86, 386) if mobile else (143, 870)
    top, base = (166, 386) if mobile else (185, 397)
    px = (left, (left + right) // 2, right)
    intervals = [(1, 3), (3, 5), (5, 7)]

    def ys(risk):
        return round(base - risk * (base - top) / 0.60, 2)

    small = 15 if mobile else 20
    heading = "Failure risk over the next two years"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{heading}</title>',
        '<desc id="desc">Estimated risk given survival to the start of each interval. From years 3 to 5, entry and exit sensors have a 47.8% chance of failure and obstacle sensors 23.6%.</desc>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
        f'<rect width="{w}" height="{h}" rx="12" fill="{PAPER}"/>',
        label(
            18 if mobile else 32,
            39 if mobile else 48,
            heading,
            23 if mobile else 32,
            weight=650,
        ),
        label(
            18 if mobile else 32,
            66 if mobile else 81,
            "For components still working at the start of each interval",
            15 if mobile else 20,
            MUTED,
        ),
    ]
    for j, (col, title) in enumerate(
        ((GOLD, "Entry/exit sensor"), (AQUA, "Obstacle sensor"))
    ):
        x = (26 if mobile else 42) + j * (202 if mobile else 246)
        y = 103 if mobile else 119
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="7" fill="{col}"/>'
            if j == 0
            else f'<rect x="{x - 7}" y="{y - 7}" width="14" height="14" fill="{col}"/>'
        )
        lines.append(
            label(x + 17, y + (5 if mobile else 6), title, small + 1, col, weight=600)
        )
    r = 62 if mobile else 109
    lines.append(
        f'<rect x="{px[1] - r}" y="{top - 33}" width="{2 * r}" height="{base - top + 81}" rx="8" fill="#1b3043"/>'
    )
    for pct in (0, 20, 40, 60):
        y = ys(pct / 100)
        lines.append(
            f'<path d="M{left - (28 if mobile else 45)} {y}H{right + 20}" stroke="#385064" stroke-width="1"/>'
        )
        lines.append(
            label(
                44 if mobile else 77,
                y + 5,
                f"{pct}%",
                small - 2 if mobile else small - 1,
                MUTED,
                "end",
            )
        )
    for i, (a, b) in enumerate(intervals):
        lines.append(
            label(
                px[i],
                base + 33,
                f"Years {a}–{b}",
                small + 1,
                INK if i == 1 else MUTED,
                "middle",
                650 if i == 1 else 450,
            )
        )
    for i, (name, col) in enumerate(zip(PAIR, (GOLD, AQUA))):
        row = curves[name, "Overall"]
        values = [row.risk(a, b) for a, b in intervals]
        coords = " ".join(f"{x},{ys(p)}" for x, p in zip(px, values))
        lines.append(
            f'<polyline points="{coords}" fill="none" stroke="{col}" stroke-width="{3 if mobile else 4}" stroke-linejoin="round"/>'
        )
        for j, (x, p) in enumerate(zip(px, values)):
            y = ys(p)
            back = "#1b3043" if j == 1 else PAPER
            if i == 0:
                lines.append(
                    f'<circle cx="{x}" cy="{y}" r="7" fill="{back}" stroke="{col}" stroke-width="4"/>'
                )
            else:
                lines.append(
                    f'<rect x="{x - 6}" y="{y - 6}" width="12" height="12" fill="{back}" stroke="{col}" stroke-width="4"/>'
                )
            shift = (-16 if i == 0 else 32) if mobile else (-20 if i == 0 else 40)
            lines.append(
                f'<g stroke="{back}" stroke-width="5" stroke-linejoin="round" paint-order="stroke">'
            )
            lines.append(
                label(
                    x,
                    round(y + shift, 2),
                    f"{p:.1%}",
                    (20 if mobile else 26) + (2 if j == 1 else 0),
                    col,
                    "middle",
                    650,
                )
            )
            lines.append("</g>")
    return "\n".join(lines + ["</svg>", ""])


def outputs():
    curves = read_curves()
    yield DOCS / "risk.svg", figure(curves)
    yield DOCS / "risk-mobile.svg", figure(curves, True)
    payload = {"years": YEARS, "locations": LOCATIONS, "series": []}
    for c in curves.values():
        payload["series"].append(
            {
                "name": c.component,
                "location": c.location,
                "count": c.records,
                "survival": c.survival,
            }
        )
    path = DOCS / "explorer.html"
    marker = '<script id="curves" type="application/json">'
    left, tail = path.read_text(encoding="utf-8").split(marker, 1)
    _, right = tail.split("</script>", 1)
    encoded = json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False
    ).replace("<", r"\u003c")
    yield path, left + marker + "\n" + encoded + "\n</script>" + right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update the figures and explorer in place"
    )
    args = parser.parse_args()
    for dest, text in outputs():
        if args.write:
            dest.write_text(text, encoding="utf-8")
        elif not dest.exists() or dest.read_text(encoding="utf-8") != text:
            raise SystemExit(
                f"Stale output in {dest.name}. Run python3 build_explorer.py --write"
            )
        print("WROTE" if args.write else "PASS", dest.name)


if __name__ == "__main__":
    main()
