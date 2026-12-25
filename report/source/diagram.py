"""Block diagram of the pipelines for the report."""

import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#c2c2c2", "#191919", "#666666"
FILL = {"in": "#eef4fc", "cls": "#ffffff", "learn": "#fff1ea", "out": "#f2f2f2"}

rows = [
    ("Base-\nlines", [("gray", "uint8"), ("127, or Otsu\n+ open 3x3", "{0,1}")], "cls"),
    (
        "A",
        [
            ("ROI: gray>20,\nerode 15", "{0,1}"),
            ("red channel", "uint8"),
            ("contrast stretch\n1-99 %", "uint8"),
            ("Otsu inside ROI", "{0,1}"),
        ],
        "cls",
    ),
    (
        "B",
        [
            ("ROI", "{0,1}"),
            ("red channel", "uint8"),
            ("median 5x5", "uint8"),
            ("contrast stretch", "uint8"),
            ("Otsu inside ROI", "{0,1}"),
        ],
        "cls",
    ),
    (
        "C",
        [
            ("ROI - highlights\n(gray>=230)", "{0,1}"),
            ("B stages", "uint8"),
            ("Otsu", "{0,1}"),
            ("close, open\nellipse 9", "{0,1}"),
            ("fill holes, drop\n<500 px, largest", "{0,1}"),
        ],
        "cls",
    ),
    (
        "D",
        [
            ("resize 256", "uint8"),
            ("21 features\nper pixel", "float32"),
            ("logistic\nregression", "p in [0,1]"),
            ("resize 512,\np > 0.65", "{0,1}"),
            ("C morphology", "{0,1}"),
        ],
        "learn",
    ),
    (
        "F\n(final)",
        [
            ("resize 256", "uint8"),
            ("scale to\n[-1, 1]", "float32 [-1,1]"),
            ("U-Net\n1.9 M weights", "p in [0,1]"),
            ("resize 512,\np > 0.45", "{0,1}"),
            ("C morphology", "{0,1}"),
        ],
        "learn",
    ),
]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, len(rows) * 10 + 4)
ax.axis("off")
box_w, gap, x0 = 13.2, 1.8, 16.5
for r, (name, stages, kind) in enumerate(rows):
    y = (len(rows) - r - 1) * 10 + 4
    ax.text(
        0.5,
        y + 3.2,
        name,
        fontsize=7.5,
        weight="bold",
        linespacing=1.0,
        color=INK,
        va="center",
    )
    ax.add_patch(
        FancyBboxPatch(
            (7.0, y + 1.0),
            7.5,
            4.4,
            boxstyle="round,pad=0.2,rounding_size=0.8",
            fc=FILL["in"],
            ec=BLUE,
            lw=0.8,
        )
    )
    ax.text(10.75, y + 3.2, "RGB\nuint8", ha="center", va="center", fontsize=6.2, color=INK)
    x = x0
    prev = 14.5
    for label, dtype in stages:
        ax.annotate(
            "",
            (x, y + 3.2),
            (prev + 0.3, y + 3.2),
            arrowprops=dict(
                arrowstyle="-|>", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=6
            ),
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y + 1.0),
                box_w,
                4.4,
                boxstyle="round,pad=0.2,rounding_size=0.8",
                fc=FILL[kind],
                ec=ORANGE if kind == "learn" else GRAY,
                lw=0.8,
            )
        )
        ax.text(
            x + box_w / 2,
            y + 3.4,
            label,
            ha="center",
            va="center",
            fontsize=5.9,
            color=INK,
            linespacing=1.05,
        )
        ax.text(
            x + box_w / 2,
            y - 0.1,
            dtype,
            ha="center",
            va="center",
            fontsize=5.3,
            color=MUTED,
            style="italic",
        )
        prev = x + box_w
        x += box_w + gap
    ax.annotate(
        "",
        (prev + 2.0, y + 3.2),
        (prev + 0.3, y + 3.2),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, mutation_scale=6),
    )
    ax.text(prev + 2.4, y + 3.2, "mask", fontsize=6.2, va="center", color=INK)
ax.text(
    50,
    1.0,
    "Every mask -> measurement (count, area, box) -> decision "
    '"polyp detected" if count > 0.   Italic: data type and range after the stage.',
    ha="center",
    fontsize=6.2,
    color=MUTED,
)
fig.tight_layout(pad=0.2)
fig.savefig(OUT, dpi=300)
