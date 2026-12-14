"""README hero figure: the paper's final test loss for the three model families (numbers from the README table).

    python docs/make_hero_figure.py docs/media/paper_results.png
"""

import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Köster & Uchida, Phys. Rev. Applied 26, 024051 (2026): final test cross-entropy in nats per character
RESULTS = [
    ("Classic reservoir\n(linear readout only)", 1.81, "#9ecae1"),
    ("Attention-enhanced reservoir\n(readout network only)", 1.73, "#3182bd"),
    ("Transformer\n(everything trained)", 1.67, "#e6550d"),
]

out = sys.argv[1] if len(sys.argv) > 1 else "paper_results.png"
fig, ax = plt.subplots(figsize=(8.0, 3.0), dpi=120)
names = [r[0] for r in RESULTS]
bpc = [r[1] / math.log(2) for r in RESULTS]
ys = range(len(RESULTS))
ax.scatter(bpc, ys, s=160, color=[r[2] for r in RESULTS], zorder=3)
for y, b, (_, nats, _) in zip(ys, bpc, RESULTS, strict=True):
    ax.text(b + 0.012, y, f"{b:.2f} bpc  ({nats:.2f} nats)", va="center", fontsize=9)
ax.set_yticks(list(ys), names)
ax.grid(axis="x", color="0.9", zorder=0)
ax.set_ylim(len(RESULTS) - 0.5, -0.5)
ax.set_xlim(2.3, 2.75)
ax.set_xlabel("test loss, bits per character (lower is better)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Next-character prediction on the complete works of Shakespeare", fontsize=10)
fig.text(0.99, 0.01, "Köster & Uchida, Phys. Rev. Applied 26, 024051 (2026)", ha="right", fontsize=7, color="0.4")
fig.tight_layout()
fig.savefig(out, dpi=120)
