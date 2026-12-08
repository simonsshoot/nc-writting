import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

# --------------------------
# Global Style (matching evolution.py)
# --------------------------
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 16,
        "axes.labelsize": 20,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "axes.linewidth": 1.0,
    }
)

ROOT = Path("/Applications/codes/nc-writting/nc-writting")

# --------------------------
# Data loading
# --------------------------
# Descending-difficulty (harder first) — from evolution.py hardcoded values
x_desc   = np.array([30, 60, 90, 120, 150, 180, 210, 240, 250])
acc_desc  = [86.7, 88.3, 88.9, 90.8, 92.0, 93.3, 93.8, 94.2, 94.4]
risk_desc = [4, 4, 4, 6, 15, 15, 17, 17, 17]
tool_desc = [21, 32, 44, 54, 66, 73, 81, 83, 84]
reuse_desc= [55.8, 69.4, 76.2, 85.7, 79.4, 79.2, 80.5, 82.0, 81.9]

# Ascending-difficulty (easy-to-hard)
rows_eh = [json.loads(l) for l in open(ROOT / "evolution_easy_hard.jsonl")]
x_asc    = np.array([r["step"] for r in rows_eh])
acc_asc  = [r["cumul_acc"]     for r in rows_eh]
risk_asc = [int(r["risk_count"]) for r in rows_eh]
tool_asc = [int(r["tool_count"]) for r in rows_eh]
reuse_asc= [r["reuse_rate"]     for r in rows_eh]

# Random shuffle
rows_sh = [json.loads(l) for l in open(ROOT / "evolution_shuffle.jsonl")]
x_shuf   = np.array([r["step"] for r in rows_sh])
acc_shuf = [r["cumul_acc"]     for r in rows_sh]
risk_shuf= [int(r["risk_count"]) for r in rows_sh]
tool_shuf= [int(r["tool_count"]) for r in rows_sh]
reuse_shuf=[r["reuse_rate"]     for r in rows_sh]

# --------------------------
# Colors per row
# --------------------------
C_DESC  = "#2E77BB"
C_ASC   = "#D11C1C"
C_SHUF  = "#2B9348"

# --------------------------
# Figure: 3 rows x 4 columns
# --------------------------
fig, axes = plt.subplots(3, 4, figsize=(20, 12.5))
fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.06,
                    hspace=0.38, wspace=0.30)

def plot_row(row_axes, x, acc, risk, tool, reuse, color, row_label):
    markers = ["-o", "-s", "-^", "-D"]
    titles = ["(a) Cumulative Accuracy", "(b) Risk Knowledge",
              "(c) Tool Library Size", "(d) Tool Reuse Rate"]
    ylabels = ["Accuracy (%)", "# Risk Categories", "Tool Count", "Reuse Rate (%)"]
    datasets = [acc, risk, tool, reuse]
    fmts = ["{:.1f}", "{:d}", "{:d}", "{:.1f}"]

    for i, ax in enumerate(row_axes):
        data = datasets[i]
        ax.plot(x, data, markers[i], color=color, linewidth=2.6, markersize=7.5)

        for xx, yy in zip(x, data):
            if i == 0:
                txt = f"{yy:.1f}"
                dy = 0.35
            elif i == 1:
                txt = str(int(yy))
                dy = 0.5
            elif i == 2:
                txt = str(int(yy))
                dy = 1.2
            else:
                txt = f"{yy:.1f}"
                dy = 2.0 if yy < np.mean(data) else -3.5
            ax.text(xx, yy + dy, txt, fontsize=10, fontweight="bold",
                    ha="center", color=color)

        ax.set_xlabel("Samples Processed")
        ax.set_ylabel(ylabels[i])
        ax.set_title(titles[i] if row_axes is axes[0] else "")
        ax.grid(True, alpha=0.25)

    # Row label on leftmost panel
    row_axes[0].annotate(row_label, xy=(0, 0.5),
                         xycoords="axes fraction",
                         xytext=(-55, 0), textcoords="offset points",
                         fontsize=16, fontweight="bold",
                         rotation=90, va="center", ha="center",
                         color=color)

plot_row(axes[0], x_desc, acc_desc, risk_desc, tool_desc, reuse_desc,
         C_DESC, "Descending")
plot_row(axes[1], x_asc, acc_asc, risk_asc, tool_asc, reuse_asc,
         C_ASC, "Ascending")
plot_row(axes[2], x_shuf, acc_shuf, risk_shuf, tool_shuf, reuse_shuf,
         C_SHUF, "Random")

plt.savefig(ROOT / "code" / "evolution_order_combined.pdf",
            dpi=400, bbox_inches="tight")
plt.savefig(ROOT / "code" / "evolution_order_combined.png",
            dpi=200, bbox_inches="tight")
print(f"Saved -> {ROOT / 'code' / 'evolution_order_combined.pdf'}")
