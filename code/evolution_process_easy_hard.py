import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

# --------------------------
# Global Style
# --------------------------
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 16,
        "axes.labelsize": 22,
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "axes.linewidth": 1.0,
    }
)

# --------------------------
# Data
# --------------------------
ROOT = Path("/Applications/codes/nc-writting/nc-writting")
rows = [json.loads(l) for l in open(ROOT / "evolution_easy_hard.jsonl")]

x      = np.array([r["step"]       for r in rows])
acc    = [r["cumul_acc"]           for r in rows]
risk   = [int(r["risk_count"])     for r in rows]
tool   = [int(r["tool_count"])     for r in rows]
reuse  = [r["reuse_rate"]          for r in rows]

fig, axes = plt.subplots(1, 4, figsize=(20, 4.2), constrained_layout=True)

# ====================================================
# (a) Cumulative Accuracy
# ====================================================
ax = axes[0]

ax.plot(x, acc, "-o", color="#2E77BB", linewidth=2.6, markersize=8)

for xx, yy in zip(x, acc):
    ax.text(xx, yy + 0.35, f"{yy:.1f}", fontsize=12, fontweight="bold", ha="center")

ax.set_title("(a) Cumulative Accuracy")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Accuracy (%)")
ax.grid(True, alpha=0.25)

# ====================================================
# (b) Risk Knowledge
# ====================================================
ax = axes[1]

ax.plot(x, risk, "-s", color="#D11C1C", linewidth=2.6, markersize=8)

for xx, yy in zip(x, risk):
    ax.text(xx, yy + 0.6, str(yy), fontsize=12, fontweight="bold", ha="center")

ax.set_title("(b) Risk Knowledge")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Risk Categories")
ax.grid(True, alpha=0.25)

# ====================================================
# (c) Tool Library Size
# ====================================================
ax = axes[2]

ax.plot(x, tool, "-^", color="#2B9348", linewidth=2.6, markersize=8)

for xx, yy in zip(x, tool):
    ax.text(xx, yy + 1.5, str(yy), fontsize=12, fontweight="bold", ha="center")

ax.set_title("(c) Tool Library Size")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Tool Count")
ax.grid(True, alpha=0.25)

# ====================================================
# (d) Tool Reuse Rate
# ====================================================
ax = axes[3]

ax.plot(x, reuse, "-D", color="#6A51A3", linewidth=2.6, markersize=8)

for xx, yy in zip(x, reuse):
    offset = 2 if yy < np.mean(reuse) else -4
    ax.text(xx, yy + offset, f"{yy:.1f}", fontsize=12, fontweight="bold", ha="center")

ax.set_title("(d) Tool Reuse Rate")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Reuse Rate (%)")
ax.grid(True, alpha=0.25)

plt.savefig(ROOT / "code" / "evolution_process_easy_hard.pdf",
            dpi=400, bbox_inches="tight")
plt.savefig(ROOT / "code" / "evolution_process_easy_hard.png",
            dpi=200, bbox_inches="tight")
print(f"Saved -> {ROOT / 'code' / 'evolution_process_easy_hard.pdf'}")
