import matplotlib.pyplot as plt
import numpy as np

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
x = np.array([30, 60, 90, 120, 150, 180, 210, 240, 250])

acc = [86.7, 88.3, 88.9, 90.8, 92.0, 93.3, 93.8, 94.2, 94.4]
risk = [4, 4, 4, 6, 15, 15, 17, 17, 17]
tool = [21, 32, 44, 54, 66, 73, 81, 83, 84]
reuse = [55.8, 69.4, 76.2, 85.7, 79.4, 79.2, 80.5, 82.0, 81.9]

fig, axes = plt.subplots(1, 4, figsize=(20, 4.2), constrained_layout=True)

# ====================================================
# (a)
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
# (b)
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
# (c)
# ====================================================
ax = axes[2]

ax.plot(x, tool, "-^", color="#2B9348", linewidth=2.6, markersize=8)

for xx, yy in zip(x, tool):
    ax.text(xx, yy + 1.2, str(yy), fontsize=12, fontweight="bold", ha="center")

ax.set_title("(c) Tool Library Size")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Tool Count")
ax.grid(True, alpha=0.25)

# ====================================================
# (d)
# ====================================================
ax = axes[3]

ax.plot(x, reuse, "-D", color="#6A51A3", linewidth=2.6, markersize=8)

for xx, yy in zip(x, reuse):
    offset = 2 if yy < 82 else -3
    ax.text(xx, yy + offset, f"{yy:.1f}", fontsize=12, fontweight="bold", ha="center")

ax.set_title("(d) Tool Reuse Rate")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Reuse Rate (%)")
ax.grid(True, alpha=0.25)

plt.savefig("evolution_process.pdf", dpi=400, bbox_inches="tight")
plt.savefig("evolution_process.png", dpi=200, bbox_inches="tight")
print("Saved -> evolution_process.pdf")
