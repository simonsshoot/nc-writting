import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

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

ROOT = Path("/Applications/codes/nc-writting/nc-writting")

# --- Harder-sample first (original main result) ---
x_H     = np.array([30, 60, 90, 120, 150, 180, 210, 240, 250])
acc_H   = [86.7, 88.3, 88.9, 90.8, 92.0, 93.3, 93.8, 94.2, 94.4]
risk_H  = [4, 4, 4, 6, 15, 15, 17, 17, 17]
tool_H  = [21, 32, 44, 54, 66, 73, 81, 83, 84]
reuse_H = [55.8, 69.4, 76.2, 85.7, 79.4, 79.2, 80.5, 82.0, 81.9]

# --- Easy-to-hard ---
rows_EH = [json.loads(l) for l in open(ROOT / "evolution_easy_hard.jsonl")]
x_EH     = np.array([r["step"]       for r in rows_EH])
acc_EH   = [r["cumul_acc"]           for r in rows_EH]
risk_EH  = [int(r["risk_count"])     for r in rows_EH]
tool_EH  = [int(r["tool_count"])     for r in rows_EH]
reuse_EH = [r["reuse_rate"]          for r in rows_EH]

# --- Shuffled (random order) ---
rows_S = [json.loads(l) for l in open(ROOT / "evolution_shuffle.jsonl")]
x_S      = np.array([r["step"]       for r in rows_S])
acc_S    = [r["cumul_acc"]           for r in rows_S]
risk_S   = [int(r["risk_count"])     for r in rows_S]
tool_S   = [int(r["tool_count"])     for r in rows_S]
reuse_S  = [r["reuse_rate"]          for r in rows_S]

C_HARDER  = "#2E77BB"
C_EASYHRD = "#D11C1C"
C_SHUFFLE = "#2CA02C"

fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))

# ====================================================
# (a) Cumulative Accuracy
# ====================================================
ax = axes[0]

ax.plot(x_H,  acc_H, "-o", color=C_HARDER, linewidth=2.6, markersize=7.5,
        label="Harder-sample first")
ax.plot(x_EH, acc_EH, "--s", color=C_EASYHRD, linewidth=2.6, markersize=7.5,
        mfc="white", mec=C_EASYHRD, mew=1.6,
        label="Easy-to-hard")
ax.plot(x_S, acc_S, "-.D", color=C_SHUFFLE, linewidth=2.6, markersize=7.0,
        mfc="white", mec=C_SHUFFLE, mew=1.6,
        label="Shuffled (random)")

for xx, yy in zip(x_H, acc_H):
    ax.text(xx, yy + 0.35, f"{yy:.1f}", fontsize=10.5, fontweight="bold",
            ha="center", color=C_HARDER)
for xx, yy in zip(x_EH, acc_EH):
    ax.text(xx, yy - 1.05, f"{yy:.1f}", fontsize=10.5, fontweight="bold",
            ha="center", va="top", color=C_EASYHRD)
for xx, yy in zip(x_S, acc_S):
    ax.text(xx, yy - 1.8, f"{yy:.1f}", fontsize=9.5, fontweight="bold",
            ha="center", va="top", color=C_SHUFFLE)

ax.set_title("(a) Cumulative Accuracy")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Accuracy (%)")
ax.grid(True, alpha=0.25)

# ====================================================
# (b) Risk Knowledge Library Size
# ====================================================
ax = axes[1]

ax.plot(x_H,  risk_H, "-o", color=C_HARDER, linewidth=2.6, markersize=7.5)
ax.plot(x_EH, risk_EH, "--s", color=C_EASYHRD, linewidth=2.6, markersize=7.5,
        mfc="white", mec=C_EASYHRD, mew=1.6)
ax.plot(x_S, risk_S, "-.D", color=C_SHUFFLE, linewidth=2.6, markersize=7.0,
        mfc="white", mec=C_SHUFFLE, mew=1.6)

for xx, yy in zip(x_H, risk_H):
    ax.text(xx, yy + 0.45, str(int(yy)), fontsize=10.5, fontweight="bold",
            ha="center", color=C_HARDER)
for xx, yy in zip(x_EH, risk_EH):
    dy_local = -1.20 if int(yy) > 0 else 0.50
    va_local = "top" if int(yy) > 0 else "bottom"
    ax.text(xx, yy + dy_local, str(int(yy)), fontsize=10.5, fontweight="bold",
            ha="center", va=va_local, color=C_EASYHRD)
for xx, yy in zip(x_S, risk_S):
    ax.text(xx, yy - 1.5, str(int(yy)), fontsize=9.5, fontweight="bold",
            ha="center", va="top", color=C_SHUFFLE)

ax.set_title("(b) Risk Knowledge")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("# Risk Categories")
ax.grid(True, alpha=0.25)

# ====================================================
# (c) Tool Library Size
# ====================================================
ax = axes[2]

ax.plot(x_H,  tool_H, "-o", color=C_HARDER, linewidth=2.6, markersize=7.5)
ax.plot(x_EH, tool_EH, "--s", color=C_EASYHRD, linewidth=2.6, markersize=7.5,
        mfc="white", mec=C_EASYHRD, mew=1.6)
ax.plot(x_S, tool_S, "-.D", color=C_SHUFFLE, linewidth=2.6, markersize=7.0,
        mfc="white", mec=C_SHUFFLE, mew=1.6)

for xx, yy in zip(x_H, tool_H):
    ax.text(xx, yy + 1.30, str(int(yy)), fontsize=10.5, fontweight="bold",
            ha="center", color=C_HARDER)
for xx, yy in zip(x_EH, tool_EH):
    ax.text(xx, yy - 3.40, str(int(yy)), fontsize=10.5, fontweight="bold",
            ha="center", va="top", color=C_EASYHRD)
for xx, yy in zip(x_S, tool_S):
    ax.text(xx, yy - 4.5, str(int(yy)), fontsize=9.5, fontweight="bold",
            ha="center", va="top", color=C_SHUFFLE)

ax.set_title("(c) Tool Library Size")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Tool Count")
ax.grid(True, alpha=0.25)

# ====================================================
# (d) Tool Reuse Rate
# ====================================================
ax = axes[3]

ax.plot(x_H,  reuse_H, "-o", color=C_HARDER, linewidth=2.6, markersize=7.5)
ax.plot(x_EH, reuse_EH, "--s", color=C_EASYHRD, linewidth=2.6, markersize=7.5,
        mfc="white", mec=C_EASYHRD, mew=1.6)
ax.plot(x_S, reuse_S, "-.D", color=C_SHUFFLE, linewidth=2.6, markersize=7.0,
        mfc="white", mec=C_SHUFFLE, mew=1.6)

for xx, yy in zip(x_H, reuse_H):
    off_local = -3.0 if yy >= 80 else 2.0
    va_local  = "top" if yy >= 80 else "bottom"
    ax.text(xx, yy + off_local, f"{yy:.1f}", fontsize=10.5, fontweight="bold",
            ha="center", va=va_local, color=C_HARDER)
for xx, yy in zip(x_EH, reuse_EH):
    off_local = 2.0 if yy < 22 else -3.0
    va_local  = "bottom" if yy < 22 else "top"
    ax.text(xx, yy + off_local, f"{yy:.1f}", fontsize=10.5, fontweight="bold",
            ha="center", va=va_local, color=C_EASYHRD)
for xx, yy in zip(x_S, reuse_S):
    ax.text(xx, yy + 2.5, f"{yy:.1f}", fontsize=9.5, fontweight="bold",
            ha="center", va="bottom", color=C_SHUFFLE)

ax.set_title("(d) Tool Reuse Rate")
ax.set_xlabel("Samples Processed")
ax.set_ylabel("Reuse Rate (%)")
ax.grid(True, alpha=0.25)

# Shared legend
handles_lg, labels_lg = axes[0].get_legend_handles_labels()
fig.legend(handles_lg, labels_lg,
           loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.00),
           handlelength=2.8, handletextpad=0.6, columnspacing=2.4)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(ROOT / "code" / "evolution_order_combined_with_shuffle.pdf",
            dpi=400, bbox_inches="tight")
plt.savefig(ROOT / "code" / "evolution_order_combined_with_shuffle.png",
            dpi=200, bbox_inches="tight")
print(f"Saved -> {ROOT / 'code' / 'evolution_order_combined_with_shuffle.pdf'}")
