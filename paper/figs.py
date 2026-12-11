import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.use14corefonts"]=True
matplotlib.rcParams["axes.unicode_minus"]=False
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "0.3",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

GREY = "0.55"
DARK = "0.15"

# ---------------------------------------------------------------- Figure 1
# E1 recall@5 with bootstrap CIs, plus the seed-only floor.
pol = ["static_global", "random", "static", "greedy_ig", "greedy_top5"]
lab = ["static\nglobal", "random", "static", "greedy\nIG", "greedy\ntop5"]
r5 = [0.606, 0.670, 0.721, 0.802, 0.807]
lo = [0.583, 0.649, 0.700, 0.785, 0.789]
hi = [0.630, 0.691, 0.742, 0.819, 0.824]

fig, ax = plt.subplots(figsize=(3.3, 2.0))
x = np.arange(len(pol))
err = np.array([np.array(r5) - np.array(lo), np.array(hi) - np.array(r5)])
cols = [GREY, GREY, GREY, DARK, DARK]
ax.bar(x, r5, color=cols, width=0.62, zorder=2)
ax.errorbar(x, r5, yerr=err, fmt="none", ecolor="0.0", elinewidth=0.8,
            capsize=2.5, capthick=0.8, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(lab)
ax.set_ylim(0.0, 0.95)
ax.set_ylabel("recall@5")
ax.yaxis.grid(True, color="0.9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.axhline(0.542, color="0.1", linestyle=(0, (4, 2)), linewidth=0.8, zorder=4)
fig.tight_layout(pad=0.3)
fig.savefig("fig_e1.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Gain in recall@5 when incidental findings can no longer answer broad
# questions. The non-adaptive floor gains far more than anything adaptive.
pol2 = ["random", "greedy_top5", "greedy_ig", "static", "static_global"]
lab2 = ["random", "greedy\ntop5", "greedy\nIG", "static", "static\nglobal"]
g = [0.019, 0.020, 0.034, 0.044, 0.159]
glo = [0.015, 0.015, 0.026, 0.035, 0.141]
ghi = [0.024, 0.026, 0.041, 0.053, 0.177]

fig, ax = plt.subplots(figsize=(3.3, 2.0))
y = np.arange(len(pol2))
err2 = np.array([np.array(g) - np.array(glo), np.array(ghi) - np.array(g)])
cols2 = [GREY, GREY, GREY, GREY, DARK]
ax.barh(y, g, color=cols2, height=0.6, zorder=2)
ax.errorbar(g, y, xerr=err2, fmt="none", ecolor="0.0", elinewidth=0.8,
            capsize=2.5, capthick=0.8, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(lab2)
ax.set_xlabel("gain in recall@5 (incidental findings isolated)", fontsize=7.5)
ax.set_xlim(0, 0.20)
ax.xaxis.grid(True, color="0.9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig("fig_mechanism.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# E4: cost against benefit. Questions to top 5 versus seconds per decision.
arms = ["greedy IG", "greedy top5", "MCTS d2, 10 sim", "expectimax d2"]
q = [2.57, 2.63, 2.90, 2.58]
sec = [0.0026, 0.0024, 0.054, 0.321]
mark = ["o", "s", "^", "D"]

fig, ax = plt.subplots(figsize=(3.3, 2.1))
for i in range(len(arms)):
    ax.scatter(sec[i], q[i], s=26, marker=mark[i],
               facecolor="white" if i < 2 else DARK,
               edgecolor=DARK, linewidth=0.9, zorder=3)
ax.set_xscale("log")
ax.set_xlabel("seconds per decision (log scale)")
ax.set_ylabel("questions to top 5")
ax.set_xlim(0.0015, 1.0)
ax.set_ylim(2.4, 3.05)
ax.yaxis.grid(True, color="0.9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
off = [(1.35, -0.085), (1.35, 0.028), (0.62, 0.035), (0.42, 0.035)]
for i, a in enumerate(arms):
    ax.annotate(a, (sec[i] * off[i][0], q[i] + off[i][1]), fontsize=6.5,
                ha="left" if i < 2 else "center", va="bottom", color="0.1")
fig.tight_layout(pad=0.3)
fig.savefig("fig_e4.pdf")
plt.close(fig)

print("wrote fig_e1.pdf fig_mechanism.pdf fig_e4.pdf")
