import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.use14corefonts"]=True
matplotlib.rcParams["axes.unicode_minus"]=False
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
                     "font.size":8,"axes.linewidth":0.6})

arms  = ["greedy-top5\n(1 step)", "expectimax\n(exact, d2)",
         "MCTS d2\n(150 sim)", "MCTS d3\n(150 sim)"]
r5    = [ 0.007, -0.023, -0.037, -0.057]
r5lo  = [-0.030, -0.063, -0.080, -0.103]
r5hi  = [ 0.040,  0.013,  0.003, -0.017]
mrr   = [-0.037, -0.076, -0.077, -0.107]
mrrlo = [-0.073, -0.113, -0.114, -0.145]
mrrhi = [-0.004, -0.045, -0.040, -0.070]

y = np.arange(len(arms))[::-1]
off = 0.17
fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.axvline(0, color="0.3", linewidth=0.8, zorder=1)

for yy, m, lo, hi in zip(y+off, r5, r5lo, r5hi):
    ax.plot([lo, hi], [yy, yy], color="0.15", linewidth=0.9, zorder=2)
    ax.plot([m], [yy], marker="o", markersize=5, markerfacecolor="white",
            markeredgecolor="0.15", markeredgewidth=1.0, zorder=3)
for yy, m, lo, hi in zip(y-off, mrr, mrrlo, mrrhi):
    ax.plot([lo, hi], [yy, yy], color="0.15", linewidth=0.9, zorder=2)
    ax.plot([m], [yy], marker="s", markersize=4.5, color="0.15", zorder=3)

ax.set_yticks(y)
ax.set_yticklabels(arms, fontsize=7.2)
ax.set_ylim(-1.05, len(arms)-0.4)
ax.set_xlabel("paired difference against greedy-IG")
ax.xaxis.grid(True, color="0.9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top","right","left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)

ax.plot([], [], marker="o", markersize=5, markerfacecolor="white",
        markeredgecolor="0.15", linestyle="none", label="recall@5")
ax.plot([], [], marker="s", markersize=4.5, color="0.15",
        linestyle="none", label="MRR")
ax.legend(loc="lower right", fontsize=7, handletextpad=0.4, borderpad=0.3)
fig.tight_layout(pad=0.3)
fig.savefig("fig_e4.pdf")
print("ok")
