import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.use14corefonts"]=True
matplotlib.rcParams["axes.unicode_minus"]=False
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
                     "font.size":8,"axes.linewidth":0.6})

assumed=[0.05,0.1,0.2,0.3]
true=[0.0,0.1,0.2,0.3]
R=np.array([[0.888,0.862,0.793,0.708],
            [0.687,0.660,0.604,0.557],
            [0.487,0.433,0.407,0.386],
            [0.281,0.248,0.228,0.214]])

fig,ax=plt.subplots(figsize=(3.3,2.45))
import matplotlib.cm as cm
from matplotlib.colors import Normalize
nrm=Normalize(vmin=0.15,vmax=0.95); cmap=matplotlib.colormaps["Greys_r"]
for _i in range(4):
    for _j in range(4):
        ax.add_patch(plt.Rectangle((_j-0.5,_i-0.5),1,1,facecolor=cmap(nrm(R[_i,_j])),edgecolor="white",linewidth=0.9))
ax.set_xlim(-0.5,3.5); ax.set_ylim(3.5,-0.5); ax.set_aspect("auto")
ax.set_xticks(range(4)); ax.set_xticklabels([str(a) for a in assumed])
ax.set_yticks(range(4)); ax.set_yticklabels([str(t) for t in true])
ax.set_xlabel("assumed flip rate (agent)")
ax.set_ylabel("true flip rate (simulator)")
for i in range(4):
    for j in range(4):
        matched = (true[i]==assumed[j])
        lab = f"{R[i,j]:.3f}" + ("*" if matched else "")
        ax.text(j,i,lab,ha="center",va="center",fontsize=7.5,
                color="white" if R[i,j]<0.52 else "0.05",
                fontweight="bold" if matched else "normal")
fig.tight_layout(pad=0.3)
fig.savefig("fig_e3.pdf")
print("ok")
