"""Node output vs interactivity, dark mode.

    python bench/final/plot_frontier.py OUT.png TITLE "label=glob" "label=glob"

x: output tok/s per user (1000 / TPOT p90). y: node output tok/s. Points labeled by concurrency.
"""
import glob, json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#f2f2f2", "#a0a0a0", "#2a2a2a"
COL = ["#c9932c", "#5fb3b3"]   # vanilla gold, ragged teal
STY = ["-", "--"]
plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 13, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
out, title, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
fig, ax = plt.subplots(figsize=(14, 8), facecolor="black")
ax.set_facecolor("black")
for k, (lab, pat) in enumerate(s.split("=", 1) for s in specs):
    pts = []
    for f in glob.glob(pat):
        d = json.load(open(f)); c = int(re.search(r"_c(\d+)\.json", f).group(1))
        pts.append((1000 / d["p90_tpot_ms"], d["output_throughput"], c))
    pts.sort()
    x, y, c = map(np.array, zip(*pts))
    ax.plot(x, y, STY[k], color=COL[k], lw=2.6, alpha=.9, solid_joinstyle="round")
    ax.scatter(x, y, s=60, color=COL[k], zorder=3, edgecolor="black", lw=1.2, label=lab)
    groups = []
    for xi, yi, ci in pts:   # points within 1.5% on both axes share one label
        for g in groups:
            if abs(g[0] - xi) / xi < .015 and abs(g[1] - yi) / yi < .015:
                g[2].append(ci); break
        else:
            groups.append([xi, yi, [ci]])
    for xi, yi, cs in groups:
        ci = ", ".join(map(str, sorted(cs)))
        dy = 14 if k == 0 else -22
        ax.annotate(str(ci), (xi, yi), textcoords="offset points", xytext=(0, dy),
                    ha="center", color=COL[k], fontsize=12)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(1.4)
ax.grid(color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax.set_xlabel("Interactivity (output tok/s/user)", fontsize=15, labelpad=10)
ax.set_ylabel("Node output (tok/s)", fontsize=15, labelpad=10)
leg = ax.legend(loc="upper right", frameon=True, fontsize=13, facecolor="black", edgecolor="#555",
                borderpad=.8, handletextpad=.6)
for t in leg.get_texts(): t.set_color(INK)
fig.text(.075, .945, title, fontsize=26, weight="bold", color=INK)
import os
fig.text(.075, .905, "8,192 input tokens / 1,024 output tokens  ·  trn2 TP" + os.environ.get("TP", "4") + " LNC2, bf16, 64 max seqs, 8192-token budget",
         fontsize=14, color=INK2)
fig.text(.98, .02, "Source: vllm bench serve JSONs in bench/final/", ha="right", fontsize=11, color=INK2)
fig.subplots_adjust(left=.09, right=.97, top=.86, bottom=.11)
fig.savefig(out, dpi=150, facecolor="black")
print("wrote", out)
