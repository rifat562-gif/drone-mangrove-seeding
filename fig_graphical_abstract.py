"""Graphical abstract (CEA: readable at 13 x 5 cm; saved 1328 x 531 px minimum)."""
import numpy as np, warnings, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
import experiments as E, planner_v3 as P3, planner_v2 as P2

INK, INK2, GRID, BLUE, GREY = "#191919", "#666666", "#e5e5e5", "#257de0", "#9a9a9a"
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1, 1.35, 1.1]))
# 1. problem
u10 = E.SITES["Chakaria"]; hs, off = P3.offsets(u10, E.PAY, E.base_cfg()); U = P2.unit(hs)
R = -off; A = R - 3 * U
for k in range(12):
    ax[0].plot([A[k, 0], R[k, 0]], [A[k, 1], R[k, 1]], color=GREY, lw=1.4)
    ax[0].plot(*R[k], "o", color=BLUE, ms=5)
ax[0].plot(0, 0, "*", color=INK, ms=16)
ax[0].annotate("", xy=(-4.8, 7.4), xytext=(-8.3, 7.4), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5))
ax[0].text(-6.6, 7.9, "wind", ha="center", color=INK2)
ax[0].set_title("1. A seed released in flight lands\nahead: 12 release poses per target", loc="left", fontsize=11)
ax[0].set_aspect("equal"); ax[0].set_xlim(-9, 9); ax[0].set_ylim(-8.5, 9); ax[0].axis("off")
# 2. route
d = np.load("sitl_logs/off_Chak_0_30_BEST_0.npz")
plan = __import__("sitl_validate").routes("Chakaria", 0, 30)["BEST"][0]
ax[1].plot(d["plan_p"][:, 0], d["plan_p"][:, 1], color=BLUE, lw=1.8)
tg = np.array(plan["targets"]); ax[1].plot(tg[:, 0], tg[:, 1], "*", color=INK, ms=7)
ax[1].plot(0, 0, "s", color=INK, ms=7)
ax[1].set_title("2. Plan order + heading together\n(release-pose GTSP, minimum-time legs)", loc="left", fontsize=11)
ax[1].set_aspect("equal"); ax[1].axis("off")
# 3. result
names = ["Stop-and-drop\n(field data)", "Ideal\nstop-and-drop", "In flight,\nno planning", "In flight,\nplanned"]
vals = [104, 239, 211, 278]
cols = [GREY, GREY, GREY, BLUE]
ax[2].barh(range(4)[::-1], vals, color=cols, height=0.6)
for i, v in enumerate(vals):
    ax[2].text(v + 5, 3 - i, f"{v}", va="center", color=INK, fontsize=11)
ax[2].set_yticks(range(4)[::-1]); ax[2].set_yticklabels(names, fontsize=10)
ax[2].set_xlim(0, 330); ax[2].set_xlabel("seeds on target per hour (Chakaria, 30-seed tank)")
for s in ("top", "right"): ax[2].spines[s].set_visible(False)
ax[2].set_title("3. 1.15 to 1.32 times an ideal stopping\ndrone; validated in PX4", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("graphical_abstract.png", dpi=150)
print(plt.imread("graphical_abstract.png").shape)
