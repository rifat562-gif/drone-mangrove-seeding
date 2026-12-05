"""Fig. 1: release poses of one target, and one planned sortie with the PX4-flown track."""
import numpy as np, warnings, matplotlib
warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import experiments as E, planner_v3 as P3, planner_v2 as P2, sitl_validate as SV

INK, INK2, GRID, BLUE, GREY = "#191919", "#666666", "#e5e5e5", "#257de0", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2})
u10 = E.SITES["Chakaria"]; cfg = E.base_cfg()
hs, off = P3.offsets(u10, E.PAY, cfg); U = P2.unit(hs)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35]))

# (a) release poses for one target
tgt = np.zeros(2)
R = tgt - off; A = R - P2.L_APPROACH * U
for k in range(len(hs)):
    a1.plot([A[k, 0], R[k, 0]], [A[k, 1], R[k, 1]], color=GREY, lw=1.2)
    a1.annotate("", xy=R[k] - 0.2 * U[k], xytext=A[k] + 0.4 * U[k], arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0, mutation_scale=11))
    a1.plot(*R[k], "o", color=BLUE, ms=4)
    a1.plot([R[k, 0], tgt[0]], [R[k, 1], tgt[1]], color=BLUE, lw=0.5, alpha=0.35, ls=":")
a1.plot(*tgt, marker="*", color=INK, ms=12)
a1.add_patch(plt.Circle(tgt, 0.5, fill=False, ec=INK, lw=0.8))
a1.annotate("", xy=(-5.0, 7.6), xytext=(-8.5, 7.6), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5))
a1.text(-6.75, 8.0, "wind", ha="center", color=INK2)
a1.text(0.3, 0.7, "target", color=INK)
a1.set_title("(a) 12 release poses of one target (grey: 3 m approach)", loc="left", fontsize=10)
a1.set_aspect("equal"); a1.set_xlabel("m"); a1.set_ylabel("m")
a1.set_xlim(-9, 9); a1.set_ylim(-8.5, 8.5); a1.grid(color=GRID, lw=0.6)

# (b) one BEST sortie: plan and PX4-flown track
plan = SV.routes("Chakaria", 0, 30)["BEST"][0]
d = np.load("sitl_logs/off_Chak_0_30_BEST_0.npz")
a2.plot(d["plan_p"][:, 0], d["plan_p"][:, 1], color=BLUE, lw=1.6, label="planned minimum-time path")
t = d["t"] - d["t_start"]; m = (t >= 0) & (t <= d["plan_t"][-1])
a2.plot(d["x"][m], d["y"][m], color=INK2, lw=0.8, ls="--", label="flown by PX4 (simulation)")
tg = np.array(plan["targets"]); Rr = np.array(plan["R"])
a2.plot(tg[:, 0], tg[:, 1], "*", color=INK, ms=7, label="targets")
a2.plot(Rr[:, 0], Rr[:, 1], "o", color=BLUE, ms=3.5, label="release points")
a2.plot(0, 0, "s", color=INK, ms=6); a2.text(2, -6, "take-off", color=INK)
a2.set_title("(b) one 30-seed sortie planned by BEST, Chakaria", loc="left", fontsize=10)
a2.set_aspect("equal"); a2.set_xlabel("m east"); a2.set_ylabel("m north"); a2.grid(color=GRID, lw=0.6)
a2.legend(loc="upper left", fontsize=8, frameon=False)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_route_example.png", dpi=200)
