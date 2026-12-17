import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

blue = "#3B5BDB"
orange = "#E8590C"
ink = "#212529"
gray = "#868E96"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": ink,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E9ECEF",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

A = np.diag([2.0, 20.0])
x = np.array([10.0, 1.0])
path = [x.copy()]
for k in range(80):
    d = -A @ x
    a = (d @ d) / (d @ A @ d)
    x = x + a * d
    path.append(x.copy())
path = np.array(path)
f = lambda p: 0.5 * p @ A @ p
count = next(i for i, p in enumerate(path) if f(p) < 1e-6 * f(path[0]))
print("steepest descent steps:", count)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
X, Y = np.meshgrid(np.linspace(-11, 11, 400), np.linspace(-1.6, 1.6, 400))
Z = X**2 + 10 * Y**2
for one in ax:
    one.contour(X, Y, Z, levels=np.geomspace(0.05, 130, 12), colors=gray, linewidths=0.5)
    one.set_xlim(-11, 11)
    one.set_ylim(-1.6, 1.6)
    one.grid(False)
    one.plot(0, 0, marker="*", color=ink, ms=7, zorder=5)
    one.set_xlabel("$x_1$")
ax[0].plot(path[:12, 0], path[:12, 1], "-o", color=blue, ms=2.5, lw=1.1)
ax[0].set_title("Steepest descent: zig-zag (%d its to $10^{-6}$)" % count)
ax[0].set_ylabel("$x_2$")
ax[1].plot([10, 0], [1, 0], "-o", color=orange, ms=3, lw=1.6)
ax[1].set_title(r"Step along $-M^{-1}\nabla f$: one step")
fig.tight_layout()
fig.savefig("zigzag.pdf")

curves = json.load(open("curves.json"))
scaling = json.load(open("scaling.json"))
late = json.load(open("late.json"))

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25))
for name, color, label in [("gd", blue, "GD"), ("ngd", orange, "NGD")]:
    for s, data in enumerate(curves[name]):
        data = np.array(data)
        ax[0].semilogy(data[:, 0], data[:, 1], color=color, lw=1.0, label=label if s == 0 else None)
ax[0].set_xlim(0, 2000)
ax[0].set_ylim(1e-6, 2)
ax[0].set_xticks([0, 1000, 2000])
ax[0].set_xlabel(r"$\alpha$")
ax[0].set_ylabel(r"$\epsilon_g$")
ax[0].legend(loc="lower left")
ax[0].set_title(r"(a) $K=10$, 3 seeds each")

for name, color, label in [("gd", blue, "GD"), ("ngd", orange, "NGD")]:
    Ks = sorted(int(K) for K in scaling[name])
    times = [scaling[name][str(K)] for K in Ks]
    mid = np.array([np.median(t) for t in times])
    good = [[t for t in group if np.isfinite(t)] for group in times]
    low = np.array([min(g) for g in good])
    high = np.array([max(g) for g in good])
    line = np.polyfit(np.log(Ks), np.log(mid), 1)
    ax[1].errorbar(Ks, mid, yerr=[mid - low, high - mid], fmt="o", color=color, ms=3, capsize=1.5, lw=0.9, label=f"{label}: slope {line[0]:.2f}")
    kk = np.linspace(2, 10, 40)
    ax[1].plot(kk, np.exp(np.polyval(line, np.log(kk))), color=color, lw=0.8, ls="--")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xticks([2, 4, 6, 10])
ax[1].set_xticklabels(["2", "4", "6", "10"])
ax[1].minorticks_off()
ax[1].set_xlabel("$K$")
ax[1].set_ylabel(r"$\alpha$ to $\epsilon_g=10^{-4}K$")
ax[1].legend(loc="upper left", fontsize=7)
ax[1].set_title("(b) learning time vs. $K$")

start = late["start"]
for K, style in [(2, "-"), (3, "--")]:
    for name, c, color in [("gd", 16.0, blue), ("ngd", 1.0, orange)]:
        group = [np.array(d) for d in late["runs"][f"{name} {K} {c}"]]
        errors = np.array([d[:, 1] for d in group])
        alphas = group[0][:, 0]
        shifted = alphas - start + c / late["rate"][name][str(K)]
        keep = alphas > start + 200
        label = f"{'GD' if name == 'gd' else 'NGD'}, $K={K}$"
        ax[2].plot(shifted[keep], shifted[keep] * errors[:, keep].mean(0) / 0.01, color=color, ls=style, lw=1.1, label=label)
    ax[2].axhline(K / 2, color=ink, lw=0.7, ls=":")
ax[2].set_ylim(0, 10)
ax[2].set_xlabel(r"$\alpha'$ (since annealing)")
ax[2].set_ylabel(r"$\alpha'\epsilon_g/\sigma^2$")
ax[2].set_title(r"(c) late error, $\sigma^2=0.01$")
ax[2].legend(loc="upper right", fontsize=6.5, ncol=2)
fig.tight_layout(w_pad=0.6)
fig.savefig("results.pdf")
