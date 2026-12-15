"""Every table and figure. Run:  python3 experiments.py   (writes results/)."""
import csv, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from profiles import PROFILES, LINKS, CLOCK_HZ, ML_KEM_768
from sim import simulate
from validate import validate

OUT = pathlib.Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
PERIODS = [0.005, 0.01, 0.02, 0.04, 0.08]
CLOCKS = [84e6, 120e6, 168e6, 240e6, 400e6, 600e6, 1000e6]
RUNS = 100
NAMES = [PROFILES[p]["label"] for p in PROFILES]
COLORS = dict(zip(PROFILES, ["#555555", "#0072B2", "#D55E00", "#CC79A7", "#009E73"]))
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

def save_csv(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

# 1. Validation
val = validate()
save_csv("validation.csv", [dict(h_ms=h*1e3, theory_ms=a*1e3, sim_ms=b*1e3) for h, a, b in val])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot([v[0]*1e3 for v in val], [v[1]*1e3 for v in val], "o-", label="Eigenvalue theory")
ax.plot([v[0]*1e3 for v in val], [v[2]*1e3 for v in val], "x--", ms=12, label="Simulator")
ax.set(xlabel="Sampling period (ms)", ylabel="Longest stable constant delay (ms)", ylim=(0, 45))
ax.legend(frameon=False); fig.savefig(OUT / "fig1_validation.png"); plt.close(fig)

# 2. Signing time distribution (rejection sampling)
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(8, 4.5))
for p in ["mldsa44", "mldsa65"]:
    s = PROFILES[p]["sign"]
    t = (s["base"] + s["per_retry"]*(rng.geometric(s["p"], 100000)-1))/CLOCK_HZ*1e3
    ax.hist(t, bins=np.linspace(0, 200, 101), alpha=0.65, color=COLORS[p], density=True,
            label=f'{PROFILES[p]["label"]}: median {np.median(t):.0f} ms, 99th pct {np.percentile(t,99):.0f} ms')
ax.set(xlabel="Time to sign one message (ms)", ylabel="Probability density", xlim=(0, 200))
ax.legend(frameon=False); fig.savefig(OUT / "fig2_sign_time.png"); plt.close(fig)

# 3. Main grid: every profile x link x period
grid = []
for lk in LINKS:
    for h in PERIODS:
        base = simulate("none", lk, h, runs=RUNS)["cost"]
        for p in PROFILES:
            r = simulate(p, lk, h, runs=RUNS)
            grid.append(dict(link=lk, profile=p, h_ms=h*1e3, cost=r["cost"], cost_ratio=r["cost"]/base,
                             fail=r["fail"], p50_ms=r["p50"]*1e3, p99_ms=r["p99"]*1e3,
                             updates_hz=r["rate"]))
save_csv("grid.csv", grid)

# A configuration "works" if no run fails and cost is within 2x of the no-auth loop
def works(r): return r["fail"] == 0 and r["cost_ratio"] <= 2.0

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
for ax, lk in zip(axes.flat, LINKS):
    M = np.zeros((len(PROFILES), len(PERIODS)))
    for i, p in enumerate(PROFILES):
        for j, h in enumerate(PERIODS):
            r = next(g for g in grid if (g["link"], g["profile"], g["h_ms"]) == (lk, p, h*1e3))
            M[i, j] = 0 if works(r) else (1 if r["fail"] == 0 else 2)
            txt = f'{r["cost_ratio"]:.1f}x' if r["fail"] == 0 else f'{r["fail"]:.0%} fail'
            ax.text(j, i, txt, ha="center", va="center", fontsize=11)
    ax.imshow(M, cmap=matplotlib.colors.ListedColormap(["#bfe3c6", "#ffe3a3", "#f4b6ac"]), vmin=0, vmax=2, aspect="auto")
    ax.set_title(LINKS[lk]["label"]); ax.set_xticks(range(len(PERIODS)), [f"{h*1e3:g}" for h in PERIODS])
    ax.set_yticks(range(len(PROFILES)), NAMES)
fig.supxlabel("Sampling period (ms)"); fig.tight_layout(); fig.savefig(OUT / "fig3_grid.png"); plt.close(fig)

# 4. Loop delay at h = 20 ms
fig, ax = plt.subplots(figsize=(10, 4.8)); w = 0.16
for i, p in enumerate(PROFILES):
    vals = [next(g for g in grid if (g["link"], g["profile"], g["h_ms"]) == (lk, p, 20.0))["p50_ms"] for lk in LINKS]
    x = np.arange(len(LINKS)) + (i-2)*w
    ax.bar(x, np.nan_to_num(vals), w, color=COLORS[p], label=PROFILES[p]["label"])
    for xx, v in zip(x, vals):
        if np.isnan(v): ax.text(xx, 1, "falls first", rotation=90, ha="center", va="bottom", fontsize=9)
margin20 = next(a for h, a, b in val if h == 0.02)*1e3
ax.axhline(margin20, ls="--", color="black"); ax.text(-0.45, margin20*1.08, f"delay limit {margin20:.0f} ms", fontsize=11)
ax.set_xticks(range(len(LINKS)), [LINKS[k]["label"] for k in LINKS]); ax.set_ylabel("Median sensor-to-actuator delay (ms)")
ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper left"); ax.set_ylim(0, ax.get_ylim()[1]*1.25)
fig.savefig(OUT / "fig4_delay.png"); plt.close(fig)

# 5. How fast must the microcontroller be? Ethernet, best period for each point
clk = []
base = {h: simulate("none", "ethernet", h, runs=RUNS, clock=CLOCKS[0])["cost"] for h in PERIODS}
for f in CLOCKS:
    for p in PROFILES:
        rs = [(simulate(p, "ethernet", h, runs=RUNS, clock=f), h) for h in PERIODS]
        ok = [(r["cost"], h) for r, h in rs if r["fail"] == 0 and r["cost"] <= 2*base[h]]
        clk.append(dict(clock_mhz=f/1e6, profile=p, works=bool(ok),
                        best_cost=min(ok)[0] if ok else "", best_h_ms=min(ok)[1]*1e3 if ok else ""))
save_csv("clock.csv", clk)
fig, ax = plt.subplots(figsize=(9, 4.5))
for p in PROFILES:
    pts = [(c["clock_mhz"], c["best_cost"]) for c in clk if c["profile"] == p and c["works"]]
    if pts: ax.plot(*zip(*pts), "o-", color=COLORS[p], label=PROFILES[p]["label"])
ax.set(xlabel="Controller clock (MHz)", ylabel="Best achievable cost (lower is better)", xscale="log", yscale="log")
ax.set_xticks([c/1e6 for c in CLOCKS], [f"{c/1e6:g}" for c in CLOCKS]); ax.minorticks_off()
ax.legend(frameon=False, fontsize=10); fig.savefig(OUT / "fig5_clock.png"); plt.close(fig)

setup = sum(ML_KEM_768.values())/CLOCK_HZ*1e3
print(f"One-time ML-KEM-768 keygen+encaps+decaps: {setup:.1f} ms of CPU at {CLOCK_HZ/1e6:g} MHz")
for c in clk:
    if c["works"]: continue
    print("does not work:", c["clock_mhz"], c["profile"])
print("done ->", OUT)