"""Figure: what the pendulum actually does under each security scheme.
Run AFTER experiments.py:   python trace_plot.py
Writes results/fig7_pendulum_traces.png and prints the 'time until it falls' numbers.

Why this exists: the grid says ML-DSA "fails". This shows what failing LOOKS like:
one line stays near zero (pendulum upright), the other drifts away until it falls.
"""
import ctypes as C, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import lib, Cfg, ptr, D, discretize, lqr, Q, R          # reuse the compiled engine and plant
from profiles import PROFILES, LINKS, CLOCK_HZ, DATA_BYTES

lib.run_trace.argtypes = [C.POINTER(Cfg), D, D, D, D, C.c_double, C.c_uint64, D, D, C.c_int, D, C.c_int]

OUT = pathlib.Path(__file__).parent / "results"
LINK, H, T, DT, STRIDE = "ethernet", 0.020, 10.0, 1e-4, 10     # the same case as the delay chart
TH_MAX, SEED, XMAX = 0.5, 1, 3.0                                          # fall line (rad), which random run to show
SHOW = ["none", "kem_hmac", "ecdsa", "mldsa44"]
COLORS = {"none": "#555555", "ecdsa": "#0072B2", "mldsa44": "#D55E00", "mldsa65": "#CC79A7", "kem_hmac": "#009E73"}

def make_cfg(profile):
    """Same settings the main experiments use (copied from sim.simulate)."""
    p, L = PROFILES[profile], LINKS[LINK]
    return Cfg(H, DT, T, CLOCK_HZ, p["sign"]["base"], p["sign"]["per_retry"], p["sign"]["p"], p["verify"],
               DATA_BYTES + p["tag"], L["rate"], L["payload"], L["over"], L["gap"], L["backoff"],
               0.0, 20.0, 0.05, TH_MAX, 2.0, 0.05)

def run_once(profile, seed):
    cfg = make_cfg(profile); Ad, Bd = discretize(DT); K = lqr(H)
    out, buf = np.zeros(4), np.zeros(int(T / H) + 2)
    trace = np.full(int(T / DT + 0.5) // STRIDE + 1, np.nan)    # NaN = "run already ended"
    lib.run_trace(C.byref(cfg), ptr(Ad), ptr(Bd), ptr(K), ptr(Q), R, seed, ptr(out), ptr(buf), len(buf), ptr(trace), STRIDE)
    return np.arange(len(trace)) * DT * STRIDE, np.degrees(trace), out

# ---- Figure: two panels. Top = full scale (shows the fall). Bottom = zoomed (shows the ones that stay up). ----
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
fall = np.degrees(TH_MAX)
for p in SHOW:
    t, th, out = run_once(p, SEED)
    for ax in (a, b):
        ax.plot(t, th, color=COLORS[p], lw=2.2, label=PROFILES[p]["label"])
    if out[1]:                                    # this run ended in a fall: mark where
        sign = np.sign(th[~np.isnan(th)][-1])
        a.plot(out[3], sign * fall, "x", color=COLORS[p], ms=14, mew=3)
        a.annotate(f"{PROFILES[p]['label']} falls at {out[3]:.1f} s", (out[3], sign * fall), xytext=(out[3] + 0.35, sign * fall * 0.62),
                   fontsize=13, color=COLORS[p], arrowprops=dict(arrowstyle="->", color=COLORS[p], lw=1.8))
for s in (fall, -fall):
    a.axhline(s, ls="--", color="black", lw=1.2)
a.text(XMAX - 0.03, -fall - 1.2, f"pendulum has fallen past {fall:.0f}\u00b0", ha="right", va="top", fontsize=11)
a.set_ylim(-fall * 1.3, fall * 1.3); b.set_ylim(-4, 4)
a.set_ylabel("Pendulum tilt (degrees)"); b.set_ylabel("Zoom: tilt (degrees)"); b.set_xlabel("Time (seconds)")
a.legend(frameon=False, loc="upper right", fontsize=12)
for ax in (a, b): ax.set_xlim(0, XMAX)
for ax in (a, b): ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig7_pendulum_traces.png", dpi=200, bbox_inches="tight")

# ---- Numbers to say out loud: how long until it falls, over 100 random runs ----
print(f"Link {LINK}, sampling {H*1e3:.0f} ms, {CLOCK_HZ/1e6:.0f} MHz, 100 random runs of {T:.0f} s each\n")
for p in ("none", "ecdsa", "kem_hmac", "mldsa44", "mldsa65"):
    runs = [run_once(p, sd)[2] for sd in range(1, 101)]
    fell = [o[3] for o in runs if o[1]]
    msg = f"fell in {len(fell):3d} of 100 runs"
    if fell: msg += f", median {np.median(fell):.1f} s, quickest {min(fell):.1f} s, slowest {max(fell):.1f} s"
    print(f"{PROFILES[p]['label']:18}{msg}")