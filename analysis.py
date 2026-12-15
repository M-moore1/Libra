"""Extra analysis for the main-result slide. Run AFTER experiments.py:   python analysis.py
Writes results/fig6_delay_breakdown.png and prints the numbers to quote on the slide.

Idea: instead of only showing THAT ML-DSA fails, show WHY, using plain arithmetic
(cycles / clock speed) that anyone in the audience can follow.
"""
import csv, math, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from profiles import PROFILES, LINKS, CLOCK_HZ, DATA_BYTES
from validate import validate

OUT = pathlib.Path(__file__).parent / "results"
H, LINK = 0.020, "ethernet"                     # the case shown on the slide
budget = next(a for h, a, b in validate() if abs(h - H) < 1e-9)   # delay the pendulum tolerates (s)

def mean_sign_cycles(p):
    """Average cycles per signature = base + per_retry * (mean attempts - 1)."""
    s = PROFILES[p]["sign"]
    return s["base"] + s["per_retry"] * (1 / s["p"] - 1)

def tx_time(link, nbytes):
    """Average time to send one message: split into frames, each pays header, gap, mean backoff."""
    L, left, t = LINKS[link], nbytes, 0.0
    for _ in range(math.ceil(nbytes / L["payload"])):
        p = min(left, L["payload"]); left -= p
        t += (p + L["over"]) * 8 / L["rate"] + L["gap"] + L["backoff"] / 2
    return t

# Measured median delay from the full simulation, for comparison with the arithmetic below
measured = {}
for r in csv.DictReader(open(OUT / "grid.csv")):
    if r["link"] == LINK and float(r["h_ms"]) == H * 1e3:
        measured[r["profile"]] = float(r["p50_ms"])

rows = []
for p, spec in PROFILES.items():
    sign = mean_sign_cycles(p) / CLOCK_HZ                  # seconds per signature
    ver = spec["verify"] / CLOCK_HZ                        # seconds per verification
    tx = tx_time(LINK, DATA_BYTES + spec["tag"])           # seconds per message
    ctrl = sign + ver                                      # controller does both for every sample
    rows.append(dict(p=p, label=spec["label"], sign=2 * sign, ver=2 * ver, net=2 * tx,
                     total=2 * sign + 2 * ver + 2 * tx, ctrl=ctrl,
                     max_rate=1 / ctrl if ctrl > 0 else float("inf"),
                     min_clock=(2 * mean_sign_cycles(p) + 2 * spec["verify"]) / budget))

# ---- Figure: where the delay comes from ----
fig, ax = plt.subplots(figsize=(10, 4.6))
ys = range(len(rows))[::-1]
for y, r in zip(ys, rows):
    left = 0
    for key, col, name in (("sign", "#D55E00", "2 signatures"), ("ver", "#0072B2", "2 verifications"),
                           ("net", "#999999", "2 transmissions")):
        ax.barh(y, r[key] * 1e3, left=left, color=col, label=name if y == 4 else None)
        left += r[key] * 1e3
    if r["p"] in measured:
        ax.plot(measured[r["p"]], y, "k|", ms=26, mew=3, label="Simulated median" if y == 4 else None)
    far = max(left, measured.get(r["p"], 0))              # put the number beyond bar AND marker
    ax.text(far + 2.5, y, f'{r["total"]*1e3:.1f} ms' if r["total"] < 1e-3 * 1 else f'{r["total"]*1e3:.0f} ms',
            va="center", fontsize=12)
ax.axvline(budget * 1e3, ls="--", color="black")
ax.text(budget * 1e3 + 1, 4.45, f"delay limit {budget*1e3:.0f} ms", fontsize=11)
ax.set_yticks(list(ys), [r["label"] for r in rows]); ax.set_xlabel("Delay per trip around the loop (ms).  Bar and number = arithmetic estimate, black mark = simulated median")
ax.set_xlim(0, 135)
ax.legend(frameon=False, loc="upper right", fontsize=11); ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "fig6_delay_breakdown.png", dpi=200, bbox_inches="tight")

# ---- Numbers to say out loud ----
print(f"Delay limit at {H*1e3:.0f} ms sampling: {budget*1e3:.1f} ms.  Chip {CLOCK_HZ/1e6:.0f} MHz, link {LINK}\n")
print(f'{"scheme":16}{"delay by arithmetic":>20}{"simulated median":>18}{"controller/sample":>19}{"max rate":>10}{"min clock":>11}')
for r in rows:
    m = f'{measured[r["p"]]:.1f} ms' if r["p"] in measured else "n/a"
    print(f'{r["label"]:16}{r["total"]*1e3:>17.1f} ms{m:>18}{r["ctrl"]*1e3:>16.1f} ms{r["max_rate"]:>8.0f}/s{r["min_clock"]/1e6:>8.0f} MHz')
print(f"\nLoop needs {1/H:.0f} updates per second at {H*1e3:.0f} ms sampling.")

print("\nHow often each scheme fails across the whole grid (20 network x period cases):")
grid = list(csv.DictReader(open(OUT / "grid.csv")))
for p in PROFILES:
    g = [r for r in grid if r["profile"] == p]
    red = sum(float(r["fail"]) > 0 for r in g)
    ok = [float(r["cost_ratio"]) for r in g if float(r["fail"]) == 0]
    rng = f"{min(ok):.1f}x to {max(ok):.1f}x" if ok else "none"
    print(f'  {PROFILES[p]["label"]:16} red cells: {red:2d} of {len(g)}   cost when no failure: {rng}')