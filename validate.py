"""Check the simulator against theory: longest constant delay that stays stable."""
import numpy as np
from sim import discretize, lqr, simulate

def stable_by_eigenvalues(h, tau):
    """Discrete closed loop with a constant delay tau (any length)."""
    K = lqr(h); d = int(tau//h); r = tau - d*h          # delay = d periods + r
    Ad, _ = discretize(h)
    _, B_new = discretize(h-r)                          # input u[k-d], last h-r
    E, _ = discretize(h-r); _, B_r = discretize(r)
    B_old = E@B_r                                       # input u[k-d-1], first r
    n = 4 + d + 1                                       # state + past inputs
    F = np.zeros((n,n)); G = np.zeros(n)
    F[:4,:4] = Ad
    if d == 0: G[:4] = B_new
    else:      F[:4,4+d-1] += B_new
    F[:4,4+d] += B_old
    G[4] = 1.0
    for i in range(1, d+1): F[4+i,4+i-1] = 1.0
    F -= np.outer(G, np.r_[K, np.zeros(d+1)])
    return max(abs(np.linalg.eigvals(F))) < 1

def margin(test, hi=0.5):
    lo = 0.0
    for _ in range(14):
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if test(mid) else (lo, mid)
    return lo

def sim_stable(h, tau):
    r = simulate("none", None, h, runs=1, T=40, extra_delay=tau, noise=0.0, th0=0.001,
                 umax=1e12)    # no saturation: it hides instability as a limit cycle
    return r["fail"] == 0

def validate(periods=(0.005,0.01,0.02,0.04,0.08)):
    return [(h, margin(lambda t: stable_by_eigenvalues(h,t)), margin(lambda t: sim_stable(h,t))) for h in periods]

if __name__ == "__main__":
    for h, th, sm in validate():
        print(f"h={h*1000:4.0f} ms   theory {th*1000:6.1f} ms   simulation {sm*1000:6.1f} ms")