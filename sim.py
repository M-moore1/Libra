"""Python wrapper: cart-pole model, LQR design, and Monte Carlo over core.c."""
import ctypes as C, subprocess, pathlib
import numpy as np
from scipy.linalg import expm, solve_discrete_are
from profiles import PROFILES, LINKS, CLOCK_HZ, DATA_BYTES

# --- Build and load the C engine
import sys
HERE = pathlib.Path(__file__).parent
WIN = sys.platform == "win32"
LIB = HERE / ("core.dll" if WIN else "core.so")
if not LIB.exists() or LIB.stat().st_mtime < (HERE / "core.c").stat().st_mtime:
    cmd = ["gcc", "-O3", "-shared", str(HERE / "core.c"), "-o", str(LIB), "-lm"]
    cmd += ["-static"] if WIN else ["-fPIC"]
    subprocess.run(cmd, check=True)
lib = C.CDLL(str(LIB))

# --- Config struct: must match the field order of Cfg in core.c exactly ---
FIELDS = ("h dt T clock sign_base sign_retry sign_p verify nbytes rate payload over "
          "gap backoff extra_delay umax noise th_max x_max th0").split()
class Cfg(C.Structure):
    _fields_ = [(f, C.c_double) for f in FIELDS]
D = C.POINTER(C.c_double)
lib.run.argtypes = [C.POINTER(Cfg), D, D, D, D, C.c_double, C.c_uint64, D, D, C.c_int]
ptr = lambda a: a.ctypes.data_as(D)

# --- The physical system: cart-pole linearized around "pole upright" ---
# State: [cart position, cart velocity, pole angle, pole angular rate]
M, m, l, g = 0.5, 0.2, 0.3, 9.81     # cart mass, pole mass, pole length, gravity
A = np.array([[0,1,0,0], [0,0,-m*g/M,0], [0,0,0,1], [0,0,(M+m)*g/(M*l),0]])
B = np.array([0, 1/M, 0, -1/(M*l)])
Q = np.array([1.0, 0.1, 10.0, 0.1]); R = 0.01   # LQR weights: Q penalizes state error, R penalizes effort

def discretize(t):
    """Turn continuous dynamics into 'state after t seconds' matrices (Ad, Bd)."""
    Z = np.zeros((5,5)); Z[:4,:4] = A; Z[:4,4] = B
    E = expm(Z*t)
    return np.ascontiguousarray(E[:4,:4]), np.ascontiguousarray(E[:4,4])

def lqr(h):
    """Optimal feedback gain K for sampling period h. Note: it assumes NO delay."""
    Ad, Bd = discretize(h); Bd = Bd[:,None]
    P = solve_discrete_are(Ad, Bd, np.diag(Q)*h, np.array([[R*h]]))
    return np.linalg.solve(R*h + Bd.T@P@Bd, Bd.T@P@Ad).ravel().copy()

def simulate(profile, link, h, runs=100, T=10.0, dt=1e-4, extra_delay=0.0, noise=0.05, th0=0.05,
             clock=CLOCK_HZ, umax=20.0):
    """Run `runs` random trials of one (scheme, network, sampling period) setting.
    Returns median cost, fraction of runs that failed, median and 99th-percentile
    delay, and how many updates per second actually reached the actuator."""
    p = PROFILES[profile]
    L = LINKS[link] if link else dict(rate=0, payload=1, over=0, gap=0, backoff=0)  # link=None: no network
    cfg = Cfg(h, dt, T, clock, p["sign"]["base"], p["sign"]["per_retry"], p["sign"]["p"],
              p["verify"], DATA_BYTES + p["tag"], L["rate"], L["payload"], L["over"], L["gap"],
              L["backoff"], extra_delay, umax, noise, 0.5, 2.0, th0)
    # failure limits: pole angle 0.5 rad, cart position 2 m; th0 = starting tilt
    Ad, Bd = discretize(dt); K = lqr(h)
    out = np.zeros(4); buf = np.zeros(int(T/h)+2)
    J, fails, delays, lived = [], 0, [], 0.0
    for seed in range(runs):                       # each seed = one random disturbance sequence
        lib.run(C.byref(cfg), ptr(Ad), ptr(Bd), ptr(K), ptr(Q), R, seed+1, ptr(out), ptr(buf), len(buf))
        J.append(out[0]); fails += int(out[1]); delays.extend(buf[:int(out[2])]); lived += out[3]
    ok = fails < runs   # unused leftover; safe to delete
    return dict(cost=float(np.median(J)), fail=fails/runs,
                p50=float(np.percentile(delays,50)) if delays else float("nan"),
                p99=float(np.percentile(delays,99)) if delays else float("nan"),
                rate=len(delays)/lived)