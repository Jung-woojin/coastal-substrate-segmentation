"""Harmonic least-squares helpers of the 46-constituent tide model (tide46.py); nodal f/u follow the standard Schureman/Pugh approximations."""
import sys
import build_paths as BP
import numpy as np
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_mosaic  # noqa: F401  (puts d2_tide_validate on the path)
from d2_tide_validate import astro
DOOD = dict(  # [tau, s, h, p]
    Sa=[0, 0, 1, 0], Ssa=[0, 0, 2, 0], Mm=[0, 1, 0, -1], MSf=[0, 2, -2, 0], Mf=[0, 2, 0, 0],
    **{"2Q1": [1, -3, 0, 2]}, sigma1=[1, -3, 2, 0], Q1=[1, -2, 0, 1], rho1=[1, -2, 2, -1], O1=[1, -1, 0, 0], M1=[1, 0, 0, 1], P1=[1, 1, -2, 0], S1=[1, 1, -1, 0], K1=[1, 1, 0, 0],
    J1=[1, 2, 0, -1], OO1=[1, 3, 0, 0],
    eps2=[2, -3, 2, 1], **{"2N2": [2, -2, 0, 2]}, mu2=[2, -2, 2, 0], N2=[2, -1, 0, 1], nu2=[2, -1, 2, -1], M2=[2, 0, 0, 0], lambda2=[2, 1, -2, 1], L2=[2, 1, 0, -1],
    T2=[2, 2, -3, 0], S2=[2, 2, -2, 0], R2=[2, 2, -1, 0], K2=[2, 2, 0, 0],
    MO3=[3, -1, 0, 0], M3=[3, 0, 0, 0], MK3=[3, 1, 0, 0], SK3=[3, 3, -2, 0],
    MN4=[4, -1, 0, 1], M4=[4, 0, 0, 0], SN4=[4, 1, -2, 1], MS4=[4, 2, -2, 0], MK4=[4, 2, 0, 0], S4=[4, 4, -4, 0],
    **{"2MN6": [6, -1, 0, 1], "2MS6": [6, 2, -2, 0], "2MK6": [6, 2, 0, 0], "2SM6": [6, 4, -4, 0]}, M6=[6, 0, 0, 0], MSN6=[6, 1, -2, 1], MSK6=[6, 4, -2, 0], M8=[8, 0, 0, 0])
RATE = np.array([14.4920521, 0.5490165, 0.0410686, 0.0046418])
SPEED = {k: float(np.dot(v, RATE)) for k, v in DOOD.items()}
def _fu(N):
    n = np.radians(N); c, s_ = np.cos, np.sin
    fM2 = 1.0004 - 0.0373 * c(n) + 0.0002 * c(2 * n); uM2 = -2.14 * s_(n)
    fK1 = 1.0060 + 0.1150 * c(n) - 0.0088 * c(2 * n) + 0.0006 * c(3 * n); uK1 = -8.86 * s_(n) + 0.68 * s_(2 * n) - 0.07 * s_(3 * n)
    fO1 = 1.0089 + 0.1871 * c(n) - 0.0147 * c(2 * n) + 0.0014 * c(3 * n); uO1 = 10.80 * s_(n) - 1.34 * s_(2 * n) + 0.19 * s_(3 * n)
    fK2 = 1.0241 + 0.2863 * c(n) + 0.0083 * c(2 * n) - 0.0015 * c(3 * n); uK2 = -17.74 * s_(n) + 0.68 * s_(2 * n) - 0.04 * s_(3 * n)
    fJ1 = 1.0129 + 0.1676 * c(n) - 0.0170 * c(2 * n) + 0.0016 * c(3 * n); uJ1 = -12.94 * s_(n) + 1.34 * s_(2 * n) - 0.19 * s_(3 * n)
    fOO = 1.1027 + 0.6504 * c(n) + 0.0317 * c(2 * n) - 0.0014 * c(3 * n); uOO = -36.68 * s_(n) + 4.02 * s_(2 * n) - 0.57 * s_(3 * n)
    fMm = 1.0 - 0.1300 * c(n); fMf = 1.0429 + 0.4135 * c(n) - 0.004 * c(2 * n); uMf = -23.74 * s_(n) + 2.68 * s_(2 * n) - 0.38 * s_(3 * n)
    one, zero = np.ones_like(n), np.zeros_like(n)
    F = dict(Sa=(one, zero), Ssa=(one, zero), Mm=(fMm, zero), MSf=(fM2, -uM2), Mf=(fMf, uMf),
             P1=(one, zero), S1=(one, zero), K1=(fK1, uK1), J1=(fJ1, uJ1), OO1=(fOO, uOO), M1=(one, zero),
             T2=(one, zero), S2=(one, zero), R2=(one, zero), K2=(fK2, uK2), SK3=(fK1, uK1), S4=(one, zero),
             MO3=(fM2 * fO1, uM2 + uO1), M3=(fM2 ** 1.5, 1.5 * uM2), MK3=(fM2 * fK1, uM2 + uK1),
             MN4=(fM2 ** 2, 2 * uM2), M4=(fM2 ** 2, 2 * uM2), SN4=(fM2, uM2), MS4=(fM2, uM2), MK4=(fM2 * fK2, uM2 + uK2),
             M6=(fM2 ** 3, 3 * uM2), MSN6=(fM2 ** 2, 2 * uM2), MSK6=(fM2 * fK2, uM2 + uK2), M8=(fM2 ** 4, 4 * uM2))
    F.update({"2MN6": (fM2 ** 3, 3 * uM2), "2MS6": (fM2 ** 2, 2 * uM2), "2MK6": (fM2 ** 2 * fK2, 2 * uM2 + uK2), "2SM6": (fM2, -uM2)})
    for k in ("2Q1", "sigma1", "Q1", "rho1", "O1"): F[k] = (fO1, uO1)
    for k in ("eps2", "2N2", "mu2", "N2", "nu2", "M2", "lambda2", "L2"): F[k] = (fM2, uM2)
    return F
def design(t_utc, cons, const=True):
    """t_utc: datetime64[m] array -> matrix [1, f cos(V+u), f sin(V+u) ...]"""
    T, s, h, p, N = astro(np.asarray(t_utc).astype("datetime64[m]")); tau = T - s + h; F = _fu(N); cols = [np.ones_like(T)] if const else []
    for c in cons:
        a = DOOD[c]; V = a[0] * tau + a[1] * s + a[2] * h + a[3] * p; f, u = F[c]; ang = np.radians(V + u)
        cols += [f * np.cos(ang), f * np.sin(ang)]
    return np.column_stack(cols)
def fit(t_utc, y, cons, const=True):
    X = design(t_utc, cons, const); m = ~np.isnan(y); beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    return dict(cons=list(cons), const=const, beta=beta, cond=float(np.linalg.cond(X[m])), n=int(m.sum()), rmse_fit=float(np.sqrt(np.mean((X[m] @ beta - y[m]) ** 2))))
def predict(model, t_utc): return design(t_utc, model["cons"], model["const"]) @ model["beta"]
def amps(model):
    b = model["beta"][1:] if model["const"] else model["beta"]
    return {c: round(float(np.hypot(b[2 * i], b[2 * i + 1])), 2) for i, c in enumerate(model["cons"])}
