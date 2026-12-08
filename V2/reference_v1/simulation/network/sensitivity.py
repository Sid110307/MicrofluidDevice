from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from capillary import burst_angles, p_burst, p_groove
from config import UL_MIN
from fill import evaporation, fill_times, total_flow
from geometry import derived
from hydraulics import resistances
from transport import rtd_metrics, step_response

# name, low, high, distribution, label
SPACE = [
    ("theta_r", 30.0, 90.0, "uniform", "resin contact angle [deg]"),
    ("theta_s", 60.0, 100.0, "uniform", "skin contact angle [deg]"),
    ("dens", 50.0, 250.0, "uniform", "gland density [/cm2]"),
    ("q_gland", 0.1, 5.0, "loguniform", "per-gland rate [nL/min]"),
    ("mu", 0.68e-3, 0.83e-3, "uniform", "viscosity [Pa s]"),
    ("gamma", 0.060, 0.072, "uniform", "surface tension [N/m]"),
    ("a", 0.150, 0.200, "uniform", "channel radius [mm] (+-25 um)"),
    ("h_res", 0.500, 0.550, "uniform", "reservoir depth [mm] (+-25 um)"),
    ("D", 1.33e-9, 1.9e-9, "uniform", "Na diffusivity [m2/s]"),
    ("skin_delta", 0.0, 0.05, "uniform", "skin intrusion [mm]"),
    ("open_factor", 0.83, 1.17, "uniform", "pore-capture margin [-]"),
    ("E_evap", 0.0, 0.02, "uniform", "vent evaporation [uL/min]"),
]
OUTPUTS = ["Q_uL_min", "t_first_min", "t_full_min", "t90_min", "R_unit_Pa_per_uLmin", "Pcap_groove_Pa",
           "Pburst_Pa", "Na_bias_pct"]


def evaluate(p, K_of_delta, kappa_half, with_t90=True):
    g = derived(p)
    a = p.a * 1e-3
    K = float(np.interp(p.skin_delta / p.a, K_of_delta[0], K_of_delta[1]))
    R = resistances(p, K)
    Q = total_flow(p)
    ft = fill_times(p, Q, evaporation(p))
    area = g["A_half"] / p.a**2
    out = {
        "Q_uL_min": Q / UL_MIN,
        "t_first_min": float(ft["t_first_min"]),
        "t_full_min": float(ft["t_full_min"]),
        "R_unit_Pa_per_uLmin": R["R_unit"] * UL_MIN,
        "Pcap_groove_Pa": p_groove(p.gamma, a, p.theta_r, p.theta_s, P_s=g["P_skin"] / p.a, area=area),
        "Pburst_Pa": p_burst(p.gamma, a, p.theta_r, min(burst_angles(p).values())),
        "Na_bias_pct": 100 * float(ft["Na_bias"]),
        "t90_min": np.nan,
    }
    if with_t90 and np.isfinite(out["t_first_min"]):
        sr = step_response(p, Q - evaporation(p), kappa_half, reservoir="1d", n_tau=6, steps_per_tau=200, nr=80)
        out["t90_min"] = rtd_metrics(sr["t"], sr["s"])["t90"] / 60
    return out


def _value(p, name, u):
    _, lo, hi, dist, _ = next(s for s in SPACE if s[0] == name)
    if dist == "loguniform":
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    return lo + u * (hi - lo)


def tornado(base, K_of_delta, kappa_half):
    b = evaluate(base, K_of_delta, kappa_half)
    rows = []
    for name, lo, hi, dist, label in SPACE:
        r_lo = evaluate(base.with_(**{name: lo}), K_of_delta, kappa_half)
        r_hi = evaluate(base.with_(**{name: hi}), K_of_delta, kappa_half)
        for o in OUTPUTS:
            rows.append({"parameter": name, "label": label, "low": lo, "high": hi,
                         "base_value": getattr(base, name) if getattr(base, name) is not None else 0.0,
                         "output": o, "base": b[o], "at_low": r_lo[o], "at_high": r_hi[o]})
    return rows


def _mc_worker(args):
    base, names, U, K_of_delta, kappa_half = args
    out = []
    for u in U:
        p = base.with_(**{n: _value(base, n, x) for n, x in zip(names, u)})
        out.append(evaluate(p, K_of_delta, kappa_half))
    return out


def monte_carlo(base, K_of_delta, kappa_half, n=2000, seed=7, workers=16):
    rng = np.random.default_rng(seed)
    names = [s[0] for s in SPACE]
    U = rng.random((n, len(names)))
    chunks = np.array_split(U, workers * 4)
    with ProcessPoolExecutor(workers) as ex:
        res = sum(ex.map(_mc_worker, [(base, names, c, K_of_delta, kappa_half) for c in chunks]), [])
    X = np.array([[_value(base, nm, x) for nm, x in zip(names, u)] for u in U])
    Y = {o: np.array([r[o] for r in res]) for o in OUTPUTS}
    rho = []
    for o in OUTPUTS:
        y = Y[o]
        ok = np.isfinite(y)
        for j, nm in enumerate(names):
            rho.append({"output": o, "parameter": nm,
                        "spearman": spearmanr(X[ok, j], y[ok])[0] if ok.sum() > 10 else np.nan})
    return names, X, Y, rho
