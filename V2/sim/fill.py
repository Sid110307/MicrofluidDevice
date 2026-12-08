import numpy as np

from config import NL_MIN, UL_MIN
from geometry import derived, region_of, strip_membership

P_ATM = 101325.0
G = 9.81


def total_flow(p):
    return p.dens / 100.0 * derived(p)["A_open"] * p.q_gland * NL_MIN


def vapour(T_C):
    T = T_C + 273.15
    p_sat = 611.21 * np.exp((18.678 - T_C / 234.5) * (T_C / (257.14 + T_C)))   # Buck (1996)
    return p_sat * 0.018015 / (8.314462 * T), 1.87e-10 * T**2.072            # c_sat [kg/m3], D_v (Marrero-Mason)


def evap_rate(p, r_v=None, L_v=None, RH=None):
    """Diffusion-limited water loss through a vent: tube resistance + hemispherical far field [m^3/s]."""
    r_v = (p.vent_r if r_v is None else r_v) * 1e-3
    L_v = (p.vent_L if L_v is None else L_v) * 1e-3
    RH = p.RH if RH is None else RH
    c_sat, D_v = vapour(p.T_C)
    resist = L_v / (D_v * np.pi * r_v**2) + 1.0 / (4 * D_v * r_v)
    return (1 - RH) * c_sat / resist / p.rho


def evaporation(p):
    return p.E_evap * UL_MIN if p.E_evap is not None else evap_rate(p)


def reservoir_front(p, V_res_mm3):
    g = derived(p)
    V = np.asarray(V_res_mm3, dtype=float)
    r_out = np.sqrt(np.clip(p.R_res**2 - V / (np.pi * p.h_res), 0, None))
    V_in = np.clip(V - g["V_ring_el"], 0, None)
    r_in = np.sqrt(np.clip(p.R_el**2 - V_in / (np.pi * (p.h_res + p.h_el)), 0, None))
    return np.where(V <= g["V_ring_el"], r_out, r_in)


def fill_times(p, Q=None, E=None):
    g = derived(p)
    Q = total_flow(p) if Q is None else Q
    E = evaporation(p) if E is None else E
    Qn = np.where(Q > E, Q - E, np.nan)
    to_min = 1e-9 / 60.0
    return {
        "Q_uL_min": Q / UL_MIN,
        "t_channels_min": g["V_channels"] * to_min / Qn,
        "t_first_min": g["V_dead"] * to_min / Qn,
        "t_full_min": g["V_total"] * to_min / Qn,
        "Na_bias": E / Qn,
    }


def transient(p, t_min, Q=None, E=None):
    g = derived(p)
    Q = total_flow(p) if Q is None else Q
    E = evaporation(p) if E is None else E
    V_in = np.maximum(Q - E, 0) * np.asarray(t_min) * 60.0 * 1e9
    V_ch = np.minimum(V_in, g["V_channels"])
    V_res = np.clip(V_in - g["V_channels"], 0, g["V_res"] + g["V_el"])
    return {"t_min": np.asarray(t_min), "V_in": V_in, "f_channels": V_ch / g["V_channels"],
            "f_reservoir": V_res / (g["V_res"] + g["V_el"]), "r_front": reservoir_front(p, V_res)}


def fill_map(p, q_grid, dens_grid):
    g = derived(p)
    qq, dd = np.meshgrid(q_grid, dens_grid)
    Q = dd / 100.0 * g["A_open"] * qq * NL_MIN
    E = evaporation(p)
    out = fill_times(p, Q, E)
    return qq, dd, out


def unit_layout(p):
    """Fill units. V1: 38 single grooves + one merged unit (grooves 1 & 40 joined by the connector).
    V2: identical trees (trunk + branches + via)."""
    g = derived(p)
    vu = g["V_groove"] + g["V_inner"]
    if p.is_v2:
        return np.full(p.n_ch, vu)
    V = np.full(p.n_ch - 1, vu)
    V[-1] = 2 * vu + g["V_conn"]
    return V


def stochastic_fill(p, n_real=4000, cv=0.5, seed=1):
    """Poisson gland placement (per strip/unit) + gamma-distributed per-gland rate (CV=cv)."""
    rng = np.random.default_rng(seed)
    g = derived(p)
    lam_g = p.dens / 100.0 * g["A_open_groove"]
    lam_c = p.dens / 100.0 * g["A_open_conn"]
    n = p.n_ch
    counts = rng.poisson(lam_g, (n_real, n))
    counts_c = rng.poisson(lam_c, n_real)
    if p.is_v2:
        unit_counts = counts
    else:
        unit_counts = np.concatenate([counts[:, 1:n - 1], (counts[:, 0] + counts[:, n - 1] + counts_c)[:, None]], axis=1)
    shape = unit_counts / cv**2
    rate = np.where(unit_counts > 0, rng.gamma(np.maximum(shape, 1e-12), cv**2), 0.0)
    Qu = rate * p.q_gland * 1e-3                               # mm^3/min per unit
    Vu = unit_layout(p)
    with np.errstate(divide="ignore"):
        tu = np.where(Qu > 0, Vu / Qu, np.inf)
    Qtot = Qu.sum(axis=1)
    V_target = g["V_ring_el"]
    order = np.argsort(tu, axis=1)
    ts = np.take_along_axis(tu, order, axis=1)
    qs = np.take_along_axis(Qu, order, axis=1)
    cq = np.cumsum(qs, axis=1)
    cqt = np.cumsum(qs * np.where(np.isfinite(ts), ts, 0), axis=1)
    t_nb = np.full(n_real, np.inf)
    for j in range(ts.shape[1]):
        cand = (V_target + cqt[:, j]) / np.where(cq[:, j] > 0, cq[:, j], np.nan)
        nxt = ts[:, j + 1] if j + 1 < ts.shape[1] else np.full(n_real, np.inf)
        ok = np.isfinite(ts[:, j]) & (cand >= ts[:, j]) & (cand <= nxt) & ~np.isfinite(t_nb)
        t_nb[ok] = cand[ok]
    t_bf = (Vu.sum() + V_target) / np.where(Qtot > 0, Qtot, np.nan)
    return {"t_first_nobackfill_min": t_nb, "t_first_backfill_min": t_bf,
            "dead_unit_frac": (Qu == 0).mean(axis=1), "glands_captured": unit_counts.sum(axis=1),
            "counts_per_groove": counts.ravel(), "Q_uL_min": Qtot}


def gland_capture(p, dens=None, n_real=200, pore_d=0.06, seed=2):
    """Geometric capture of uniformly random gland pores under the contact disc."""
    rng = np.random.default_rng(seed)
    g = derived(p)
    dens = p.dens if dens is None else dens
    Rc = p.R_dev - p.fillet
    lam = dens / 100.0 * np.pi * Rc**2
    labels = ["captured (centre in strip)", "partial (pore straddles edge)", "between grooves",
              "centre (under reservoir)", "gap sector (no grooves)", "rim (outside channel field)"]
    tally = {k: 0.0 for k in labels}
    for _ in range(n_real):
        n = rng.poisson(lam)
        r = Rc * np.sqrt(rng.random(n))
        th = 2 * np.pi * rng.random(n)
        x, y = r * np.cos(th), r * np.sin(th)
        inner = strip_membership(p, x, y, margin=-pore_d / 2) >= 0
        centre = strip_membership(p, x, y) >= 0
        outer = strip_membership(p, x, y, margin=+pore_d / 2) >= 0
        tally[labels[0]] += centre.sum()
        tally[labels[1]] += (outer & ~inner).sum()
        reg = region_of(p, x[~outer], y[~outer])
        for lab in labels[2:]:
            tally[lab] += (reg == lab).sum()
    total = lam * n_real
    rows = [{"category": k, "fraction": v / total, "glands_per_device": v / n_real} for k, v in tally.items()]
    rows.append({"category": "analytic open-area fraction", "fraction": g["A_open"] / g["A_contact"],
                 "glands_per_device": dens / 100.0 * g["A_open"]})
    return rows


def backpressure(p, P_visc, P_cap_groove, P_burst):
    g = derived(p)
    sources = {
        "viscous network (max node)": P_visc,
        "capillary resistance of groove (if Pc<0)": max(0.0, -P_cap_groove),
        "burst at inner-channel exit": P_burst,
        "hydrostatic, device vertical (r_out)": p.rho * G * g["r_out"] * 1e-3,
        "sealed reservoir, 10% air compression": P_ATM * (1 / 0.9 - 1),
    }
    return [{"source": k, "P_Pa": v, "q_over_q0": max(0.0, 1 - v / p.P_s)} for k, v in sources.items()]


def sealed_capacity(p):
    """Liquid volume admitted before trapped air reaches the gland stall pressure."""
    g = derived(p)
    return g["V_total"] * p.P_s / (P_ATM + p.P_s)
