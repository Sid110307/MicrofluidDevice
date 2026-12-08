import numpy as np
from scipy.integrate import solve_ivp

from hydraulics import K_CIRCLE, k_half_series, k_rect_series


def cosd(x):
    return np.cos(np.radians(x))


def p_groove(gamma, a_m, th_r, th_s, P_r=np.pi, P_s=2.0, area=np.pi / 2):
    """Composite-perimeter Young-Laplace (Princen/Mayer-Stowe) for a unit-radius section scaled by a."""
    return gamma * (P_r * cosd(th_r) + P_s * cosd(th_s)) / (area * a_m)


def p_circle(gamma, r_m, th):
    return 2 * gamma * cosd(th) / r_m


def p_gap(gamma, h_m, th1, th2):
    return gamma * (cosd(th1) + cosd(th2)) / h_m


def p_burst(gamma, a_m, th, beta):
    """Gibbs-pinned meniscus at an expansion with wall turning angle beta (Cho 2007 form, circular)."""
    return -2 * gamma * cosd(np.minimum(th + beta, 180.0)) / a_m


def burst_angles(p):
    if p.is_v2:
        return {"via exit into chamber floor (beta=90)": 90.0}
    return {"top edge (beta=90-phi)": 90.0 - p.phi, "side (beta=90)": 90.0, "bottom edge (beta=90+phi)": 90.0 + p.phi}


def p_rect(gamma, d_m, w_m, th_r, th_s, P_skin_m=None, area_m2=None):
    """Composite-perimeter Young-Laplace for a skin-closed rectangular groove (resin floor + 2 walls, skin lid)."""
    P_skin_m = w_m if P_skin_m is None else P_skin_m
    area_m2 = w_m * d_m if area_m2 is None else area_m2
    return gamma * ((w_m + 2 * d_m) * cosd(th_r) + P_skin_m * cosd(th_s)) / area_m2


def groove_pressures(p, th_r, th_s, g=None):
    """Capillary pressure of every skin-open groove type; the minimum limits wicking."""
    if not p.is_v2:
        return {"groove": p_groove(p.gamma, p.a * 1e-3, th_r, th_s)}
    return {"groove (branch)": p_rect(p.gamma, p.d_g * 1e-3, p.w_g * 1e-3, th_r, th_s),
            "groove (trunk)": p_rect(p.gamma, p.d_g * 1e-3, p.w_t * 1e-3, th_r, th_s)}


def groove_wicking(p, th_r, th_s, dw=0.0, dd=0.0, delta=0.0):
    """Weakest wicking pressure of the skin-open grooves [Pa] for a printed width offset dw (total), depth offset dd and
    a circular skin bulge delta [mm] (V1: half-round groove of radius a + dw/2)."""
    from geometry import skin_segment
    if not p.is_v2:
        a = p.a + dw / 2
        seg, P_s = skin_segment(a, delta)
        return p_groove(p.gamma, a * 1e-3, th_r, th_s, P_s=P_s / a, area=(np.pi * a**2 / 2 - seg) / a**2)
    out = []
    d = p.d_g + dd
    for w in (p.w_g + dw, p.w_t + dw):
        seg, P_s = skin_segment(w / 2, min(delta, 0.999 * d))
        out.append(p_rect(p.gamma, d * 1e-3, w * 1e-3, th_r, th_s, P_s * 1e-3, (w * d - seg) * 1e-6))
    return np.minimum(*out)


def fill_barrier(p, th_r, th_s=None, th_lid=None):
    """Largest pressure the glands must supply to push the sweat front through the path [Pa]: max over the elements
    of the capillary resistance (where capillarity pushes back) and the burst pressure at the exit into the chamber.
    The front crosses one element at a time, so the barriers do not add. Lid angle = resin angle unless given."""
    th_s = p.theta_s if th_s is None else th_s
    th_lid = th_r if th_lid is None else th_lid
    e = element_pressures(p, th_r, th_s, th_lid)
    resist = [np.maximum(-v, 0.0) for k, v in e.items() if not k.startswith("burst")]
    burst = np.minimum.reduce([np.maximum(v, 0.0) for k, v in e.items() if k.startswith("burst")])
    return np.maximum.reduce(resist + [burst])


def element_pressures(p, th_r, th_s, th_lid=None):
    th_lid = p.theta_lid if th_lid is None else th_lid
    if p.is_v2:
        rv = p.via_r * 1e-3
        out = {**groove_pressures(p, th_r, th_s),
               "via": p_circle(p.gamma, rv, th_r),
               "chamber gap": p_gap(p.gamma, p.h_res * 1e-3, th_r, th_lid),
               "lid vent": p_circle(p.gamma, p.vent_r * 1e-3, th_lid)}
        for name, beta in burst_angles(p).items():
            out["burst " + name] = p_burst(p.gamma, rv, th_r, beta)
        return out
    a = p.a * 1e-3
    out = {
        "groove": p_groove(p.gamma, a, th_r, th_s),
        "connector": p_groove(p.gamma, a, th_r, th_s),
        "inner channel": p_circle(p.gamma, a, th_r),
        "reservoir gap": p_gap(p.gamma, p.h_res * 1e-3, th_r, th_lid),
        "electrode pipe": p_circle(p.gamma, p.r_pipe * 1e-3, th_r),
    }
    for name, beta in burst_angles(p).items():
        out["burst " + name] = p_burst(p.gamma, a, th_r, beta)
    return out


def mobility(kind, a_m, asp=1.0):
    """K_A = (Q/A) * mu / G  [m^2]; a_m = radius (circle, half) or depth (rect of width asp*depth)."""
    if kind == "circle":
        return K_CIRCLE / np.pi * a_m**2
    if kind == "rect":
        return k_rect_series(asp) / asp * a_m**2
    return k_half_series() / (np.pi / 2) * a_m**2


def washburn_x(t, Pc, KA, mu):
    return np.sqrt(np.maximum(2 * Pc * KA * t / mu, 0.0))


def washburn_time(L, Pc, KA, mu):
    return np.where(Pc > 0, mu * L**2 / (2 * Pc * KA), np.inf)


def washburn_ode(t_eval, Pc, KA, mu, rho, a_m, area_m2, c_end=1.5):
    """Bosanquet inertia + Sampson entrance (c_end*mu/a^3) + viscous; returns x(t)."""
    Rs = c_end * mu / a_m**3 * area_m2

    def rhs(t, y):
        x, v = y
        return [v, (Pc - (mu / KA) * x * v - Rs * v - rho * v**2) / (rho * x)]

    x0 = 1e-7
    v0 = np.sqrt(max(Pc, 0.0) / rho)
    sol = solve_ivp(rhs, (0.0, t_eval[-1]), [x0, v0], t_eval=t_eval, method="LSODA", rtol=1e-8, atol=[1e-12, 1e-12])
    return sol.y[0]
