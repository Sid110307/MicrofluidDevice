import numpy as np
from scipy.integrate import solve_ivp

from hydraulics import K_CIRCLE, k_half_series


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
    return {"top edge (beta=90-phi)": 90.0 - p.phi, "side (beta=90)": 90.0, "bottom edge (beta=90+phi)": 90.0 + p.phi}


def element_pressures(p, th_r, th_s, th_lid=None):
    a = p.a * 1e-3
    th_lid = p.theta_lid if th_lid is None else th_lid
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


def mobility(kind, a_m):
    """K_A = (Q/A) * mu / G  [m^2]."""
    if kind == "circle":
        return K_CIRCLE / np.pi * a_m**2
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
