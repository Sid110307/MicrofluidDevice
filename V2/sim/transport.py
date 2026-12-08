import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.sparse.linalg import splu

from geometry import derived

KAPPA_CIRCLE = 1.0 / 48.0
KAPPA_GAP = 1.0 / 210.0


def _tridiag_solve(lo, di, up, rhs):
    ab = np.zeros((3, len(di)))
    ab[0, 1:] = up[:-1]
    ab[1] = di
    ab[2, :-1] = lo[1:]
    return solve_banded((1, 1), ab, rhs)


class Groove1D:
    """Dead-end groove fed uniformly along its skin-open length (x=0 outer end, x=L outlet).
    V1: one half-round groove. V2: one tree unit as an equivalent groove of the same volume and path length."""

    def __init__(self, p, kappa, n=60):
        g = derived(p)
        self.A = g["A_eq"] * 1e-6
        self.a = g["ell"] * 1e-3
        L = g["L_groove"] * 1e-3
        L_open = g["L_open"] * 1e-3
        self.dx = L / n
        xf = np.linspace(0, L, n + 1)
        frac = np.clip((L_open - xf[:-1]) / self.dx, 0, 1)
        self.S = frac / frac.sum()
        self.Qf = np.concatenate([[0.0], np.cumsum(self.S)])
        self.V = np.full(n, self.A * self.dx)
        self.D, self.kappa, self.n = p.D, kappa, n
        self.c = np.zeros(n)

    def coeffs(self, Q, dt):
        Qf = self.Qf * Q
        U = Qf / self.A
        d = self.A * self.D * (1 + self.kappa * (U * self.a / self.D) ** 2) / self.dx
        d[0] = d[-1] = 0.0
        di = self.V / dt + Qf[1:] + d[:-1] + d[1:]
        lo = -(Qf[:-1] + d[:-1])
        up = -d[1:]
        return lo, di, up

    def step(self, Q, dt, c_g):
        lo, di, up = self.coeffs(Q, dt)
        self.c = _tridiag_solve(lo, di, up, self.V / dt * self.c + self.S * Q * c_g)
        return self.c[-1]


class Pipe1D:
    """Circular inner channel (V1) / via (V2): plug flow + Taylor-Aris dispersion, Danckwerts inlet."""

    def __init__(self, p, n=20):
        g = derived(p)
        self.A = g["A_circ"] * 1e-6
        self.a = g["r_c"] * 1e-3
        self.dx = g["L_inner"] * 1e-3 / n
        self.V = np.full(n, self.A * self.dx)
        self.V[-1] += (g["V_inner"] - g["A_circ"] * g["L_inner"]) * 1e-9      # widened via end (V2 SL1)
        self.D, self.n = p.D, n
        self.c = np.zeros(n)

    def step(self, Q, dt, c_in):
        U = Q / self.A
        d = self.A * self.D * (1 + KAPPA_CIRCLE * (U * self.a / self.D) ** 2) / self.dx
        dd = np.full(self.n + 1, d)
        dd[0] = dd[-1] = 0.0
        di = self.V / dt + Q + dd[:-1] + dd[1:]
        lo = -(Q + dd[:-1])
        up = -dd[1:]
        rhs = self.V / dt * self.c
        rhs[0] += Q * c_in
        self.c = _tridiag_solve(lo, di, up, rhs)
        return self.c[-1]


class Reservoir1D:
    """Depth-averaged radial reservoir, inlet ring -> central vent, Taylor dispersion across the gap.
    V1: inlet at the side wall. V2: inlet at the via ring (floor); the annulus outside it is diffusion-only."""

    def __init__(self, p, n=120):
        self.R, self.h = p.R_res * 1e-3, p.h_res * 1e-3
        self.rf = np.linspace(0, self.R, n + 1)
        r_in = p.r_v * 1e-3 if p.is_v2 else self.R
        self.j_in = int(np.clip(np.searchsorted(self.rf, r_in) - 1, 0, n - 1))
        rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        depth = np.where(rc < p.R_el * 1e-3, self.h + p.h_el * 1e-3, self.h)
        self.V = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2) * depth
        self.el = rc < p.R_el * 1e-3
        self.w_el = (self.rf[1:] ** 2 - self.rf[:-1] ** 2) * self.el
        self.D, self.n = p.D, n
        self.c = np.zeros(n)

    def step(self, Q, dt, c_in):
        dr = self.rf[1] - self.rf[0]
        r = self.rf[1:-1]
        Qf = np.where(np.arange(1, self.n) <= self.j_in, Q, 0.0)          # inward flux through internal faces
        U = Qf / (2 * np.pi * r * self.h)
        d = self.D * (1 + KAPPA_GAP * (U * self.h / self.D) ** 2) * 2 * np.pi * r * self.h / dr
        dd = np.concatenate([[0.0], d, [0.0]])
        q_out = np.concatenate([[Q], Qf])                                   # flux leaving each cell inward
        q_in = np.concatenate([Qf, [0.0]])                                  # flux entering from the outer cell
        di = self.V / dt + q_out + dd[:-1] + dd[1:]
        up = -(q_in + dd[1:])
        lo = -dd[:-1]
        rhs = self.V / dt * self.c
        rhs[self.j_in] += Q * c_in
        self.c = _tridiag_solve(lo, di, up, rhs)
        return self.reading()

    def reading(self):
        return float(np.sum(self.c * self.w_el) / np.sum(self.w_el))


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Reservoir2D:
    """Axisymmetric (r,z) finite-volume reservoir. Ring inlet on the side wall (smeared 40 inner channels),
    divergence-free flow from a Stokes stream function; fill-and-displace front, then an outlet mode:
    'vent' (central lid vent overflow), 'ring' (floor outlet at the electrode-pipe openings), 'sealed' (no flow)."""

    def __init__(self, p, nr=120, nz_main=21, ring=(1.75, 2.75)):
        g = derived(p)
        mm = 1e-3
        self.p = p
        self.R, self.h, self.h_el = p.R_res * mm, p.h_res * mm, p.h_el * mm
        k = max(1, int(np.ceil(p.h_el / (p.h_res / nz_main) - 1e-9)))       # whole layers in the electrode pocket
        nz_main = max(nz_main, int(round(p.h_res * k / p.h_el)))            # V1: 21 (unchanged), V2: 24
        self.dz = self.h / nz_main
        self.n_rec = max(1, int(round(self.h_el / self.dz)))
        self.nz = nz_main + self.n_rec
        self.nr = nr
        self.rf = np.linspace(0, self.R, nr + 1)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.z0 = (p.t_dev - p.h_res - p.h_el) * mm
        self.zf = self.z0 + np.arange(self.nz + 1) * self.dz
        self.z_floor = self.z0 + self.n_rec * self.dz
        self.r_el, self.i_el = p.R_el * mm, int(np.sum(self.rc < p.R_el * mm))
        self.fluid = np.ones((nr, self.nz), bool)
        self.fluid[self.i_el:, :self.n_rec] = False
        ring_area = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)
        self.vol = np.outer(ring_area, np.full(self.nz, self.dz))
        self.z_c, self.b = (g["z_wall"]) * mm + (self.z_floor - (p.t_dev - p.h_res) * mm), g["b_open"] * mm
        self.floor_inlet = p.is_v2
        self.r_v = p.r_v * mm
        self.ring = (ring[0] * mm, ring[1] * mm)
        self.vent_r = p.vent_r * mm
        self.D = p.D
        self.idx = -np.ones((nr, self.nz), int)
        self.c = np.zeros((nr, self.nz))
        self.active_cols = np.zeros(nr, bool)
        self.psi_cache = {}

    def psi(self, mode):
        if mode in self.psi_cache:
            return self.psi_cache[mode]
        r = self.rf[:, None]
        z = self.zf[None, :]
        zeta = np.clip((z - self.z_floor) / self.h, 0, 1)
        F = 3 * zeta**2 - 2 * zeta**3
        if self.floor_inlet:
            u = np.clip((r - self.r_v) / self.b, -1, 1)
            S_in = 0.5 + (u * np.sqrt(1 - u**2) + np.arcsin(u)) / np.pi       # via ring smeared on the floor
            if mode == "fill":                         # front sweeps inward from the wall, as in V1
                out = np.where(z <= self.z_floor + 1e-15, 0.0, F + 0 * r)
            elif mode == "vent":                       # floor ring in, central lid vent out; recess diffusion-only
                out = S_in * (1 - F) + np.minimum(1.0, (r / self.vent_r) ** 2) * F
                out = np.where(z < self.z_floor - 1e-15, 0.0, out)
            else:
                out = np.zeros((self.nr + 1, self.nz + 1))
            self.psi_cache[mode] = out
            return out
        u = np.clip((z - self.z_c) / self.b, -1, 1)
        F_in = 0.5 + (u * np.sqrt(1 - u**2) + np.arcsin(u)) / np.pi
        w = np.exp(-(self.R - r) / (self.h / np.pi))
        base = w * F_in + (1 - w) * F
        base = np.where(z <= self.z_floor + 1e-15, 0.0, base)
        if mode == "fill":
            out = base * np.ones_like(r)
        elif mode == "vent":
            out = base * np.minimum(1.0, (r / self.vent_r) ** 2)
        elif mode == "ring":
            s = _smoothstep((r - self.ring[0]) / (self.ring[1] - self.ring[0]))
            out = s * (base - 1.0)
        else:
            out = np.zeros((self.nr + 1, self.nz + 1))
        self.psi_cache[mode] = out
        return out

    def fluxes(self, mode):
        P = self.psi(mode)
        Fr = -(P[:, 1:] - P[:, :-1])          # (nr+1, nz) outward radial flux per unit Q
        Fz = P[1:, :] - P[:-1, :]             # (nr, nz+1) upward flux per unit Q
        return Fr, Fz

    def build(self, Q, dt, mode):
        act = self.fluid & self.active_cols[:, None]
        self.idx[:] = -1
        cells = np.argwhere(act)
        self.idx[act] = np.arange(len(cells))
        N = len(cells)
        Fr, Fz = self.fluxes(mode)
        Fr, Fz = Fr * Q, Fz * Q
        rows, cols, vals = [], [], []
        diag = self.vol[act] / dt
        diag = diag.copy()
        out_front = np.zeros(self.nz)
        b_in = np.zeros(N)
        I, K = cells[:, 0], cells[:, 1]
        me = self.idx[I, K]
        dr = self.rf[1] - self.rf[0]

        def add_face(i0, k0, i1, k1, F, cond):
            """Face between cell0 (i0,k0) and cell1 (i1,k1); F>0 flows 0->1."""
            n0 = self.idx[i0, k0]
            n1 = np.where((i1 >= 0) & (i1 < self.nr) & (k1 >= 0) & (k1 < self.nz),
                          self.idx[np.clip(i1, 0, self.nr - 1), np.clip(k1, 0, self.nz - 1)], -1)
            both = n1 >= 0
            n0, n1, F, cond = n0[both], n1[both], F[both], cond[both]
            fp, fm = np.maximum(F, 0), np.maximum(-F, 0)
            np.add.at(diag, n0, fp + cond)
            np.add.at(diag, n1, fm + cond)
            rows.extend([n1, n0])
            cols.extend([n0, n1])
            vals.extend([-fp - cond, -fm - cond])

        sel = I < self.nr - 1
        i0, k0 = I[sel], K[sel]
        cond = self.D * 2 * np.pi * self.rf[i0 + 1] * self.dz / dr
        add_face(i0, k0, i0 + 1, k0, Fr[i0 + 1, k0], cond)
        front = (I > 0) & ~self.active_cols[np.maximum(I - 1, 0)]
        n_f = me[front]
        F_in_front = -Fr[I[front], K[front]]
        np.add.at(diag, n_f, np.maximum(F_in_front, 0))
        np.add.at(out_front, K[front], np.maximum(F_in_front, 0))
        self.front_cells = (I[front], K[front], np.maximum(F_in_front, 0))
        wall = I == self.nr - 1
        Fw = Fr[self.nr, K[wall]]
        b_in[me[wall]] += np.maximum(-Fw, 0)
        np.add.at(diag, me[wall], np.maximum(Fw, 0))
        sel = K < self.nz - 1
        i0, k0 = I[sel], K[sel]
        area = np.pi * (self.rf[i0 + 1] ** 2 - self.rf[i0] ** 2)
        add_face(i0, k0, i0, k0 + 1, Fz[i0, k0 + 1], self.D * area / self.dz)
        top = K == self.nz - 1
        Ft = Fz[I[top], self.nz]
        np.add.at(diag, me[top], np.maximum(Ft, 0))
        bottom_k = np.where(I < self.i_el, 0, self.n_rec)
        bot = K == bottom_k
        Fb = -Fz[I[bot], K[bot]]
        np.add.at(diag, me[bot], np.maximum(Fb, 0))
        np.add.at(b_in, me[bot], np.maximum(-Fb, 0))
        self.out_cells = (np.concatenate([me[top], me[bot]]), np.concatenate([np.maximum(Ft, 0), np.maximum(Fb, 0)]))
        rows.append(np.arange(N))
        cols.append(np.arange(N))
        vals.append(diag)
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        return splu(A), b_in, act

    def reading(self):
        act = self.fluid[:, 0] & self.active_cols & (self.rc < self.r_el)
        if not act.any():
            return np.nan
        w = (self.rf[1:] ** 2 - self.rf[:-1] ** 2)[act]
        return float(np.sum(self.c[act, 0] * w) / np.sum(w))

    def mass(self):
        act = self.fluid & self.active_cols[:, None]
        return float(np.sum(self.c[act] * self.vol[act]))

    def col_volume(self, i):
        return float(np.sum(self.vol[i][self.fluid[i]]))


class Chain:
    """Representative groove -> inner channel -> reservoir, n_ch identical units in parallel."""

    def __init__(self, p, kappa_half, reservoir="2d", nr=120):
        self.p = p
        self.groove = Groove1D(p, kappa_half)
        self.pipe = Pipe1D(p)
        self.res = Reservoir2D(p, nr=nr) if reservoir == "2d" else Reservoir1D(p, n=nr)
        self.is2d = reservoir == "2d"
        self.m_in = self.m_out = 0.0
        self._lu = {}

    def upstream(self, Q, dt, c_g):
        Qu = Q / self.p.n_ch
        return self.pipe.step(Qu, dt, self.groove.step(Qu, dt, c_g))

    def set_full(self, c0=0.0):
        self.groove.c[:] = c0
        self.pipe.c[:] = c0
        self.res.c[:] = c0
        if self.is2d:
            self.res.active_cols[:] = True

    def step_full(self, Q, dt, c_g, mode="vent"):
        if mode == "sealed":
            Q = 0.0
        c_in = self.upstream(Q, dt, c_g)
        if not self.is2d:
            return self.res.step(Q, dt, c_in)
        key = (Q, dt, mode)
        if key not in self._lu:
            self._lu = {key: self.res.build(Q, dt, mode)}
        lu, b_in, act = self._lu[key]
        c_old = self.res.c[act]
        new = lu.solve(self.res.vol[act] / dt * c_old + b_in * c_in)
        self.res.c[act] = new
        idx, F = self.res.out_cells
        self.m_in += Q * dt * c_in
        self.m_out += dt * np.sum(F * new[idx])
        self.c_out = float(np.sum(F * new[idx]) / np.sum(F)) if np.sum(F) > 0 else np.nan
        return self.res.reading()

    def fill_reservoir(self, Q_of_t, cg_of_t, t0, dt_max, record=None):
        """Column-by-column fill-and-displace (front moves inward, fountain mixing at the meniscus)."""
        res = self.res
        t = t0
        out = []
        for j in range(res.nr - 1, -1, -1):
            Q = Q_of_t(t)
            V_col = res.col_volume(j)
            T_col = V_col / Q
            n_sub = max(1, int(np.ceil(T_col / dt_max)))
            dt = T_col / n_sub
            m_new = 0.0
            if res.active_cols.any():
                lu, b_in, act = res.build(Q, dt, "fill")
                fi, fk, fF = res.front_cells
                for _ in range(n_sub):
                    t += dt
                    c_in = self.upstream(Q, dt, cg_of_t(t))
                    new = lu.solve(res.vol[act] / dt * res.c[act] + b_in * c_in)
                    res.c[act] = new
                    m_new += dt * np.sum(fF * res.c[fi, fk])
                    self.m_in += Q * dt * c_in
                    out.append((t, res.reading(), res.rf[j + 1]))
                    if record is not None:
                        record(t, self)
            else:
                for _ in range(n_sub):
                    t += dt
                    c_in = self.upstream(Q, dt, cg_of_t(t))
                    m_new += Q * dt * c_in
                    self.m_in += Q * dt * c_in
            res.c[j, res.fluid[j]] = m_new / V_col
            res.active_cols[j] = True
            out.append((t, res.reading(), res.rf[j]))
            if record is not None:
                record(t, self)
        return t, np.array(out)


def step_response(p, Q, kappa_half, reservoir="2d", mode="vent", n_tau=8.0, steps_per_tau=300, nr=120):
    g = derived(p)
    tau = g["V_total"] * 1e-9 / Q
    dt = tau / steps_per_tau
    ch = Chain(p, kappa_half, reservoir, nr=nr)
    ch.set_full(0.0)
    n = int(n_tau * steps_per_tau)
    t = np.arange(1, n + 1) * dt
    s, s_out = np.empty(n), np.full(n, np.nan)
    for i in range(n):
        s[i] = ch.step_full(Q, dt, 1.0, mode)
        if ch.is2d:
            s_out[i] = ch.c_out
    out = {"t": t, "s": s, "tau": tau, "s_out": s_out}
    if ch.is2d:
        out["mass_err"] = (ch.m_in - ch.m_out - ch.res.mass()) / max(ch.m_in, 1e-300)
    return out


def crossing(t, s, level):
    i = np.argmax(s >= level)
    if s[i] < level:
        return np.nan
    if i == 0:
        return t[0] * level / max(s[0], 1e-300)
    return t[i - 1] + (level - s[i - 1]) * (t[i] - t[i - 1]) / (s[i] - s[i - 1])


def rtd_metrics(t, s):
    """Moments of the step response F(t)=s; tanks-in-series N and closed-closed axial-dispersion Pe."""
    one = np.clip(1 - s, 0, None)
    dt = np.diff(np.concatenate([[0.0], t]))
    tm = np.sum(one * dt)
    var = 2 * np.sum(t * one * dt) - tm**2
    N = tm**2 / var
    r = var / tm**2

    def f(Pe):
        return 2 / Pe - 2 / Pe**2 * (1 - np.exp(-Pe)) - r

    Pe = brentq(f, 1e-6, 1e5) if 0 < r < 1 else np.nan
    return {"t_mean": tm, "variance": var, "N_tanks": N, "Pe_axial": Pe,
            "t10": crossing(t, s, 0.1), "t50": crossing(t, s, 0.5), "t90": crossing(t, s, 0.9)}


def tis_response(t, tm, N):
    from scipy.special import gammainc
    return gammainc(N, N * t / tm)


def groove_cstr_check(p, Q, kappa_half):
    """High-Pe limit: distributed-inflow dead-end groove outlet obeys 1-exp(-t/tau_g) (plug flow)."""
    pp = p.with_(D=1e-15)
    g = derived(p)
    Qu = Q / p.n_ch
    tau = g["V_groove"] * 1e-9 / Qu
    gr = Groove1D(pp, kappa_half, n=400)
    dt = tau / 800
    t = np.arange(1, 8001) * dt
    out = np.array([gr.step(Qu, dt, 1.0) for _ in t])
    L_open = g["L_open"]
    tau_open = tau * L_open / g["L_groove"]
    delay = tau - tau_open
    exact = np.where(t > delay, 1 - np.exp(-(t - delay) / tau_open), 0.0)
    return t, out, exact, tau


def peclet_table(p, Q_list, kappa_half):
    g = derived(p)
    a, rc, h = g["ell"] * 1e-3, g["r_c"] * 1e-3, p.h_res * 1e-3
    rows = []
    for Q in Q_list:
        Qu = Q / p.n_ch
        Ug = Qu / (g["A_eq"] * 1e-6)
        Ui = Qu / (g["A_circ"] * 1e-6)
        Ur = Q / (2 * np.pi * p.R_el * 1e-3 * h)
        rows.append({
            "Q_uL_min": Q / (1e-9 / 60),
            "Pe_groove_a": Ug * a / p.D, "TaylorFactor_groove": 1 + kappa_half * (Ug * a / p.D) ** 2,
            "Pe_groove_L": Ug * g["L_groove"] * 1e-3 / p.D,
            "Pe_inner_a": Ui * rc / p.D, "TaylorFactor_inner": 1 + KAPPA_CIRCLE * (Ui * rc / p.D) ** 2,
            "Pe_inner_L": Ui * g["L_inner"] * 1e-3 / p.D,
            "Pe_gap_at_Rel": Ur * h / p.D, "TaylorFactor_gap": 1 + KAPPA_GAP * (Ur * h / p.D) ** 2,
            "Pe_reservoir_radial": Q / (2 * np.pi * h * p.D),
            "tau_groove_min": g["V_groove"] * 1e-9 / Qu / 60, "tau_inner_min": g["V_inner"] * 1e-9 / Qu / 60,
            "tau_reservoir_min": (g["V_res"] + g["V_el"]) * 1e-9 / Q / 60, "tau_total_min": g["V_total"] * 1e-9 / Q / 60,
            "t_diff_gap_min": h**2 / p.D / 60, "t_diff_groove_section_min": a**2 / p.D / 60,
            "Pe_reservoir_radial_check": Q / (2 * np.pi * h * p.D),
        })
    return rows
