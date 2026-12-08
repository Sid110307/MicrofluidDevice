"""Animation data for mfd_v2_flow from the V2 simulation (V2/sim, imported read-only).

Writes data/anim_data.npz (arrival-time rasters, pores, per-frame levels, Na+ fields, flow-line paths) and
data/meta.json.  Run with any Python that has numpy, scipy, shapely and contourpy:  python prep_data.py
"""
import csv
import json
import sys
from pathlib import Path

import contourpy
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "sim"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SIM))
from config import PIXEL, v2_params  # noqa: E402
from geometry import derived, v2_member, v2_shapes  # noqa: E402
import fill  # noqa: E402
import transport as tr  # noqa: E402

FPS = 30
# video second -> real minute (PCHIP: monotone, flat during the title and the end card)
KNOTS = np.array([(0.0, 0.0), (4.0, 0.0), (9.5, 8.0), (16.5, 67.0), (20.0, 76.5), (26.0, 95.0), (28.5, 120.0),
                  (34.0, 420.0), (38.5, 420.0)])
N_FRAMES = int(round(KNOTS[-1, 0] * FPS))
NA0, NA1 = 50.0, 80.0                  # gland [Na+] before / after the step (as in sim/results/memory_protocol.csv)
T_STEP = 120.0                         # min; gland [Na+] steps here (chamber full at 93.9 min)
KAPPA = 0.0288696                      # key_numbers.csv: branch-rectangle Taylor coefficient
H = PIXEL / 2                          # groove raster cell [mm]
HC = 0.03                              # chamber raster cell [mm]
HG = 0.025                             # global groove-texture cell [mm]
EXT_G = 14.2                           # global raster half-size [mm]
THETA_C = 2.8125                       # cutaway plane [deg]: centreline of a second-level branch of tree 0
SECTION_R = (9.3, 10.6, 11.9)          # pores placed on that plane (their ducts show in the section)
R_CONTACT = 14.5                       # skin contact disc (inside the rounded edge)
W_OUT = 0.35                           # growth weight of fronts moving away from the via (air must leave
                                       # through the skin contact there; toward the via it escapes freely)
THETA_SKIN = 80.0
PAD_R, PAD_PHI_H = 5.0, 0.24           # absorbent pad radius [mm], porosity x thickness [mm] (illustrative)
INSET = 0.003                          # liquid surfaces kept this far inside the resin walls [mm]


def key_numbers():
    with open(SIM / "results" / "key_numbers.csv", newline="") as f:
        return {r["quantity"]: r["value"] for r in csv.DictReader(f)}


def step_row():
    with open(SIM / "results" / "step_response_lag.csv", newline="") as f:
        return next(r for r in csv.DictReader(f)
                    if abs(float(r["Q_uL_min"]) - 0.481499) < 1e-4 and r["reservoir_model"] == "2d"
                    and r["outlet"] == "vent")


def time_map():
    T = PchipInterpolator(KNOTS[:, 0], KNOTS[:, 1])
    tau = np.arange(N_FRAMES) / FPS
    return tau, T(tau), 60.0 * T.derivative()(tau)


# ------------------------------------------------------------------------------------------- growth model
class Growth:
    """Supply-limited liquid growth on a raster: every wet cluster fills its dry neighbour cells at its total
    supply rate, shared by contact weight (smooth, round fronts) and optionally by direction (slower away from
    the via). Clusters merge on contact; volume is exact, so fill times are volume / supply."""

    OFFS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def __init__(self, mask, vol, dv=None, h=1.0):
        self.ij = np.argwhere(mask)
        n = len(self.ij)
        idx = -np.ones(mask.shape, int)
        idx[mask] = np.arange(n)
        self.nbr = -np.ones((n, 8), int)
        for k, (di, dj) in enumerate(self.OFFS):
            i, j = self.ij[:, 0] + di, self.ij[:, 1] + dj
            ok = (i >= 0) & (i < mask.shape[0]) & (j >= 0) & (j < mask.shape[1])
            self.nbr[ok, k] = idx[i[ok], j[ok]]
        self.diag = np.array([False] * 4 + [True] * 4)
        self.vol = np.asarray(vol, float) * np.ones(n)
        self.dv, self.h = dv, h
        self.lab = -np.ones(n, int)
        self.T = np.full(n, np.inf)
        self.acc = np.zeros(n)
        self.own = -np.ones(n, int)
        self.front = np.zeros(n, bool)
        self.blocked = np.zeros(n, bool)
        self.q, self.pool, self.parent = [], [], []
        self.t = 0.0
        self.drops = []

    def find(self, c):
        while self.parent[c] != c:
            self.parent[c] = self.parent[self.parent[c]]
            c = self.parent[c]
        return c

    def roots(self):
        return np.array([self.find(c) for c in range(len(self.parent))], int)

    def new_cluster(self, q, pool=0.0):
        self.q.append(q)
        self.pool.append(pool)
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[b] = a
            self.q[a] += self.q[b]
            self.pool[a] += self.pool[b]
            self.q[b] = self.pool[b] = 0.0
        return a

    def seed(self, cell, cid):
        """Cell becomes frontier of cluster cid (fills at the cluster rate even without wet neighbours)."""
        self.front[cell] = True
        self.own[cell] = cid

    def wet(self, cells, cid_of_cells):
        cells = np.atleast_1d(cells)
        cids = np.atleast_1d(cid_of_cells)
        self.lab[cells] = cids
        self.T[cells] = self.t
        self.front[cells] = False
        self.acc[cells] = 0.0
        for c, a in zip(cells, cids):
            nb = self.nbr[c]
            nb = nb[nb >= 0]
            for o in np.unique(self.lab[nb][self.lab[nb] >= 0]):
                self.union(a, o)
            add = nb[(self.lab[nb] < 0) & ~self.front[nb] & ~self.blocked[nb]]
            self.front[add] = True
            self.own[add] = self.find(a)
        if self.drops:
            self.absorb(cells)

    def absorb(self, cells):
        xy = self.ij[cells] * self.h
        for d in self.drops:
            if not d["active"]:
                continue
            b = drop_radius(d["q"] * self.t)
            if np.min(np.hypot(xy[:, 0] - d["ij"][0] * self.h, xy[:, 1] - d["ij"][1] * self.h)) <= b + self.h:
                k = int(np.argmin(np.hypot(xy[:, 0] - d["ij"][0] * self.h, xy[:, 1] - d["ij"][1] * self.h)))
                r = self.find(self.lab[cells[k]])
                self.q[r] += d["q"]
                self.pool[r] += d["q"] * self.t
                d["active"], d["t_end"], d["bridged"] = False, self.t, False

    def weights(self, idx, roots):
        nb = self.nbr[idx]
        lab = np.where(nb >= 0, self.lab[np.maximum(nb, 0)], -1)
        owner = roots[self.own[idx]]
        same = (lab >= 0) & (roots[np.maximum(lab, 0)] == owner[:, None])
        w = (same & ~self.diag).sum(1) + 0.5 * (same & self.diag).sum(1)
        if self.dv is not None:
            dvn = np.where(same, self.dv[np.maximum(nb, 0)], np.inf).min(1)
            w = w * np.where(self.dv[idx] > dvn + 0.5 * self.h, W_OUT, 1.0)
        return np.where(same.any(1), w, 1.0), owner

    def run(self, t_stop=np.inf):
        V_BR = bridge_volume()
        while True:
            idx = np.flatnonzero(self.front)
            nxt_drop = min((V_BR / d["q"] for d in self.drops if d["active"]), default=np.inf)
            if len(idx) == 0 and not np.isfinite(nxt_drop):
                return
            roots = self.roots()
            q = np.array(self.q)
            pool = np.array(self.pool)
            if len(idx):
                w, owner = self.weights(idx, roots)
                Ws = np.bincount(owner, w, minlength=len(q))
            else:
                w, owner = np.zeros(0), np.zeros(0, int)
                Ws = np.zeros(len(q))
            live = (roots == np.arange(len(q))) & (Ws > 0)
            if np.any(pool[live] > 0):
                self.acc[idx] += pool[owner] * w / Ws[owner]
                for c in np.flatnonzero(live):
                    self.pool[c] = 0.0
                over = self.acc[idx] >= self.vol[idx] * (1 - 1e-12)
                if over.any():
                    cells = idx[over]
                    for c, ex in zip(owner[over], self.acc[cells] - self.vol[cells]):
                        self.pool[c] += ex
                    self.wet(cells, owner[over])
                    continue
            rate = np.where(Ws[owner] > 0, q[owner] * w / np.maximum(Ws[owner], 1e-300), 0.0)
            need = self.vol[idx] - self.acc[idx]
            tc = np.where(rate > 0, need / np.maximum(rate, 1e-300), np.inf)
            dt_c = tc.min() if len(tc) else np.inf
            dt_d = nxt_drop - self.t
            dt = max(min(dt_c, dt_d, t_stop - self.t), 0.0)
            self.acc[idx] += rate * dt
            for c in np.flatnonzero((roots == np.arange(len(q))) & (Ws <= 0) & (q > 0)):
                self.pool[c] += q[c] * dt
            self.t += dt
            if self.t >= t_stop - 1e-12:
                return
            if dt_d <= dt_c:
                for d in self.drops:
                    if d["active"] and V_BR / d["q"] <= self.t + 1e-12:
                        self.bridge(d, V_BR)
                continue
            done = tc <= dt * (1 + 1e-9) + 1e-15
            self.wet(idx[done], owner[done])

    def bridge(self, d, V_BR):
        c = d["cell"]
        d["active"], d["t_end"], d["bridged"] = False, self.t, True
        if self.lab[c] >= 0 or self.front[c]:
            r = self.find(self.lab[c] if self.lab[c] >= 0 else self.own[c])
            self.q[r] += d["q"]
            self.pool[r] += V_BR
            return
        cid = self.new_cluster(d["q"], V_BR - self.vol[c])
        self.wet(np.array([c]), np.array([cid]))


def bridge_volume(h=None, th=THETA_SKIN):
    p = v2_params()
    h = p.d_g if h is None else h
    R = h / (1 - np.cos(np.radians(th)))
    return np.pi * h * h * (3 * R - h) / 3


def drop_radius(V, th=THETA_SKIN):
    c = np.cos(np.radians(th))
    R = (3 * max(V, 0.0) / (np.pi * (2 - 3 * c + c ** 3))) ** (1 / 3)
    return R * np.sin(np.radians(th))


# ------------------------------------------------------------------------------------------- geometry
def unit_polygon(p, inset=0.0):
    """Union of one unit's printed groove shapes (unit axis on +x), optionally inset."""
    parts = []
    for s in v2_shapes(p):
        if s[0] == "rect":
            _, ang, s0, s1, hw = s
            ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            c = np.array([[s0, -hw], [s1, -hw], [s1, hw], [s0, hw]])
            parts.append(Polygon(np.stack([c[:, 0] * ca - c[:, 1] * sa, c[:, 0] * sa + c[:, 1] * ca], 1)))
        elif s[0] == "arc":
            _, rc, hb, a0, a1 = s
            th = np.radians(np.linspace(a0, a1, max(8, int((a1 - a0) / 0.25))))
            outer = np.stack([(rc + hb) * np.cos(th), (rc + hb) * np.sin(th)], 1)
            inner = np.stack([(rc - hb) * np.cos(th), (rc - hb) * np.sin(th)], 1)[::-1]
            parts.append(Polygon(np.concatenate([outer, inner])))
        else:
            parts.append(Point(s[1], s[2]).buffer(s[3], 64))
    u = unary_union(parts)
    return u.buffer(-inset, join_style=2) if inset else u


def ring_coords(poly, step=0.03):
    """Exterior ring resampled so no edge is longer than step (keeps corners)."""
    c = np.asarray(poly.exterior.coords)[:-1]
    out = []
    for a, b in zip(c, np.roll(c, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    r = np.concatenate(out)
    return r[::-1] if _signed(r) < 0 else r


def _signed(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def unit_raster(p):
    x0, x1, y0, y1 = 1.95, 14.1, -2.45, 2.45
    xs = np.arange(x0, x1, H) + H / 2
    ys = np.arange(y0, y1, H) + H / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    F = 360.0 / p.n_ch
    th = np.degrees(np.arctan2(Y, X))
    mask = v2_member(p, X, Y) & (np.abs(th) < F / 2)
    return xs, ys, mask


def geodesic(mask, src_ij, h):
    ij = np.argwhere(mask)
    n = len(ij)
    idx = -np.ones(mask.shape, int)
    idx[mask] = np.arange(n)
    rows, cols, vals = [], [], []
    for di, dj in Growth.OFFS:
        i, j = ij[:, 0] + di, ij[:, 1] + dj
        ok = (i >= 0) & (i < mask.shape[0]) & (j >= 0) & (j < mask.shape[1])
        nb = np.full(n, -1)
        nb[ok] = idx[i[ok], j[ok]]
        sel = nb >= 0
        rows.append(np.flatnonzero(sel))
        cols.append(nb[sel])
        vals.append(np.full(sel.sum(), h * np.hypot(di, dj)))
    G = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return dijkstra(G, indices=idx[src_ij]), ij


def filled(field, valid):
    _, (ii, jj) = distance_transform_edt(~valid, return_indices=True)
    return field[ii, jj]


def smooth_in(T, m, sigma):
    """Gaussian smoothing restricted to the cells of m (rounds the raster fronts)."""
    a = gaussian_filter(np.where(m, T, 0.0), sigma)
    b = gaussian_filter(m.astype(float), sigma)
    return np.where(m, a / np.maximum(b, 1e-9), T)


# ------------------------------------------------------------------------------------------- groove fill
def make_pores(p, rng):
    n = rng.poisson(p.dens / 100.0 * np.pi * R_CONTACT ** 2)
    r = R_CONTACT * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    x, y = r * np.cos(th), r * np.sin(th)
    sec = np.array([[rr * np.cos(np.radians(THETA_C)), rr * np.sin(np.radians(THETA_C))] for rr in SECTION_R])
    far = np.min(np.hypot(x[:, None] - sec[None, :, 0], y[:, None] - sec[None, :, 1]), 1) > 0.45
    x, y = np.concatenate([x[far], sec[:, 0]]), np.concatenate([y[far], sec[:, 1]])
    captured = v2_member(p, x, y)
    F = 360.0 / p.n_ch
    unit = np.where(captured, np.round(np.degrees(np.arctan2(y, x)) / F).astype(int) % p.n_ch, -1)
    rate = rng.gamma(4.0, 0.25, len(x))
    section = np.zeros(len(x), bool)
    section[-len(SECTION_R):] = True
    return dict(x=x, y=y, captured=captured, unit=unit, rate=rate, section=section)


def fill_units(p, g, pores, xs, ys, mask, dv_cells, ij):
    Qu = fill.total_flow(p) * 60e9 / p.n_ch          # mm^3/min per unit
    n = mask.sum()
    vc = g["V_groove"] / n
    F = np.radians(360.0 / p.n_ch)
    T_units, t_raw = [], 0.0
    t_end = np.full(len(pores["x"]), np.nan)
    bridged = np.zeros(len(pores["x"]), bool)
    q_pore = np.zeros(len(pores["x"]))
    for k in range(p.n_ch):
        sel = np.flatnonzero(pores["unit"] == k)
        q = Qu * pores["rate"][sel] / pores["rate"][sel].sum()
        q_pore[sel] = q
        gr = Growth(mask, vc, dv=dv_cells, h=H)
        ca, sa = np.cos(-k * F), np.sin(-k * F)
        lx = pores["x"][sel] * ca - pores["y"][sel] * sa
        ly = pores["x"][sel] * sa + pores["y"][sel] * ca
        ii = np.clip(((lx - xs[0]) / H + 0.5).astype(int), 0, len(xs) - 1)
        jj = np.clip(((ly - ys[0]) / H + 0.5).astype(int), 0, len(ys) - 1)
        lut = -np.ones(mask.shape, int)
        lut[mask] = np.arange(n)
        for m, (a, b, qq) in enumerate(zip(ii, jj, q)):
            c = lut[a, b]
            if c < 0:
                d2 = (ij[:, 0] - a) ** 2 + (ij[:, 1] - b) ** 2
                c = int(np.argmin(d2))
            gr.drops.append(dict(cell=c, ij=np.array([(lx[m] - xs[0]) / H, (ly[m] - ys[0]) / H]), q=qq,
                                 active=True, t_end=np.nan, bridged=False))
        gr.run()
        Tr = np.zeros(mask.shape)
        Tr[mask] = gr.T
        T_units.append(np.minimum(smooth_in(Tr, mask, 1.2)[mask], gr.T.max()))
        t_raw = max(t_raw, gr.T.max())
        for m, d in zip(sel, gr.drops):
            t_end[m], bridged[m] = d["t_end"], d["bridged"]
        print(f"  unit {k:2d}: {len(sel):2d} pores, {sum(bridged[sel])} bridged, grooves full {gr.T.max():.4f} min")
    return np.array(T_units), t_raw, t_end, bridged, q_pore


def global_groove_raster(p, T_units, xs, ys, mask):
    """Arrival time on a global grid (filled outside the grooves with the nearest groove value)."""
    g1 = np.arange(-EXT_G, EXT_G, HG) + HG / 2
    X, Y = np.meshgrid(g1, g1, indexing="ij")
    F = 360.0 / p.n_ch
    k = np.round(np.degrees(np.arctan2(Y, X)) / F).astype(int) % p.n_ch
    a = -np.radians(k * F)
    lx, ly = X * np.cos(a) - Y * np.sin(a), X * np.sin(a) + Y * np.cos(a)
    ii = np.floor((lx - (xs[0] - H / 2)) / H).astype(int)
    jj = np.floor((ly - (ys[0] - H / 2)) / H).astype(int)
    ok = (ii >= 0) & (ii < len(xs)) & (jj >= 0) & (jj < len(ys))
    lut = -np.ones(mask.shape, int)
    lut[mask] = np.arange(mask.sum())
    cell = np.full(X.shape, -1)
    cell[ok] = lut[ii[ok], jj[ok]]
    valid = cell >= 0
    out = np.zeros(X.shape)
    out[valid] = T_units[k[valid], cell[valid]]
    return filled(out, valid), valid


# ------------------------------------------------------------------------------------------- chamber fill
def pocket_mask(p, X, Y):
    off = 10 * PIXEL          # half of the 20-pixel rib between the two pockets
    a = (X ** 2 + (Y - off) ** 2 <= p.R_el ** 2) & (Y >= off)
    b = (X ** 2 + (Y + off) ** 2 <= p.R_el ** 2) & (Y <= -off)
    return a | b


def fill_chamber(p, g, t0):
    c1 = np.arange(-p.R_res, p.R_res, HC) + HC / 2
    X, Y = np.meshgrid(c1, c1, indexing="ij")
    ch = X ** 2 + Y ** 2 <= p.R_res ** 2
    pk = pocket_mask(p, X, Y) & ch
    thin = ch & ~pk
    Qu = fill.total_flow(p) * 60e9 / p.n_ch
    V_pk = g["V_res"] + g["V_el"] - g["V_ring_el"]
    vol = np.where(pk[ch], V_pk / pk.sum(), g["V_ring_el"] / thin.sum())
    gr = Growth(ch, vol, h=HC)
    gr.t = t0
    gr.blocked[pk[ch]] = True
    lut = -np.ones(ch.shape, int)
    lut[ch] = np.arange(ch.sum())
    F = np.radians(360.0 / p.n_ch)
    for k in range(p.n_ch):
        vx, vy = p.r_v * np.cos(k * F), p.r_v * np.sin(k * F)
        i, j = int((vx - c1[0]) / HC + 0.5), int((vy - c1[0]) / HC + 0.5)
        gr.seed(lut[i, j], gr.new_cluster(Qu))
    gr.run()
    t_contact = gr.t
    assert (gr.lab[~pk[ch]] >= 0).all() and (gr.lab[pk[ch]] < 0).all()
    gr.blocked[:] = False
    cells = np.flatnonzero(pk[ch])
    nb = gr.nbr[cells]
    touch = ((nb >= 0) & (gr.lab[np.maximum(nb, 0)] >= 0)).any(1)
    root = gr.find(int(gr.lab[gr.lab >= 0][0]))
    gr.front[cells[touch]] = True
    gr.own[cells[touch]] = root
    gr.run()
    T = np.zeros(ch.shape)
    T[ch] = gr.T
    T_thin = filled(np.minimum(smooth_in(T, thin, 1.5), t_contact), thin)
    T_pk = filled(np.maximum(smooth_in(T, pk, 1.5), t_contact), pk)
    return c1, T_thin, T_pk, filled(np.where(pk, T_pk, T_thin), ch), t_contact, gr.t


# ------------------------------------------------------------------------------------------- transport
def na_transport(p, Q, times):
    """transport.Chain (2D chamber, vent outlet) full at NA0; gland [Na+] stepped to NA1 at T_STEP."""
    g = derived(p)
    ch = tr.Chain(p, KAPPA, "2d")
    ch.set_full(NA0)
    dt = g["V_total"] * 1e-9 / Q / 300 / 60          # tau/300 as in step_response_lag.csv
    need = times[times > T_STEP]
    G, P, R, S, O = [], [], [], [], []
    hist_t, hist_s = [T_STEP], [NA0]
    t, i = T_STEP, 0
    while i < len(need):
        reading = ch.step_full(Q, dt * 60.0, NA1, "vent")
        t += dt
        hist_t.append(t)
        hist_s.append(reading)
        while i < len(need) and need[i] <= t + 1e-9:
            G.append(ch.groove.c.copy())
            P.append(ch.pipe.c.copy())
            R.append(ch.res.c.copy())
            S.append(reading)
            O.append(ch.c_out)
            i += 1
    res = ch.res
    return dict(groove=np.array(G), pipe=np.array(P), res=np.array(R), sensor=np.array(S), c_out=np.array(O),
                rc=res.rc * 1e3, zc=0.5 * (res.zf[1:] + res.zf[:-1]) * 1e3, z_floor=res.z_floor * 1e3,
                n_rec=res.n_rec, hist_t=np.array(hist_t), hist_s=np.array(hist_s), dt=dt)


def chamber_streamlines(p, levels=(0.2, 0.45, 0.7)):
    """Vent-mode streamlines (r, z_physical, travel time) of transport.Reservoir2D.psi, floor inlet -> vent."""
    res = tr.Reservoir2D(p)
    psi = res.psi("vent")
    rf, zf = res.rf * 1e3, res.zf * 1e3
    gen = contourpy.contour_generator(rf, zf, psi.T)
    Qmm = fill.total_flow(p) * 60e9
    gr = RegularGridInterpolator((rf, zf), np.gradient(psi, rf, axis=0), bounds_error=False, fill_value=None)
    gz = RegularGridInterpolator((rf, zf), np.gradient(psi, zf, axis=1), bounds_error=False, fill_value=None)
    zfl = res.z_floor * 1e3
    out = []
    for lv in levels:
        seg = max(gen.lines(lv), key=len)
        seg = seg[seg[:, 1] >= zfl - 1e-9]
        if seg[0, 0] < seg[-1, 0]:
            seg = seg[::-1]
        r, z = seg[:, 0], seg[:, 1]
        pts = np.stack([r, z], 1)
        speed = Qmm / (2 * np.pi * np.maximum(r, 0.02)) * np.hypot(gr(pts), gz(pts))
        ds = np.hypot(np.diff(r), np.diff(z))
        tt = np.concatenate([[0], np.cumsum(ds / np.maximum(0.5 * (speed[1:] + speed[:-1]), 1e-6))])
        out.append(np.stack([r, p.t_dev + (z - zfl), tt], 1))
    return out


def tree_streaks(p, g):
    """Centre lines of one tree (unit axis on +x) with tt = -(travel time to the via top) along the flow:
    flux at a point = unit flow x groove area upstream of it / unit area (uniform gland density)."""
    Qu = fill.total_flow(p) * 60e9 / p.n_ch
    A, w, d = g["unit_A_unit"], p.w_g, p.d_g
    F = np.radians(360.0 / p.n_ch)
    r0, r1, r2, ro, rv = p.r0, p.r1, p.r2, p.r_out, p.r_v
    t_via = g["V_inner"] / Qu
    a2_half = r2 * F / 8
    a1_half = r1 * F / 4
    A_l2 = w * (ro - r2)
    A_l1_up = 2 * A_l2 + 2 * w * a2_half
    paths = []

    def seg(pts, area_up):
        """area_up(s): upstream groove area at arc length s along pts (flow direction)."""
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        u = Qu * np.maximum(area_up(s), 1e-4) / A / (w * d)
        dt = np.diff(s) / (0.5 * (u[1:] + u[:-1]))
        return s, np.concatenate([[0], np.cumsum(dt)])

    def time_to_via_from_trunk(rr):
        s = np.linspace(rr, rv, 40)
        up = A - w * (s - r0)
        u = Qu * up / A / (w * d)
        return np.trapezoid(1 / u, x=rr - s) if rr > rv else 0.0

    T_r1 = time_to_via_from_trunk(r1)
    arc1_pts = lambda a: np.stack([r1 * np.cos(np.linspace(a, 0, 24)), r1 * np.sin(np.linspace(a, 0, 24))], 1)
    s, tt = seg(arc1_pts(F / 4), lambda s: A_l1_up + w * (r2 - r1) + w * s)
    T_arc1 = tt[-1]
    s_l1 = np.linspace(r2, r1, 60)
    _, tt_l1 = seg(np.stack([s_l1, 0 * s_l1], 1), lambda s: A_l1_up + w * s)
    T_l1 = tt_l1[-1]
    for a in (-F / 4, F / 4):
        base_l1 = T_r1 + T_arc1 + T_l1
        for b in (a - F / 8, a + F / 8):
            rr = np.linspace(ro - 0.3, r2, 120)
            pts = np.stack([rr * np.cos(b), rr * np.sin(b)], 1)
            _, tt = seg(pts, lambda s: w * (0.3 + s))
            th = np.linspace(b, a, 16)
            pa = np.stack([r2 * np.cos(th), r2 * np.sin(th)], 1)
            _, tta = seg(pa, lambda s: A_l2 + w * s)
            T_down = base_l1 + tta[-1] + t_via
            paths.append(np.c_[pts, np.zeros(len(pts)), tt - tt[-1] - T_down])
            paths.append(np.c_[pa, np.zeros(len(pa)), tta - tta[-1] - base_l1 - t_via])
        pl = np.stack([s_l1 * np.cos(a), s_l1 * np.sin(a)], 1)
        paths.append(np.c_[pl, np.zeros(len(pl)), tt_l1 - T_l1 - T_r1 - T_arc1 - t_via])
        pa1 = arc1_pts(a)
        _, tta1 = seg(pa1, lambda s: A_l1_up + w * (r2 - r1) + w * s)
        paths.append(np.c_[pa1, np.zeros(len(pa1)), tta1 - tta1[-1] - T_r1 - t_via])
    rr = np.linspace(r1, rv, 40)
    up = A - w * (rr - r0)
    u = Qu * up / A / (w * d)
    tt = np.concatenate([[0], np.cumsum(np.diff(r1 - rr) / (0.5 * (u[1:] + u[:-1])))])
    paths.append(np.c_[rr, 0 * rr, 0 * rr, tt - tt[-1] - t_via])
    rr = np.linspace(r0 + 0.2, rv, 20)
    u = Qu * w * (rr - r0) / A / (w * d)
    tt = np.concatenate([[0], np.cumsum(np.diff(rr) / (0.5 * (u[1:] + u[:-1])))])
    paths.append(np.c_[rr, 0 * rr, 0 * rr, tt - tt[-1] - t_via])
    z = np.linspace(0.05, p.t_dev, 40)
    area = np.where(z < p.t_dev - p.via_exit_h, np.pi * p.via_r ** 2, np.pi * p.via_exit_r ** 2)
    uz = Qu / area
    ttz = np.concatenate([[0], np.cumsum(np.diff(z) / (0.5 * (uz[1:] + uz[:-1])))])
    paths.append(np.c_[np.full(40, rv), np.zeros(40), z, ttz - ttz[-1]])
    return paths


# ------------------------------------------------------------------------------------------- main
def main():
    p = v2_params()
    g = derived(p)
    kn = key_numbers()
    Q = fill.total_flow(p)
    Qmm = Q * 60e9
    Qu = Qmm / p.n_ch
    tau, t_min, comp = time_map()
    rng = np.random.default_rng(5)

    xs, ys, mask = unit_raster(p)
    via_ij = (int((p.r_v - xs[0]) / H + 0.5), int((0.0 - ys[0]) / H + 0.5))
    dv_cells, ij = geodesic(mask, via_ij, H)
    pores = make_pores(p, rng)
    print(f"pores {len(pores['x'])}, captured {pores['captured'].sum()} "
          f"(expected {p.dens / 100 * g['A_open']:.1f}); raster cells per unit {mask.sum()}")
    T_units, t_grooves, t_end, bridged, q_pore = fill_units(p, g, pores, xs, ys, mask, dv_cells, ij)
    t_ch = t_grooves + g["V_inner"] / Qu
    Tg, valid_g = global_groove_raster(p, T_units, xs, ys, mask)
    dv_local = np.full(mask.shape, np.nan)
    dv_local[mask] = dv_cells
    dv_local = filled(np.nan_to_num(dv_local), mask)

    c1, Tc_thin, Tc_pk, Tc, t_contact, t_full = fill_chamber(p, g, t_ch)
    t_vent = t_full + g["V_vent"] / Qmm
    print(f"grooves full {t_grooves:.4f} (V_groove/Q_unit {g['V_groove'] / Qu:.4f}); vias full {t_ch:.4f} "
          f"(key_numbers channels {float(kn['time to fill channels (baseline)']):.4f})")
    print(f"electrode contact {t_contact:.4f} (key_numbers {float(kn['time to first electrode contact (baseline)']):.4f}); "
          f"chamber full {t_full:.4f} (key_numbers {float(kn['time to full reservoir (baseline)']):.4f}); vent full {t_vent:.4f}")
    print(f"sweat collected before first reading {Qmm * t_contact:.2f} uL (V_dead {g['V_dead']:.2f}); Q {Q * 60e9:.4f} uL/min")

    a_via = np.pi * p.via_r ** 2
    a_exit = np.pi * p.via_exit_r ** 2
    z_exit = p.t_dev - p.via_exit_h
    V_via = np.clip(Qu * (t_min - t_grooves), 0, g["V_inner"])
    V_low = a_via * (z_exit - p.d_g)
    via_level = np.where(V_via <= V_low, p.d_g + V_via / a_via, z_exit + (V_via - V_low) / a_exit)
    via_level[t_min <= t_grooves] = 0.0
    a_v = np.pi * p.vent_r ** 2
    a_ve = np.pi * p.vent_exit_r ** 2
    z_ceil = p.t_dev + p.h_res
    z_vexit = z_ceil + p.vent_L - p.vent_exit_h
    V_v = np.clip(Qmm * (t_min - t_full), 0, g["V_vent"])
    V_vlow = a_v * (z_vexit - z_ceil)
    vent_level = np.where(V_v <= V_vlow, z_ceil + V_v / a_v, z_vexit + (V_v - V_vlow) / a_ve)
    vent_level[t_min <= t_full] = 0.0
    V_out = np.clip(Qmm * (t_min - t_vent), 0, None)
    pad_r = np.minimum(np.sqrt(V_out / (np.pi * PAD_PHI_H)), PAD_R)

    na = na_transport(p, Q, t_min)
    sfrac = (na["hist_s"] - NA0) / (NA1 - NA0)
    cross = {str(lv): float(tr.crossing(na["hist_t"] - T_STEP, sfrac, lv)) for lv in (0.1, 0.5, 0.9)}
    row = step_row()
    print("step response t10/t50/t90 here:", {k: round(v, 3) for k, v in cross.items()},
          "| step_response_lag.csv (Q=0.4815, 2d, vent):", row["t10"], row["t50"], row["t90"])

    F = len(t_min)
    late = t_min > T_STEP
    n_groove = np.full((F, na["groove"].shape[1]), NA0, np.float32)
    n_pipe = np.full((F, na["pipe"].shape[1]), NA0, np.float32)
    n_res = np.full((F,) + na["res"].shape[1:], NA0, np.float32)
    c_out = np.full(F, NA0, np.float32)
    n_groove[late], n_pipe[late], n_res[late], c_out[late] = na["groove"], na["pipe"], na["res"], na["c_out"]
    sensor = np.full(F, np.nan)
    sensor[t_min >= t_contact] = NA0
    sensor[late] = na["sensor"]

    stream = chamber_streamlines(p)
    paths = tree_streaks(p, g)
    t_pulse = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(t_min), 0.22))])

    poly_g = unit_polygon(p, INSET)
    ring_g = ring_coords(poly_g, 0.03)
    print(f"unit outline: {len(ring_g)} points, area {poly_g.area:.4f} mm2 (printed {g['unit_A_unit']:.4f})")

    out = HERE / "data"
    out.mkdir(exist_ok=True)
    arrays = dict(tau=tau, t_min=t_min, comp=comp, t_pulse=t_pulse, via_level=via_level, vent_level=vent_level,
                  pad_r=pad_r, Tg=Tg.astype(np.float16), Tg_valid=np.packbits(valid_g),
                  dv_local=dv_local.astype(np.float16), unit_x=xs, unit_y=ys, unit_mask=np.packbits(mask),
                  Tc=Tc.astype(np.float32), Tc_thin=Tc_thin.astype(np.float32), Tc_pk=Tc_pk.astype(np.float32),
                  chamber_c=c1, pore_x=pores["x"], pore_y=pores["y"], pore_captured=pores["captured"], pore_unit=pores["unit"], pore_q=q_pore, pore_t_end=t_end,
                  pore_bridged=bridged, pore_section=pores["section"], na_groove=n_groove.astype(np.float16),
                  na_pipe=n_pipe.astype(np.float16), na_res=n_res.astype(np.float16), na_rc=na["rc"],
                  na_zc=na["zc"], c_out=c_out, sensor=sensor, gland=np.where(late, NA1, NA0),
                  hist_t=na["hist_t"], hist_s=na["hist_s"], unit_ring=ring_g)
    for i, line in enumerate(stream):
        arrays[f"stream{i}"] = line
    for i, line in enumerate(paths):
        arrays[f"path{i}"] = line
    np.savez_compressed(out / "anim_data.npz", **arrays)
    meta = dict(fps=FPS, n_frames=F, na0=NA0, na1=NA1, t_step=T_STEP, Q_uL_min=Q * 60e9, Q_unit=Qu,
                t_grooves=t_grooves, t_channels=t_ch, t_contact=t_contact, t_full=t_full, t_vent=t_vent,
                t_end=float(t_min[-1]), V_total=g["V_total"], V_dead=g["V_dead"], V_channels=g["V_channels"],
                V_groove=g["V_groove"], V_inner=g["V_inner"], V_vent=g["V_vent"], capture=float(kn[
                    "captured gland fraction (centre in open strip)"]), step_cross=cross,
                step_csv={k: float(row[k]) for k in ("t10", "t50", "t90")}, key_numbers=kn,
                n_stream=len(stream), n_paths=len(paths), knots=KNOTS.tolist(), theta_c=THETA_C,
                section_r=list(SECTION_R), bridge_volume=bridge_volume(), theta_skin=THETA_SKIN, inset=INSET,
                raster=dict(H=H, HC=HC, HG=HG, ext_g=EXT_G),
                n_rec=int(na["n_rec"]), z_floor_model=float(na["z_floor"]), pad_R=PAD_R,
                geom=dict(R_dev=p.R_dev, t_dev=p.t_dev, fillet=p.fillet, n_ch=p.n_ch, w_g=p.w_g, d_g=p.d_g,
                          r0=p.r0, r1=p.r1, r2=p.r2, r_out=p.r_out, r_v=p.r_v, via_r=p.via_r,
                          via_exit_r=p.via_exit_r, via_exit_h=p.via_exit_h, R_res=p.R_res, h_res=p.h_res,
                          R_el=p.R_el, h_el=p.h_el, rib=20 * PIXEL, vent_r=p.vent_r, vent_L=p.vent_L,
                          vent_exit_r=p.vent_exit_r, vent_exit_h=p.vent_exit_h, L_groove=g["L_groove"],
                          lid_R=6.0, lid_t=0.8, peg_r=13 * PIXEL / 2, peg_L=0.3, peg_pos=4.6,
                          peg_ang=360.0 / p.n_ch / 2, peg_hole_r=17 * PIXEL / 2, peg_hole_d=0.6,
                          plate_grow=4 * PIXEL, plate_depth=0.15, wire_r=9 * PIXEL / 2, wire_pos=1.4,
                          pixel=PIXEL))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    size = (out / "anim_data.npz").stat().st_size / 1e6
    print(f"frames {F} -> {out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
