"""Animation data for mfd_flow from the network model (Simulation/network, imported read-only).

Writes data/anim_data.npz (paths, per-frame fill state, Na+ fields, tracers, streamlines) and data/meta.json.
Run with the Simulation env:  ..\\Simulation\\env\\Scripts\\python.exe prep_data.py
"""
import csv
import json
import sys
from pathlib import Path

import contourpy
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NET = ROOT / "Simulation" / "network"
sys.dont_write_bytecode = True
sys.path.insert(0, str(NET))
from config import from_sheet  # noqa: E402
from geometry import derived, groove_angles, strip_membership  # noqa: E402
import fill  # noqa: E402
import transport as tr  # noqa: E402

FPS = 30
# video second -> real minute (PCHIP: monotone, flat during the title and the end card)
KNOTS = np.array([(0.0, 0.0), (4.0, 0.0), (9.6, 11.0), (16.2, 96.0), (20.2, 126.0),
                  (26.6, 254.0), (33.4, 720.0), (37.0, 720.0)])
N_FRAMES = int(round(KNOTS[-1, 0] * FPS))
NA0, NA1 = 50.0, 80.0                      # gland [Na+] before / after the step (memory-protocol values)
KAPPA_HALF = 0.0153014                     # key_numbers.csv: half-disc Taylor coefficient
SECTION_K = 13                             # groove lying in the cutaway plane (theta = 0)
SECTION_PORES_R = (7.8, 9.0, 10.3)         # its pores, placed on the plane so their ducts show in section
SLICE_K = list(range(14, 19))              # grooves inside the lifted cutaway slice (theta 0..40 deg)
R_PORES = 45.0
DT_FILL = 0.01                             # min
DT_TRACE = 0.05                            # min
T_FILL_SIM = 135.0                         # min; every unit is full well before this


def key_numbers():
    with open(NET / "results" / "key_numbers.csv", newline="") as f:
        return {r["quantity"]: r["value"] for r in csv.DictReader(f)}


def step_row():
    with open(NET / "results" / "step_response_lag.csv", newline="") as f:
        return next(r for r in csv.DictReader(f)
                    if r["Q_uL_min"] == "0.18" and r["reservoir_model"] == "2d" and r["outlet"] == "vent")


def time_map():
    T = PchipInterpolator(KNOTS[:, 0], KNOTS[:, 1])
    tau = np.arange(N_FRAMES) / FPS
    return tau, T(tau), 60.0 * T.derivative()(tau)


def resample(pts, step=0.02):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    si = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(si, s, pts[:, i]) for i in range(3)], 1), si


def u_path(p, ang):
    """Grooves 0 and 39 joined by the connector arc: tip of groove 0 -> R_conn -> arc -> tip of groove 39."""
    th0, th1 = np.radians(ang[0]), np.radians(ang[p.n_ch - 1])
    u0 = np.array([np.cos(th0), np.sin(th0), 0])
    u1 = np.array([np.cos(th1), np.sin(th1), 0])
    arc = np.linspace(th0, th1, 400)
    raw = np.concatenate([[u0 * p.r_tip], np.stack([p.R_conn * np.cos(arc), p.R_conn * np.sin(arc), 0 * arc], 1),
                          [u1 * p.r_tip]])
    path, s = resample(raw, 0.01)
    pad = 200
    ext = np.concatenate([2 * path[0] - path[pad:0:-1], path, 2 * path[-1] - path[-2:-pad - 2:-1]])
    sm = gaussian_filter1d(ext, 12.0, axis=0)[pad:-pad]          # rounds the two 90 deg corners (~0.25 mm)
    sm[:, 2] = 0.0
    return resample(sm, 0.02)


def build_units(p, g, rng):
    ang = groove_angles(p)
    n = rng.poisson(p.dens / 100 * np.pi * R_PORES ** 2)
    r = R_PORES * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    px, py = r * np.cos(th), r * np.sin(th)
    mem = strip_membership(p, px, py)
    keep = mem != SECTION_K
    px = np.concatenate([px[keep], SECTION_PORES_R])
    py = np.concatenate([py[keep], np.zeros(len(SECTION_PORES_R))])
    mem = np.concatenate([mem[keep], np.full(len(SECTION_PORES_R), SECTION_K)])
    if np.bincount(mem[mem >= 0], minlength=p.n_ch + 1)[:p.n_ch].min() < 1:
        return None
    rate = rng.gamma(4.0, 0.25, len(px))               # relative gland rates, CV 0.5 as in fill.stochastic_fill
    r_out = g["r_out"]
    v_tip = g["V_groove"] - g["A_half"] * (r_out - p.R_sup)
    Q_tot = fill.total_flow(p) * 60e9                  # mm^3/min
    units = []
    for k in range(1, p.n_ch - 1):                     # regular units: one groove + its inner channel
        th_k = np.radians(ang[k])
        u = np.array([np.cos(th_k), np.sin(th_k), 0.0])
        path, s = resample(np.array([u * r_out, u * p.r_tip]))
        idx = np.where(mem == k)[0]
        Qk = Q_tot * g["A_open_groove"] / g["A_open"]
        units.append(dict(kind="groove", grooves=[k], path=path, s=s, V=g["V_groove"],
                          sv=np.array([0.0, r_out - p.R_sup, s[-1]]),
                          vv=np.array([0.0, g["A_half"] * (r_out - p.R_sup), g["V_groove"]]),
                          pores=idx, s_p=r_out - (px[idx] * u[0] + py[idx] * u[1]),
                          q_p=Qk * rate[idx] / rate[idx].sum(), Q=Qk))
    path, s = u_path(p, ang)
    L = s[-1]
    V_U = 2 * g["V_groove"] + g["V_conn"]
    idx = np.where((mem == 0) | (mem == p.n_ch - 1) | (mem == p.n_ch))[0]
    d = np.linalg.norm(path[None, :, :2] - np.stack([px[idx], py[idx]], 1)[:, None, :], axis=2)
    QU = Q_tot * (2 * g["A_open_groove"] + g["A_open_conn"]) / g["A_open"]
    units.append(dict(kind="U", grooves=[0, p.n_ch - 1], path=path, s=s, V=V_U,
                      sv=np.array([0.0, p.R_sup - p.r_tip, L - (p.R_sup - p.r_tip), L]),
                      vv=np.array([0.0, v_tip, V_U - v_tip, V_U]),
                      pores=idx, s_p=s[np.argmin(d, axis=1)], q_p=QU * rate[idx] / rate[idx].sum(), Q=QU))
    return units, dict(x=px, y=py, member=mem, rate=rate)


def inner_channel(p, g, k):
    th = np.radians(groove_angles(p)[k])
    phi = np.radians(p.phi)
    r0 = p.r_tip + p.a * np.sin(phi)
    P0 = np.array([np.cos(th) * r0, np.sin(th) * r0, p.a * np.cos(phi)])
    d = np.array([-np.cos(th) * np.cos(phi), -np.sin(th) * np.cos(phi), np.sin(phi)])
    return P0, d


def simulate_units(units, g, p, times):
    """Discrete-pore fill per unit: sessile drops bridge into slugs that grow and merge (volume-exact);
    a full groove then fills its inner channel(s); the surplus overflows into the reservoir."""
    V_bridge = 2.0 / 3.0 * np.pi * p.a ** 3
    recs = []
    for un in units:
        V = un["V"]
        n_ch = len(un["grooves"])
        v_p = np.interp(un["s_p"], un["sv"], un["vv"])
        q_p = un["q_p"]
        vol = np.zeros(len(v_p))
        in_slug = np.zeros(len(v_p), bool)
        slugs, ic, ovf, full_t = [], 0.0, 0.0, None
        rec, ti, t, eps = [], 0, 0.0, 1e-12

        def clamp(sl):
            if sl[0] < 0:
                sl[1] -= sl[0]
                sl[0] = 0.0
            if sl[1] > V:
                sl[0] -= sl[1] - V
                sl[1] = V
                sl[0] = max(sl[0], 0.0)

        while ti < len(times):
            while ti < len(times) and times[ti] <= t + 1e-9:
                drops = [(int(un["pores"][i]), vol[i]) for i in np.where(~in_slug & (vol > 0))[0]]
                ivs = [(np.interp(a, un["vv"], un["sv"]), np.interp(b, un["vv"], un["sv"])) for a, b, _ in slugs]
                rec.append((ivs, drops, ic / n_ch / g["A_circ"], ovf))
                ti += 1
            t += DT_FILL
            if full_t is not None:
                ic += un["Q"] * DT_FILL
                if ic > n_ch * g["V_inner"]:
                    ovf += ic - n_ch * g["V_inner"]
                    ic = n_ch * g["V_inner"]
                continue
            grow = ~in_slug
            vol[grow] += q_p[grow] * DT_FILL
            for i in np.where(grow & (vol >= V_bridge))[0]:
                sl = [v_p[i] - vol[i] / 2, v_p[i] + vol[i] / 2, q_p[i]]
                clamp(sl)
                slugs.append(sl)
                in_slug[i] = True
            for sl in slugs:
                dV = sl[2] * DT_FILL
                lb, rb = sl[0] <= eps, sl[1] >= V - eps
                if lb and rb:
                    ic += dV
                elif lb:
                    sl[1] += dV
                elif rb:
                    sl[0] -= dV
                else:
                    sl[0] -= dV / 2
                    sl[1] += dV / 2
                clamp(sl)
            slugs.sort(key=lambda z: z[0])
            merged = []
            for sl in slugs:
                if merged and sl[0] <= merged[-1][1]:
                    m = merged[-1]
                    o = m[1] - sl[0]
                    m[0], m[1], m[2] = m[0] - o / 2, sl[1] + o / 2, m[2] + sl[2]
                    clamp(m)
                else:
                    merged.append(sl)
            slugs = merged
            for i in np.where(~in_slug & (vol > 0))[0]:
                for sl in slugs:
                    if sl[0] <= v_p[i] <= sl[1]:
                        sl[0] -= vol[i] / 2
                        sl[1] += vol[i] / 2
                        sl[2] += q_p[i]
                        clamp(sl)
                        in_slug[i] = True
                        break
            if len(slugs) == 1 and slugs[0][0] <= eps and slugs[0][1] >= V - eps and in_slug.all():
                full_t = t
        un["t_groove_full"] = full_t
        un["t_full"] = full_t + n_ch * g["V_inner"] / un["Q"]
        recs.append(rec)
    return recs


def na_transport(p, Q, t_step, times):
    """transport.Chain (2D reservoir) full at NA0; gland [Na+] stepped to NA1 at t_step; lid-vent overflow."""
    ch = tr.Chain(p, KAPPA_HALF, "2d")
    ch.set_full(NA0)
    dt = 0.25
    need = times[times > t_step]
    G, P, R, S = [], [], [], []
    hist_t, hist_s = [t_step], [NA0]
    t, i = t_step, 0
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
            i += 1
    res = ch.res
    return dict(groove=np.array(G), pipe=np.array(P), res=np.array(R), sensor=np.array(S),
                rc=res.rc * 1e3, zc=0.5 * (res.zf[1:] + res.zf[:-1]) * 1e3, fluid=res.fluid,
                hist_t=np.array(hist_t), hist_s=np.array(hist_s))


def vent_streamlines(p, levels=(0.3, 0.5, 0.7)):
    """Streamlines (r, z, travel time) of the axisymmetric Stokes stream function transport.Reservoir2D.psi('vent')."""
    res = tr.Reservoir2D(p)
    psi = res.psi("vent")
    rf, zf = res.rf * 1e3, res.zf * 1e3
    gen = contourpy.contour_generator(rf, zf, psi.T)
    Qmm = fill.total_flow(p) * 60e9
    from scipy.interpolate import RegularGridInterpolator
    gr = RegularGridInterpolator((rf, zf), np.gradient(psi, rf, axis=0), bounds_error=False, fill_value=None)
    gz = RegularGridInterpolator((rf, zf), np.gradient(psi, zf, axis=1), bounds_error=False, fill_value=None)
    out = []
    for lv in levels:
        seg = max(gen.lines(lv), key=len)
        if seg[0, 0] < seg[-1, 0]:
            seg = seg[::-1]
        r, z = seg[:, 0], seg[:, 1]
        pts = np.stack([r, z], 1)
        speed = Qmm / (2 * np.pi * np.maximum(r, 0.02)) * np.hypot(gr(pts), gz(pts))
        ds = np.hypot(np.diff(r), np.diff(z))
        tt = np.concatenate([[0], np.cumsum(ds / np.maximum(0.5 * (speed[1:] + speed[:-1]), 1e-6))])
        out.append(np.stack([r, z, tt], 1))
    return out


def tracers(units, p, g, times, t_full_res, r_front_of, stream):
    """Lagrangian tracers moved with the model's velocities: 1D groove flow from the pores, inner-channel plug
    flow, radial reservoir inflow during the fill, then along the vent streamlines. Returns sparse per-frame rows."""
    rng = np.random.default_rng(11)
    Qmm = fill.total_flow(p) * 60e9
    nU = len(units)
    ds = 0.005
    Lmax = max(u["s"][-1] for u in units)
    grid = np.arange(0, Lmax + ds, ds)
    vel_tab = np.zeros((nU, len(grid)))
    for ui, un in enumerate(units):
        o = np.argsort(un["s_p"])
        F = np.concatenate([[0], np.cumsum(un["q_p"][o])])[np.searchsorted(un["s_p"][o], grid, side="right")]
        if un["kind"] == "U":
            F = F - un["Q"] / 2
        vel_tab[ui] = F / g["A_half"]
    spawn = []
    for ui, un in enumerate(units):
        n = int((times[-1] - un["t_groove_full"]) / 8.0) + 1
        ts = un["t_groove_full"] + 8.0 * (np.arange(n) + rng.random())
        pick = rng.choice(len(un["q_p"]), size=n, p=un["q_p"] / un["q_p"].sum())
        spawn += [(t0, ui, un["s_p"][j]) for t0, j in zip(ts, pick)]
    spawn.sort()
    N = len(spawn)
    t0 = np.array([a for a, _, _ in spawn])
    u = np.array([b for _, b, _ in spawn])
    s = np.array([c for _, _, c in spawn])
    lat = rng.uniform(-0.09, 0.09, N)
    zo = rng.uniform(0.04, 0.12, N)
    lvl = rng.integers(0, len(stream), N)
    jit = rng.uniform(-1, 1, N)
    state = np.zeros(N, int)                 # 0 unborn, 1 groove, 2 inner channel, 3 reservoir, 4 gone
    ch = np.zeros(N, int)
    l = np.zeros(N)
    r = np.zeros(N)
    tt = np.zeros(N)
    phi = np.zeros(N)
    is_u = np.array([units[i]["kind"] == "U" for i in u])
    L = np.array([units[i]["s"][-1] for i in u])
    qch = np.array([units[i]["Q"] / len(units[i]["grooves"]) for i in u])
    ang = np.radians(groove_angles(p))
    first_groove = np.array([units[i]["grooves"][0] for i in u])
    last_groove = np.array([units[i]["grooves"][-1] for i in u])
    chan = {k: inner_channel(p, g, k) for k in range(p.n_ch)}
    P0 = np.array([chan[k][0] for k in range(p.n_ch)])
    D = np.array([chan[k][1] for k in range(p.n_ch)])
    side = np.cross(D, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    up = np.cross(side, D)
    lines_r = [ln[::-1, 0] for ln in stream]
    lines_t = [ln[::-1, 2] for ln in stream]
    rows = []
    prev = {}
    t = t0.min()
    f0 = int(np.searchsorted(times, t))
    full_done = False
    for f in range(f0, len(times)):
        while t < times[f] - 1e-9:
            dt = min(DT_TRACE, times[f] - t)
            t += dt
            state[(state == 0) & (t0 <= t)] = 1
            m = state == 1
            if m.any():
                gi = np.clip((s[m] / ds).astype(int), 0, len(grid) - 1)
                s[m] += vel_tab[u[m], gi] * dt
                out = m & ((s >= L) | (s <= 0))
                ch[out] = np.where(s[out] <= 0, 0, 1)
                l[out] = 0.0
                state[out] = 2
            m = state == 2
            if m.any():
                l[m] += qch[m] / g["A_circ"] * dt
                out = m & (l >= g["s_wall"])
                k = np.where(ch[out] == 0, first_groove[out], last_groove[out])
                k = np.where(is_u[out], k, first_groove[out])
                phi[out] = ang[k]
                r[out] = p.R_res - 0.02
                state[out] = 3
                if t >= t_full_res:
                    for i in np.where(out)[0]:
                        tt[i] = 0.0
            m = state == 3
            if m.any():
                if t < t_full_res:
                    r[m] = np.maximum(r[m] - Qmm / (2 * np.pi * np.maximum(r[m], 0.05) * p.h_res) * dt,
                                      r_front_of(t) + 0.03)
                else:
                    if not full_done:
                        for i in np.where(m)[0]:
                            tt[i] = np.interp(r[i], lines_r[lvl[i]], lines_t[lvl[i]])
                        full_done = True
                    tt[m] += dt
                    tend = np.array([stream[v][-1, 2] for v in lvl[m]])
                    gone = np.where(m)[0][tt[m] >= tend]
                    state[gone] = 4
        cur = {}
        for i in np.where((state >= 1) & (state <= 3))[0]:
            un = units[u[i]]
            if state[i] == 1:
                j = min(int(np.searchsorted(un["s"], s[i])), len(un["s"]) - 1)
                j0 = max(j - 1, 0)
                pt = un["path"][j0] + (un["path"][j] - un["path"][j0]) * (
                    (s[i] - un["s"][j0]) / max(un["s"][j] - un["s"][j0], 1e-9))
                tan = un["path"][j] - un["path"][j0]
                tan = tan / (np.linalg.norm(tan) + 1e-12)
                pos = pt + np.array([-tan[1], tan[0], 0.0]) * lat[i] + [0, 0, zo[i]]
            elif state[i] == 2:
                k = un["grooves"][ch[i]] if un["kind"] == "U" else un["grooves"][0]
                pos = P0[k] + D[k] * l[i] + side[k] * lat[i] + up[k] * (zo[i] - 0.08)
            else:
                if t < t_full_res:
                    rr, zz = r[i], 0.6 + 0.3 * (zo[i] - 0.04) / 0.08
                else:
                    ln = stream[lvl[i]]
                    rr = np.interp(tt[i], ln[:, 2], ln[:, 0])
                    zz = np.interp(tt[i], ln[:, 2], ln[:, 1])
                ph = phi[i] + 0.06 * jit[i] * (1 - rr / p.R_res)
                pos = np.array([rr * np.cos(ph), rr * np.sin(ph), zz])
            cur[i] = pos
            v = pos - prev[i] if i in prev else np.zeros(3)
            rows.append((f, i, *pos, *v))
        prev = cur
    return np.array(rows, np.float32)


def main():
    p = from_sheet()
    g = derived(p)
    kn = key_numbers()
    ft = fill.fill_times(p)
    tau, t_min, comp = time_map()
    seed = 7
    built = build_units(p, g, np.random.default_rng(seed))
    while built is None:
        seed += 1
        built = build_units(p, g, np.random.default_rng(seed))
    units, pores = built
    t_sim = t_min[t_min <= T_FILL_SIM]
    recs = simulate_units(units, g, p, t_sim)
    Qmm = fill.total_flow(p) * 60e9
    ovf_t = np.array([sum(rc[i][3] for rc in recs) for i in range(len(t_sim))])
    V_res = np.interp(t_min, t_sim, ovf_t)
    after = t_min > t_sim[-1]
    V_res[after] = ovf_t[-1] + Qmm * (t_min[after] - t_sim[-1])
    V_res_tot = g["V_res"] + g["V_el"]
    t_contact = t_sim[-1] + (g["V_ring_el"] - ovf_t[-1]) / Qmm
    t_full = t_sim[-1] + (V_res_tot - ovf_t[-1]) / Qmm
    r_front = fill.reservoir_front(p, np.clip(V_res, 0, V_res_tot))
    r_front[V_res <= 0] = p.R_res
    r_front[V_res >= V_res_tot] = 0.0
    gf = [u["t_groove_full"] for u in units]
    uf = [u["t_full"] for u in units]
    print(f"seed {seed}; captured pores {np.sum(pores['member'] >= 0)}; per-unit pores "
          f"{min(len(u['pores']) for u in units)}..{max(len(u['pores']) for u in units)}")
    print(f"groove full: regular {np.median(gf[:-1]):.2f} min, U {gf[-1]:.2f}; unit full: regular "
          f"{np.median(uf[:-1]):.2f}, U {uf[-1]:.2f}; lumped channels {float(ft['t_channels_min']):.2f}")
    print(f"first contact {t_contact:.2f} (key_numbers {float(kn['time to first electrode contact (baseline)']):.2f}),"
          f" full {t_full:.2f} (key_numbers {float(kn['time to full reservoir (baseline)']):.2f})")

    t_step = t_full
    na = na_transport(p, fill.total_flow(p), t_step, t_min)
    sfrac = (na["hist_s"] - NA0) / (NA1 - NA0)
    cross = {str(lv): float(np.interp(lv, sfrac, na["hist_t"] - t_step)) for lv in (0.1, 0.5, 0.9)}
    row = step_row()
    print("step response t10/t50/t90 here:", {k: round(v, 1) for k, v in cross.items()},
          "| step_response_lag.csv (Q=0.18, 2d, vent):", row["t10"], row["t50"], row["t90"])

    stream = vent_streamlines(p)
    trc = tracers(units, p, g, t_min, t_full, lambda tq: float(np.interp(tq, t_min, r_front)), stream)
    print("tracer rows", trc.shape)

    F, nU, MAXS = len(t_min), len(units), 24
    slug = np.full((F, nU, MAXS, 2), np.nan, np.float32)
    ic_len = np.zeros((F, nU), np.float32)
    drops = []
    for f in range(F):
        for ui in range(nU):
            if f < len(t_sim):
                ivs, dr, icl, _ = recs[ui][f]
                for j, iv in enumerate(ivs[:MAXS]):
                    slug[f, ui, j] = iv
                ic_len[f, ui] = icl
                drops += [(f, pi, v) for pi, v in dr]
            else:
                slug[f, ui, 0] = (0.0, units[ui]["s"][-1])
                ic_len[f, ui] = g["s_wall"]
    drops = np.array(drops, np.float64).reshape(-1, 3)

    sensor = np.full(F, np.nan)
    sensor[t_min >= t_contact] = NA0
    sensor[t_min > t_step] = na["sensor"]
    late = t_min > t_step
    n_groove = np.full((F, na["groove"].shape[1]), NA0, np.float32)
    n_pipe = np.full((F, na["pipe"].shape[1]), NA0, np.float32)
    n_res = np.full((F,) + na["res"].shape[1:], NA0, np.float32)
    n_groove[late], n_pipe[late], n_res[late] = na["groove"], na["pipe"], na["res"]

    out = HERE / "data"
    out.mkdir(exist_ok=True)
    arrays = dict(tau=tau, t_min=t_min, comp=comp, r_front=r_front, V_res=V_res, slug=slug, ic_len=ic_len,
                  drops=drops, pore_x=pores["x"], pore_y=pores["y"], pore_member=pores["member"],
                  pore_rate=pores["rate"], na_groove=n_groove, na_pipe=n_pipe, na_res=n_res, na_rc=na["rc"],
                  na_zc=na["zc"], sensor=sensor, gland=np.where(late, NA1, NA0),
                  hist_t=na["hist_t"], hist_s=na["hist_s"], tracers=trc, groove_angles=groove_angles(p))
    for ui, un in enumerate(units):
        arrays[f"u{ui}_path"] = un["path"]
        arrays[f"u{ui}_s"] = un["s"]
    for i, line in enumerate(stream):
        arrays[f"stream{i}"] = line
    np.savez_compressed(out / "anim_data.npz", **arrays)
    meta = dict(fps=FPS, n_frames=F, n_units=nU, n_stream=len(stream), na0=NA0, na1=NA1,
                unit_kind=[u["kind"] for u in units], unit_grooves=[u["grooves"] for u in units],
                unit_Q_nL_min=[u["Q"] * 1e3 for u in units], unit_pores=[len(u["pores"]) for u in units],
                t_channels=float(ft["t_channels_min"]), t_contact=float(t_contact), t_full=float(t_full),
                t_step=float(t_step), t_groove_full=gf, t_unit_full=uf, Q_uL_min=float(ft["Q_uL_min"]),
                V_total=float(g["V_total"]), V_channels=float(g["V_channels"]), V_dead=float(g["V_dead"]),
                step_cross=cross, step_csv={k: float(row[k]) for k in ("t10", "t50", "t90")},
                key_numbers=kn, section_k=SECTION_K, slice_k=SLICE_K, seed=seed,
                geom=dict(a=p.a, r_tip=p.r_tip, r_out=g["r_out"], R_res=p.R_res, h_res=p.h_res, R_el=p.R_el,
                          h_el=p.h_el, phi=p.phi, s_wall=g["s_wall"], z_wall=g["z_wall"], R_sup=p.R_sup,
                          t_sup=p.t_sup, vent_r=p.vent_r, R_conn=p.R_conn, R_dev=p.R_dev),
                knots=KNOTS.tolist())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("frames", F, "->", out)


if __name__ == "__main__":
    main()
