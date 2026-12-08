import os, sys, json, time, argparse
import numpy as np
import cfd3d as C

RES, FIG, MSH = C.OUT["results"], C.OUT["figures"], C.OUT["meshes"]
H_CH = [0.09, 0.068, 0.051, 0.038, 0.029]
QHAT = C.halfdisc_Q(C.A)
RP_HD = C.MU / QHAT
RP_C = 8 * C.MU / (np.pi * C.A ** 4)
S_WALL = (C.IC_R0 - C.R_RES) / np.cos(C.IC_ANG)
L_SKIN = C.R_OUT - C.R_FILM
S_CUT = 0.45
H_RES = {"coarse": (0.16, 0.055, 0.08), "fine": (0.12, 0.042, 0.06)}
QS = np.array([0.05, 0.15, 0.5, 1.5, 5.0])
A_GROOVE = 2 * C.A * L_SKIN
A_CONN_HALF = 0.5 * ((np.pi / 4) * ((C.R_CONN + C.A) ** 2 - (C.R_CONN - C.A) ** 2) - 2 * C.A * 2 * C.A / 2)
A_SECTOR = (270.0 / 39.0) / 360.0 * np.pi * (C.R_OUT ** 2 - C.R_FILM ** 2)


def flow_fractions(model="open"):
    """Fraction of total sweat flow carried by each of the 40 inner channels (k=0 and k=39 are fed by the connector)."""
    base = A_GROOVE if model == "open" else A_SECTOR
    a = np.full(40, base)
    a[[0, 39]] += A_CONN_HALF
    return a / a.sum()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_json(name, d):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(d, f, indent=1, default=float)


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    with open(os.path.join(RES, name), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.10g}" if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in keys) + "\n")


def halfdisc_wall_shear(n=4000):
    """Mean |dw/dn| on the flat and curved walls of the unit half-disc (-lap w = 1) from the exact series."""
    e = 1e-6
    y = np.linspace(-1 + 1e-4, 1 - 1e-4, n)
    flat = (C.halfdisc_series(y, np.full_like(y, e)) / e).mean()
    th = np.linspace(1e-4, np.pi - 1e-4, n)
    r = 1 - e
    curved = (C.halfdisc_series(r * np.cos(th), r * np.sin(th)) / e).mean()
    return flat, curved


# ---------------------------------------------------------------- verification
def straight_duct(shape, h, L=1.75, path=None):
    occ = C.gm_init()
    v = occ.addCylinder(0, 0, 0, L, 0, 0, C.A)
    if shape == "half":
        r, _ = occ.intersect([(3, v)], [(3, occ.addBox(-1, -1, 0, L + 2, 2, 1))])
        v = r[0][1]
    occ.synchronize()
    e = 1e-5
    C.classify([(3, v)], [("in", lambda c, b: b[3] < e), ("out", lambda c, b: b[0] > L - e)])
    C.size_fields([{"type": "math", "expr": f"{h}"}])
    m, bnd, ml = C.mesh_and_extract(path)
    C.gmsh.finalize()
    return m, bnd, ml


def verify():
    rows = []
    for shape in ("circle", "half"):
        ex = np.pi / 8 if shape == "circle" else C.halfdisc_Q()
        for h in (0.2, 0.1, 0.05, 0.025):
            r = C.poisson2d(shape, h)
            rows.append(dict(shape=shape, h_over_a=h, ndof=r["ndof"], Qhat=r["Q"], Qhat_exact=ex, rel_err=r["Q"] / ex - 1,
                             kappa=r["kappa"]))
    for shape in ("circle", "half"):
        sub = [r for r in rows if r["shape"] == shape]
        for r in sub:
            r["Qhat_richardson"] = sub[-1]["Qhat"] + (sub[-1]["Qhat"] - sub[-2]["Qhat"]) / 3
            r["kappa_richardson"] = sub[-1]["kappa"] + (sub[-1]["kappa"] - sub[-2]["kappa"]) / 3
    write_csv("verify_poisson2d.csv", rows)
    save_json("verify_summary.json", {"kappa_circle": [r for r in rows if r["shape"] == "circle"][-1]["kappa_richardson"],
                                      "kappa_half": [r for r in rows if r["shape"] == "half"][-1]["kappa_richardson"],
                                      "Qhat_half_series": C.halfdisc_Q(), "Qhat_half_fem_richardson": rows[-1]["Qhat_richardson"],
                                      "V_device_mm3": C.device_volume_check()})
    log("poisson2d done")
    out = []
    for shape in ("circle", "half"):
        for h in (0.07, 0.05, 0.035):
            m, bnd, ml = straight_duct(shape, h)
            L = 1.75
            if shape == "circle":
                umax = 2.0 / (np.pi * C.A ** 2)
                prof = lambda x: np.stack([umax * np.clip(1 - (x[1] ** 2 + x[2] ** 2) / C.A ** 2, 0, None), 0 * x[0], 0 * x[0]])
                Rp = RP_C
            else:
                prof = lambda x: np.stack([C.halfdisc_series(x[1], x[2], C.A) / QHAT, 0 * x[0], 0 * x[0]])
                Rp = RP_HD
            S = C.stokes(m, [(bnd["in"], [0, 1, 2], prof), (bnd["wall"], [0, 1, 2], None)])
            qin = -C.facet_flux(S, bnd["in"])
            qout = C.facet_flux(S, bnd["out"])
            G = (C.facet_mean(m, S["pb"].elem, S["p"], bnd["in"]) - C.facet_mean(m, S["pb"].elem, S["p"], bnd["out"])) / L
            out.append(dict(shape=shape, h=h, tets=m.nelements, ndof=S["ndof"], Q_in=qin, Q_out=qout, mass_err=qout / qin - 1,
                            Rprime_3D=G / qin, Rprime_exact=Rp, rel_err=G / qin / Rp - 1, div_rel=C.div_norm(S), lin_res=S["res"]))
            log("duct", shape, h, out[-1]["rel_err"])
    write_csv("verify_stokes3d_ducts.csv", out)


def section_p(S, ml, kind, s0, d=0.05):
    """Volume-average pressure and mean axial coordinate over a thin slab of elements around a cross-section."""
    xc = C.centroids(ml)
    if kind == "groove":
        coord_v = ml.p[0]
        sel = np.nonzero((np.abs(xc[0] - s0) < d) & (xc[2] < C.A + 0.01))[0]
    else:
        c0, ax = C.ic_axis(0.0)
        coord_v = ax @ (ml.p - c0[:, None])
        sc = ax @ (xc - c0[:, None])
        rad = np.linalg.norm(xc - c0[:, None] - np.outer(ax, sc), axis=0)
        sel = np.nonzero((np.abs(sc - s0) < d) & (rad < C.A))[0]
    return C.elem_mean(S["pb"], coord_v, sel), C.elem_mean(S["pb"], S["p"], sel)


# ---------------------------------------------------------------- single channel
def channel_bcs(bnd, case, Qh):
    bcs = [(bnd["sym"], [1], None), (bnd["side_y"], [1], None), (bnd["side_x"], [0], None)]
    if case == "end":
        prof = lambda x: np.stack([-Qh / (QHAT / 2) * C.halfdisc_series(x[1], x[2], C.A), 0 * x[0], 0 * x[0]])
        bcs += [(bnd["groove_end"], [0, 1, 2], prof), (bnd["skin"], [0, 1, 2], None)]
    else:
        wmax = Qh / ((2 * C.A / 3) * L_SKIN)
        prof = lambda x: np.stack([0 * x[0], 0 * x[0], wmax * np.clip(1 - (x[1] / C.A) ** 2, 0, None)])
        bcs += [(bnd["skin"], [0, 1, 2], prof), (bnd["groove_end"], [0, 1, 2], None)]
    return bcs + [(bnd["wall"], [0, 1, 2], None), (bnd["film"], [0, 1, 2], None)]


def wall_groups(m, bnd):
    c0, ax = C.ic_axis(0.0)
    fc = m.p[:, m.facets[:, bnd["wall"]]].mean(1)
    d = fc - c0[:, None]
    s = ax @ d
    rad = np.linalg.norm(d - np.outer(ax, s), axis=0)
    sk = m.p[:, m.facets[:, bnd["skin"]]].mean(1)
    return {"groove_wall": bnd["wall"][(fc[0] > 5.5) & (fc[0] < 12.5) & (fc[2] > 1e-6)],
            "skin": bnd["skin"][(sk[0] > 5.5) & (sk[0] < 12.5)],
            "ic_wall": bnd["wall"][(s > 0.35) & (s < 0.85) & (np.abs(rad - C.A) < 0.02)],
            "junction": bnd["wall"][np.linalg.norm(fc - np.array([[4.56], [0], [0.09]]), axis=0) < 0.3]}


def channel_case(m, bnd, ml, case):
    S = C.stokes(m, channel_bcs(bnd, case, 0.5))
    inlet = bnd["groove_end"] if case == "end" else bnd["skin"]
    q = 2 * -C.facet_flux(S, inlet)
    qout = 2 * C.facet_flux(S, bnd["outlet"])
    p_end = C.facet_mean(m, S["pb"].elem, S["p"], bnd["groove_end"])
    p_out = C.facet_mean(m, S["pb"].elem, S["p"], bnd["outlet"])
    xs, pg = np.array([section_p(S, ml, "groove", x) for x in np.arange(5.5, 12.51, 0.5)]).T
    ss, pi = np.array([section_p(S, ml, "ic", s) for s in (0.3, 0.4, 0.5, 0.6, 0.7)]).T
    r = dict(case=case, tets=m.nelements, ndof=S["ndof"], Q=q, mass_err=qout / q - 1, div_rel=C.div_norm(S), lin_res=S["res"],
             R_total=(p_end - p_out) / q, p_out_mean=p_out, R_diss=2 * S["mu"] * S["u"] @ (S["Av"] @ S["u"]) / q ** 2)
    if case == "end":
        sl, ic_ = np.polyfit(xs[1:], pg[1:], 1)
        r["Rprime_groove"] = sl / q
        sli, ici = np.polyfit(ss, pi, 1)
        r["Rprime_ic"] = -sli / q
        r["dp_junction"] = ((sl * C.R_CAP + ic_) - ici) / q
        r["dp_exit"] = ((sli * S_WALL + ici) - p_out) / q
    gm = wall_groups(ml, bnd)
    if case == "skin":
        gm.pop("skin")
    for k, fac in gm.items():
        t, a = C.wss(S, fac)
        r[f"wss_{k}_mean"] = (t * a).sum() / a.sum() / q
        r[f"wss_{k}_max"] = t.max() / q
    t, a = C.wss(S, np.r_[bnd["wall"], bnd["film"]] if case == "skin" else np.r_[bnd["wall"], bnd["film"], bnd["skin"]])
    r["wss_all_max"] = t.max() / q
    return S, r, dict(xs=xs, pg=pg / q, ss=ss, pi=pi / q)


def channel():
    rows, prof = [], {}
    for h in H_CH:
        t0 = time.time()
        path = os.path.join(MSH, f"channel_h{h:.3f}.msh") if h in (H_CH[-1], H_CH[-2]) else None
        m, bnd, ml, V, w = C.build_channel(h, path)
        for case in ("end", "skin"):
            S, r, pr = channel_case(m, bnd, ml, case)
            r.update(h=h, V_half=V, t_solve=time.time() - t0)
            rows.append(r)
            prof[(case, h)] = pr
            log("channel", h, case, r["tets"], r["ndof"], r["R_total"], r["mass_err"])
            if h == H_CH[-1]:
                C.write_vtu(os.path.join(RES, f"channel_{case}.vtu"), m, ml, C.stokes_fields(S))
            if h == H_CH[-2]:
                np.savez_compressed(os.path.join(RES, f"channel_{case}_field.npz"), p=ml.p, t=ml.t, doflocs=m.doflocs, u=S["u"],
                                    **{f"bnd_{k}": v for k, v in bnd.items()})
    write_csv("channel_mesh_study.csv", rows)
    np.savez(os.path.join(RES, "channel_profiles.npz"), **{f"{c}_{h}_{k}": v for (c, h), d in prof.items() for k, v in d.items()})
    flat, curved = halfdisc_wall_shear()
    fin = [x for x in rows if x["h"] == H_CH[-1]]
    summ = {"R_end_ref": fin[0]["R_total"], "R_skin_ref": fin[1]["R_total"], "Rprime_hd_exact": RP_HD, "Rprime_circ_exact": RP_C, "Qhat_hd": QHAT, "s_wall": S_WALL,
            "R_HP_groove_8.25": RP_HD * (C.R_OUT - C.R_CAP), "R_HP_ic_to_wall": RP_C * S_WALL,
            "wss_hd_flat_per_Q": RP_HD * C.A * flat, "wss_hd_curved_per_Q": RP_HD * C.A * curved,
            "force_balance_check": (2 * flat + np.pi * curved) / (np.pi / 2),
            "wss_hd_perimeter_mean_per_Q": RP_HD * (np.pi * C.A ** 2 / 2) / (np.pi * C.A + 2 * C.A),
            "wss_circ_per_Q": 4 * C.MU / (np.pi * C.A ** 3)}
    for case in ("end", "skin"):
        sub = [r for r in rows if r["case"] == case][::-1]
        for key in ("R_total", "R_diss") + (("Rprime_groove", "Rprime_ic", "dp_junction") if case == "end" else ()):
            g = C.gci([sub[0][key], sub[1][key], sub[2][key]], [sub[0]["tets"], sub[1]["tets"], sub[2]["tets"]])
            summ[f"{case}_{key}_gci"] = g
    save_json("channel_summary.json", summ)


# ---------------------------------------------------------------- reservoir
def pois(st, ax, Q):
    umax = 2 * Q / (np.pi * C.A ** 2)

    def f(x):
        d = x - st[:, None]
        s = ax @ d
        rho2 = (d * d).sum(0) - s * s
        return umax * np.clip(1 - rho2 / C.A ** 2, 0, None)[None, :] * ax[:, None]
    return f


def reservoir_regions(ml, bnd):
    xc = C.centroids(ml)
    tip = C.pipe_exit()
    return {"recess": np.nonzero((xc[2] < C.Z_FLOOR) & (np.hypot(xc[0], xc[1]) < 2.5))[0],
            "wire_tip": np.nonzero(np.linalg.norm(xc - tip[:, None], axis=0) < 0.3)[0],
            "lower_center": np.nonzero((xc[2] < C.Z_FLOOR + 0.15) & (np.hypot(xc[0], xc[1]) < 2.4))[0]}


def reservoir_solve(m, bnd, starts, axes, case, Qtot, solver):
    f = flow_fractions("open")
    bcs = [(bnd["sym"], [1], None)]
    for k in starts:
        bcs.append((bnd[f"in{k}"], [0, 1, 2], pois(starts[k], axes[k], Qtot * f[k])))
    bal = None
    if case == "wick":
        bcs.append((bnd["outlet"], [2], lambda x: np.stack([0 * x[0], 0 * x[0], 1 + 0 * x[0]])))
        bal = len(bcs) - 1
    bcs += [(bnd["wall"], [0, 1, 2], None), (bnd["electrode"], [0, 1, 2], None)]
    return C.stokes(m, bcs, solver=solver, pin_p=0 if case == "wick" else None, balance=bal)


def reservoir():
    rows, Qtot = [], 0.5 * C.ULMIN
    ch = load_json("channel_summary.json")
    for lvl, (hb, hi, hr) in H_RES.items():
        t0 = time.time()
        m, bnd, ml, V, starts, axes = C.build_reservoir(hb, hi, hr, S_CUT, os.path.join(MSH, f"reservoir_{lvl}.msh"))
        reg = reservoir_regions(ml, bnd)
        A_top = C.facet_area(m, bnd["outlet"])
        log("reservoir mesh", lvl, m.nelements, round(time.time() - t0, 1))
        fields = {}
        for case in ("open", "wick"):
            t0 = time.time()
            S = reservoir_solve(m, bnd, starts, axes, case, Qtot, "direct" if lvl == "coarse" else "minres")
            q_in = -sum(C.facet_flux(S, bnd[f"in{k}"]) for k in starts)
            q_out = C.facet_flux(S, bnd["outlet"])
            p_out = C.facet_mean(m, S["pb"].elem, S["p"], bnd["outlet"])
            pin = np.array([C.facet_mean(m, S["pb"].elem, S["p"], bnd[f"in{k}"]) for k in starts]) - p_out
            U_top = 2 * q_in / (2 * A_top)
            cb = C.Basis(m, C.ElementTetP2(), intorder=4)
            spd = np.linalg.norm(np.asarray(cb.with_element(C.ElementVector(C.ElementTetP2())).interpolate(S["u"]).value), axis=0)
            dx = cb.dx
            r = dict(level=lvl, case=case, tets=m.nelements, ndof=S["ndof"], solver_its=S["its"], lin_res=S["res"],
                     t_solve=time.time() - t0, V_half=V, Q_in_half=q_in, mass_err=q_out / q_in - 1, div_rel=C.div_norm(S),
                     U_top=U_top, p_in_mean=pin.mean(), p_in_spread=pin.max() - pin.min(),
                     p_in_spread_over_channel_dp=(pin.max() - pin.min()) / (ch["R_skin_ref"] * Qtot * flow_fractions()[20]))
            for thr in (0.01, 0.1):
                r[f"vol_frac_speed_lt_{thr}Utop"] = float(dx[spd < thr * U_top].sum() / dx.sum())
            for k, el in reg.items():
                sub = C.Basis(m, C.ElementTetP2(), intorder=4, elements=el)
                sv = np.linalg.norm(np.asarray(sub.with_element(C.ElementVector(C.ElementTetP2())).interpolate(S["u"]).value), axis=0)
                r[f"speed_{k}_over_Utop"] = float((sv * sub.dx).sum() / sub.dx.sum() / U_top)
            rows.append(r)
            fields[case] = S
            log("reservoir", lvl, case, r["ndof"], r["solver_its"], r["mass_err"], r["t_solve"])
        np.savez_compressed(os.path.join(RES, f"reservoir_{lvl}_fields.npz"), p=ml.p, t=ml.t, doflocs=m.doflocs, V=V,
                            u_open=fields["open"]["u"], u_wick=fields["wick"]["u"], p_open=fields["open"]["p"], p_wick=fields["wick"]["p"],
                            **{f"bnd_{k}": v for k, v in bnd.items()}, **{f"reg_{k}": v for k, v in reg.items()},
                            starts=np.array([starts[k] for k in starts]), axes=np.array([axes[k] for k in starts]), Qtot=Qtot)
        if lvl == "coarse":
            for case in ("open", "wick"):
                pdict = C.stokes_fields(fields[case])
                C.write_vtu(os.path.join(RES, f"reservoir_{case}.vtu"), m, ml, pdict)
    write_csv("reservoir_flow.csv", rows)


# ---------------------------------------------------------------- transients
def load_field(name):
    z = np.load(os.path.join(RES, name))
    ml = C.MeshTet(z["p"], z["t"])
    m = C.MeshTet2(z["doflocs"], z["t"], sort_t=False)
    bnd = {k[4:]: z[k] for k in z.files if k.startswith("bnd_")}
    reg = {k[4:]: z[k] for k in z.files if k.startswith("reg_")}
    return m, ml, bnd, reg, z


def slab_flux_weights(op, m, ml, u, elements, ax, D):
    """Weights giving the total-flux (advective + molecular) concentration through a slab of elements normal to ax."""
    sub = C.Basis(m, C.ElementTetP2(), intorder=4, elements=elements)
    uu = sub.with_element(C.ElementVector(C.ElementTetP2())).interpolate(u)
    a3 = np.asarray(ax, float)[:, None, None]
    wa = C.asm(C.LinearForm(lambda v, w: C.dot(w["uu"], a3) * v), sub, uu=uu)
    wd = C.asm(C.LinearForm(lambda v, w: C.dot(C.grad(v), a3) + 0 * v), sub)
    return wa, wd


def t_cross(t, y, level):
    i = np.nonzero(y >= level)[0]
    if len(i) == 0:
        return np.nan
    i = i[0]
    return float(np.interp(level, [y[i - 1], y[i]], [t[i - 1], t[i]])) if i > 0 else float(t[0])


def stages_for(tau, t_end):
    return [(tau / 3000, tau / 30), (tau / 600, tau / 3), (tau / 150, t_end)]


def taylor_run(args):
    shape, supg, h = args
    L, Pe = 10.0, 8.0
    m, bnd, ml = straight_duct(shape, h, L)
    U = Pe * C.D_NA / C.A
    ub = C.Basis(m, C.ElementVector(C.ElementTetP2()))
    u = np.zeros(ub.N)
    ix = np.r_[ub.nodal_dofs[0], ub.edge_dofs[0]]
    y, z = ub.doflocs[1, ix], ub.doflocs[2, ix]
    if shape == "circle":
        u[ix] = 2 * U * np.clip(1 - (y ** 2 + z ** 2) / C.A ** 2, 0, None)
    else:
        u[ix] = U * (np.pi * C.A ** 2 / 2) / QHAT * C.halfdisc_series(y, z, C.A)
    op = C.ad_operators(m, ml, u, C.D_NA, bnd["in"], bnd["out"], supg=supg)
    xc = C.centroids(ml)[0]
    xs = (3.0, 7.0)
    outputs = {}
    for x0 in xs:
        wa, wd = slab_flux_weights(op, m, ml, u, np.nonzero(np.abs(xc - x0) < 0.04)[0], np.array([1.0, 0, 0]), C.D_NA)
        outputs[f"a{x0}"], outputs[f"d{x0}"], outputs[f"q{x0}"] = wa, wd, wa
    t_end = (xs[1] + 6 * np.sqrt(2 * 3.5 * C.D_NA * xs[1] / U)) / U
    ts, ys, _, info = C.ad_transient(op, t_end, [(0.15, t_end)], lambda t: 1.0, outputs)
    mom, Fs = {}, {}
    for x0 in xs:
        F = (ys[f"a{x0}"] - C.D_NA * ys[f"d{x0}"]) / outputs[f"q{x0}"].sum()
        G = 1 - F
        tbar = np.trapezoid(G, ts)
        mom[x0] = (tbar, 2 * np.trapezoid(ts * G, ts) - tbar ** 2, F[-1])
        Fs[f"F{x0}"] = F
    Uo = (xs[1] - xs[0]) / (mom[xs[1]][0] - mom[xs[0]][0])
    Deff = Uo ** 3 * (mom[xs[1]][1] - mom[xs[0]][1]) / (2 * (xs[1] - xs[0]))
    kap = 1 / 48 if shape == "circle" else load_json("verify_summary.json")["kappa_half"]
    np.savez(os.path.join(RES, f"taylor_{shape}_{'supg' if supg else 'gal'}_h{h:g}.npz"), t=ts, **Fs)
    return dict(shape=shape, supg=int(supg), h=h, Pe=Pe, U=U, U_measured=Uo, Deff_over_D=Deff / C.D_NA, Aris_Deff_over_D=1 + kap * Pe ** 2,
                rel_err=(Deff / C.D_NA) / (1 + kap * Pe ** 2) - 1, F_end=mom[xs[1]][2], ndof=op["M"].shape[0], balance_err=info["balance_err"])


def channel_transient_run(args):
    Qul, mode = args
    m, ml, bnd, reg, z = load_field(f"channel_{mode}_field.npz")
    inflow = bnd["skin"] if mode == "skin" else bnd["groove_end"]
    ub = C.Basis(m, C.ElementVector(C.ElementTetP2()), intorder=2)
    q_full = -2 * C.facet_flux(dict(m=m, ub=ub, u=z["u"]), inflow)
    Qch = Qul * C.ULMIN * flow_fractions()[20]
    u = z["u"] * Qch / q_full
    op = C.ad_operators(m, ml, u, C.D_NA, inflow, bnd["outlet"])
    c0, ax = C.ic_axis(0.0)
    xc = C.centroids(ml)
    sc = ax @ (xc - c0[:, None])
    rad = np.linalg.norm(xc - c0[:, None] - np.outer(ax, sc), axis=0)
    in_ic = rad < C.A
    upstream = ((xc[0] > C.R_CAP - 0.3) & (xc[2] < C.A + 0.01) & ~in_ic) | (in_ic & (sc < S_CUT))
    V_up = 2 * C.vol_weights(op["cb"], np.nonzero(upstream)[0]).sum()
    wa, wd = slab_flux_weights(op, m, ml, u, np.nonzero(in_ic & (np.abs(sc - S_CUT) < 0.04))[0], ax, C.D_NA)
    tau = V_up / Qch
    t_end = 7 * tau
    ts, ys, _, info = C.ad_transient(op, t_end, stages_for(tau, t_end), lambda t: 1.0,
                                    {"a": wa, "d": wd, "out": op["w_out"]})
    c_adv = ys["a"] / wa.sum()
    c_tot = (ys["a"] - C.D_NA * ys["d"]) / wa.sum()
    c_out = ys["out"] / op["w_out"].sum()
    np.savez(os.path.join(RES, f"chtrans_{mode}_Q{Qul:g}.npz"), t=ts, c_adv=c_adv, c_tot=c_tot, c_out=c_out, tau=tau)
    U_ic = Qch / (np.pi * C.A ** 2)
    row = dict(mode=mode, Q_total_ulmin=Qul, Q_ch_ulmin=Qch / C.ULMIN, V_up=V_up, tau_s=tau, Pe_ic=U_ic * C.A / C.D_NA,
               Pe_groove_L=Qch / (np.pi * C.A ** 2 / 2) * (C.R_OUT - C.R_CAP) / C.D_NA, balance_err=info["balance_err"])
    for lv in (0.1, 0.5, 0.9, 0.99):
        row[f"t{int(lv * 100)}_s"] = t_cross(ts, c_tot, lv)
        row[f"t{int(lv * 100)}_over_tau"] = row[f"t{int(lv * 100)}_s"] / tau
    row["t90_cstr_over_tau"] = np.log(10)
    row["max_adv_minus_tot"] = float(np.abs(c_adv - c_tot).max())
    return row


def reservoir_transient_run(args):
    Qul, case, inlet, level = args
    m, ml, bnd, reg, z = load_field(f"reservoir_{level}_fields.npz")
    u = z[f"u_{case}"] * Qul / (float(z["Qtot"]) / C.ULMIN)
    inflow = np.concatenate([bnd[f"in{k}"] for k in range(20, 40)])
    op = C.ad_operators(m, ml, u, C.D_NA, inflow, bnd["outlet"])
    cb = op["cb"]
    W = {k: C.vol_weights(cb, el) for k, el in reg.items()}
    fe = C.FacetBasis(m, C.ElementTetP2(), facets=bnd["electrode"], intorder=4)
    W["electrode"] = C.asm(C._one, fe)
    W["all"], W["outlet"] = op["one"], op["w_out"]
    V = float(z["V"])
    Qh = Qul * C.ULMIN / 2
    tau = V / Qh
    tau_ch = None
    age = C.ad_steady_age(op)
    t_res = max(8 * tau, 4 * float(W["electrode"] @ age / W["electrode"].sum()))
    if inlet == "step":
        cin = lambda t: 1.0
        t_end = t_res
    else:
        d = np.load(os.path.join(RES, f"chtrans_skin_Q{Qul:g}.npz"))
        tc, cc, tau_ch = d["t"], d["c_tot"], float(d["tau"])
        cin = lambda t: float(np.interp(t, tc, cc, right=cc[-1]))
        t_end = t_res + 6 * tau_ch
    snaps = [f * tau for f in (0.1, 0.3, 1.0, 2.0)] if (Qul == 0.5 and inlet == "step" and level == "coarse") else []
    ts, ys, snap, info = C.ad_transient(op, t_end, stages_for(tau, t_end), cin, W, snaps)
    out = {k: ys[k] / W[k].sum() for k in W}
    tag = f"{level}_{case}_{inlet}_Q{Qul:g}"
    if snap:
        out["snap_t"] = np.array(sorted(snap)) / tau
        out["snap_c"] = np.array([snap[k] for k in sorted(snap)])
    row = dict(level=level, case=case, inlet=inlet, Q_total_ulmin=Qul, V_model_full=2 * V, tau_s=tau, tau_ch_s=tau_ch or 0.0,
               Pe_res=2 * Qh / (np.pi * C.D_NA * (C.Z_TOP - C.Z_FLOOR)), balance_err=info["balance_err"], ndof=op["M"].shape[0])
    for k in ("electrode", "recess", "wire_tip", "lower_center", "all", "outlet"):
        for lv in (0.5, 0.9):
            row[f"t{int(lv * 100)}_{k}_s"] = t_cross(ts, out[k], lv)
    if inlet == "step":
        row["age_outlet_over_tau"] = float(op["w_out"] @ age / op["w_out"].sum() / tau)
        for k in ("electrode", "recess", "wire_tip", "lower_center", "all"):
            row[f"age_{k}_over_tau"] = float(W[k] @ age / W[k].sum() / tau)
        dx = C.Basis(m, C.ElementTetP2(), intorder=2)
        ag = dx.interpolate(age).value
        for f in (2, 3):
            row[f"vol_frac_age_gt_{f}tau"] = float(dx.dx[ag > f * tau].sum() / dx.dx.sum())
        out["age_over_tau"] = age / tau
        if Qul == 0.5 and level == "coarse":
            pdat = {"age_over_tau": C.p2_vertex_edge(cb, age) / tau}
            pdat.update(C.stokes_fields(dict(ub=cb.with_element(C.ElementVector(C.ElementTetP2())), m=m, u=u, p=z[f"p_{case}"] * Qul / 0.5)))
            for tt, cs in snap.items():
                pdat[f"c_t{tt / tau:.1f}tau"] = C.p2_vertex_edge(cb, cs)
            C.write_vtu(os.path.join(RES, f"reservoir_{case}_transport.vtu"), m, ml, pdat)
    np.savez_compressed(os.path.join(RES, f"restrans_{tag}.npz"), t=ts, tau=tau, **out)
    return row


def adcheck():
    """Constant-state test of the transport operator on the Taylor-Hood velocity: c_in = 1 must give c = 1 everywhere."""
    m, ml, bnd, reg, z = load_field("reservoir_coarse_fields.npz")
    inflow = np.concatenate([bnd[f"in{k}"] for k in range(20, 40)])
    we = C.asm(C._one, C.FacetBasis(m, C.ElementTetP2(), facets=bnd["electrode"], intorder=4))
    rows = []
    for case in ("open", "wick"):
        for Qul in (0.05, 5.0):
            op = C.ad_operators(m, ml, z[f"u_{case}"] * Qul / 0.5, C.D_NA, inflow, bnd["outlet"])
            lu = C.LU(op["K"])
            c = lu(op["f_in"])
            lu.free()
            rows.append(dict(case=case, Q_total_ulmin=Qul, max_abs_dev=np.abs(c - 1).max(), vol_mean_dev=op["one"] @ c / op["one"].sum() - 1,
                             electrode_dev=we @ c / we.sum() - 1, outlet_dev=op["w_out"] @ c / op["w_out"].sum() - 1))
    write_csv("verify_transport_constant_state.csv", rows)


def read_csv(name):
    with open(os.path.join(RES, name)) as f:
        keys = f.readline().strip().split(",")
        rows = []
        for line in f:
            r = {}
            for k, v in zip(keys, line.strip().split(",")):
                try:
                    r[k] = float(v)
                except ValueError:
                    r[k] = v
            rows.append(r)
    return rows


def ring():
    """Reduced 40-channel + connector model built from the 3D component results."""
    ch = load_json("channel_summary.json")
    R_end, R_skin = ch["end_R_total_gci"]["f_ext"], ch["skin_R_total_gci"]["f_ext"]
    ct = {r["Q_total_ulmin"]: r for r in read_csv("channel_transient.csv") if r["mode"] == "skin"}
    rf = {r["case"]: r for r in read_csv("reservoir_flow.csv") if r["level"] == "fine"}
    L_c = 0.5 * (np.pi / 2) * C.R_CONN
    V_c = 0.5 * np.pi * C.A ** 2 * L_c
    rows, dev = [], []
    for model in ("open", "sector"):
        f = flow_fractions(model)
        for Qul in QS:
            Q = Qul * C.ULMIN
            V_up = ct[Qul]["V_up"]
            q = f * Q
            q_c = Q * f[0] * A_CONN_HALF / (A_CONN_HALF + (A_GROOVE if model == "open" else A_SECTOR))
            q_g = q - np.where(np.isin(np.arange(40), [0, 39]), q_c, 0.0)
            p_max = R_skin * q_g + np.where(np.isin(np.arange(40), [0, 39]), R_end * q_c, 0.0)
            p_conn_mid = p_max[0] + RP_HD * q_c * L_c / 2
            tau = (V_up + np.where(np.isin(np.arange(40), [0, 39]), V_c, 0.0)) / q
            t90 = tau * ct[Qul]["t90_over_tau"]
            for k in range(40):
                rows.append(dict(model=model, Q_total_ulmin=Qul, k=k, theta_deg=np.degrees(C.THETA[k]), flow_fraction=f[k],
                                 Q_ch_ulmin=q[k] / C.ULMIN, p_closed_end_Pa=p_max[k], tau_s=tau[k], t90_s=t90[k]))
            dev.append(dict(model=model, Q_total_ulmin=Qul, Q_end_over_Q_regular=f[0] / f[20], p_max_regular_Pa=p_max[20],
                            p_max_end_channel_Pa=p_max[0], p_connector_mid_Pa=p_conn_mid,
                            reservoir_inlet_p_spread_open_Pa=rf["open"]["p_in_spread"] * Qul / 0.5,
                            reservoir_inlet_p_spread_wick_Pa=rf["wick"]["p_in_spread"] * Qul / 0.5,
                            tau_regular_s=tau[20], tau_end_s=tau[0], t90_regular_s=t90[20], t90_end_s=t90[0],
                            V_channels_total=40 * V_up + 2 * V_c))
    write_csv("ring_channels.csv", rows)
    write_csv("ring_device.csv", dev)


BETA_NA = 0.0419          # kg/m3 per mM NaCl (dilute solution density increment)
DC_STEP = 30.0            # mM, 30 -> 60 mM step


def buoyancy():
    """A-posteriori check: Stokes flow driven by the density field of the forced-convection solution (Boussinesq),
    lid top (u_z = 0, shear-free), all inflows closed.  Compared with the forced flow at the same instant."""
    m, ml, bnd, reg, z = load_field("reservoir_coarse_fields.npz")
    ub = C.Basis(m, C.ElementVector(C.ElementTetP2()), intorder=2)
    cbq = ub.with_element(C.ElementTetP2())
    gdirs = {"flat_g_-z": np.array([0, 0, -1.0]), "upright_g_-x": np.array([-1.0, 0, 0])}
    bcs = [(bnd["sym"], [1], None)] + [(bnd[f"in{k}"], [0, 1, 2], None) for k in range(20, 40)]
    bcs += [(bnd["outlet"], [2], None), (bnd["wall"], [0, 1, 2], None), (bnd["electrode"], [0, 1, 2], None)]
    cb4 = C.Basis(m, C.ElementTetP2(), intorder=4)
    vb4 = cb4.with_element(C.ElementVector(C.ElementTetP2()))
    regs = dict(reg, all=np.arange(m.nelements))
    rows, vtu = [], {}

    def mean_speed(u, el):
        sub = C.Basis(m, C.ElementVector(C.ElementTetP2()), intorder=4, elements=el)
        s = np.linalg.norm(np.asarray(sub.interpolate(u).value), axis=0)
        return float((s * sub.dx).sum() / sub.dx.sum())
    for case in ("open", "wick"):
        d = np.load(os.path.join(RES, f"restrans_coarse_{case}_step_Q0.5.npz"))
        uf = z[f"u_{case}"]
        for j, tt in enumerate(np.round(d["snap_t"], 3)):
            if tt not in (0.3, 1.0):
                continue
            cq = cbq.interpolate(d["snap_c"][j])
            for gname, gv in gdirs.items():
                g3 = gv[:, None, None] * 9.81 * BETA_NA * DC_STEP * 1e-3
                body = C.asm(C.LinearForm(lambda v, w: w["c"] * C.dot(g3, v)), ub, c=cq)
                S = C.stokes(m, bcs, pin_p=0, body=body)
                r = dict(case=case, t_over_tau=tt, gravity=gname, delta_c_mM=DC_STEP, drho_kg_m3=BETA_NA * DC_STEP,
                         mass_err_abs=float(abs(C.facet_flux(S, bnd["outlet"]))), lin_res=S["res"])
                for k, el in regs.items():
                    ubk, ufk = mean_speed(S["u"], el), mean_speed(uf, el)
                    r[f"speed_buoy_{k}_um_s"] = 1e3 * ubk
                    r[f"speed_forced_{k}_um_s"] = 1e3 * ufk
                    r[f"ratio_{k}"] = ubk / ufk
                r["speed_buoy_max_um_s"] = 1e3 * float(np.linalg.norm(np.asarray(vb4.interpolate(S["u"]).value), axis=0).max())
                rows.append(r)
                log("buoyancy", case, tt, gname, r["ratio_all"])
                if tt == 1.0:
                    vtu[f"u_buoy_{case}_{gname}"] = np.stack([C.p2_vertex_edge(ub, S["u"], c) for c in range(3)], 1)
    vtu["velocity_forced_wick"] = np.stack([C.p2_vertex_edge(ub, z["u_wick"], c) for c in range(3)], 1)
    C.write_vtu(os.path.join(RES, "reservoir_buoyancy.vtu"), m, ml, vtu)
    write_csv("buoyancy_check.csv", rows)


def pool_map(fn, jobs, workers):
    from concurrent.futures import ProcessPoolExecutor
    os.environ["MKL_NUM_THREADS"] = str(max(1, 30 // workers))
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs))


def taylor():
    rows = pool_map(taylor_run, [(s, g, h) for h in (0.0357, 0.045) for s in ("circle", "half") for g in (False, True)], 2)
    write_csv("taylor_aris_check.csv", rows)


def chtransient():
    rows = pool_map(channel_transient_run, [(q, mode) for q in QS for mode in ("skin", "end")], 5)
    write_csv("channel_transient.csv", rows)


def restransient():
    jobs = [(0.5, case, "step", "fine") for case in ("open", "wick")]
    jobs += [(q, case, inlet, "coarse") for q in QS for case in ("open", "wick") for inlet in ("step", "chain")]
    rows = pool_map(reservoir_transient_run, jobs, 6)
    write_csv("reservoir_transient.csv", rows)


def headline():
    s = load_json("channel_summary.json")
    fin = {r["case"]: r for r in read_csv("channel_mesh_study.csv") if r["h"] == H_CH[-1]}
    rf = {(r["level"], r["case"]): r for r in read_csv("reservoir_flow.csv")}
    ct = {(r["mode"], r["Q_total_ulmin"]): r for r in read_csv("channel_transient.csv")}
    rt = {(r["level"], r["case"], r["inlet"], r["Q_total_ulmin"]): r for r in read_csv("reservoir_transient.csv")}
    dev = {(r["model"], r["Q_total_ulmin"]): r for r in read_csv("ring_device.csv")}
    ta = read_csv("taylor_aris_check.csv")
    bu = read_csv("buoyancy_check.csv")
    ac = read_csv("verify_transport_constant_state.csv")
    du = read_csv("verify_stokes3d_ducts.csv")
    rows = []

    def add(name, value, unit, note=""):
        rows.append(dict(quantity=name, value=float(value), unit=unit, note=note))
    q05 = 0.5 * C.ULMIN * flow_fractions()[20]
    add("V_device", load_json("verify_summary.json")["V_device_mm3"], "uL", "gmsh fused fluid volume without electrode pipes")
    add("V_channels", dev[("open", 0.5)]["V_channels_total"], "uL", "40 grooves + inner channels + connector")
    add("V_reservoir", rt[("coarse", "open", "step", 0.5)]["V_model_full"], "uL", "incl. recess")
    add("R_channel_end_inlet", s["end_R_total_gci"]["f_ext"], "Pa s/mm3", f"GCI {100 * s['end_R_total_gci']['gci_fine']:.3f} %")
    add("R_channel_HP_sum", s["R_HP_groove_8.25"] + s["R_HP_ic_to_wall"], "Pa s/mm3", "groove 8.25 mm + inner channel to wall")
    add("junction_excess_loss", s["end_dp_junction_gci"]["f_ext"], "Pa s/mm3", f"GCI {100 * s['end_dp_junction_gci']['gci_fine']:.2f} %")
    add("exit_loss", fin["end"]["dp_exit"], "Pa s/mm3", "inner channel exit into reservoir")
    add("pmax_over_Q_distributed", s["skin_R_total_gci"]["f_ext"], "Pa s/mm3", f"GCI {100 * s['skin_R_total_gci']['gci_fine']:.3f} %")
    add("Rprime_groove_rel_err", fin["end"]["Rprime_groove"] / RP_HD - 1, "-", "vs exact half-disc")
    add("Rprime_ic_rel_err", fin["end"]["Rprime_ic"] / RP_C - 1, "-", "vs exact circle")
    add("duct3d_max_rel_err", max(abs(r["rel_err"]) for r in du if r["h"] == 0.035), "-", "straight circle/half-disc ducts")
    for k, lab in (("wss_groove_wall_mean", "groove wall"), ("wss_skin_mean", "skin side"), ("wss_ic_wall_mean", "inner channel"),
                   ("wss_junction_max", "junction peak (singular edge)")):
        add(f"{k}_at_0.5ulmin", fin["end"][k] * q05 * 1e3, "mPa", lab)
    for m in ("open", "sector"):
        d = dev[(m, 0.5)]
        add(f"p_regular_channel_0.5ulmin_{m}", 1e3 * d["p_max_regular_Pa"], "mPa", "closed groove end")
        add(f"p_connector_mid_0.5ulmin_{m}", 1e3 * d["p_connector_mid_Pa"], "mPa", "device maximum")
        add(f"Q_end_over_regular_{m}", d["Q_end_over_Q_regular"], "-", "channels 0 and 39")
    add("reservoir_inlet_p_spread_over_channel_dp", rf[("fine", "open")]["p_in_spread_over_channel_dp"], "-", "fine mesh")
    for c in ("open", "wick"):
        r = rf[("fine", c)]
        add(f"dead_volume_lt1pct_{c}", r["vol_frac_speed_lt_0.01Utop"], "-", "speed < 0.01 U_top")
        add(f"dead_volume_lt10pct_{c}", r["vol_frac_speed_lt_0.1Utop"], "-", "speed < 0.1 U_top")
        add(f"recess_speed_over_Utop_{c}", r["speed_recess_over_Utop"], "-", "")
    add("channel_tau_0.5ulmin", ct[("skin", 0.5)]["tau_s"] / 60, "min", "V_channel/Q_channel")
    for q in QS:
        add(f"channel_t90_over_tau_skin_Q{q:g}", ct[("skin", q)]["t90_over_tau"], "-", "distributed inflow; CSTR 2.303")
        add(f"channel_t90_over_tau_end_Q{q:g}", ct[("end", q)]["t90_over_tau"], "-", "outer-end inlet")
    for q in QS:
        for c in ("open", "wick"):
            r = rt[("coarse", c, "step", q)]
            add(f"electrode_t90_over_tau_{c}_Q{q:g}", r["t90_electrode_s"] / r["tau_s"], "-", f"tau = {r['tau_s'] / 60:.1f} min; CSTR 2.303")
            add(f"electrode_t90_min_{c}_Q{q:g}", r["t90_electrode_s"] / 60, "min", "step at reservoir inlets")
            add(f"electrode_t90_min_chain_{c}_Q{q:g}", rt[("coarse", c, "chain", q)]["t90_electrode_s"] / 60, "min", "step at skin")
            add(f"electrode_age_over_tau_{c}_Q{q:g}", r["age_electrode_over_tau"], "-", "steady mean age")
    for c in ("open", "wick"):
        a, b = rt[("coarse", c, "step", 0.5)], rt[("fine", c, "step", 0.5)]
        add(f"electrode_t90_mesh_change_{c}", b["t90_electrode_s"] / a["t90_electrode_s"] - 1, "-", "fine vs coarse at 0.5 uL/min")
    for r in ta:
        add(f"taylor_Deff_rel_err_{r['shape']}_{'supg' if r['supg'] else 'gal'}_h{r['h']:g}", r["rel_err"], "-", "vs Aris")
    add("transport_constant_state_electrode_max_dev", max(abs(r["electrode_dev"]) for r in ac), "-", "c_in = 1 test")
    for r in bu:
        add(f"buoyant_over_forced_speed_{r['case']}_{r['gravity']}_t{r['t_over_tau']:g}", r["ratio_all"], "-", "volume mean")
    write_csv("headline_numbers.csv", rows)


def figures():
    import plots
    plots.make_all()


STAGES = ["verify", "channel", "reservoir", "taylor", "chtransient", "restransient", "adcheck", "ring", "buoyancy", "headline",
          "figures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="3D Stokes / Na+ transport study of the sweat patch. Stages: " + ", ".join(STAGES))
    ap.add_argument("stages", nargs="*", default=STAGES)
    a = ap.parse_args()
    for st in a.stages:
        log("stage", st)
        globals()[st]()
