import argparse
import copy
import csv
import time

import numpy as np

import capillary as cap
import fill
import hydraulics as hyd
import sensitivity as sens
import sensor
import transport as tr
from cad import cad_measurements, v2_cad
from config import RESULTS, UL_MIN, preset
from geometry import derived, groove_angles, strip_membership, volume_table

Q_V1_UL = np.array([0.006, 0.012, 0.025, 0.05, 0.1, 0.18, 0.35, 0.7, 1.5])   # V1 flows; V2 uses the same sweat rates
IB, IMAX = 5, 8                                                             # baseline (1 nL/min/gland) and max index
Q_LIST_UL = Q_V1_UL
OUT = RESULTS
VERIFY = []
KEY = []


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{float(v):.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def verify(check, value, reference, tol, note=""):
    rel = abs(value / reference - 1) if reference not in (0, 0.0) else abs(value)
    VERIFY.append({"check": check, "computed": value, "reference": reference, "rel_or_abs_error": rel,
                   "tolerance": tol, "pass": bool(rel <= tol), "note": note})


def key(name, value, unit, note=""):
    if not isinstance(value, str):
        value = float(value)
    KEY.append({"quantity": name, "value": value, "unit": unit, "note": note})


def stage_geometry(p):
    cad = {"v1": cad_measurements, "v2": v2_cad}.get(p.design, lambda: None)()
    rows, g = volume_table(p, cad)
    write_csv("geometry_volumes", rows)
    extra = [
        ("total sweat path (grooves+inner+connector+reservoir+recess)", g["V_total"], "uL"),
        ("channels only (grooves+inner+connector)", g["V_channels"], "uL"),
        ("dead volume before electrodes wet (channels + reservoir ring r>R_el)", g["V_dead"], "uL"),
        ("skin-open (gland-capturing) area", g["A_open"], "mm2"),
        ("skin contact disc area", g["A_contact"], "mm2"),
        ("resin wetted area, channels", p.n_ch * (g["A_resin_groove"] + g["A_resin_inner"]) + g["A_resin_conn"], "mm2"),
        ("resin wetted area, reservoir floor+wall+recess", g["A_res_floor"] + g["A_res_wall"] + g["A_recess"], "mm2"),
        ("lid area over reservoir", g["A_lid"], "mm2"),
        ("groove pitch at tip / outer end", f"{g['pitch_tip']:.3f} / {g['pitch_out']:.3f}", "mm"),
        ("inner channel length (groove tip to reservoir wall)", g["L_inner"], "mm"),
        ("inner channel exit height above skin", g["z_wall"], "mm"),
    ]
    write_csv("geometry_totals", [{"quantity": n, "value": v, "unit": u} for n, v, u in extra])
    if cad and p.is_v2:
        n = p.n_ch
        checks = [
            ("chamber volume", g["V_res"], cad["V_chamber"]),
            ("electrode recess volume", g["V_el"], cad["V_recess"]),
            ("groove volume (per unit)", g["V_groove"], cad["V_grooves"] / n),
            ("via volume (each)", g["V_inner"], cad["V_vias"] / n),
            ("skin-open area [mm2]", g["A_open"], cad["A_skin_open"]),
            ("lid vent volume", g["V_vent"], cad["V_vent"]),
        ]
        if "V_fluid_step_gmsh" in cad:
            checks.append(("fluid-domain STEP volume (gmsh) vs FreeCAD", cad["V_fluid_step_gmsh"], cad["V_fluid"]))
        write_csv("cad_crosscheck", [{"quantity": n_, "analytic": a, "CAD": c, "rel_diff": a / c - 1}
                                     for n_, a, c in checks])
        for n_, a, c in checks:
            verify(f"CAD vs analytic: {n_}", a, c, 0.01)
    elif cad:
        checks = [
            ("reservoir volume", g["V_res"], cad["V_reservoir"]),
            ("electrode recess volume", g["V_el"], cad["V_recess"]),
            ("groove volume (each, net of support pad)", g["V_groove"],
             (cad["V_grooves_all"] - cad["V_support_fill"]) / p.n_ch),
            ("inner channel volume (each)", g["V_inner"], cad["V_inner_all"] / p.n_ch),
            ("connector volume", g["V_conn"], cad["V_connector"]),
            ("skin-open area [mm2]", g["A_open"], g["A_contact"] - cad["A_skin_resin"]),
            ("groove pitch [deg]", p.clamp / (p.n_ch - 1), cad["groove_pitch_deg"]),
            ("empty sector between groove 40 and 1 [deg]", 360 - p.clamp, cad["groove_gap_deg"]),
        ]
        write_csv("cad_crosscheck", [{"quantity": n, "analytic": a, "CAD": c, "rel_diff": a / c - 1}
                                     for n, a, c in checks])
        for n, a, c in checks[:6]:
            verify(f"CAD vs analytic: {n}", a, c, 0.01)
    key("total sweat-path volume", g["V_total"], "uL")
    key("dead volume to first electrode contact", g["V_dead"], "uL", "channels + reservoir ring outside R_el")
    key("skin-open (gland-capturing) area", g["A_open"] / 100, "cm2")
    return {"g": g, "cad": cad, "rows": rows}


def stage_hydraulics(p):
    conv = hyd.convergence_study()
    write_csv("poisson_convergence", conv)
    half = hyd.section_flow("half", 0.03)
    circ = hyd.section_flow("circle", 0.03)
    k_exact = hyd.k_half_series()
    verify("FEM circle K vs Hagen-Poiseuille pi/8", circ["K"], hyd.K_CIRCLE, 1e-6)
    verify("FEM half-disc K vs exact series", half["K"], k_exact, 1e-5)
    verify("FEM half-disc fRe vs Shah&London 15.767", half["fRe"], hyd.FRE_SEMICIRCLE_LIT, 1e-3)
    verify("FEM circle Taylor kappa vs 1/48", circ["kappa"], 1 / 48, 1e-4)
    deltas = [0, 5, 10, 15, 20, 25, 30, 40, 50]
    if p.is_v2:
        secs = {"b": hyd.section_flow("rect", 0.03, 0.0, p.w_g / p.d_g),
                "t": hyd.section_flow("rect", 0.03, 0.0, p.w_t / p.d_g)}
        for k_, lab, w in (("b", "branch", p.w_g), ("t", "trunk", p.w_t)):
            verify(f"FEM rectangle K vs exact series ({lab} {w:g} x {p.d_g:g} mm)", secs[k_]["K"],
                   hyd.k_rect_series(w / p.d_g), 1e-5)
        K = {k_: s_["K"] for k_, s_ in secs.items()}
        intr = hyd.intrusion_sweep(deltas, p.d_g, kind="rect", asp=p.w_g / p.d_g)
        intr_t = hyd.intrusion_sweep(deltas, p.d_g, kind="rect", asp=p.w_t / p.d_g)
        K_of_delta = tuple((np.array([r["delta_over_a"] for r in t]), np.array([r["K"] for r in t])) for t in (intr, intr_t))
        sec = secs["b"]
    else:
        intr = hyd.intrusion_sweep(deltas, p.a)
        K = half["K"]
        K_of_delta = (np.array([r["delta_over_a"] for r in intr]), np.array([r["K"] for r in intr]))
        sec = half
    for r in intr:
        r["R_over_R0"] = intr[0]["K"] / r["K"]
        r["V_over_V0"] = r["area"] / intr[0]["area"]
    write_csv("skin_intrusion", intr)
    write_csv("resistance_approximations", hyd.approximation_table(p, K))
    R = hyd.resistances(p, K)
    q_max = p.with_(q_gland=5.0, dens=250.0)
    nets = {"baseline": hyd.network(p, K), "max (5 nL/min, 250/cm2)": hyd.network(q_max, K)}
    summ = []
    for name, n in nets.items():
        summ.append({"case": name, "Q_total_uL_min": n["Q_total"] / UL_MIN, "P_max_Pa": n["P_max"],
                     "R_eff_Pmax_over_Q_Pa_s_m3": n["P_max"] / n["Q_total"],
                     "q_inner_regular_uL_min": np.median(n["q_inner"]) / UL_MIN,
                     "q_inner_end_grooves_uL_min": n["q_inner"][0] / UL_MIN,
                     "mass_balance_error": n["mass_balance"], "kirchhoff_residual": n["residual"]})
        verify(f"network mass balance ({name})", 1 + n["mass_balance"], 1.0, 1e-9)
    if p.is_v2:
        pa = hyd.groove_analytic_pmax_v2(p, nets["baseline"], K)
        verify("network unit p_max vs analytic distributed inflow", nets["baseline"]["P_max"], pa, 2e-3)
    else:
        Qu = np.median(nets["baseline"]["q_inner"])
        pa = hyd.groove_analytic_pmax(p, Qu, half["K"])
        verify("network regular groove p_max vs analytic distributed inflow", nets["baseline"]["P_groove"][20].max(), pa,
               2e-3)
    write_csv("network_summary", summ)
    write_csv("network_inner_flows", [{"channel": k + 1, "angle_deg": a, "q_baseline_nL_min": qb / (UL_MIN / 1e3),
                                       "q_max_nL_min": qm / (UL_MIN / 1e3)}
                                      for k, (a, qb, qm) in enumerate(zip(groove_angles(p), nets["baseline"]["q_inner"],
                                                                         nets["max (5 nL/min, 250/cm2)"]["q_inner"]))])
    res_rows = [{"element": k, "value_Pa_s_m3": v, "value_Pa_per_uL_min": v * UL_MIN} for k, v in R.items()]
    write_csv("hydraulic_resistances", res_rows)
    ent = []
    for name, n in nets.items():
        for r in hyd.entrance_table(p, np.median(n["q_inner"]), K):
            ent.append({"case": name, **r})
    write_csv("entrance_effects", ent)
    stokes = []
    for L in [1.0, derived(p)["L_inner"] / derived(p)["r_c"]]:
        Rf = hyd.stokes_pore_resistance(L)
        dagan = 3 + 8 * L / np.pi
        stokes.append({"L_over_a": L, "R_FEM_a3_over_mu": Rf, "R_Dagan": dagan, "R_HagenPoiseuille": 8 * L / np.pi,
                       "end_correction_FEM": Rf - 8 * L / np.pi})
        verify(f"axisymmetric Stokes pore vs Dagan (L/a={L:.2f})", Rf, dagan, 0.01)
    write_csv("stokes_end_correction", stokes)
    if p.is_v2:
        key("groove resistance, tip to via (FEM rectangles, shares of unit flow)", R["R_groove"], "Pa s/m3",
            f"{R['R_groove'] * UL_MIN:.2f} Pa per uL/min")
        key("via resistance incl. Dagan end correction", R["R_inner"], "Pa s/m3")
        key(f"{p.n_ch} units in parallel", R["R_parallel"], "Pa s/m3")
        key("branch rectangle fRe (FEM)", sec["fRe"], "-")
        key("branch rectangle Taylor coefficient kappa (Pe=U d/D)", sec["kappa"], "-")
        key("max network back-pressure at max sweat rate (5 nL/min, 250/cm2)", nets["max (5 nL/min, 250/cm2)"]["P_max"],
            "Pa")
    else:
        key("groove resistance (FEM half-disc, 8.33 mm)", R["R_groove"], "Pa s/m3", f"{R['R_groove'] * UL_MIN:.2f} Pa per uL/min")
        key("inner channel resistance incl. Dagan end correction", R["R_inner"], "Pa s/m3")
        key("connector resistance", R["R_conn"], "Pa s/m3")
        key("40 units in parallel", R["R_parallel"], "Pa s/m3")
        key("half-disc fRe (FEM)", half["fRe"], "-", "Shah&London 15.767; circle 16")
        key("half-disc Taylor coefficient kappa (Pe=Ua/D)", half["kappa"], "-", "circle 1/48=0.02083")
        key("max network back-pressure at 1.5 uL/min", nets["max (5 nL/min, 250/cm2)"]["P_max"], "Pa")
    return {"half": half, "circ": circ, "conv": conv, "intr": intr, "R": R, "nets": nets, "stokes": stokes,
            "K": K, "kappa": sec["kappa"], "sec": sec, "K_of_delta": K_of_delta}


def stage_capillary(p, H):
    g = derived(p)
    rows = []
    for th_r in np.arange(30, 91, 5):
        for th_s in np.arange(60, 101, 10):
            e = cap.element_pressures(p, th_r, th_s, th_lid=th_r)
            rows.append({"theta_resin": th_r, "theta_skin": th_s, **{k + "_Pa": v for k, v in e.items()}})
    write_csv("capillary_elements", rows)
    th_r = np.linspace(20, 100, 161)
    th_s = np.linspace(50, 110, 121)
    TR, TS = np.meshgrid(th_r, th_s)
    if p.is_v2:
        d = p.d_g * 1e-3
        pc_groove = lambda tr_, ts_: np.minimum(cap.p_rect(p.gamma, d, p.w_g * 1e-3, tr_, ts_),
                                                cap.p_rect(p.gamma, d, p.w_t * 1e-3, tr_, ts_))
        KA_g, KA_c = cap.mobility("rect", d, p.w_g / p.d_g), cap.mobility("circle", p.via_r * 1e-3)
        elements = lambda tr_, ts_: [
            ("groove (tip to via)", g["L_groove"], pc_groove(tr_, ts_), KA_g, g["A_g"]),
            ("via", g["L_inner"], cap.p_circle(p.gamma, p.via_r * 1e-3, tr_), KA_c, g["A_circ"])]
        a_ode = d
    else:
        a = p.a * 1e-3
        pc_groove = lambda tr_, ts_: cap.p_groove(p.gamma, a, tr_, ts_)
        KA_g, KA_c = cap.mobility("half", a), cap.mobility("circle", a)
        elements = lambda tr_, ts_: [
            ("groove", g["L_groove"], cap.p_groove(p.gamma, a, tr_, ts_), KA_g, g["A_half"]),
            ("inner channel", g["L_inner"], cap.p_circle(p.gamma, a, tr_), KA_c, g["A_circ"]),
            ("connector", g["L_conn"], cap.p_groove(p.gamma, a, tr_, ts_), KA_g, g["A_half"])]
        a_ode = a
    Pmap = pc_groove(TR, TS)
    Qu_base = np.median(H["nets"]["baseline"]["q_inner"])
    Qu_max = np.median(H["nets"]["max (5 nL/min, 250/cm2)"]["q_inner"])
    wash = []
    combos = [(30, 60), (60, 80), (80, 100), (90, 100)]
    for tr_, ts_ in combos:
        for name, L, Pc, KA, A in elements(tr_, ts_):
            wash.append({"theta_resin": tr_, "theta_skin": ts_, "element": name, "L_mm": L, "Pc_Pa": Pc,
                         "t_washburn_s": float(cap.washburn_time(L * 1e-3, Pc, KA, p.mu)),
                         "t_gland_fed_baseline_s": A * L * 1e-9 / Qu_base,
                         "t_gland_fed_max_s": A * L * 1e-9 / Qu_max,
                         "Ca_at_max_flow": p.mu * Qu_max / (A * 1e-6) / p.gamma})
    write_csv("washburn_fill_times", wash)
    t = np.logspace(-6, 1, 300)
    Pc = pc_groove(p.theta_r, p.theta_s)
    x_ode = cap.washburn_ode(t, Pc, KA_g, p.mu, p.rho, a_ode, g["A_g"] * 1e-6)
    x_ana = cap.washburn_x(t, Pc, KA_g, p.mu)
    i = np.argmin(np.abs(t - 10.0))
    verify("Washburn: ODE (inertia + Sampson entrance) -> Lucas-Washburn, t=10 s", x_ode[i], x_ana[i], 1e-3)
    j = np.argmax(x_ode >= g["L_groove"] * 1e-3)
    key("capillary-only groove fill time (60/80 deg), ODE vs Washburn",
        f"{t[j] * 1e3:.0f} ms vs {float(cap.washburn_time(g['L_groove'] * 1e-3, Pc, KA_g, p.mu)) * 1e3:.0f} ms",
        "-", "inertia adds a few %")
    e = cap.element_pressures(p, p.theta_r, p.theta_s, th_lid=p.theta_lid)
    e["groove"] = min(v for k_, v in e.items() if k_.startswith("groove"))
    burst = next(k_ for k_ in e if k_.startswith("burst"))
    key("groove capillary pressure (theta_r=60, theta_s=80)", e["groove"], "Pa")
    key("groove capillary pressure range over theta_r 30-90, theta_s 60-100",
        f"{Pmap[(TS >= 60) & (TS <= 100) & (TR >= 30) & (TR <= 90)].min():.0f} .. "
        f"{Pmap[(TS >= 60) & (TS <= 100) & (TR >= 30) & (TR <= 90)].max():.0f}", "Pa")
    key("burst pressure, " + ("via exit into chamber floor (beta=90 deg)" if p.is_v2 else
                              "inner-channel exit top edge (beta=54.5 deg)"), e[burst], "Pa")
    key("viscous / capillary pressure ratio at " + ("max sweat rate" if p.is_v2 else "1.5 uL/min"),
        H["nets"]["max (5 nL/min, 250/cm2)"]["P_max"] / e["groove"], "-")
    th = np.arange(40.0, 95.01, 0.5)
    key("lowest groove capillary pressure over resin 40-95 deg (skin 80 deg)",
        float(cap.groove_wicking(p, th, p.theta_s).min()), "Pa", "positive = grooves wick by themselves")
    hi = np.arange(40.0, 130.01, 0.5)
    pw = cap.groove_wicking(p, hi, p.theta_s)
    key("resin contact angle above which the grooves stop wicking (skin 80 deg)",
        float(hi[np.argmax(pw < 0)]) if (pw < 0).any() else np.nan, "deg")
    fb = cap.fill_barrier(p, th)
    key("largest pressure the glands must supply, resin 40-95 deg (lid = resin)", float(fb.max()), "Pa",
        f"gland stall pressure {p.P_s:.0f} Pa")
    return {"TR": TR, "TS": TS, "Pmap": Pmap, "wash": wash, "t": t, "x_ode": x_ode, "x_ana": x_ana,
            "elements": e, "burst": burst, "KA": (KA_g, KA_c), "Qu": (Qu_base, Qu_max)}


def stage_fill(p, H, C):
    g = derived(p)
    ft = fill.fill_times(p)
    q_grid = np.logspace(np.log10(0.1), np.log10(5.0), 41)
    d_grid = np.linspace(50, 250, 41)
    qq, dd, fm = fill.fill_map(p, q_grid, d_grid)
    write_csv("fill_map", [{"q_gland_nL_min": q, "dens_per_cm2": d, "Q_uL_min": Q, "t_channels_min": a,
                            "t_first_min": b, "t_full_min": c}
                           for q, d, Q, a, b, c in zip(qq.ravel(), dd.ravel(), fm["Q_uL_min"].ravel(),
                                                       fm["t_channels_min"].ravel(), fm["t_first_min"].ravel(),
                                                       fm["t_full_min"].ravel())])
    trans = {}
    rows = []
    for q in (0.3, 1.0, 3.0):
        pq = p.with_(q_gland=q)
        tq = fill.fill_times(pq)
        t = np.linspace(0, 1.15 * float(tq["t_full_min"]), 400)
        tr_ = fill.transient(pq, t)
        trans[q] = (tr_, tq)
        rows += [{"q_gland_nL_min": q, "t_min": a, "f_channels": b, "f_reservoir": c, "r_front_mm": d}
                 for a, b, c, d in zip(tr_["t_min"], tr_["f_channels"], tr_["f_reservoir"], tr_["r_front"])]
    write_csv("fill_transient", rows)
    st, det = {}, {}
    srows = []
    for dens in (50, 150, 250):
        s = fill.stochastic_fill(p.with_(dens=dens))
        st[dens] = s
        det[dens] = float(fill.fill_times(p.with_(dens=dens))["t_first_min"])
        for m in ("nobackfill", "backfill"):
            v = s[f"t_first_{m}_min"]
            v = v[np.isfinite(v)]
            srows.append({"dens_per_cm2": dens, "model": m, "t_first_p5_min": np.percentile(v, 5),
                          "t_first_p50_min": np.percentile(v, 50), "t_first_p95_min": np.percentile(v, 95),
                          "deterministic_min": float(fill.fill_times(p.with_(dens=dens))["t_first_min"]),
                          "mean_glands_per_groove": s["counts_per_groove"].mean(),
                          "P_groove_without_gland": (s["counts_per_groove"] == 0).mean(),
                          "mean_dead_unit_fraction": s["dead_unit_frac"].mean()})
    write_csv("fill_stochastic_summary", srows)
    cap_rows = fill.gland_capture(p)
    write_csv("gland_capture", cap_rows)
    rng = np.random.default_rng(3)
    Rc = p.R_dev - p.fillet
    n = rng.poisson(p.dens / 100 * np.pi * Rc**2)
    r = Rc * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    gx, gy = r * np.cos(th), r * np.sin(th)
    member = strip_membership(p, gx, gy)
    member_out = strip_membership(p, gx, gy, margin=0.03)
    E_vent = fill.evap_rate(p)
    E_pipes = 2 * fill.evap_rate(p, r_v=p.r_pipe, L_v=2.0)
    vent = f"D{2 * p.vent_r:.2g} mm lid vent"
    evap = []
    for RH in (0.3, 0.5, 0.7, 0.9):
        evap.append({"case": f"lid vent D{2 * p.vent_r:.2f} mm x {p.vent_L} mm", "RH": RH,
                     "E_uL_min": fill.evap_rate(p, RH=RH) / UL_MIN})
        if not p.is_v2:
            evap.append({"case": "two open electrode pipes (D1.05, ~2 mm)", "RH": RH,
                         "E_uL_min": 2 * fill.evap_rate(p, r_v=p.r_pipe, L_v=2.0, RH=RH) / UL_MIN})
    write_csv("evaporation_rates", evap)
    Qs = np.logspace(np.log10(0.005), np.log10(1.6), 120) * UL_MIN
    ev_curves = {}
    erows = []
    cases = [("no evaporation", 0.0), (f"{vent} ({E_vent / UL_MIN * 1e3:.0f} nL/min)", E_vent)]
    if not p.is_v2:
        cases.append((f"two open electrode pipes ({E_pipes / UL_MIN * 1e3:.0f} nL/min)", E_pipes))
    for lab, E in cases:
        out = fill.fill_times(p, Qs, E)
        ev_curves[lab] = out
        erows += [{"case": lab, "E_uL_min": E / UL_MIN, "Q_uL_min": q / UL_MIN, "t_first_min": a, "Na_bias": b}
                  for q, a, b in zip(Qs, out["t_first_min"], out["Na_bias"])]
    write_csv("evaporation_fill", erows)
    e = C["elements"]
    bp = fill.backpressure(p, H["nets"]["max (5 nL/min, 250/cm2)"]["P_max"], e["groove"], max(0.0, e[C["burst"]]))
    bp_alt = fill.backpressure(p.with_(P_s=40e3), H["nets"]["max (5 nL/min, 250/cm2)"]["P_max"], e["groove"],
                               max(0.0, e[C["burst"]]))
    for r, ra in zip(bp, bp_alt):
        r["q_over_q0_if_Ps_40kPa"] = ra["q_over_q0"]
    write_csv("backpressure", bp)
    sealed = fill.sealed_capacity(p)
    key("total captured sweat flow (baseline 1 nL/min/gland, 150/cm2)", ft["Q_uL_min"], "uL/min")
    key("time to fill channels (baseline)", ft["t_channels_min"], "min")
    key("time to first electrode contact (baseline)", ft["t_first_min"], "min")
    key("time to full reservoir (baseline)", ft["t_full_min"], "min")
    fmin, fmax = np.nanmin(fm["t_first_min"]), np.nanmax(fm["t_first_min"])
    key("time to first electrode contact, full sweep", f"{fmin:.0f} .. {fmax:.0f}", "min",
        "q 0.1-5 nL/min/gland x 50-250 glands/cm2")
    key(f"evaporation through {vent} (33 C, 50% RH)", E_vent / UL_MIN, "uL/min")
    key("sealed (unvented) device: sweat admitted before gland stall", sealed, "uL", "P_s = 2.65 kPa")
    key("captured gland fraction (centre in open strip)", cap_rows[0]["fraction"], "-")
    return {"ft": ft, "qq": qq, "dd": dd, "fm": fm, "trans": trans, "st": st, "deterministic": det, "capture": cap_rows,
            "glands": (gx, gy, member, member_out), "ev_curves": ev_curves, "Qs": Qs, "E": (E_vent, E_pipes),
            "bp": bp, "sealed": sealed}


def _snapshotter(targets_mm, store):
    def rec(t, ch):
        res = ch.res
        if not res.active_cols.any():
            return
        r_front = res.rf[np.argmax(res.active_cols)] * 1e3
        for tg in list(targets_mm):
            if r_front <= tg:
                store.append((tg, t, res.c.copy(), res.active_cols.copy()))
                targets_mm.remove(tg)
    return rec


def stage_transport(p, H, workers):
    g = derived(p)
    kh = H["kappa"]
    qb_ul = round(Q_LIST_UL[IB], 4)
    write_csv("peclet_taylor", tr.peclet_table(p, Q_LIST_UL * UL_MIN, kh))
    from concurrent.futures import ProcessPoolExecutor
    modes = (("2d", "vent"), ("1d", "vent")) + (() if p.is_v2 else (("2d", "ring"),))   # V2 has no floor outlet
    jobs = [(p, q * UL_MIN, kh, res_, mode) for q in Q_LIST_UL for res_, mode in modes]
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        outs = list(ex.map(_sr_job, jobs, chunksize=1))
    rows, curves = [], {}
    for (pp, Q, _, res_, mode), out in zip(jobs, outs):
        m = tr.rtd_metrics(out["t"], out["s"])
        rows.append({"Q_uL_min": Q / UL_MIN, "reservoir_model": res_, "outlet": mode,
                     "tau_total_min": out["tau"] / 60, **{k: (v / 60 if k.startswith("t") else v) for k, v in m.items()
                                                          if k != "variance"},
                     "mass_error": out.get("mass_err", np.nan)})
        curves[(round(Q / UL_MIN, 4), res_, mode)] = out
        if res_ == "2d" and mode == "vent":
            verify(f"2D reservoir Na mass conservation (Q={Q / UL_MIN:g} uL/min)", 1 + abs(out["mass_err"]), 1.0, 1e-9)
    write_csv("step_response_lag", rows)
    b2 = [r for r in rows if r["reservoir_model"] == "2d" and r["outlet"] == "vent"]
    b1 = [r for r in rows if r["reservoir_model"] == "1d"]
    for r2, r1 in zip(b2, b1):
        if abs(r2["Q_uL_min"] - Q_LIST_UL[IB]) < 1e-9:
            verify(f"2D (r,z) vs 1D Taylor-averaged reservoir t50 ({qb_ul:g} uL/min)", r1["t50"], r2["t50"], 0.02)
    pick = lambda rows_, q: next(r for r in rows_ if abs(r["Q_uL_min"] - q) < 1e-9)
    lo = pick(b2, Q_LIST_UL[0])
    V_chain = p.n_ch * (g["V_groove"] + g["V_inner"]) + g["V_res"] + g["V_el"]
    cv = curves[(qb_ul, "2d", "vent")]
    verify(f"chain outlet mean residence time = V_chain/Q ({qb_ul:g} uL/min, 2D vent)",
           tr.rtd_metrics(cv["t"], cv["s_out"])["t_mean"] / 60, V_chain * 1e-9 / (Q_LIST_UL[IB] * UL_MIN) / 60, 5e-3,
           "" if p.is_v2 else "connector volume (0.95 uL) not in representative unit")
    taus = np.array([g["V_groove"] * p.n_ch, g["V_inner"] * p.n_ch, g["V_res"] + g["V_el"]]) * 1e-9 / (
            Q_LIST_UL[0] * UL_MIN)
    tt = np.linspace(0, 10 * taus.sum(), 200001)
    F3 = 1 - sum(ti**2 * np.exp(-tt / ti) / np.prod([ti - tj for tj in taus if tj != ti]) for ti in taus)
    verify(f"low-Pe limit ({Q_LIST_UL[0]:.4g} uL/min): 2D chain t50 vs 3 CSTRs in series", lo["t50"],
           tr.crossing(tt, F3, 0.5) / 60, 0.05, "groove Pe_L~0.3, so only nearly well mixed")
    tcheck, gout, gex, gtau = tr.groove_cstr_check(p, Q_LIST_UL[IB] * UL_MIN, kh)
    dt = tcheck[1] - tcheck[0]
    verify("groove distributed-inflow model mean residence time vs analytic tau_g (D->0)",
           np.sum(1 - gout) * dt, gtau, 0.01, "plug-flow limit: exponential RTD after closed-section delay")
    Qb = fill.total_flow(p)
    ft = fill.fill_times(p)
    ch = tr.Chain(p, kh, "2d")
    t_ch = g["V_channels"] * 1e-9 / Qb
    ch.groove.c[:] = t_ch / 120.0
    ch.pipe.c[:] = t_ch / 120.0
    snaps = []
    rec = _snapshotter([3.0, p.R_el - 0.02, 0.0], snaps)
    t_end, fill_trace = ch.fill_reservoir(lambda t: Qb, lambda t: t / 60.0, t_ch, g["V_total"] * 1e-9 / Qb / 400, rec)
    verify("2D fill-and-displace: fill end time vs V_total/Q", t_end, float(ft["t_full_min"]) * 60, 1e-9)
    verify("2D fill-and-displace: tracer mass conservation", ch.res.mass(), ch.m_in, 1e-9)
    tau_res = (g["V_res"] + g["V_el"]) * 1e-9 / Qb
    dt = tau_res / 200
    vent_trace = []
    for i in range(200):
        t_now = t_end + (i + 1) * dt
        vent_trace.append((t_now, ch.step_full(Qb, dt, t_now / 60.0, "vent")))
    snaps.append(("vent +1 tau_res", t_end + 200 * dt, ch.res.c.copy(), ch.res.active_cols.copy()))
    first = fill_trace[np.argmax(np.isfinite(fill_trace[:, 1]))]
    key("age of first sample reaching electrodes (baseline)", first[0] / 60 - first[1], "min",
        "mean time since secretion")
    base_row = pick(b2, Q_LIST_UL[IB])
    max_row = pick(b2, Q_LIST_UL[IMAX])
    key(f"sensor t90 to a [Na+] step, baseline {qb_ul:g} uL/min (vent overflow)", base_row["t90"], "min")
    key(f"sensor t50 to a [Na+] step, baseline {qb_ul:g} uL/min", base_row["t50"], "min")
    key(f"sensor t90, {Q_LIST_UL[IMAX]:.4g} uL/min", max_row["t90"], "min")
    key(f"sensor t90, {Q_LIST_UL[0]:.4g} uL/min", lo["t90"], "min")
    key("tanks-in-series equivalent N (baseline)", base_row["N_tanks"], "-")
    mem = memory_protocol(p, kh)
    write_csv("memory_protocol", mem["rows"])
    return {"rows": rows, "curves": curves, "snaps": snaps, "fill_trace": fill_trace, "vent_trace": np.array(vent_trace),
            "res_geom": ch.res, "mem": mem, "groove_check": (tcheck, gout, gex, gtau), "t_ch": t_ch, "t_end": t_end}


def _sr_job(args):
    p, Q, kh, res_, mode = args
    return tr.step_response(p, Q, kh, reservoir=res_, mode=mode)


def memory_protocol(p, kh):
    phases = [(0.0, 2.0), (150.0, 4.0), (300.0, 1.0)]
    t_stop = 720.0

    def q_of(t_min):
        return [q for t0, q in phases if t_min >= t0][-1]

    na = lambda q: float(np.clip(20 + 15 * q, 10, 100))
    Q_of_t = lambda t: p.dens / 100 * derived(p)["A_open"] * q_of(t / 60) * 1e-12 / 60
    cg_of_t = lambda t: na(q_of(t / 60))
    g = derived(p)
    vol, t = 0.0, 0.0
    dt0 = 10.0
    m = 0.0
    while vol < g["V_channels"] * 1e-9:
        Q = Q_of_t(t)
        vol += Q * dt0
        m += Q * dt0 * cg_of_t(t)
        t += dt0
    ch = tr.Chain(p, kh, "2d")
    ch.groove.c[:] = m / vol
    ch.pipe.c[:] = m / vol
    t_full, trace = ch.fill_reservoir(Q_of_t, cg_of_t, t, 30.0)
    trace = trace[np.r_[np.diff(trace[:, 0]) > 0, True]]
    ch._lu = {}
    closed = copy.deepcopy(ch)
    rows = [{"t_min": a / 60, "q_gland_nL_min": q_of(a / 60), "Na_gland_mM": cg_of_t(a), "Na_sensor_vent_mM": b,
             "Na_sensor_airvent_mM": b} for a, b, _ in trace]
    tt = t_full
    while tt < t_stop * 60:
        dt = 30.0
        tt += dt
        rv = ch.step_full(Q_of_t(tt), dt, cg_of_t(tt), "vent")
        rs = closed.step_full(0.0, dt, cg_of_t(tt), "sealed")
        rows.append({"t_min": tt / 60, "q_gland_nL_min": q_of(tt / 60), "Na_gland_mM": cg_of_t(tt),
                     "Na_sensor_vent_mM": rv, "Na_sensor_airvent_mM": rs})
    t_first = next(a for a, b, _ in trace if np.isfinite(b))
    return {"rows": rows, "t_channels": t / 60, "t_first": t_first / 60, "t_full": t_full / 60, "phases": phases,
            "t_stop": t_stop}


def stage_sensor(p, T):
    T_C = p.T_C
    c = np.logspace(1, 2, 61)
    cal = []
    for cK in (4.0, 6.0, 8.0):
        for logK in (-3.0, -2.5, -2.0, -1.5, -1.0):
            E = sensor.potential(c, cK, T_C, logK)
            err = sensor.interference_error(c, cK, T_C, logK)
            cal += [{"c_K_mM": cK, "logK_NaK": logK, "c_Na_mM": a, "E_mV": b, "Na_error_mM": d, "Na_error_pct": 100 * d / a}
                    for a, b, d in zip(c, E, err)]
    write_csv("sensor_interference", cal)
    E_ideal = sensor.slope_mV(T_C) * np.log10(c / 1000)
    E_act = sensor.potential(c, 0.0, T_C, -9)
    E_K = sensor.potential(c, p.c_K, T_C, p.logK_NaK)
    slopes = {"ideal (concentration)": sensor.apparent_slope(c, E_ideal), "activity (Davies)": sensor.apparent_slope(c, E_act),
              f"activity + K+ {p.c_K:g} mM, logK {p.logK_NaK}": sensor.apparent_slope(c, E_K),
              "activity + K+ 6 mM, logK -1": sensor.apparent_slope(c, sensor.potential(c, 6.0, T_C, -1.0))}
    write_csv("sensor_calibration", [{"c_Na_mM": a, "E_ideal_mV": b, "E_activity_mV": d, "E_activity_K_mV": e,
                                      "gamma_Na_davies": 10 ** sensor.log_gamma(sensor.ionic_strength(a, p.c_K), T_C)}
                                     for a, b, d, e in zip(c, E_ideal, E_act, E_K)])
    res_rows = []
    for TC in (32.0, 33.0, 34.0):
        for sig in (0.1, 0.2, 0.5, 1.0):
            res_rows.append({"T_C": TC, "slope_mV_dec": sensor.slope_mV(TC), "sigma_E_mV": sig,
                             "min_detectable_rel_change_3sigma": sensor.resolution(sig, TC),
                             "min_detectable_at_50mM_mM": 50 * sensor.resolution(sig, TC)})
    write_csv("sensor_resolution", res_rows)
    write_csv("sensor_slopes", [{"model": k, "apparent_slope_10_100mM_mV_dec": v} for k, v in slopes.items()])
    det = []
    for q in Q_LIST_UL[[3, IB, 7, IMAX]]:
        q = round(q, 4)
        cv = T["curves"][(q, "2d", "vent")]
        for tm in (10, 30, 60, 120, 240, 480):
            s = np.interp(tm * 60, cv["t"], cv["s"])
            det.append({"Q_uL_min": q, "t_after_change_min": tm, "fraction_seen": s,
                        "min_detectable_step_mM_at_50mM": float(sensor.min_detectable_step(np.array(tm), s, 50.0, p.sigma_E, T_C))})
    write_csv("sensor_detectability", det)
    verify("Nernst slope at 33 C", sensor.slope_mV(33.0), 60.7467, 1e-4, "ln10 RT/F")
    verify("Davies gamma at 0.1 M, 25 C vs NaCl mean activity coeff. 0.778", 10 ** sensor.log_gamma(0.1, 25.0), 0.778, 0.01)
    key("Nernst slope at 33 C", sensor.slope_mV(33.0), "mV/decade", "32 C: %.2f, 34 C: %.2f" % (sensor.slope_mV(32), sensor.slope_mV(34)))
    key("apparent slope vs log[Na+] 10-100 mM (Davies)", slopes["activity (Davies)"], "mV/decade")
    key("K+ interference at 10 mM Na+, 6 mM K+, logK=-2.5", float(sensor.interference_error(10.0, 6.0, T_C, -2.5)), "mM")
    key("3-sigma detectable change, sigma_E=0.2 mV", 100 * sensor.resolution(0.2, T_C), "%")
    return {"c": c, "E_ideal": E_ideal, "E_act": E_act, "E_K": E_K, "slopes": slopes, "det": det}


def stage_sensitivity(p, H, n_mc, workers):
    base = p.with_(E_evap=fill.evap_rate(p) / UL_MIN)
    torn = sens.tornado(base, H["K_of_delta"], H["kappa"])
    write_csv("sensitivity_tornado", torn)
    names, X, Y, rho = sens.monte_carlo(base, H["K_of_delta"], H["kappa"], n=n_mc, workers=workers)
    samples = [{**{nm: X[i, j] for j, nm in enumerate(names)}, **{o: Y[o][i] for o in sens.OUTPUTS}}
               for i in range(len(X))]
    write_csv("montecarlo_samples", samples)
    summ = []
    for o in sens.OUTPUTS:
        y = Y[o][np.isfinite(Y[o])]
        summ.append({"output": o, "n_finite": len(y), "p5": np.percentile(y, 5), "p25": np.percentile(y, 25),
                     "p50": np.percentile(y, 50), "p75": np.percentile(y, 75), "p95": np.percentile(y, 95)})
    write_csv("montecarlo_summary", summ)
    write_csv("montecarlo_spearman", rho)
    frac_neg = float(np.mean(Y["Pcap_groove_Pa"] < 0))
    key("MC: fraction of samples with non-wicking groove (Pcap<0)", frac_neg, "-")
    s = {r["output"]: r for r in summ}
    key("MC t_first 5/50/95 %", f"{s['t_first_min']['p5']:.0f} / {s['t_first_min']['p50']:.0f} / {s['t_first_min']['p95']:.0f}", "min")
    key("MC t90 5/50/95 %", f"{s['t90_min']['p5']:.0f} / {s['t90_min']['p50']:.0f} / {s['t90_min']['p95']:.0f}", "min")
    return {"torn": torn, "names": names, "X": X, "Y": Y, "rho": rho, "summ": summ}


def main():
    global OUT, Q_LIST_UL
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=("v1", "v2_first", "v2"), default="v2")
    ap.add_argument("--mc", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    p = preset(args.design)
    OUT = RESULTS if args.design == "v2" else RESULTS / args.design
    OUT.mkdir(parents=True, exist_ok=True)
    if p.is_v2:
        Q_LIST_UL = Q_V1_UL * fill.total_flow(p) / UL_MIN / Q_V1_UL[IB]
    t0 = time.time()
    stages = {}
    for name, fn in [("geometry", lambda: stage_geometry(p)), ("hydraulics", lambda: stage_hydraulics(p)),
                     ("capillary", lambda: stage_capillary(p, stages["hydraulics"])),
                     ("fill", lambda: stage_fill(p, stages["hydraulics"], stages["capillary"])),
                     ("transport", lambda: stage_transport(p, stages["hydraulics"], args.workers)),
                     ("sensor", lambda: stage_sensor(p, stages["transport"])),
                     ("sensitivity", lambda: stage_sensitivity(p, stages["hydraulics"], args.mc, args.workers))]:
        ts = time.time()
        stages[name] = fn()
        print(f"[{time.time() - t0:7.1f}s] {name} done ({time.time() - ts:.1f}s)", flush=True)
    write_csv("verification", VERIFY)
    write_csv("key_numbers", KEY)
    n_fail = sum(not v["pass"] for v in VERIFY)
    print(f"verification: {len(VERIFY) - n_fail}/{len(VERIFY)} checks pass")
    for k in KEY:
        v = k["value"]
        print(f"  {k['quantity']}: {v:.4g} {k['unit']}" if isinstance(v, (float, np.floating)) else
              f"  {k['quantity']}: {v} {k['unit']}")


if __name__ == "__main__":
    main()
