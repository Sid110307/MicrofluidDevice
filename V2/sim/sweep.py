"""Design sweep for the SL1 V2 on the printable grid (widths in whole SL1 pixels, depths in whole 25 um layers).
Stage 1 screens every candidate against the SL1 design rules and the capillary-robustness requirement; stage 2 runs
the Monte Carlo (same ranges as V1) on the best printable candidates; stage 3 varies one knob at a time around the
chosen design. Same physics and baseline as V1. Writes results/sweep_*.csv."""
import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import capillary as cap
import fill
import geometry
import hydraulics as hyd
import sensitivity as sens
import transport as tr
from config import LAYER, PIXEL, RESULTS, UL_MIN, preset, v2_params
from geometry import derived

# SL1 design rules, printed sizes [mm]; the device prints flat with the skin face toward the vat (design_notes.txt 2)
XY_COMP = PIXEL                # assumed sideways over-cure per side; the CAD adds it to every cavity
XY_SPREAD = PIXEL              # unknown resin: actual over-cure per side = XY_COMP +- this, before calibration
GROOVE_OPEN_MIN = 4 * PIXEL    # a groove must stay at least this wide in the worst print case
DEPTH_MIN = 4 * LAYER          # groove depth: half the groove stays open under 0.05 mm of skin intrusion
RIB_MIN = 0.20                 # resin rib between two open grooves (CAD rib = this - 2 px >= 2 px)
VIA_MIN = 10 * PIXEL           # via diameter (vertical hole: only sideways over-cure acts)
PLATE_GROW = 4 * PIXEL         # holes reaching the build-plate face are widened by this per side over 6 layers
PLATE_DEPTH = 6 * LAYER        # (over-exposed first layers grow sideways much more than later ones)
CHAMBER_EDGE = 0.20            # widened via end to chamber wall: lid centring tolerance + margin
THETA_R = np.arange(40.0, 95.01, 1.0)     # required range of the resin contact angle
THETA_S = 80.0                             # nominal skin angle (V1 assumption)


def up(x, step=0.05):
    return float(np.ceil(x / step - 1e-9) * step)


def layout(n, wg_px, wt_px, via_px, d, levels, h_res=0.20, r_out=14.0):
    """Printed-size parameters of one candidate; radii placed by the rules (rounded up to 0.05 mm)."""
    w, wt, vr = wg_px * PIXEL, wt_px * PIXEL, via_px * PIXEL / 2
    R_res = 3.75
    r_v = round(np.floor((R_res - CHAMBER_EDGE - vr - PLATE_GROW) / 0.05 + 1e-9) * 0.05, 3)
    r0 = max(2.0, up(n * (wt + RIB_MIN) / (2 * np.pi)))
    r1 = max(up(r_v + vr + w / 2 + 0.1), up(2 * n * (w + RIB_MIN) / (2 * np.pi)))
    r2 = max(up(r1 + 1.0), up(4 * n * (w + RIB_MIN) / (2 * np.pi))) if levels >= 2 else r1
    return v2_params(n_ch=n, w_g=w, w_t=wt, via_r=vr, d_g=d, levels=levels, r0=r0, r1=r1, r2=r2, r_v=r_v,
                     h_res=h_res, r_out=r_out, R_res=R_res, via_exit_r=vr + PLATE_GROW, via_exit_h=PLATE_DEPTH)


def rules(p):
    """Printability checks (printed sizes). Returns values and an overall pass flag."""
    walls = geometry.v2_walls(p)
    out = {"rib_min_mm": min(walls.values()), "via_d_mm": 2 * p.via_r, "groove_worst_print_mm": p.w_g - 2 * XY_SPREAD,
           "trunk_ledge_mm": (p.w_t - 2 * p.via_r) / 2, "via_exit_to_wall_mm": p.R_res - p.r_v - p.via_exit_r}
    ok = (out["rib_min_mm"] >= RIB_MIN - 1e-9 and 2 * p.via_r >= VIA_MIN - 1e-9 and p.d_g >= DEPTH_MIN - 1e-9
          and out["groove_worst_print_mm"] >= GROOVE_OPEN_MIN - 1e-9 and out["trunk_ledge_mm"] >= PIXEL - 1e-9
          and out["via_exit_to_wall_mm"] >= CHAMBER_EDGE - 1e-9 and p.r0 < p.r_v - p.via_r)
    out["printable"] = bool(ok)
    return out


def capillary_robustness(p):
    """Smallest groove wicking pressure over resin 40-95 deg at skin 80 deg: nominal print, and worst print case
    (every groove 2 px narrower, no skin bulge). Fill barrier over the same range (largest push the glands must
    supply, lid = resin)."""
    nom = cap.groove_wicking(p, THETA_R, THETA_S)
    worst = cap.groove_wicking(p, THETA_R, THETA_S, dw=-2 * XY_SPREAD)
    barrier = cap.fill_barrier(p, THETA_R)
    hi = cap.groove_wicking(p, np.arange(95.0, 120.01, 0.5), THETA_S)
    lost = np.arange(95.0, 120.01, 0.5)[np.argmax(hi < 0)] if (hi < 0).any() else np.nan
    return {"Pc_60_80_Pa": float(cap.groove_wicking(p, 60.0, 80.0)), "Pc_min_nominal_Pa": float(nom.min()),
            "Pc_min_worst_print_Pa": float(worst.min()), "theta_r_wicking_lost_deg": lost,
            "fill_barrier_max_Pa": float(barrier.max()), "fill_margin_min_Pa": float(p.P_s - barrier.max())}


def screen(args):
    p, with_t90 = args
    g = derived(p)
    row = {"units": p.n_ch, "branch_px": round(p.w_g / PIXEL), "trunk_px": round(p.w_t / PIXEL),
           "via_px": round(2 * p.via_r / PIXEL), "groove_w_mm": p.w_g, "trunk_w_mm": p.w_t, "via_d_mm_print": 2 * p.via_r,
           "depth_mm": p.d_g, "splits": p.levels, "r0": p.r0, "r1": p.r1, "r2": p.r2, "r_via": p.r_v,
           "chamber_depth": p.h_res, **rules(p)}
    Q = fill.total_flow(p)
    ft = fill.fill_times(p, Q, 0.0)
    row.update({"A_open_mm2": g["A_open"], "capture_pct": 100 * g["A_open"] / g["A_contact"], "Q_uL_min": Q / UL_MIN,
                "V_to_electrode_uL": g["V_dead"], "V_total_uL": g["V_total"], "t_first_min": float(ft["t_first_min"]),
                "t_full_min": float(ft["t_full_min"]), **capillary_robustness(p)})
    row["capillary_robust"] = bool(row["Pc_min_worst_print_Pa"] > 0)
    row["t90_min"] = np.nan
    if with_t90:
        kap = hyd.section_flow("rect", 0.04, 0.0, p.w_g / p.d_g)["kappa"]
        sr = tr.step_response(p, Q, kap, reservoir="1d", n_tau=6, steps_per_tau=200, nr=80)
        row["t90_min"] = tr.rtd_metrics(sr["t"], sr["s"])["t90"] / 60
    return row


def monte_carlo(args):
    label, p, n_mc = args
    kap = hyd.section_flow("rect", 0.04, 0.0, p.w_g / p.d_g)["kappa"] if p.is_v2 else 0.0153014
    base = p.with_(E_evap=fill.evap_rate(p) / UL_MIN)
    rng = np.random.default_rng(11)
    names = [s[0] for s in sens.SPACE]
    U = rng.random((n_mc, len(names)))
    kt = k_tables(p)
    res = [sens.evaluate(base.with_(**{nm: sens._value(base, nm, x) for nm, x in zip(names, u)}), kt, kap,
                         with_t90=False) for u in U]
    tf = np.array([r["t_first_min"] for r in res])
    pc = np.array([r["Pcap_groove_Pa"] for r in res])
    never, nowick, slow = ~np.isfinite(tf), pc < 0, np.isfinite(tf) & (tf > 240)
    return {"label": label, "MC_never_fill_pct": 100 * never.mean(), "MC_no_wick_pct": 100 * nowick.mean(),
            "MC_first_after_4h_pct": 100 * slow.mean(), "MC_any_failure_pct": 100 * (never | nowick | slow).mean(),
            "MC_t_first_p50_min": float(np.nanmedian(np.where(np.isfinite(tf), tf, np.nan)))}


def k_tables(p):
    deltas = np.array([0, 10, 20, 30, 40, 50]) * 1e-3
    if not p.is_v2:
        t = hyd.intrusion_sweep(deltas * 1e3, p.a)
        return np.array([r["delta_over_a"] for r in t]), np.array([r["K"] for r in t])
    out = []
    for w in (p.w_g, p.w_t):
        t = hyd.intrusion_sweep(deltas * 1e3, p.d_g, kind="rect", asp=w / p.d_g)
        out.append((np.array([r["delta_over_a"] for r in t]), np.array([r["K"] for r in t])))
    return tuple(out)


def candidates():
    out = []
    for n, wg, via, extra, lv, d in itertools.product((12, 14, 16, 18, 20), range(7, 14), (10, 11, 12), (2, 4), (1, 2),
                                                      (0.10, 0.125, 0.15)):
        out.append(layout(n, wg, max(wg, via + extra), via, d, lv))
    return out


def one_at_a_time(c):
    """Single-knob variations around the chosen design (printed sizes)."""
    px = lambda x: round(x / PIXEL)
    n, wg, wt, via, d, lv = c.n_ch, px(c.w_g), px(c.w_t), px(2 * c.via_r), c.d_g, c.levels
    ex = wt - via
    rows = [("chosen", "chosen", c)]
    rows += [(f"depth {x:g}", "groove depth", layout(n, wg, wt, via, x, lv)) for x in (0.075, 0.10, 0.125, 0.15, 0.20)]
    rows += [(f"branch {x} px", "groove width", layout(n, x, max(wt, x), via, d, lv)) for x in range(6, 15)]
    rows += [(f"trunk {x} px", "trunk width", layout(n, wg, x, via, d, lv)) for x in range(via + 2, via + 7)]
    rows += [(f"{x} trees", "tree count", layout(x, wg, wt, via, d, lv)) for x in (12, 14, 16, 18, 20)]
    rows += [(f"{x} splits", "branching", layout(n, wg, wt, via, d, x)) for x in (1, 2)]
    rows += [(f"via {x} px", "via diameter", layout(n, wg, max(wg, x + ex), x, d, lv)) for x in (8, 9, 10, 11, 12, 13)]
    rows += [(f"chamber {x:g} deep", "chamber depth", layout(n, wg, wt, via, d, lv, h_res=x))
             for x in (0.15, 0.20, 0.25, 0.30)]
    return rows


def theta_table():
    rows = []
    P = {k: preset(k) for k in ("v1", "v2_first", "v2")}
    for th in np.arange(30.0, 120.01, 5.0):
        r = {"theta_resin_deg": th}
        for k, p in P.items():
            for ts in (70.0, 80.0, 90.0):
                r[f"{k}_Pc_skin{ts:g}_Pa"] = float(cap.groove_wicking(p, th, ts))
            r[f"{k}_fill_barrier_Pa"] = float(cap.fill_barrier(p, th))
        rows.append(r)
    return rows


def _set_raster(h):
    geometry.RASTER_H = h


def pool(a, h):
    """Worker pool whose processes use planform raster cell h (spawned workers do not inherit module state)."""
    _set_raster(h)
    return ProcessPoolExecutor(a.workers, initializer=_set_raster, initargs=(h,))


def write(name, rows):
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def screen_stage(a):
    cands = candidates()
    with pool(a, 0.01) as ex:
        rows = list(ex.map(screen, [(p, False) for p in cands], chunksize=4))
    ok = [i for i, r in enumerate(rows) if r["printable"] and r["capillary_robust"]]
    best = sorted(ok, key=lambda i: rows[i]["t_first_min"])[:a.finalists]
    with pool(a, 0.01) as ex:
        t90 = list(ex.map(screen, [(cands[i], True) for i in best]))
        mc = list(ex.map(monte_carlo, [(str(i), cands[i], a.mc) for i in best]))
    for i, r9, m in zip(best, t90, mc):
        rows[i]["t90_min"] = r9["t90_min"]
        rows[i].update({k: v for k, v in m.items() if k != "label"})
    write("sweep_screen", rows)
    write("sweep_finalists", [rows[i] for i in best])
    print(f"{len(rows)} candidates, {sum(r['printable'] for r in rows)} printable, {len(ok)} printable + capillary-robust")
    for i in best:
        r = rows[i]
        print(f"N{r['units']:>3} br {r['branch_px']:>2}px tr {r['trunk_px']:>2}px via {r['via_px']:>2}px d {r['depth_mm']:.3f} "
              f"sp {r['splits']} cap {r['capture_pct']:5.1f}% t1 {r['t_first_min']:6.1f} t90 {r['t90_min']:6.1f} "
              f"Pcw {r['Pc_min_worst_print_Pa']:6.1f} fail {r['MC_any_failure_pct']:5.1f}%")


def design_stage(a):
    oat = one_at_a_time(v2_params())
    with pool(a, 0.005) as ex:
        orows = list(ex.map(screen, [(p, True) for _, _, p in oat]))
        omc = list(ex.map(monte_carlo, [(lab, p, a.mc) for lab, _, p in oat]))
    write("sweep_design", [{"label": lab, "group": grp, **r, **{k: v for k, v in m.items() if k != "label"}}
                           for (lab, grp, _), r, m in zip(oat, orows, omc)])
    write("sweep_theta", theta_table())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--finalists", type=int, default=16)
    ap.add_argument("--stage", choices=("all", "screen", "design"), default="all")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.stage in ("all", "screen"):
        screen_stage(a)
    if a.stage in ("all", "design"):
        design_stage(a)


if __name__ == "__main__":
    main()
