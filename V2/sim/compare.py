"""V1 vs first V2 vs SL1 V2: results/v1_vs_v2.csv, results/v1_reproduction.csv and figures/cmp_*.png.
Needs results/v1, results/v2_first and results (run_all.py --design v1 / v2_first / v2)."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import capillary as cap
import fill
from config import DESIGNS, FIGURES, RESULTS, UL_MIN, V1_ORIG, preset
from geometry import derived

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ORDER = ("v1", "v2_first", "v2")
COL = {"v1": SLOT[0], "v2_first": SLOT[3], "v2": SLOT[2]}
DPI = 150
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "axes.edgecolor": AXIS, "axes.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlecolor": INK, "lines.linewidth": 1.0, "lines.solid_capstyle": "round"})


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def keyed(rows):
    return {r["quantity"]: r["value"] for r in rows}


def mc(rows):
    out = {k: np.array([num(r[k]) for r in rows]) for k in rows[0]}
    tf, pc = out["t_first_min"], out["Pcap_groove_Pa"]
    out["never"], out["nowick"] = ~np.isfinite(tf), pc < 0
    out["slow"] = np.isfinite(tf) & (tf > 240)
    out["fail"] = out["never"] | out["nowick"] | out["slow"]
    return out


def first(keys, prefix):
    return next(v for k, v in keys.items() if k.startswith(prefix))


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", ha="left", color=INK, fontsize=8.5)


def main():
    FIGURES.mkdir(exist_ok=True)
    P = {d: preset(d) for d in ORDER}
    G = {d: derived(p) for d, p in P.items()}
    src = {"v1": RESULTS / "v1", "v2_first": RESULTS / "v2_first", "v2": RESULTS}
    K = {d: keyed(read(src[d] / "key_numbers.csv")) for d in P}
    VER = {d: read(src[d] / "verification.csv") for d in P}
    SR = {d: [r for r in read(src[d] / "step_response_lag.csv") if r["reservoir_model"] == "2d" and r["outlet"] == "vent"]
          for d in P}
    MC = {d: mc(read(src[d] / "montecarlo_samples.csv")) for d in P}
    CAPT = {d: {r["category"]: num(r["fraction"]) for r in read(src[d] / "gland_capture.csv")} for d in P}
    Q = {d: fill.total_flow(p) / UL_MIN for d, p in P.items()}
    base = {d: min(SR[d], key=lambda r: abs(num(r["Q_uL_min"]) - Q[d])) for d in P}

    rows = []

    def row(name, unit, vals, note=""):
        r = {"quantity": name, "unit": unit, **{d: vals[d] for d in ORDER}}
        v1, a, b = (vals[d] for d in ORDER)
        ok = all(isinstance(x, float) and np.isfinite(x) for x in (v1, a, b))
        r["SL1_over_V1"] = b / v1 if ok and v1 != 0 else ""
        r["SL1_over_first_V2"] = b / a if ok and a != 0 else ""
        r["note"] = note
        rows.append(r)

    pct = lambda x: 100 * float(np.mean(x))
    each = lambda f: {d: f(d) for d in ORDER}
    row("skin-open (gland-capturing) area", "mm2", each(lambda d: G[d]["A_open"]))
    row("share of the skin contact disc that is open groove", "%", each(lambda d: 100 * G[d]["A_open"] / G[d]["A_contact"]))
    row("glands captured (pore centre over a groove, Monte Carlo)", "%",
        each(lambda d: 100 * CAPT[d]["captured (centre in strip)"]))
    row("captured sweat flow at baseline (1 nL/min/gland, 150/cm2)", "uL/min", Q)
    row("volume to fill before the electrode is wetted", "uL", each(lambda d: G[d]["V_dead"]))
    row("total sweat-path volume", "uL", each(lambda d: G[d]["V_total"]))
    row("time to first electrode contact (baseline)", "min",
        each(lambda d: num(first(K[d], "time to first electrode contact (b"))))
    row("time to full chamber (baseline)", "min", each(lambda d: num(first(K[d], "time to full reservoir"))))
    row("sensor t50 to a sodium step (baseline, 2D chamber model)", "min", each(lambda d: num(base[d]["t50"])))
    row("sensor t90 to a sodium step (baseline, 2D chamber model)", "min", each(lambda d: num(base[d]["t90"])))
    row("groove capillary pressure, resin 60 deg / skin 80 deg", "Pa",
        each(lambda d: num(first(K[d], "groove capillary pressure ("))))
    row("lowest groove capillary pressure, resin 40-95 / skin 80 deg", "Pa",
        each(lambda d: num(first(K[d], "lowest groove capillary pressure over resin 40-95"))),
        "positive = grooves wick by themselves for any resin up to 95 deg")
    row("resin angle above which the grooves stop wicking (skin 80 deg)", "deg",
        each(lambda d: num(first(K[d], "resin contact angle above which"))))
    TR, TS = np.meshgrid(np.linspace(30, 90, 61), np.linspace(60, 100, 41))
    pmap = {d: cap.groove_wicking(P[d], TR, TS) for d in ORDER}
    row("lowest groove capillary pressure, resin 30-90 / skin 60-100 deg", "Pa", each(lambda d: float(pmap[d].min())),
        "negative = groove does not wick by itself")
    row("contact-angle range where the groove does not wick", "% of range", each(lambda d: pct(pmap[d] < 0)))
    row("burst pressure at the channel exit into the chamber", "Pa", each(lambda d: num(first(K[d], "burst pressure"))),
        "higher = sweat held back harder at the exit")
    row("largest pressure the glands must supply, resin 40-95 deg", "Pa",
        each(lambda d: num(first(K[d], "largest pressure the glands must supply"))), "gland stall pressure 2650 Pa")
    row("max viscous back-pressure at the highest sweat rate", "Pa",
        each(lambda d: num(first(K[d], "max network back-pressure"))), "gland secretion pressure ~2.65 kPa")
    for d in P:
        MC[d]["tf_ok"] = MC[d]["t_first_min"][np.isfinite(MC[d]["t_first_min"])]
        MC[d]["t90_ok"] = MC[d]["t90_min"][np.isfinite(MC[d]["t90_min"])]
    for q, lab in ((50, "median"), (95, "95th percentile")):
        row(f"Monte Carlo time to first reading, {lab}", "min", each(lambda d: float(np.percentile(MC[d]["tf_ok"], q))),
            "devices that fill at all")
        row(f"Monte Carlo sensor t90, {lab}", "min", each(lambda d: float(np.percentile(MC[d]["t90_ok"], q))))
    for k, lab in (("never", "never fills (evaporation >= inflow)"), ("nowick", "groove does not wick (Pc < 0)"),
                   ("slow", "first reading later than 4 h"), ("fail", "any of the three")):
        row(f"Monte Carlo failure: {lab}", "% of devices", each(lambda d: pct(MC[d][k])))
    rows.append({"quantity": "verification checks passed", "unit": "count",
                 **{d: f"{sum(r['pass'] == 'True' for r in VER[d])}/{len(VER[d])}" for d in ORDER},
                 "SL1_over_V1": "", "SL1_over_first_V2": "", "note": "first V2 has no CAD of its own any more"})
    with open(RESULTS / "v1_vs_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

    orig = {r["quantity"]: r for r in read(V1_ORIG / "key_numbers.csv")}
    rep = []
    for r in read(src["v1"] / "key_numbers.csv"):
        o = orig.get(r["quantity"])
        if o is None:
            continue
        a, b = num(r["value"]), num(o["value"])
        same = (abs(a - b) <= 1e-9 * max(1.0, abs(b))) if np.isfinite(a) and np.isfinite(b) else r["value"] == o["value"]
        rep.append({"quantity": r["quantity"], "original_V1": o["value"], "adapted_code_V1": r["value"], "identical": same})
    ov = {r["check"]: r for r in read(V1_ORIG / "verification.csv")}
    for r in VER["v1"]:
        o = ov.get(r["check"])
        rep.append({"quantity": "check: " + r["check"], "original_V1": o["pass"] if o else "missing",
                    "adapted_code_V1": r["pass"], "identical": bool(o) and o["pass"] == r["pass"] == "True"})
    with open(RESULTS / "v1_reproduction.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rep[0].keys()))
        w.writeheader()
        w.writerows(rep)
    print(f"V1 reproduction: {sum(r['identical'] for r in rep)}/{len(rep)} identical")
    figures(P, G, Q, SR, MC, CAPT)
    for r in rows:
        print(r["quantity"], *(r[d] for d in ORDER))


def figures(P, G, Q, SR, MC, CAPT):
    lab = DESIGNS
    rev = ORDER[::-1]
    parts = [("grooves", lambda d, g: P[d].n_ch * g["V_groove"]),
             ("inner channels / vias", lambda d, g: P[d].n_ch * g["V_inner"]),
             ("outer connector", lambda d, g: g["V_conn"]),
             ("chamber ring around the electrode", lambda d, g: g["V_ring_el"])]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.grid(axis="y", visible=False)
    for i, d in enumerate(rev):
        left = 0.0
        for j, (name, fn) in enumerate(parts):
            v = fn(d, G[d])
            if v <= 0:
                continue
            ax.barh(i, v - 0.15, left=left, height=0.5, color=SLOT[j], label=name if i == 0 else None)
            if v > 3:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", color="#ffffff" if j != 3 else "#0b0b0b",
                        fontsize=8)
            left += v
        ax.text(left + 0.6, i, f"{G[d]['V_dead']:.1f} uL", va="center", color=INK, fontsize=9, fontweight="bold")
    ax.set_yticks(range(3), [lab[d] for d in rev])
    ax.set_xlabel("sweat volume that must collect before the electrode is wetted [uL]")
    ax.set_xlim(0, 42)
    ax.set_title("Volume to the electrode")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, fontsize=8, handlelength=1.0)
    save(fig, "cmp_volume_to_electrode.png")

    q = np.logspace(np.log10(0.1), np.log10(5.0), 120)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, d in enumerate(ORDER):
        p, g = P[d], G[d]
        Qd = p.dens / 100 * g["A_open"] * q * 1e-3
        t = fill.fill_times(p, Qd * UL_MIN, 0.0)["t_first_min"]
        ax.loglog(q, t, color=COL[d], lw=1.2, label=lab[d])
        tb = float(fill.fill_times(p, Q[d] * UL_MIN, 0.0)["t_first_min"])
        ax.plot(1.0, tb, "o", ms=5.5, color=COL[d], mec="white", mew=1.0, zorder=5)
        end_label(ax, 1.0, tb, f"{tb:.0f} min", dy=(10, -2, -12)[k])
    ax.axhline(240, color=AXIS, lw=0.6)
    ax.text(0.105, 255, "4 h", color=INK2, fontsize=8)
    ax.set_xlabel("sweat rate per gland [nL/min]  (150 glands/cm2)")
    ax.set_ylabel("time to first electrode contact [min]")
    ax.set_title("Time to first reading vs sweat rate")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "cmp_first_reading_vs_sweat_rate.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, d in enumerate(ORDER):
        g, p = G[d], P[d]
        qq = np.array([num(r["Q_uL_min"]) for r in SR[d]]) / (p.dens / 100 * g["A_open"] * 1e-3)
        t90 = np.array([num(r["t90"]) for r in SR[d]])
        ax.loglog(qq, t90, "-o", color=COL[d], lw=1.2, ms=4.5, mec="white", mew=0.8, label=lab[d])
        i = int(np.argmin(abs(qq - 1.0)))
        end_label(ax, qq[i], t90[i], f"{t90[i]:.0f} min", dy=(10, -2, -12)[k])
    ax.set_xlabel("sweat rate per gland [nL/min]  (150 glands/cm2)")
    ax.set_ylabel("t90 after a sodium step [min]")
    ax.set_title("Response time (t90) vs sweat rate")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "cmp_t90_vs_sweat_rate.png")

    missed = {"missed: between grooves": ["between grooves"],
              "missed: centre, empty sector, rim": ["centre (under reservoir)", "gap sector (no grooves)",
                                                    "rim (outside channel field)"]}
    share = {d: {"captured (pore centre over a groove)": CAPT[d]["captured (centre in strip)"],
                 **{k: sum(CAPT[d][c] for c in v) for k, v in missed.items()}} for d in P}
    for d in P:
        share[d]["pore only touches a groove edge"] = 1 - sum(share[d].values())
    cats = ["captured (pore centre over a groove)", "pore only touches a groove edge", *missed]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.grid(axis="y", visible=False)
    for i, d in enumerate(rev):
        left = 0.0
        for j, c in enumerate(cats):
            v = 100 * share[d][c]
            ax.barh(i, max(v - 0.3, 0), left=left, height=0.5, color=SLOT[j], label=c if i == 0 else None)
            if v > 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        color="#ffffff" if j != 3 else "#0b0b0b", fontsize=8)
            left += v
    ax.set_yticks(range(3), [lab[d] for d in rev])
    ax.set_xlim(0, 100)
    ax.set_xlabel("sweat glands under the patch [%]")
    ax.set_title("Where the glands under the patch end up")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8, handlelength=1.0)
    save(fig, "cmp_gland_capture.png")

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, k, xl in ((axs[0], "tf_ok", "time to first reading [min]"), (axs[1], "t90_ok", "t90 after a sodium step [min]")):
        for j, d in enumerate(ORDER):
            x = np.sort(MC[d][k])
            y = np.arange(1, len(x) + 1) / len(MC[d]["t_first_min"])
            ax.semilogx(x, 100 * y, color=COL[d], lw=1.2, label=lab[d])
            m = float(np.median(x))
            ax.plot(m, 100 * np.interp(m, x, y), "o", ms=5, color=COL[d], mec="white", mew=1.0, zorder=5)
        ax.axvline(240, color=AXIS, lw=0.6)
        ax.text(255, 101, "4 h", color=INK2, fontsize=8, va="bottom")
        ax.set_xlabel(xl)
    axs[0].set_ylabel("simulated devices [%]")
    axs[0].set_title(f"Monte Carlo ({len(MC['v2']['t_first_min'])} simulated devices per design)")
    axs[1].legend(loc="lower right", fontsize=8)
    save(fig, "cmp_montecarlo.png")

    th = np.linspace(30, 110, 161)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, d in enumerate(ORDER):
        p = P[d]
        lo, mid, hi = (cap.groove_wicking(p, th, s) for s in (100.0, 80.0, 60.0))
        ax.fill_between(th, lo, hi, color=COL[d], alpha=0.1, lw=0)
        ax.plot(th, mid, color=COL[d], lw=1.2, label=lab[d])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvspan(40, 95, color=AXIS, alpha=0.18, lw=0)
    ax.text(41, ax.get_ylim()[1] * 0.9, "required: resin 40-95 deg", color=INK2, fontsize=8)
    ax.set_xlabel("contact angle of sweat on the printed resin [deg]")
    ax.set_ylabel("groove capillary pressure [Pa]")
    ax.set_title("Wicking margin: line = skin 80 deg, band = skin 60-100 deg")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "cmp_capillary_margin.png")


if __name__ == "__main__":
    main()
