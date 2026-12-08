import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.tri import Triangulation

import capillary as cap
import hydraulics as hyd
import sensor
from config import FIGURES, UL_MIN
from geometry import derived, groove_angles
from transport import tis_response

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                                                "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#9b2526", "#ec4647", "#f5b3b3", NEUTRAL, "#b6d5f8", "#338ced",
                                                "#0e3d7e"])
LIQ, RESIN, SKIN = "#cce3fd", "#e4e4e4", "#f3d5c6"
Q_COL = {0.05: C[0], 0.18: C[1], 0.7: C[2], 1.5: C[3]}
DENS_COL = {50: C[0], 150: C[1], 250: C[2]}
PIPES = [((-1.16, 0.67), (-6.34, -2.81)), ((0.67, -1.16), (-2.81, -6.34))]   # approx. from CAD bounding boxes
PARAM_LABEL = {
    "theta_r": ("resin contact angle", 1, "°"), "theta_s": ("skin contact angle", 1, "°"),
    "dens": ("gland density", 1, "/cm²"), "q_gland": ("per-gland rate", 1, "nL/min"),
    "mu": ("viscosity", 1e3, "mPa·s"), "gamma": ("surface tension", 1e3, "mN/m"),
    "a": ("channel radius", 1e3, "µm"), "h_res": ("reservoir depth", 1e3, "µm"),
    "D": ("Na⁺ diffusivity", 1e9, "×10⁻⁹ m²/s"), "skin_delta": ("skin intrusion", 1e3, "µm"),
    "open_factor": ("pore-capture margin", 1, "×"), "E_evap": ("vent evaporation", 1e3, "nL/min"),
}
OUT_LABEL = {"Q_uL_min": "captured\nflow", "t_first_min": "time to\nfirst contact", "t_full_min": "time to\nfull",
             "t90_min": "sensor\nt90", "R_unit_Pa_per_uLmin": "unit\nresistance", "Pcap_groove_Pa": "groove\ncapillary P",
             "Pburst_Pa": "exit burst\nbarrier", "Na_bias_pct": "evaporation\nNa⁺ bias"}
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def _setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5,
        "axes.titlesize": 9.5, "axes.labelsize": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 7.5, "legend.labelcolor": INK2, "savefig.dpi": 300,
        "figure.dpi": 100, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5, "mathtext.default": "regular",
    })


def _save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plain(ax, which="both"):
    for axis in ([ax.xaxis] if which == "x" else [ax.yaxis] if which == "y" else [ax.xaxis, ax.yaxis]):
        axis.set_major_formatter(PLAIN)
        axis.set_minor_formatter(NullFormatter())


def _lab(ax, x, y, s, dx=4, dy=0, ha="left", va="center", color=INK2, size=7.5, **kw):
    ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, color=color,
                **kw)


def _pa(v):
    return f"{v:,.0f} Pa" if v >= 100 else f"{v:.2g} Pa"


def _strip(u, r0, r1, hw):
    n = np.array([-u[1], u[0]])
    return np.array([r0 * u + hw * n, r1 * u + hw * n, r1 * u - hw * n, r0 * u - hw * n])


def _device_outline(ax, p, lw=0.7):
    ax.add_patch(patches.Circle((0, 0), p.R_dev, fc="none", ec=AXIS, lw=lw))
    ax.add_patch(patches.Circle((0, 0), p.R_res, fc="none", ec=AXIS, lw=lw))
    ax.set_aspect("equal")
    ax.set_xlim(-p.R_dev - 0.6, p.R_dev + 0.6)
    ax.set_ylim(-p.R_dev - 0.6, p.R_dev + 0.6)
    ax.grid(False)


# 01 ------------------------------------------------------------------------------------------------------------------
def fig_geometry(p, G):
    g, rows = G["g"], G["rows"]
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 0.82], width_ratios=[1.2, 1.0], hspace=0.3, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(patches.Circle((0, 0), p.R_dev, fc="#f7f7f7", ec=AXIS, lw=0.8))
    ax.add_patch(patches.Circle((0, 0), p.R_dev - p.fillet, fc="none", ec=AXIS, lw=0.5, ls=(0, (2, 2))))
    ax.add_patch(patches.Circle((0, 0), p.R_sup, fc="none", ec=INK2, lw=0.5, ls=(0, (1, 1.5))))
    for ang in groove_angles(p):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        ax.add_patch(patches.Polygon(_strip(u, p.R_res, p.r_tip + p.a, p.a), fc=C[2], ec="none"))
        ax.add_patch(patches.Polygon(_strip(u, p.r_tip, p.R_sup, p.a), fc="#84b9f3", ec="none"))
        ax.add_patch(patches.Polygon(_strip(u, p.R_sup, g["r_out"], p.a), fc=C[0], ec="none"))
    ax.add_patch(patches.Wedge((0, 0), p.R_conn + p.a, 180, 270, width=2 * p.a, fc=C[0], ec="none"))
    ax.add_patch(patches.Circle((0, 0), p.R_res, fc=LIQ, ec=C[0], lw=0.6))
    ax.add_patch(patches.Circle((0, 0), p.R_el, fc="#9dc8f7", ec=C[0], lw=0.6))
    for (x0, y0), (x1, y1) in PIPES:
        u = np.array([x1 - x0, y1 - y0])
        L = np.hypot(*u)
        ax.add_patch(patches.Polygon(_strip(u / L, 0, L, p.r_pipe) + [x0, y0], fc=C[1], ec="none", alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlim(-16, 16)
    ax.set_ylim(-16, 16)
    ax.grid(False)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    kw = dict(fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.annotate("groove 1 (270°)", (0, -12.9), (2.2, -15.0), va="center", **kw)
    ax.annotate("groove 40\n(180°)", (-12.9, 0), (-11.9, -2.4), va="center", **kw)
    ax.annotate("connector arc", (-9.1, -9.1), (-10.9, -5.8), va="center", **kw)
    ax.set_title("(a) Plan view (grooves face the skin)")
    handles = [patches.Patch(fc=C[0], label="groove / connector, open to skin"),
               patches.Patch(fc="#84b9f3", label="groove over support film (closed floor)"),
               patches.Patch(fc=C[2], label="inner channel, 35.5° rise to reservoir wall"),
               patches.Patch(fc=LIQ, ec=C[0], lw=0.6, label="reservoir Ø7.5 × 0.525 mm"),
               patches.Patch(fc="#9dc8f7", ec=C[0], lw=0.6, label="electrode recess Ø4.5 × 0.05 mm"),
               patches.Patch(fc=C[1], alpha=0.85, label="electrode pipes Ø1.05 (path approx.)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6.8,
              handlelength=1.4, columnspacing=1.0)

    ax2 = fig.add_subplot(gs[0, 1])
    names = ["grooves (×40)", "inner channels (×40)", "connector arc", "reservoir", "electrode recess"]
    vals = [r["V_total_uL"] for r in rows[:5]]
    cadv = [r["V_unit_CAD_uL"] * r["count"] for r in rows[:5]]
    y = np.arange(len(names))[::-1]
    ax2.barh(y, vals, height=0.62, color=C[0])
    ax2.plot(cadv, y, "|", color=INK, ms=11, mew=1.2, label="CAD (FCStd) value")
    for yi, v in zip(y, vals):
        _lab(ax2, v, yi, f"{v:.2f} µL", dx=5, color=INK)
    ax2.set_yticks(y, names)
    ax2.set_xlim(0, 31)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("volume [µL]")
    ax2.legend(loc="lower right", fontsize=7)
    ax2.set_title("(b) Sweat-path volumes")
    ax2.text(0.98, 0.665, f"channels {g['V_channels']:.1f} µL\nbefore electrode contact {g['V_dead']:.1f} µL\n"
                          f"total path {g['V_total']:.1f} µL\nskin-open area {g['A_open'] / 100:.2f} cm²",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, color=INK, linespacing=1.5)

    ax3 = fig.add_subplot(gs[1, :])
    _section(ax3, p, g)
    _save(fig, "fig01_device_geometry")


def _section(ax, p, g):
    t, f, a, phi = p.t_dev, p.fillet, p.a, np.radians(p.phi)
    ax.add_patch(patches.Rectangle((-0.3, -0.16), p.R_dev + 0.8, 0.16, fc=SKIN, ec="none"))
    arc = np.linspace(-np.pi / 2, 0, 20)
    body = np.vstack([[0, 0], [p.R_dev - f, 0], np.c_[p.R_dev - f + f * np.cos(arc), f + f * np.sin(arc)],
                      [p.R_dev, t], [0, t]])
    ax.add_patch(patches.Polygon(body, fc=RESIN, ec=AXIS, lw=0.6))
    void = dict(fc=LIQ, ec=C[0], lw=0.5)
    ax.add_patch(patches.Rectangle((0, t - p.h_res), p.R_res, p.h_res, **void))
    ax.add_patch(patches.Rectangle((0, t - p.h_res - p.h_el), p.R_el, p.h_el, **void))
    th = np.linspace(np.pi, np.pi / 2, 20)
    groove = np.vstack([np.c_[p.r_tip + a + a * np.cos(th), a * np.sin(th)], [g["r_out"], a], [g["r_out"], 0]])
    ax.add_patch(patches.Polygon(groove, **void))
    A0 = np.array([p.r_tip + a * np.sin(phi), a * np.cos(phi)])
    d, n = np.array([-np.cos(phi), np.sin(phi)]), np.array([np.sin(phi), np.cos(phi)])
    A1 = A0 + d * (g["s_wall"] + 0.06)
    ax.add_patch(patches.Polygon([A0 - a * n, A1 - a * n, A1 + a * n, A0 + a * n], **void))
    ax.add_patch(patches.Rectangle((p.r_tip, 0), p.R_sup - p.r_tip, p.t_sup, fc=INK2, ec="none"))
    ax.plot([0, p.R_res + 0.4], [t, t], color=INK, lw=1.0, ls=(0, (4, 2)))
    ax.plot([0, 0], [-0.2, t + 0.12], color=INK2, lw=0.6, ls=(0, (6, 2, 1, 2)))
    for r in (6.5, 9.0, 11.5):
        ax.annotate("", (r, 0.13), (r, -0.14), arrowprops=dict(arrowstyle="-|>", color=C[0], lw=0.9,
                                                                 mutation_scale=6))
    kw = dict(fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(1.9, 0.76, "reservoir", ha="center", va="center", fontsize=7.5, color=INK)
    ax.annotate("electrode recess (sensor)", (1.2, t - p.h_res - p.h_el / 2), (-0.2, -0.42), **kw)
    ax.annotate("inner channel Ø0.35 mm, 35.5°", A0 + d * 0.5 * g["s_wall"], (5.3, 0.82), **kw)
    ax.annotate("half-round groove r = 0.175 mm, sealed by skin", (10.0, a / 2), (9.4, 0.6), **kw)
    ax.annotate("support film 17 µm (closed floor, r < 4.85 mm)", (4.68, p.t_sup), (3.5, -0.42), **kw)
    ax.annotate("sensor lid (assumed), central Ø0.5 mm vent", (2.6, t), (4.3, 1.2), **kw)
    ax.text(15.3, -0.3, "skin (glands secrete upward)", ha="right", va="center", fontsize=7, color=INK2)
    ax.set_xlim(-0.4, p.R_dev + 0.5)
    ax.set_ylim(-0.5, 1.3)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_aspect(3.0)
    ax.grid(False)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title("(c) Section along a groove axis (z exaggerated ×3)")


# 02 ------------------------------------------------------------------------------------------------------------------
def fig_cross_section(H):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8), gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    levels = np.linspace(0, 2.2, 12)
    for ax, sec, title in [(axs[0, 0], H["half"], "(a) Groove: half-disc, skin at y = 0"),
                           (axs[0, 1], H["circ"], "(b) Inner channel: circle")]:
        tri = Triangulation(sec["xy"][0], sec["xy"][1])
        cs = ax.tricontourf(tri, sec["u"], levels=levels, cmap=SEQ)
        ax.tricontour(tri, sec["u"], levels=levels[1:-1:2], colors="white", linewidths=0.4)
        if sec["kind"] == "half":
            ax.plot([-1, 1], [0, 0], color="#d98c6a", lw=2.2, solid_capstyle="butt")
            _lab(ax, 0, 0, "skin (no-slip)", dy=-6, ha="center", va="top")
            txt = f"K = {sec['K']:.6f} a⁴ (series {hyd.k_half_series():.6f})\nfRe = {sec['fRe']:.3f} " \
                  f"(Shah & London 15.767)\nTaylor κ = {sec['kappa']:.5f}"
            ax.text(-1.05, -0.38, txt, fontsize=7, color=INK, va="top")
        else:
            txt = f"K = {sec['K']:.6f} a⁴ (π/8 = {np.pi / 8:.6f})\nfRe = {sec['fRe']:.3f}\nTaylor κ = " \
                  f"{sec['kappa']:.5f} (1/48 = {1 / 48:.5f})"
            ax.text(0.0, -0.02, txt, transform=ax.transAxes, fontsize=7, color=INK, va="top")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title)
    cb = fig.colorbar(cs, ax=axs[0, :], shrink=0.85, pad=0.02)
    cb.set_label("u / ū  (Poisson −Δw = 1, no-slip walls)", color=INK2)
    cb.outline.set_visible(False)
    ax = axs[1, 0]
    for i, kind in enumerate(("circle", "half")):
        rs = [r for r in H["conv"] if r["section"] == kind]
        ax.loglog([r["ndof"] for r in rs], [abs(r["rel_err_K"]) for r in rs], "-o", color=C[i],
                  label={"circle": "circle vs π/8", "half": "half-disc vs exact series"}[kind])
    ax.set_xlabel("P2 degrees of freedom")
    ax.set_ylabel("|relative error of K|")
    ax.legend(loc="lower left")
    ax.set_title("(c) Mesh convergence (isoparametric P2)")
    ax = axs[1, 1]
    d = np.array([r["delta_um"] for r in H["intr"]])
    ax.plot(d, [r["R_over_R0"] for r in H["intr"]], "-o", ms=3.5, color=C[0], label="hydraulic resistance R/R₀")
    ax.plot(d, [r["V_over_V0"] for r in H["intr"]], "-o", ms=3.5, color=C[1], label="section area A/A₀")
    i25 = int(np.argmin(np.abs(d - 25)))
    _lab(ax, d[i25], H["intr"][i25]["R_over_R0"], f"+{100 * (H['intr'][i25]['R_over_R0'] - 1):.0f} % at 25 µm",
         dx=8, dy=-6, va="top")
    ax.set_xlabel("skin bulge into groove δ [µm]")
    ax.set_ylabel("ratio to flat skin")
    ax.legend(loc="upper left")
    ax.set_title("(d) Skin intrusion (circular bulge)")
    _save(fig, "fig02_cross_section_flow")


# 03 ------------------------------------------------------------------------------------------------------------------
def fig_network(p, H):
    net = H["nets"]["max (5 nL/min, 250/cm2)"]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    segs, vals = [], []
    for k, ang in enumerate(groove_angles(p)):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        pts = net["r_nodes"][:, None] * u
        segs += list(np.stack([pts[:-1], pts[1:]], axis=1))
        vals += list(0.5 * (net["P_groove"][k, :-1] + net["P_groove"][k, 1:]))
    P_arc = np.concatenate([[net["P_groove"][0, -1]], net["P_conn"], [net["P_groove"][-1, -1]]])
    th = np.radians(np.linspace(270, 180, len(P_arc)))
    pts = np.c_[p.R_conn * np.cos(th), p.R_conn * np.sin(th)]
    segs += list(np.stack([pts[:-1], pts[1:]], axis=1))
    vals += list(0.5 * (P_arc[:-1] + P_arc[1:]))
    lc = LineCollection(segs, cmap=SEQ, norm=Normalize(0, net["P_max"]), linewidths=2.2, capstyle="butt")
    lc.set_array(np.array(vals))
    ax.add_collection(lc)
    _device_outline(ax, p)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    cb = fig.colorbar(lc, ax=ax, orientation="horizontal", shrink=0.8, pad=0.12)
    cb.set_label("pressure above reservoir [Pa]", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"(a) Pressure field at {net['Q_total'] / UL_MIN:.2f} µL/min (max case)")
    xm = p.R_conn * np.cos(np.radians(225))
    ax.annotate(f"max {net['P_max']:.3f} Pa\nat connector\nmidpoint", (xm, xm), (-5.6, -6.0), ha="center",
                va="center", fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))

    ax = fig.add_subplot(gs[0, 1])
    k = p.n_ch // 2
    Qu = net["q_inner"][k]
    r = net["r_nodes"]
    ax.plot(r, net["P_groove"][k], "o", ms=3, color=C[0], label="nodal network (groove 21)")
    rr = np.linspace(r[0], r[-1], 300)
    ax.plot(rr, _groove_profile(p, Qu, H["half"]["K"], rr), color=INK, lw=1.0, label="analytic, uniform inflow")
    ax.axvline(p.R_sup, color=INK2, lw=0.6, ls=":")
    _lab(ax, p.R_sup, net["P_groove"][k].max(), "support-film edge", dx=3, va="top", size=6.8)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("pressure [Pa]")
    ax.legend(loc="lower right")
    ax.set_title("(b) Along one groove")

    ax = fig.add_subplot(gs[1, 1])
    q = net["q_inner"] / np.median(net["q_inner"])
    idx = np.arange(1, p.n_ch + 1)
    ax.vlines(idx, 1, q, color=C[0], lw=1.2)
    ax.plot(idx, q, "o", ms=3, color=C[0])
    ax.set_xlabel("inner channel #")
    ax.set_ylabel("flow / typical channel")
    _lab(ax, 1, q[0], f"channels 1 & 40 also drain\nthe connector (+{100 * (q[0] - 1):.0f} %)", dx=8, dy=-4,
         va="top")
    ax.set_title("(c) Flow split (same at any Q)")
    _save(fig, "fig03_network")


def _groove_profile(p, Qu, K, r):
    g = derived(p)
    R = hyd.resistances(p, K)
    r0 = g["r_out"] - g["L_groove"]
    Lo = g["r_out"] - p.R_sup
    P = R["R_inner"] * Qu + R["Rp_half"] * Qu * (np.minimum(r, p.R_sup) - r0) * 1e-3
    s = np.clip(r - p.R_sup, 0, None)
    return P + R["Rp_half"] * Qu * (s - s**2 / (2 * Lo)) * 1e-3


# 04 ------------------------------------------------------------------------------------------------------------------
def fig_capillary(p, H, Cp, F):
    a = p.a * 1e-3
    fig = plt.figure(figsize=(7.2, 6.4))
    top = fig.add_gridspec(1, 2, left=0.08, right=0.98, top=0.95, bottom=0.6, wspace=0.42)
    ax = fig.add_subplot(top[0, 0])
    TR, TS, Pm = Cp["TR"], Cp["TS"], Cp["Pmap"]
    lim = np.abs(Pm).max()
    im = ax.pcolormesh(TR, TS, Pm, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), shading="auto", rasterized=True)
    cs = ax.contour(TR, TS, Pm, levels=[200, 400, 600, 800], colors=INK2, linewidths=0.5)
    ax.clabel(cs, fmt="%d", fontsize=6.5)
    ax.contour(TR, TS, Pm, levels=[0], colors=INK, linewidths=1.2)
    ax.text(99, 109, "Pc < 0:\nno wicking", ha="right", va="top", fontsize=6.8, color=INK)
    ax.add_patch(patches.Rectangle((30, 60), 60, 40, fc="none", ec=INK, lw=0.8, ls=(0, (3, 2))))
    ax.plot(p.theta_r, p.theta_s, "o", color=INK, mec="white", mew=1.2, ms=6)
    _lab(ax, p.theta_r, p.theta_s, "baseline", dx=6, dy=4, color=INK)
    ax.set_xlabel("resin contact angle θr [°]")
    ax.set_ylabel("skin contact angle θs [°]")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03)
    cb.ax.set_title("Pa", fontsize=7.5, color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("(a) Groove capillary pressure (box: swept)")

    ax = fig.add_subplot(top[0, 1])
    th = np.linspace(20, 100, 161)
    ax.fill_between(th, cap.p_groove(p.gamma, a, th, 100), cap.p_groove(p.gamma, a, th, 60), color=C[0],
                    alpha=0.15, lw=0)
    series = [(cap.p_groove(p.gamma, a, th, p.theta_s), "groove (θs 80°; band 60–100°)"),
              (cap.p_circle(p.gamma, a, th), "inner channel"),
              (cap.p_gap(p.gamma, p.h_res * 1e-3, th, th), "reservoir gap (lid = resin)"),
              (cap.p_burst(p.gamma, a, th, 90 - p.phi), "burst barrier at channel exit")]
    for i, (y, lab) in enumerate(series):
        ax.plot(th, y, color=C[i], label=lab, ls="-" if i < 3 else (0, (4, 2)))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(p.phi, color=INK2, lw=0.6, ls=":")
    _lab(ax, p.phi, -660, "exit does not\npin below\nθr = 35.5°", dx=-3, ha="right", va="bottom", size=6.5)
    ax.set_xlim(20, 100)
    ax.set_ylim(-700, 1500)
    ax.set_xlabel("resin contact angle θr [°]")
    ax.set_ylabel("pressure [Pa]  (>0 drives filling)")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("(b) Drive and stop pressures")

    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.37, right=0.9, top=0.47, bottom=0.07)[0, 0])
    e, nets = Cp["elements"], H["nets"]
    bp = {r["source"]: r["P_Pa"] for r in F["bp"]}
    items = [
        ("viscous drop, network at 0.18 µL/min", nets["baseline"]["P_max"], 1),
        ("viscous drop, network at 1.5 µL/min", nets["max (5 nL/min, 250/cm2)"]["P_max"], 1),
        ("hydrostatic head, device held vertical", bp["hydrostatic, device vertical (r_out)"], 1),
        ("reservoir-gap capillary pull (60°/60°)", e["reservoir gap"], 0),
        ("burst barrier, inner-channel exit (top edge)", e["burst top edge (beta=90-phi)"], 1),
        ("groove capillary pull (60°/80°)", e["groove"], 0),
        ("gland secretion stall pressure (Choi 2017)", p.P_s, 0),
        ("trapped air, unvented device at 10 % compression", bp["sealed reservoir, 10% air compression"], 1),
    ]
    items.sort(key=lambda x: x[1])
    y = np.arange(len(items))
    ax.barh(y, [v for _, v, _ in items], color=[C[c] for _, _, c in items], height=0.62)
    for yi, (_, v, _) in zip(y, items):
        _lab(ax, v, yi, _pa(v), dx=4, color=INK)
    ax.set_yticks(y, [n for n, _, _ in items])
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 6e4)
    ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000, 10000])
    _plain(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("pressure [Pa] (log)")
    ax.legend(handles=[patches.Patch(fc=C[0], label="drives filling"), patches.Patch(fc=C[1], label="opposes filling")],
              loc="lower right")
    ax.set_title("(c) Pressure budget: viscous losses are negligible")
    _save(fig, "fig04_capillary")


# 05 ------------------------------------------------------------------------------------------------------------------
def fig_washburn(p, Cp):
    g = derived(p)
    a = p.a * 1e-3
    KA = Cp["KA"][0]
    L = g["L_groove"]
    t = np.logspace(-6, 5, 600)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
    ax = axs[0]
    for i, (tr_, ts_) in enumerate([(30, 60), (60, 80), (80, 100)]):
        Pc = cap.p_groove(p.gamma, a, tr_, ts_)
        x = cap.washburn_x(t, Pc, KA, p.mu) * 1e3
        m = x <= L
        ax.loglog(t[m], x[m], color=C[i], label=f"capillary, θr {tr_}° / θs {ts_}° (Pc {Pc:.0f} Pa)")
    xo = Cp["x_ode"] * 1e3
    m = xo <= L
    ax.plot(Cp["t"][m][::10], xo[m][::10], "o", mfc="none", mec=INK, ms=3.5, mew=0.7,
            label="ODE incl. inertia + entrance (60°/80°)")
    for Qu, ls, lab, xl, ha, dx in [(Cp["Qu"][0], (0, (4, 2)), "0.18 µL/min", 1e-2, "left", 5),
                                    (Cp["Qu"][1], ":", "1.5 µL/min", 0.4, "right", -5)]:
        x = Qu * t / (g["A_half"] * 1e-6) * 1e3
        m = x <= L
        ax.loglog(t[m], x[m], color=INK2, lw=1.1, ls=ls)
        j = np.argmin(np.abs(x - xl))
        _lab(ax, t[j], x[j], f"gland-fed\nfront,\n{lab}", dx=dx, ha=ha, size=6.8)
    ax.axhline(L, color=INK2, lw=0.6)
    _lab(ax, 2e-6, L, f"groove full ({L:.1f} mm)", dx=0, dy=3, va="bottom", size=6.8)
    ax.set_xlim(1e-6, 1e5)
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("front position [mm]")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=6.8)
    ax.set_title("(a) Capillary wicking vs gland supply")
    ax = axs[1]
    rows = [r for r in Cp["wash"] if r["theta_resin"] == 60 and r["theta_skin"] == 80]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.17, [r["t_washburn_s"] for r in rows], height=0.32, color=C[0], label="capillary-limited")
    ax.barh(y - 0.17, [r["t_gland_fed_baseline_s"] for r in rows], height=0.32, color=C[1],
            label="supply-limited, 0.18 µL/min")
    for yi, r in zip(y, rows):
        _lab(ax, r["t_washburn_s"], yi + 0.17, f"{r['t_washburn_s']:.2g} s", size=6.8, color=INK)
        _lab(ax, r["t_gland_fed_baseline_s"], yi - 0.17, f"{r['t_gland_fed_baseline_s'] / 60:.0f} min", size=6.8,
             color=INK)
    ax.set_yticks(y, [r["element"] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time to fill one element [s]")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=6.8)
    ax.set_title("(b) Element fill times (60°/80°)")
    _save(fig, "fig05_washburn")


# 06 ------------------------------------------------------------------------------------------------------------------
def fig_fill_transient(p, F):
    g = derived(p)
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.5, wspace=0.32)
    ax, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for i, q in enumerate(sorted(F["trans"])):
        tr_, tq = F["trans"][q]
        th = tr_["t_min"] / 60
        ax.plot(th, np.minimum(tr_["V_in"], g["V_total"]), color=C[i],
                label=f"{q:g} nL/min/gland (Q = {float(tq['Q_uL_min']):.3f} µL/min)")
        m = tr_["f_reservoir"] > 0
        ax2.plot(th[m], tr_["r_front"][m], color=C[i])
    for V, lab, x, ha in [(g["V_channels"], "channels full", 14.6, "right"),
                          (g["V_dead"], "electrode contact", 4.6, "left"),
                          (g["V_total"], "reservoir full", 14.6, "right")]:
        ax.axhline(V, color=INK2, lw=0.6, ls=":")
        _lab(ax, x, V, f"{lab} {V:.1f} µL", dx=0, dy=2, ha=ha, va="bottom", size=6.8)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 50)
    ax.set_xlabel("time since sweating onset [h]")
    ax.set_ylabel("collected volume [µL]")
    ax.legend(loc="lower right", fontsize=6.6)
    ax.set_title("(a) Supply-limited filling, 150 glands/cm²")
    ax2.axhline(p.R_el, color=INK2, lw=0.6, ls=":")
    _lab(ax2, 5.0, p.R_el, "electrode recess edge", dx=0, dy=-2, va="top", size=6.8)
    ax2.set_xlim(0, 15)
    ax2.set_ylim(0, p.R_res + 0.2)
    ax2.set_xlabel("time since sweating onset [h]")
    ax2.set_ylabel("reservoir meniscus radius [mm]")
    ax2.set_title("(b) Inward fill front in the reservoir")

    ax = fig.add_subplot(gs[1, :])
    labels, yy = [], 0
    for dens in (50, 150, 250):
        s = F["st"][dens]
        det = F["deterministic"][dens]
        for model in ("backfill", "nobackfill"):
            v = s[f"t_first_{model}_min"]
            v = v[np.isfinite(v)] / 60
            p5, p50, p95 = np.percentile(v, [5, 50, 95])
            ax.plot([p5, p95], [yy, yy], color=DENS_COL[dens], lw=2.2, solid_capstyle="round")
            ax.plot(p50, yy, "o", color=DENS_COL[dens] if model == "backfill" else "white", mec=DENS_COL[dens],
                    mew=1.4, ms=7)
            ax.plot(det / 60, yy, "|", color=INK, ms=10, mew=1.2)
            labels.append(f"{dens} glands/cm², {'pooled' if model == 'backfill' else 'independent'}")
            yy -= 1
        yy -= 0.5
    ax.set_yticks([0, -1, -2.5, -3.5, -5, -6], labels)
    ax.grid(axis="y", visible=False)
    ax.set_xscale("log")
    ax.set_xticks([1.5, 2, 3, 4, 6, 8, 10, 15])
    _plain(ax, "x")
    ax.set_xlabel("time to first electrode contact [h] (log)")
    ax.legend(handles=[Line2D([], [], color=INK2, lw=2.2, label="5–95 % of 4000 random gland layouts"),
                       Line2D([], [], marker="o", color=INK2, ls="", ms=6, label="median, pooled"),
                       Line2D([], [], marker="o", mfc="white", mec=INK2, ls="", ms=6, label="median, independent"),
                       Line2D([], [], marker="|", color=INK, ls="", ms=9, mew=1.2, label="uniform-supply value")],
              loc="lower right", fontsize=6.8)
    ax.set_title("(c) Stochastic glands: Poisson counts per groove, gamma rates (CV 0.5), 1 nL/min/gland mean")
    _save(fig, "fig06_fill_transient")


# 07 ------------------------------------------------------------------------------------------------------------------
def fig_fill_map(p, F):
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.5, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    T = F["fm"]["t_first_min"] / 60
    im = ax.pcolormesh(F["qq"], F["dd"], T, cmap=SEQ, norm=LogNorm(0.3, 120), shading="auto", rasterized=True)
    cs = ax.contour(F["qq"], F["dd"], T, levels=[0.5, 1, 2, 4, 8, 24, 72], colors=[INK2] * 3 + ["white"] * 4,
                    linewidths=0.6)
    ax.clabel(cs, fmt=lambda v: f"{v:g} h", fontsize=6.8)
    ax.plot(p.q_gland, p.dens, "o", color=INK, mec="white", mew=1.2, ms=6)
    _lab(ax, p.q_gland, p.dens, f"baseline {float(np.asarray(F['ft']['t_first_min'])) / 60:.1f} h", dx=7, dy=5,
         color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    _plain(ax, "x")
    ax.set_xlabel("per-gland sweat rate [nL/min]")
    ax.set_ylabel("active gland density [/cm²]")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0.5, 1, 2, 4, 8, 24, 72])
    cb.ax.yaxis.set_major_formatter(PLAIN)
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    cb.set_label("time to first electrode contact [h]", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("(a) Time to first sample (no evaporation; uniform supply)")
    ax, ax2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    Q = F["Qs"] / UL_MIN
    for i, (lab, out) in enumerate(F["ev_curves"].items()):
        lab = lab.replace("D0.5", "Ø0.5")
        ax.loglog(Q, out["t_first_min"] / 60, color=C[i], label=lab)
        if i > 0:
            ax2.loglog(Q, 100 * out["Na_bias"], color=C[i], label=lab)
    ax.set_xlabel("captured sweat flow Q [µL/min]")
    ax.set_ylabel("time to first contact [h]")
    ax.set_ylim(0.2, 300)
    _plain(ax)
    ax.legend(loc="lower left", fontsize=6.6)
    ax.set_title("(b) Evaporation stalls slow sweaters")
    res = sensor.resolution(p.sigma_E, p.T_C) * 100
    ax2.axhline(res, color=INK2, lw=0.6, ls=":")
    _lab(ax2, 0.0075, res, "sensor 3σ resolution", dx=0, dy=-2, va="top", size=6.6)
    ax2.set_ylim(0.1, 300)
    _plain(ax2)
    ax2.set_xlabel("captured sweat flow Q [µL/min]")
    ax2.set_ylabel("Na⁺ concentration bias [%]")
    ax2.legend(loc="lower left", fontsize=6.6, bbox_to_anchor=(0, 0.12))
    ax2.set_title("(c) Evaporative enrichment E/(Q−E)")
    _save(fig, "fig07_fill_map")


# 08 ------------------------------------------------------------------------------------------------------------------
def fig_gland_capture(p, F):
    g = derived(p)
    gx, gy, member, member_out = F["glands"]
    fig = plt.figure(figsize=(7.2, 4.9))
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.06, right=0.46, top=0.93, bottom=0.2)[0, 0])
    for ang in groove_angles(p):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        ax.add_patch(patches.Polygon(_strip(u, p.R_sup, g["r_out"], p.a), fc="#e3eefc", ec="none"))
    ax.add_patch(patches.Wedge((0, 0), p.R_conn + p.a, 180, 270, width=2 * p.a, fc="#e3eefc", ec="none"))
    cap_ = member >= 0
    part = (~cap_) & (member_out >= 0)
    miss = ~(cap_ | part)
    ax.scatter(gx[miss], gy[miss], s=1.8, color="#b5b5b5", lw=0, label="not captured")
    ax.scatter(gx[part], gy[part], s=4, color=C[1], lw=0, label="pore straddles strip edge")
    ax.scatter(gx[cap_], gy[cap_], s=4, color=C[0], lw=0, label="captured (pore centre in open strip)")
    _device_outline(ax, p)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=6.8, markerscale=3)
    ax.set_title(f"(a) One random layout, {p.dens:g} glands/cm²")
    right = fig.add_gridspec(2, 1, left=0.72, right=0.98, top=0.93, bottom=0.1, hspace=0.6)
    ax = fig.add_subplot(right[0, 0])
    rows = [r for r in F["capture"] if not r["category"].startswith("analytic")]
    an = next(r for r in F["capture"] if r["category"].startswith("analytic"))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [100 * r["fraction"] for r in rows], color=[C[0], C[1]] + ["#9e9e9e"] * (len(rows) - 2), height=0.62)
    for yi, r in zip(y, rows):
        _lab(ax, 100 * r["fraction"], yi, f"{100 * r['fraction']:.1f} %", size=6.8, color=INK,
             bbox=dict(fc="white", ec="none", pad=0.4))
    ax.axvline(100 * an["fraction"], color=INK, lw=0.7, ls=":", zorder=1)
    _lab(ax, 100 * an["fraction"], y[1], f"open-area\nfraction {100 * an['fraction']:.1f} %", dx=3, size=6.5)
    ax.set_yticks(y, [r["category"] for r in rows], fontsize=7)
    ax.set_xlim(0, 60)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of glands under the device [%]")
    ax.set_title("(b) Where the glands sit")
    ax = fig.add_subplot(right[1, 0])
    for dens in (50, 150, 250):
        c = F["st"][dens]["counts_per_groove"]
        k = np.arange(0, 21)
        pk = np.array([(c == kk).mean() for kk in k])
        ax.step(k, pk, where="mid", color=DENS_COL[dens], label=f"{dens} /cm²: P(empty) {100 * pk[0]:.1f} %")
    ax.set_xlabel("glands feeding one groove")
    ax.set_ylabel("probability")
    ax.set_ylim(0, 0.48)
    ax.legend(loc="upper right", fontsize=6.4)
    ax.set_title("(c) Glands per groove (Poisson)")
    _save(fig, "fig08_gland_capture")


# 09 ------------------------------------------------------------------------------------------------------------------
def fig_reservoir(p, T):
    res, snaps = T["res_geom"], T["snaps"]
    r, z = res.rf * 1e3, res.zf * 1e3
    ages = [t / 60 - c for _, t, c, _ in snaps]
    vmax = max(np.max(a_[res.fluid & act[:, None]]) for a_, (_, _, _, act) in zip(ages, snaps))
    fig, axs = plt.subplots(len(snaps), 1, figsize=(7.2, 1.45 * len(snaps) + 0.6), sharex=True,
                            gridspec_kw={"hspace": 0.6})
    for ax, age, (tag, t, c, act) in zip(axs, ages, snaps):
        live = res.fluid & act[:, None]
        m = ax.pcolormesh(r, z, np.ma.array(age, mask=~live).T, cmap=SEQ, vmin=0, vmax=vmax, shading="flat",
                          rasterized=True)
        ax.fill_between([p.R_el, p.R_res], z[0], res.z_floor * 1e3, color=RESIN, lw=0)
        ok = np.concatenate([act, [act[-1]]])
        ps = np.where(ok[:, None], res.psi("vent" if isinstance(tag, str) else "fill"), np.nan)
        ax.contour(r, z, ps.T, levels=np.linspace(0.1, 0.9, 5), colors="white", linewidths=0.5)
        ax.plot([0, p.R_el], [z[0], z[0]], color=C[1], lw=3, solid_capstyle="butt")
        if isinstance(tag, str):
            title = "(d) Vent overflow, one residence time later"
        elif tag == 0.0:
            title = "(c) Reservoir just full"
        elif tag >= 2.9:
            title = "(a) Fill front at r = 3 mm"
        else:
            title = "(b) First electrode contact"
        ax.set_title(f"{title}   t = {t / 60:.0f} min;  age {age[live].min():.0f}–{age[live].max():.0f} min",
                     fontsize=8.5)
        ax.set_ylim(z[0], z[-1])
        ax.set_xlim(0, p.R_res)
        ax.grid(False)
        ax.set_ylabel("z [mm]")
        if not act.all():
            front = r[np.argmax(act)]
            ax.text(front / 2, (z[0] + z[-1]) / 2 + 0.1, "air", ha="center", va="center", fontsize=7, color=INK2)
    axs[-1].set_xlabel("r [mm]  (axis at r = 0; inner-channel inlets on the wall at r = 3.75 mm)")
    axs[0].text(0.05, z[0] + 0.03, "electrode (recess floor)", ha="left", va="bottom", fontsize=6.8, color=INK)
    cb = fig.colorbar(m, ax=axs, shrink=0.6, pad=0.015)
    cb.set_label("fluid age since secretion [min]", color=INK2)
    cb.outline.set_visible(False)
    _save(fig, "fig09_reservoir_2d")


# 10 ------------------------------------------------------------------------------------------------------------------
def fig_step_response(p, T):
    g = derived(p)
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    rows = [r for r in T["rows"] if r["reservoir_model"] == "2d" and r["outlet"] == "vent"]
    for q, col in Q_COL.items():
        cv = T["curves"][(q, "2d", "vent")]
        ax.plot(cv["t"] / 3600, cv["s"], color=col, label=f"{q:g} µL/min")
        rq = next(r for r in rows if abs(r["Q_uL_min"] - q) < 1e-9)
        ax.plot(rq["t90"] / 60, 0.9, "o", color=col, mec="white", mew=1)
        _lab(ax, rq["t90"] / 60, 0.9, f"t90 {rq['t90'] / 60:.1f} h", dx=4, dy=-7, size=6.8)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 200)
    _plain(ax, "x")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time after a step in gland [Na⁺] [h] (log)")
    ax.set_ylabel("fraction of step seen by sensor")
    ax.legend(loc="upper left", title="captured flow", title_fontsize=7, fontsize=7)
    ax.set_title("(a) Sensor step response (2D reservoir, vent overflow)")
    ax = fig.add_subplot(gs[1, 0])
    Q = np.array([r["Q_uL_min"] for r in rows])
    for i, k in enumerate(("t10", "t50", "t90")):
        ax.loglog(Q, [r[k] / 60 for r in rows], "-o", ms=3.5, color=C[i], label=k)
    ax.loglog(Q, g["V_total"] / Q / 60, color=INK2, lw=1.0, ls=(0, (4, 2)), label="V_total / Q")
    _plain(ax)
    ax.set_xlabel("captured sweat flow Q [µL/min]")
    ax.set_ylabel("lag [h]")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("(b) Lag scales as V/Q")
    ax = fig.add_subplot(gs[1, 1])
    base = next(r for r in rows if abs(r["Q_uL_min"] - 0.18) < 1e-9)
    for i, (key, lab) in enumerate([((0.18, "2d", "vent"), "2D reservoir, central vent"),
                                    ((0.18, "1d", "vent"), "1D Taylor-averaged reservoir"),
                                    ((0.18, "2d", "ring"), "2D, outlet at pipe openings")]):
        cv = T["curves"][key]
        ax.plot(cv["t"] / cv["tau"], cv["s"], color=C[i], label=lab, ls="-" if i != 1 else (0, (4, 2)))
    cv = T["curves"][(0.18, "2d", "vent")]
    ax.plot(cv["t"] / cv["tau"], tis_response(cv["t"], base["t_mean"] * 60, base["N_tanks"]), color=INK, lw=1.0,
            ls=":", label=f"tanks-in-series N = {base['N_tanks']:.1f}")
    ax.set_xlim(0, 4)
    ax.set_xlabel("t / τ  (τ = V_total/Q)")
    ax.set_ylabel("fraction of step")
    ax.legend(loc="lower right", fontsize=6.6)
    ax.set_title("(c) Model cross-check at 0.18 µL/min")
    _save(fig, "fig10_step_response")


# 11 ------------------------------------------------------------------------------------------------------------------
def fig_memory(p, T):
    M = T["mem"]
    rows = M["rows"]
    t = np.array([r["t_min"] for r in rows]) / 60
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    tt = np.linspace(0, M["t_stop"], 2000)
    q_of = lambda x: [q for t0, q in M["phases"] if x >= t0][-1]
    na = [float(np.clip(20 + 15 * q_of(x), 10, 100)) for x in tt]
    for i, (t0, q) in enumerate(M["phases"]):
        t1 = M["phases"][i + 1][0] if i + 1 < len(M["phases"]) else M["t_stop"]
        if i % 2:
            ax.axvspan(t0 / 60, t1 / 60, color="#f4f4f4", lw=0)
        ax.text((t0 + t1) / 120, 98, f"{q:g} nL/min/gland", ha="center", va="top", fontsize=7, color=INK2)
    ax.plot(tt / 60, na, color=INK2, lw=1.2, ls=(0, (4, 2)), label="gland [Na⁺] (assumed 20 + 15·q)")
    ax.plot(t, [r["Na_sensor_vent_mM"] for r in rows], color=C[0], label="sensor, overflow vent (flow-through)")
    ax.plot(t, [r["Na_sensor_airvent_mM"] for r in rows], color=C[1],
            label="sensor, air-only vent (flow stops when full)")
    for x, lab in [(M["t_channels"], "channels full"), (M["t_first"], "first contact"), (M["t_full"], "full")]:
        ax.axvline(x / 60, color=AXIS, lw=0.8, ls=":")
        ax.text(x / 60, 3, f" {lab}", rotation=90, fontsize=6.8, color=INK2, va="bottom", ha="right")
    ax.set_xlim(0, M["t_stop"] / 60)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time since sweating onset [h]")
    ax.set_ylabel("[Na⁺] [mM]")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("Memory effect: the reading lags and averages gland [Na⁺] changes (150 glands/cm²)")
    _save(fig, "fig11_memory")


# 12 ------------------------------------------------------------------------------------------------------------------
def fig_sensor(p, S, T):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.55})
    ax = axs[0]
    c = S["c"]
    ax.semilogx(c, S["E_ideal"], color=INK2, lw=1.1, ls=(0, (4, 2)), label="ideal, concentration")
    ax.semilogx(c, S["E_act"], color=C[0], label="Davies activity")
    ax.set_xticks([10, 20, 50, 100])
    _plain(ax, "x")
    ax.set_xlabel("[Na⁺] [mM]")
    ax.set_ylabel("E − E⁰ [mV]")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.text(0.97, 0.03, f"slopes at {p.T_C:g} °C:\nNernst {sensor.slope_mV(p.T_C):.2f} mV/dec\n"
                        f"Davies {S['slopes']['activity (Davies)']:.2f} mV/dec", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=6.4, color=INK)
    ax.set_title("(a) Nernstian response")
    ax = axs[1]
    for i, lk in enumerate((-3.0, -2.5, -2.0, -1.0)):
        ax.loglog(c, 100 * sensor.interference_error(c, p.c_K, p.T_C, lk) / c, color=C[i], label=f"log K = {lk:g}")
    res = 100 * sensor.resolution(p.sigma_E, p.T_C)
    ax.axhline(res, color=INK2, lw=0.6, ls=":")
    _lab(ax, c[0], res, "3σ resolution", dx=2, dy=-2, va="top", size=6.4)
    ax.set_xticks([10, 20, 50, 100])
    _plain(ax)
    ax.set_ylim(3e-3, 40)
    ax.set_xlabel("[Na⁺] [mM]")
    ax.set_ylabel("over-read from K⁺ [%]")
    ax.legend(loc="upper right", fontsize=6.2, title=f"K⁺ {p.c_K:g} mM", title_fontsize=6.4, ncol=2,
              columnspacing=0.8, handlelength=1.2)
    ax.set_title("(b) K⁺ interference")
    ax = axs[2]
    dc = 50 * sensor.resolution(p.sigma_E, p.T_C)
    for q, col in Q_COL.items():
        cv = T["curves"][(q, "2d", "vent")]
        with np.errstate(divide="ignore"):
            y = np.where(cv["s"] > 0, dc / cv["s"], np.inf)
        ax.loglog(cv["t"] / 3600, y, color=col, label=f"{q:g} µL/min")
    ax.axhline(dc, color=INK2, lw=0.6, ls=":")
    _lab(ax, 0.06, dc, f"floor {dc:.2f} mM", dx=0, dy=-3, va="top", size=6.4)
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.5, 100)
    ax.set_xticks([0.1, 1, 10, 100])
    _plain(ax)
    ax.set_xlabel("time after the change [h]")
    ax.set_ylabel("smallest detectable step [mM]")
    ax.legend(loc="upper right", fontsize=6.2)
    ax.set_title("(c) Resolution vs mixing lag")
    _save(fig, "fig12_sensor")


# 13 ------------------------------------------------------------------------------------------------------------------
def _plabel(name, lo, hi):
    t, s, u = PARAM_LABEL[name]
    return f"{t}  {lo * s:.3g}–{hi * s:.3g} {u}"


def fig_tornado(Sn):
    outs = [("t_first_min", "time to first electrode contact", "min", True),
            ("t90_min", "sensor t90", "min", True),
            ("Pcap_groove_Pa", "groove capillary pressure", "Pa", False),
            ("R_unit_Pa_per_uLmin", "unit hydraulic resistance", "Pa per µL/min", False)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw={"hspace": 0.55, "wspace": 1.15})
    fig.subplots_adjust(top=0.9)
    for ax, (o, lab, unit, logx), letter in zip(axs.ravel(), outs, "abcd"):
        rows = [r for r in Sn["torn"] if r["output"] == o]
        base = rows[0]["base"]
        sw = [(abs(r["at_high"] - r["at_low"]), r) for r in rows if np.isfinite(r["at_low"]) and
              np.isfinite(r["at_high"]) and abs(r["at_high"] - r["at_low"]) > 1e-6 * abs(base)]
        sw = sorted(sw, key=lambda x: x[0])[-7:]
        for yi, (_, r) in enumerate(sw):
            for v, col in [(r["at_low"], C[0]), (r["at_high"], C[1])]:
                ax.barh(yi, abs(v - base), left=min(v, base), color=col, height=0.6)
        ax.axvline(base, color=INK, lw=0.8)
        ax.set_yticks(range(len(sw)), [_plabel(r["parameter"], r["low"], r["high"]) for _, r in sw], fontsize=6.8)
        if logx:
            ax.set_xscale("log")
            _plain(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{lab} [{unit}]")
        ax.set_title(f"({letter}) {lab}, base {base:.3g} {unit}", fontsize=8.5)
    fig.legend(handles=[patches.Patch(fc=C[0], label="parameter at low end of range"),
                        patches.Patch(fc=C[1], label="parameter at high end of range")],
               loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2)
    _save(fig, "fig13_tornado")


# 14 ------------------------------------------------------------------------------------------------------------------
def fig_montecarlo(Sn):
    Y, names = Sn["Y"], Sn["names"]
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.6, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    for i, (o, lab) in enumerate([("t_first_min", "time to first contact"), ("t90_min", "sensor t90")]):
        y = np.sort(Y[o][np.isfinite(Y[o])]) / 60
        ax.step(y, np.arange(1, len(y) + 1) / len(Y[o]), where="post", color=C[i],
                label=f"{lab} (median {np.percentile(y, 50):.1f} h)")
    ax.set_xscale("log")
    _plain(ax, "x")
    ax.set_xlabel("time [h] (log)")
    ax.set_ylabel("cumulative share of samples")
    nf = np.mean(~np.isfinite(Y["t_first_min"]))
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"(a) Times, n = {len(Y['t_first_min'])}" + (f"; {100 * nf:.1f} % never fill" if nf else ""))
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(-500, 1300, 46)
    top = 0
    for i, (o, lab) in enumerate([("Pcap_groove_Pa", "groove capillary"), ("Pburst_Pa", "exit burst barrier")]):
        n_, _, _ = ax.hist(Y[o], bins=bins, histtype="step", color=C[i], lw=1.4, label=lab)
        top = max(top, n_.max())
    ax.set_ylim(0, 1.4 * top)
    ax.axvline(0, color=INK, lw=0.7)
    neg = 100 * np.mean(Y["Pcap_groove_Pa"] < 0)
    _lab(ax, -480, 1.32 * top, f"Pc < 0\n(no wicking)\nin {neg:.1f} %", dx=0, va="top", size=6.4)
    ax.set_xlabel("pressure [Pa]")
    ax.set_ylabel("samples")
    ax.legend(loc="upper right", fontsize=6.6)
    ax.set_title("(b) Capillary pressures")
    ax = fig.add_subplot(gs[1, :])
    outs = list(Y.keys())
    M = np.array([[next(r["spearman"] for r in Sn["rho"] if r["output"] == o and r["parameter"] == n)
                   for o in outs] for n in names])
    im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]) and abs(M[i, j]) >= 0.05:
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if abs(M[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(outs)), [OUT_LABEL[o] for o in outs], fontsize=7)
    ax.set_yticks(range(len(names)), [PARAM_LABEL[n][0] for n in names], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, shrink=0.9)
    cb.set_label("Spearman rank correlation", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("(c) Which input drives which output (|ρ| < 0.05 unlabelled)")
    _save(fig, "fig14_montecarlo")


def make_all(p, S):
    _setup()
    FIGURES.mkdir(exist_ok=True)
    G, H, Cp, F, T, Se, Sn = (S[k] for k in ("geometry", "hydraulics", "capillary", "fill", "transport", "sensor",
                                             "sensitivity"))
    fig_geometry(p, G)
    fig_cross_section(H)
    fig_network(p, H)
    fig_capillary(p, H, Cp, F)
    fig_washburn(p, Cp)
    fig_fill_transient(p, F)
    fig_fill_map(p, F)
    fig_gland_capture(p, F)
    fig_reservoir(p, T)
    fig_step_response(p, T)
    fig_memory(p, T)
    fig_sensor(p, Se, T)
    fig_tornado(Sn)
    fig_montecarlo(Sn)
