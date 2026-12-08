import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy.special import erfc
import cfd3d as C

RES, FIG = C.OUT["results"], C.OUT["figures"]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORD5 = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                                                     "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7.5,
                     "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.dpi": 170, "savefig.bbox": "tight"})


def rcsv(name):
    with open(os.path.join(RES, name)) as f:
        keys = f.readline().strip().split(",")
        out = []
        for line in f:
            r = {}
            for k, v in zip(keys, line.strip().split(",")):
                try:
                    r[k] = float(v)
                except ValueError:
                    r[k] = v
            out.append(r)
    return out


def rjson(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def crop(img, pad=6):
    m = (img[..., :3] < 250).any(2)
    r, c = np.nonzero(m)
    return img[max(r.min() - pad, 0):r.max() + pad, max(c.min() - pad, 0):c.max() + pad]


def render(items, view, focus, scale, size=(1600, 800), zscale=1.0):
    import pyvista as pv
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    for ds, kw in items:
        if view == "side":
            ds = ds.scale([-1.0, 1.0, zscale], inplace=False)
        pl.add_mesh(ds, show_scalar_bar=False, lighting=False, **kw)
    pl.enable_parallel_projection()
    if view == "top":
        pl.camera_position = [(focus[0], focus[1], 50), (focus[0], focus[1], 0), (0, 1, 0)]
    else:
        pl.camera_position = [(-focus[0], 50, focus[2] * zscale), (-focus[0], 0, focus[2] * zscale), (0, 0, 1)]
    pl.camera.parallel_scale = scale
    img = pl.screenshot(return_img=True)
    pl.close()
    return crop(img)


def outline(sl):
    return sl.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)


def colorbar(fig, axes, cmap, vmin, vmax, label, **kw):
    cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), ax=axes, shrink=0.85, pad=0.02, **kw)
    cb.set_label(label, color=INK)
    cb.outline.set_visible(False)
    return cb


# ------------------------------------------------------------------ verification
def fig_verification():
    p2, d3 = rcsv("verify_poisson2d.csv"), rcsv("verify_stokes3d_ducts.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for i, shape in enumerate(("circle", "half")):
        lab = "circle" if shape == "circle" else "half-disc"
        r = [x for x in p2 if x["shape"] == shape]
        ax[0].loglog([x["h_over_a"] for x in r], [abs(x["rel_err"]) for x in r], "o-", color=CAT[i], label=lab)
        r = [x for x in d3 if x["shape"] == shape]
        ax[1].loglog([x["h"] / C.A for x in r], [abs(x["rel_err"]) for x in r], "o-", color=CAT[i], label=lab)
    h = np.array([0.025, 0.2])
    ax[0].loglog(h, 2e-4 * (h / 0.025) ** 2, color="#c2c2c2", lw=1, ls="--", label="slope 2")
    ax[0].set(xlabel="mesh size h / a", ylabel="|Q_FEM / Q_exact - 1|", title="2D Poiseuille, P2 (exact: series / pi a^4/8)")
    ax[1].set(xlabel="mesh size h / a", ylabel="|R'_3D / R'_exact - 1|", title="3D straight duct, Taylor-Hood P2/P1, curved")
    for a in ax:
        a.legend()
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xticks([0.025, 0.05, 0.1, 0.2], ["0.025", "0.05", "0.1", "0.2"])
    ax[1].set_xticks([0.2, 0.3, 0.4], ["0.2", "0.3", "0.4"])
    save(fig, "fig01_verification.png")


# ------------------------------------------------------------------ single channel
def fig_channel_convergence():
    rows, s = rcsv("channel_mesh_study.csv"), rjson("channel_summary.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    series = [("end", "R_total", s["end_R_total_gci"]["f_ext"], "R total, end inflow (ref: Richardson)"),
              ("skin", "R_total", s["skin_R_total_gci"]["f_ext"], "p_max/Q, distributed inflow (ref: Richardson)"),
              ("end", "Rprime_groove", s["Rprime_hd_exact"], "R' groove (ref: exact half-disc)"),
              ("end", "Rprime_ic", s["Rprime_circ_exact"], "R' inner channel (ref: exact circle)"),
              ("end", "dp_junction", s["end_dp_junction_gci"]["f_ext"], "junction loss (ref: Richardson)")]
    Nf = max(r["tets"] for r in rows)
    for i, (case, key, ref, lab) in enumerate(series):
        r = [x for x in rows if x["case"] == case]
        hr = [(x["tets"] / Nf) ** (-1 / 3) for x in r]
        ax.plot(hr, [100 * (x[key] / ref - 1) for x in r], "o-", color=CAT[i], label=lab)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set(xlabel="relative mesh size (N_tets / N_finest)^(-1/3)", ylabel="deviation from reference [%]",
           title="Single channel: mesh convergence (5 meshes, 6k-85k curved P2 tets)")
    ax.legend(loc="lower left")
    save(fig, "fig02_channel_convergence.png")


def fig_channel_pressure():
    s = rjson("channel_summary.json")
    pr = np.load(os.path.join(RES, "channel_profiles.npz"))
    hf = 0.029
    f20 = channel_fraction()
    Qch = 0.5 * C.ULMIN * f20
    k = 1e3 * Qch
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    Rp = s["Rprime_hd_exact"]
    L = C.R_OUT - C.R_FILM
    xx = np.linspace(5.3, 12.9, 200)
    for i, case in enumerate(("end", "skin")):
        xs, pg = pr[f"{case}_{hf}_xs"], pr[f"{case}_{hf}_pg"]
        if case == "end":
            hp = Rp * xx
            lab = "outer-end inlet"
        else:
            hp = Rp * np.where(xx > C.R_FILM, (xx - C.R_FILM) - (xx - C.R_FILM) ** 2 / (2 * L), 0) + Rp * np.minimum(xx, C.R_FILM)
            lab = "distributed (skin) inflow"
        hpx = np.interp(xs, xx, hp)
        off = np.mean(pg - hpx)
        ax[0].plot(xx, k * (hp + off), color=CAT[i], lw=1.2, label=f"{lab}: Hagen-Poiseuille")
        ax[0].plot(xs, k * pg, "o", color=CAT[i], mfc="white", label=f"{lab}: 3D section means")
    ax[0].set(xlabel="radial position along groove x [mm]", ylabel="pressure above reservoir [mPa]",
              title="Groove pressure at Q_total = 0.5 uL/min (one regular channel)")
    ax[0].legend(fontsize=7)
    parts = [("groove HP (8.25 mm)", s["R_HP_groove_8.25"]), ("junction excess", s["end_dp_junction_gci"]["f_ext"]),
             ("inner channel HP", s["R_HP_ic_to_wall"]), ("exit + reservoir", s["R_end_ref"] - s["R_HP_groove_8.25"]
                                                          - s["end_dp_junction_gci"]["f_ext"] - s["R_HP_ic_to_wall"])]
    left = 0
    for i, (lab, v) in enumerate(parts):
        ax[1].barh([0], [v], left=left, color=CAT[i], height=0.5, edgecolor="white", linewidth=2, label=f"{lab}: {v:.2f}")
        left += v
    ax[1].set(xlabel="resistance [Pa s / mm^3]", yticks=[], title=f"End-inlet resistance budget (3D total {s['R_end_ref']:.2f})")
    ax[1].set_ylim(-0.6, 1.4)
    ax[1].legend(loc="upper left", fontsize=7)
    save(fig, "fig03_channel_pressure.png")


def channel_fraction():
    import run
    return run.flow_fractions()[20]


def fig_channel_velocity():
    import pyvista as pv
    g = pv.read(os.path.join(RES, "channel_end.vtu"))
    Um = 1.0 / (np.pi * C.A ** 2 / 2)
    g["s"] = g["speed"] / Um
    sl = g.slice(normal="y", origin=(0, 1e-4, 0))
    img = render([(sl, dict(scalars="s", cmap=SEQ, clim=(0, 2.5))), (outline(sl), dict(color="#666666", line_width=1))],
                 "side", (4.0, 0, 0.5), 0.62, size=(1600, 700))
    xs = g.slice(normal="x", origin=(8.5, 0, 0))
    y, zz, ux = xs.points[:, 1], xs.points[:, 2], -xs["velocity"][:, 0] / Um
    fig = plt.figure(figsize=(9.2, 3.0))
    a0 = fig.add_axes([0.0, 0.05, 0.6, 0.85])
    a0.imshow(img)
    a0.axis("off")
    a0.set_title("Symmetry plane: groove -> junction -> inner channel -> reservoir (end inflow)")
    a1 = fig.add_axes([0.66, 0.18, 0.27, 0.62])
    Y, Z = np.r_[y, -y], np.r_[zz, zz]
    U = np.r_[ux, ux]
    a1.tricontourf(Y, Z, U, levels=np.linspace(0, 2.6, 14), cmap=SEQ)
    t = np.linspace(0, np.pi, 200)
    a1.plot(C.A * np.cos(t), C.A * np.sin(t), color="#666666", lw=0.8)
    yy, zz2 = np.meshgrid(np.linspace(-C.A, C.A, 161), np.linspace(0, C.A, 81))
    ex = (C.halfdisc_series(yy.ravel(), zz2.ravel(), C.A) / (C.halfdisc_Q(C.A) / (np.pi * C.A ** 2 / 2))).reshape(yy.shape)
    ex[np.hypot(yy, zz2) > C.A] = np.nan
    cs = a1.contour(yy, zz2, ex, levels=[0.5, 1.0, 1.5, 2.0], colors=INK, linewidths=0.8, linestyles="--")
    a1.clabel(cs, fontsize=6)
    a1.set_aspect("equal")
    a1.set(xlabel="y [mm]", ylabel="z [mm]", title="Groove section x = 8.5 mm\nfill: 3D, dashed: exact series")
    a1.grid(False)
    colorbar(fig, [a0, a1], SEQ, 0, 2.5, "speed / groove mean velocity")
    save(fig, "fig04_channel_velocity.png")


# ------------------------------------------------------------------ reservoir
Y_SIDE = 1.0


def seeds(z, n=2):
    pts = []
    for st, ax in zip(z["starts"], z["axes"]):
        e1 = np.cross(ax, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        pts.append(st + 0.03 * ax)
        for t in np.linspace(-1, 1, n):
            pts.append(st + 0.03 * ax + 0.5 * C.A * t * e1)
    return np.array(pts)


def res_slices(g, z_top):
    top = g.slice(normal="z", origin=(0, 0, z_top))
    top["r"] = np.hypot(top.points[:, 0], top.points[:, 1])
    top = top.threshold(C.R_RES + 0.01, scalars="r", invert=True)
    side = g.slice(normal="y", origin=(0, Y_SIDE, 0))
    return top, side


def res_pair(axs, g, z_top, kw, lines=None):
    top, side = res_slices(g, z_top)
    edge = dict(color="#666666", line_width=2)
    it = [(top, kw), (outline(top.extract_surface(algorithm=None)), edge)]
    if lines is not None:
        it.append((lines.translate((0, 0, 5.0), inplace=False), dict(color=CAT[1], line_width=2, opacity=0.85)))
    axs[0].imshow(render(it, "top", (0, 2.0, 0.7), 2.3, size=(1600, 860)))
    it = [(side, kw), (outline(side), edge)]
    axs[1].imshow(render(it, "side", (0, 0, 0.71), 1.0, size=(2300, 520), zscale=3.0))
    for a in axs:
        a.axis("off")


def fig_reservoir_flow():
    import pyvista as pv
    rf = {(r["level"], r["case"]): r for r in rcsv("reservoir_flow.csv")}
    z = np.load(os.path.join(RES, "reservoir_coarse_fields.npz"))
    src = pv.PolyData(seeds(z))
    fig, axs = plt.subplots(2, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1, 1.55]))
    for i, case in enumerate(("open", "wick")):
        g = pv.read(os.path.join(RES, f"reservoir_{case}.vtu"))
        g["ls"] = np.log10(np.maximum(g["speed"] / rf[("coarse", case)]["U_top"], 1e-4))
        st = g.streamlines_from_source(src, vectors="velocity", integration_direction="forward", max_length=40.0,
                                       initial_step_length=0.2, max_steps=20000, terminal_speed=1e-12)
        res_pair(axs[i], g, 0.74, dict(scalars="ls", cmap=SEQ, clim=(-3, 1)), st if st.n_points else None)
        nm = "open top (do-nothing outflow)" if case == "open" else "wick top (uniform extraction)"
        axs[i, 0].set_title(f"{nm}\nplan view at z = 0.74 mm")
        axs[i, 1].set_title(f"{nm}\nsection y' = {Y_SIDE:g} mm through electrode recess (z x3)")
    colorbar(fig, axs, SEQ, -3, 1, "log10( |u| / U_top ),  U_top = Q / A_top = 0.19 um/s")
    fig.suptitle("Reservoir (mirror half) at 0.5 uL/min: speed; orange = streamlines from the 20 inner-channel inlets",
                 fontsize=9.5, fontweight="bold", color=INK)
    save(fig, "fig05_reservoir_flow.png")


def fig_reservoir_age():
    import pyvista as pv
    fig, axs = plt.subplots(2, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.55]))
    for i, case in enumerate(("open", "wick")):
        g = pv.read(os.path.join(RES, f"reservoir_{case}_transport.vtu"))
        res_pair(axs[i], g, 0.6, dict(scalars="age_over_tau", cmap=SEQ, clim=(0, 3)))
        nm = "open top" if case == "open" else "wick top"
        axs[i, 0].set_title(f"{nm}: plan view z = 0.6 mm")
        axs[i, 1].set_title(f"{nm}: section y' = {Y_SIDE:g} mm (z x3)")
    colorbar(fig, axs, SEQ, 0, 3, "mean age / (V_res / Q)")
    fig.suptitle("Steady mean age of reservoir fluid, 0.5 uL/min", fontsize=9.5, fontweight="bold", color=INK)
    save(fig, "fig06_reservoir_age.png")


def fig_concentration():
    import pyvista as pv
    fig, axs = plt.subplots(4, 4, figsize=(12.5, 5.0), gridspec_kw=dict(height_ratios=[2.3, 1, 2.3, 1], hspace=0.25))
    for i, case in enumerate(("open", "wick")):
        g = pv.read(os.path.join(RES, f"reservoir_{case}_transport.vtu"))
        for j, tt in enumerate(("0.1", "0.3", "1.0", "2.0")):
            res_pair([axs[2 * i, j], axs[2 * i + 1, j]], g, 0.6, dict(scalars=f"c_t{tt}tau", cmap=SEQ, clim=(0, 1)))
            axs[2 * i, j].set_title(f"{'open' if case == 'open' else 'wick'} top, t = {tt} V/Q")
    colorbar(fig, axs, SEQ, 0, 1, "c* = (c - 30 mM) / 30 mM")
    fig.suptitle("Na+ step 30 -> 60 mM at all inlets, 0.5 uL/min: plan view z = 0.6 mm and section y' = 1 mm (z x3)",
                 fontsize=9.5, fontweight="bold", color=INK)
    save(fig, "fig07_concentration_snapshots.png")


def fig_response():
    rt = rcsv("reservoir_transient.csv")
    QS = [0.05, 0.15, 0.5, 1.5, 5.0]
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.4))
    ax = axs.ravel()
    tt = np.linspace(0, 6, 300)
    for i, case in enumerate(("open", "wick")):
        for j, q in enumerate(QS):
            d = np.load(os.path.join(RES, f"restrans_coarse_{case}_step_Q{q:g}.npz"))
            ax[i].plot(d["t"] / d["tau"], d["electrode"], color=ORD5[j], label=f"{q:g} uL/min")
        ax[i].plot(tt, 1 - np.exp(-tt), color=INK, lw=1, ls="--", label="ideal CSTR")
        ax[i].set(xlim=(0, 6), ylim=(0, 1.02), xlabel="t / (V_res / Q)", ylabel="c* at electrode surface",
                  title=f"{'Open' if case == 'open' else 'Wick'} top: electrode response to a step at the inlets")
        ax[i].legend(loc="lower right")
    k = 0
    for case in ("open", "wick"):
        for inlet in ("step", "chain"):
            r = sorted([x for x in rt if x["case"] == case and x["inlet"] == inlet and x["level"] == "coarse"],
                       key=lambda x: x["Q_total_ulmin"])
            lab = f"{case} top, {'step at reservoir inlets' if inlet == 'step' else 'step at skin (channels + reservoir)'}"
            ax[2].loglog([x["Q_total_ulmin"] for x in r], [x["t90_electrode_s"] / 60 for x in r], "o-", color=CAT[k], label=lab)
            if inlet == "step":
                ax[3].semilogx([x["Pe_res"] for x in r], [x["t90_electrode_s"] / x["tau_s"] for x in r], "o-", color=CAT[k],
                               label=f"{case} top, electrode")
                ax[3].semilogx([x["Pe_res"] for x in r], [x["t90_all_s"] / x["tau_s"] for x in r], "s:", color=CAT[k], ms=4,
                               label=f"{case} top, volume mean")
            k += 1
    r = sorted([x for x in rt if x["case"] == "open" and x["inlet"] == "step" and x["level"] == "coarse"], key=lambda x: x["Q_total_ulmin"])
    ax[2].loglog([x["Q_total_ulmin"] for x in r], [np.log(10) * x["tau_s"] / 60 for x in r], color=INK, lw=1, ls="--",
                 label="ideal CSTR, ln10 V_res/Q")
    ax[2].set(xlabel="total sweat rate Q [uL/min]", ylabel="t90 at electrode [min]", title="Electrode t90 vs sweat rate")
    ax[2].legend(fontsize=6.6)
    ax[3].axhline(np.log(10), color=INK, lw=1, ls="--", label="ideal CSTR, ln 10")
    ax[3].set(xlabel="reservoir Peclet number Q / (pi D H)", ylabel="t90 / (V_res / Q)", title="Normalised t90 vs Peclet number")
    ax[3].legend(fontsize=6.6)
    fig.tight_layout()
    save(fig, "fig08_response_curves.png")


def fig_channel_transport():
    ct = rcsv("channel_transient.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for i, mode in enumerate(("skin", "end")):
        d = np.load(os.path.join(RES, f"chtrans_{mode}_Q0.5.npz"))
        ax[0].plot(d["t"] / d["tau"], d["c_tot"], color=CAT[i], label="distributed skin inflow" if mode == "skin" else "outer-end inlet")
        r = sorted([x for x in ct if x["mode"] == mode], key=lambda x: x["Q_total_ulmin"])
        ax[1].semilogx([x["Q_total_ulmin"] for x in r], [x["t90_over_tau"] for x in r], "o-", color=CAT[i],
                       label="distributed skin inflow" if mode == "skin" else "outer-end inlet")
    tt = np.linspace(0, 6, 300)
    ax[0].plot(tt, 1 - np.exp(-tt), color=INK, lw=1, ls="--", label="ideal CSTR")
    ax[0].plot([0, 1, 1, 6], [0, 0, 1, 1], color="#c2c2c2", lw=1, label="ideal plug flow")
    ax[0].set(xlim=(0, 5), xlabel="t / (V_channel / Q_channel)", ylabel="c* entering reservoir",
              title="Single channel response, 0.5 uL/min total")
    ax[0].legend(loc="lower right")
    ax[1].axhline(np.log(10), color=INK, lw=1, ls="--", label="CSTR, ln 10")
    ax[1].axhline(1.0, color="#c2c2c2", lw=1, label="plug flow")
    ax[1].set(xlabel="total sweat rate Q [uL/min]", ylabel="t90 / (V/Q)", title="Channel t90 vs flow rate", ylim=(0, 3))
    ax[1].legend()
    save(fig, "fig09_channel_transport.png")


def fig_taylor():
    tr = rcsv("taylor_aris_check.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
    hmin = min(x["h"] for x in tr)
    for i, shape in enumerate(("circle", "half")):
        r = [x for x in tr if x["shape"] == shape and x["h"] == hmin and not x["supg"]][0]
        d = np.load(os.path.join(RES, f"taylor_{shape}_gal_h{hmin:g}.npz"))
        De = r["Aris_Deff_over_D"] * C.D_NA
        t = d["t"][1:]
        for x0, ls in ((3.0, ":"), (7.0, "-")):
            ex = 0.5 * erfc((x0 - r["U"] * t) / (2 * np.sqrt(De * t)))
            lab = "circle" if shape == "circle" else "half-disc"
            ax[0].plot(t, d[f"F{x0}"][1:], color=CAT[i], ls=ls, label=f"{lab}, x = {x0:g} mm (3D)")
            ax[0].plot(t, ex, color=INK, lw=0.7, ls="--")
    ax[0].set(xlabel="t [s]", ylabel="flux-averaged c*", title="Step breakthrough, Pe = 8 (dashed: 1D Aris)")
    ax[0].legend(fontsize=6.8)
    labels, k = [], 0
    for shape in ("circle", "half"):
        for supg in (0.0, 1.0):
            r = sorted([x for x in tr if x["shape"] == shape and x["supg"] == supg], key=lambda x: -x["h"])
            ax[1].plot([k + 0.12 * j for j in range(len(r))], [x["Deff_over_D"] for x in r], "o", color=CAT[int(supg)],
                       label=("SUPG" if supg else "Galerkin") if shape == "circle" else None)
            ax[1].hlines(r[0]["Aris_Deff_over_D"], k - 0.25, k + 0.4, color=INK, lw=1, ls="--")
            labels.append(f"{'circle' if shape == 'circle' else 'half-disc'}\n{'SUPG' if supg else 'Galerkin'}")
            k += 1
    ax[1].set_xticks(range(4), labels)
    ax[1].set(ylabel="D_eff / D", title="Taylor-Aris: 3D (markers: h = 0.045, 0.0357 mm) vs exact (dashed)")
    ax[1].legend()
    save(fig, "fig10_taylor_aris.png")


def fig_ring():
    rc = rcsv("ring_channels.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for i, model in enumerate(("open", "sector")):
        r = [x for x in rc if x["model"] == model and x["Q_total_ulmin"] == 0.5]
        k = [x["k"] for x in r]
        lab = "open-groove area collection" if model == "open" else "skin-sector collection"
        ax[0].plot(k, [100 * x["flow_fraction"] for x in r], "o-", color=CAT[i], ms=4, label=lab)
        ax[1].plot(k, [1e3 * x["p_closed_end_Pa"] for x in r], "o-", color=CAT[i], ms=4, label=lab)
    dev = {r["model"]: r for r in rcsv("ring_device.csv") if r["Q_total_ulmin"] == 0.5}
    ax[0].set(xlabel="channel index k (k = 0, 39 joined by the connector)", ylabel="share of total flow [%]",
              title="Flow distribution among the 40 channels", ylim=(0, 6))
    ax[1].set(xlabel="channel index k", ylabel="closed-end pressure [mPa]", title="Max pressure per channel at 0.5 uL/min",
              ylim=(0, 50))
    ax[1].text(20, 40, f"connector midpoint: {1e3 * dev['open']['p_connector_mid_Pa']:.0f} mPa (open), "
                       f"{1e3 * dev['sector']['p_connector_mid_Pa']:.0f} mPa (sector)\nreservoir inlet spread: "
                       f"{1e3 * dev['open']['reservoir_inlet_p_spread_open_Pa']:.2f} mPa", ha="center", fontsize=7, color=INK2)
    for a in ax:
        a.legend(loc="lower center")
    save(fig, "fig11_ring_distribution.png")


def fig_buoyancy():
    b = rcsv("buoyancy_check.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    groups = [(c, t) for c in ("open", "wick") for t in (0.3, 1.0)]
    w = 0.25
    for j, (key, col, lab) in enumerate([("forced", INK2, "forced flow, 0.5 uL/min"),
                                         ("flat_g_-z", CAT[0], "buoyancy, patch horizontal (g normal to skin)"),
                                         ("upright_g_-x", CAT[1], "buoyancy, patch vertical (g in plane)")]):
        vals, ratios = [], []
        for c, t in groups:
            if key == "forced":
                r = [x for x in b if x["case"] == c and x["t_over_tau"] == t][0]
                vals.append(r["speed_forced_all_um_s"])
                ratios.append(None)
            else:
                r = [x for x in b if x["case"] == c and x["t_over_tau"] == t and x["gravity"] == key][0]
                vals.append(r["speed_buoy_all_um_s"])
                ratios.append(r["ratio_all"])
        x = np.arange(4) + (j - 1) * w
        ax.bar(x, vals, w * 0.92, color=col, label=lab)
        for xi, v, rr in zip(x, vals, ratios):
            if rr is not None:
                ax.text(xi, v * 1.15, f"x{rr:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 3e3)
    ax.set_xticks(range(4), [f"{c} top\nt = {t:g} V/Q" for c, t in groups])
    ax.set(ylabel="volume-mean speed [um/s]",
           title="A-posteriori buoyancy check, 30 -> 60 mM step (drho = 1.26 kg/m^3); labels: buoyant / forced")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig12_buoyancy_check.png")


def make_all():
    for f in (fig_verification, fig_channel_convergence, fig_channel_pressure, fig_channel_velocity, fig_reservoir_flow,
              fig_reservoir_age, fig_concentration, fig_response, fig_channel_transport, fig_taylor, fig_ring, fig_buoyancy):
        f()
        print("figure", f.__name__, flush=True)
