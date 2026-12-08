"""Labelled drawings in V2/images from cad/image_data.json (image_data.py), sim/results/v1_vs_v2.csv (sim/compare.py)
and print_test/coupon_features.csv (print_test/build_coupon.py). Run with the simulation Python."""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch, PathPatch
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
OUT = V2 / "images"
D = json.loads((HERE / "image_data.json").read_text(encoding="utf-8"))
P = D["z"]
CMP = {r["quantity"]: r for r in csv.DictReader(open(V2 / "sim" / "results" / "v1_vs_v2.csv", encoding="utf-8"))}
FEAT = list(csv.DictReader(open(V2 / "print_test" / "coupon_features.csv", encoding="utf-8")))
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
RESIN, LIDC, SWEAT, ELEC = "#d4d4d4", "#ededed", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK})


def loops(raw):
    out = []
    for l in raw:
        a = np.array(l, float)
        if len(a) > 1 and np.allclose(a[0], a[-1]):
            a = a[:-1]
        if len(a) >= 3:
            out.append(a)
    return out


def area(a):
    x, y = a[:, 0], a[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def fill(ax, ls, mirror=False, **kw):
    """Fill closed loops as one region set (holes by nesting depth)."""
    ls = [l * [-1, 1] if mirror else l for l in ls]
    if not ls:
        return
    paths = [MPath(l) for l in ls]
    verts, codes = [], []
    for i, l in enumerate(ls):
        depth = sum(paths[j].contains_point(l[0]) for j in range(len(ls)) if j != i)
        if (depth % 2 == 0) != (area(l) > 0):
            l = l[::-1]
        verts += [*l, l[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(l) - 1) + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), **kw))


def outline(ax, lps, **kw):
    for l in lps:
        ax.plot(*np.vstack([l, l[:1]]).T, **kw)


def centre(l):
    return l.mean(axis=0)


def size(l):
    return float(np.hypot(*(l.max(axis=0) - l.min(axis=0))))


def rad(l):
    return float(np.hypot(*centre(l)))


def callout(ax, xy, xytext, text, ha):
    ax.annotate(text, xy, xytext=xytext, ha=ha, va="center", color=INK, fontsize=8, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=3, shrinkB=0, relpos=(1 if ha == "right" else 0, 0.5)))
    ax.plot(*xy, "o", ms=2.6, color=INK, zorder=20)


def polar(r, deg, mirror=False):
    x, y = r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))
    return (-x if mirror else x, y)


def cmp(q, col):
    return float(CMP[q][col])


def section_line(ax, ang, mirror=False):
    (x0, y0), (x1, y1) = polar(15.8, ang + 180, mirror), polar(15.8, ang, mirror)
    ax.plot([x0, x1], [y0, y1], color=INK2, lw=0.7, ls=(0, (8, 3, 2, 3)), zorder=15)
    for x, y in ((x0, y0), (x1, y1)):
        ax.text(x * 1.065, y * 1.065, "A", ha="center", va="center", fontsize=9, fontweight="bold", color=INK)


def disc_axes(ax, lim):
    ax.set_xlim(-lim[0], lim[0])
    ax.set_ylim(-lim[1], lim[1])
    ax.set_aspect("equal")
    ax.axis("off")


def top_view():
    v = D["v2"]
    n = int(P["Units"])
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    disc_axes(ax, (31, 18))
    ax.add_patch(Circle((0, 0), 15, fc="white", ec=INK, lw=1.2, zorder=1))
    fill(ax, loops(v["skin"]), fc=SWEAT, alpha=0.28, lw=0, zorder=2)
    fill(ax, loops(v["vias"]), fc=SWEAT, lw=0, zorder=3)
    peg_holes = [l for l in loops(v["dev_top"]) if abs(rad(l) - P["PegRadialPos"]) < 0.2]
    outline(ax, peg_holes, color=INK2, lw=0.6, zorder=3)
    lid = loops(v["lid_mid"])
    fill(ax, [max(lid, key=size)], fc=LIDC, alpha=0.6, ec=INK, lw=1.0, zorder=4)
    glue = [l for l in loops(v["lid_glue"]) if P["GlueInnerR"] - 0.2 < rad(l) + size(l) / 2.83 < P["GlueOuterR"] + 0.2]
    outline(ax, glue, color=INK2, lw=0.6, ls=(0, (1.5, 1.5)), zorder=5)
    fill(ax, loops(v["chamber"]), fc=SWEAT, alpha=0.14, ec=SWEAT, lw=1.1, zorder=5)
    pk = loops(v["pockets"])
    fill(ax, [l for l in pk if size(l) > 1.0], fc=ELEC, alpha=0.7, ec=INK, lw=0.6, zorder=6)
    holes = [l for l in lid if size(l) < 2.0]
    fill(ax, [l for l in holes if rad(l) > 0.5], fc="white", ec=INK, lw=0.6, zorder=7)
    fill(ax, [l for l in holes if rad(l) <= 0.5], fc=SWEAT, ec=INK, lw=0.6, zorder=7)
    fill(ax, loops(v["pegs"]), fc=INK2, lw=0, zorder=8)
    section_line(ax, D["cut"]["v2"])

    R, L = 17.5, -17.5
    pa = P["PegAngle"]
    callout(ax, polar(5.9, 30), (R, 13.2), "Lid, 12 mm across: printed separately,\nglued on top of the patch", "left")
    callout(ax, polar(P["PegRadialPos"], pa), (R, 8.8), "Centring pegs (2) under the lid,\nin blind holes in the patch", "left")
    callout(ax, polar(P["WireRadialPos"], P["RecessRotation"]), (R, 4.6), "Electrode wire holes (2), through the lid", "left")
    callout(ax, (0.0, 0.0), (R, 0.6), "Vent: the only way out of the chamber,\nstraight up into the absorbent pad", "left")
    callout(ax, polar(11.0, 360 * 13 / n + 360 / n * 3 / 8), (R, -6.0),
            f"Sweat-collecting grooves on the skin side:\n{n} branching trees all the way round", "left")
    callout(ax, polar(15.8, D["cut"]["v2"] + 180), (R, -12.6), "Cut line A-A of the cross-section image", "left")
    callout(ax, polar(P["GlueOuterR"], 125), (L, 12.0), "Glue groove in the lid underside", "right")
    callout(ax, polar(P["ChamberRadius"], 150), (L, 7.4),
            f"Sensing chamber, {2 * P['ChamberRadius']:g} mm wide, {P['ChamberDepth']:g} mm high\n"
            "(recess in the lid underside)", "right")
    callout(ax, polar(1.5, 180 + P["RecessRotation"] + 35), (L, 2.4),
            "Electrode pockets (2) in the chamber ceiling:\nthe electrodes are deposited here", "right")
    callout(ax, polar(P["ViaRadialPos"], 360 * 9 / n), (L, -3.2), "Vias: one straight hole per tree, from the\n"
            "grooves up into the chamber", "right")
    ax.set_title("V2 patch for the SL1, top view (resin drawn see-through), 30 mm across", loc="left", fontsize=10,
                 fontweight="bold", color=INK)
    fig.savefig(OUT / "V2_top_view.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def skin_view():
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 6.0))
    for ax, d in zip(axs, ("v1", "v2")):
        v = D[d]
        disc_axes(ax, (17.6, 17.6))
        ax.add_patch(Circle((0, 0), 15, fc="white", ec=INK, lw=1.2, zorder=1))
        ax.add_patch(Circle((0, 0), 14.5, fill=False, ec=AXIS, lw=0.6, zorder=1))
        fill(ax, loops(v["skin"]), mirror=True, fc=SWEAT, lw=0, zorder=3)
        ax.add_patch(Circle((0, 0), 3.75, fill=False, ec=INK2, lw=0.8, ls=(0, (4, 2)), zorder=4))
        section_line(ax, D["cut"][d], mirror=True)
        a = cmp("skin-open (gland-capturing) area", d)
        c = cmp("glands captured (pore centre over a groove, Monte Carlo)", d)
        if d == "v1":
            title = (f"V1 (as built): 40 grooves over three quarters of the disc\n"
                     f"{a:.0f} mm2 open to the skin, about {c:.0f}% of glands captured")
            ax.text(*polar(8.5, 225, True), "no grooves\nin this quarter", ha="center", va="center", color=INK2, fontsize=8)
        else:
            title = (f"V2 for the SL1: {int(P['Units'])} branching groove trees all the way round\n"
                     f"{a:.0f} mm2 open to the skin, about {c:.0f}% of glands captured")
            fill(ax, loops(v["vias"]), mirror=True, fc=INK, lw=0, zorder=5)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=4)
    callout(axs[0], polar(3.75, 120, True), (-16.5, 16.4), "reservoir above (dashed)", "left")
    callout(axs[0], polar(12.75, 240, True), (16.5, -16.4), "connector groove joining the\nfirst and last groove", "right")
    callout(axs[1], polar(3.75, 120, True), (-16.5, 16.4), "chamber above (dashed)", "left")
    callout(axs[1], polar(P["ViaRadialPos"], 360 * 10 / P["Units"], True), (16.5, -16.4),
            "via up to the chamber\n(black dot)", "right")
    fig.suptitle("Skin side (the face that touches the skin, seen from below): green = grooves open to the skin",
                 x=0.125, ha="left", fontsize=10, fontweight="bold", color=INK, y=0.955)
    fig.subplots_adjust(wspace=0.06, top=0.85)
    fig.savefig(OUT / "V1_vs_V2_skin_side.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cross_section():
    ex = 5.0
    fig, axs = plt.subplots(2, 1, figsize=(11.5, 7.0))
    for ax, d in zip(axs, ("v1", "v2")):
        v = D[d]
        ax.axhspan(-0.12, 0.0, color=AXIS, alpha=0.35, lw=0, zorder=0)
        fill(ax, loops(v["sec_dev"]), fc=RESIN, ec=INK2, lw=0.5, zorder=2)
        fill(ax, loops(v["sec_flu"]), fc=SWEAT, ec=INK2, lw=0.4, zorder=3)
        if "sec_lid" in v:
            fill(ax, loops(v["sec_lid"]), fc=LIDC, ec=INK2, lw=0.5, zorder=2)
        ax.set_xlim(-16.5, 16.5)
        ax.set_ylim(-0.15 if d == "v1" else -0.6, 2.0)
        ax.set_aspect(ex)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
            ax.spines[s].set_linewidth(0.5)
        ax.tick_params(colors=INK2, labelsize=7.5, length=2.5, width=0.5)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.set_ylabel("height above skin [mm]", color=INK2, fontsize=8)
        ax.text(-16.3, -0.07, "skin", va="center", color=INK2, fontsize=8)
    axs[1].set_xlabel("position along cut A-A [mm]   (heights drawn 5x larger than widths)", color=INK2, fontsize=8)
    a0, a1 = axs
    a0.set_title("V1 (as built, no lid in the CAD): cut A-A through two grooves", loc="left", fontsize=10,
                 fontweight="bold", color=INK)
    callout(a0, (8.5, 0.08), (6.0, 1.3), "half-round groove, open to the skin", "left")
    callout(a0, (4.15, 0.35), (6.0, 1.7), "slanted channel up to the reservoir", "left")
    callout(a0, (-2.5, 0.75), (-6.0, 1.8), "reservoir 0.525 mm deep, open at the top", "right")
    callout(a0, (-1.2, 0.45), (-6.0, 1.5), "electrode pocket", "right")
    callout(a0, (-2.9, 0.3), (-6.0, 1.2), "electrode wire pipe (cut at an angle)", "right")
    a1.set_title("V2 for the SL1: cut A-A through two groove trees, with the lid", loc="left", fontsize=10,
                 fontweight="bold", color=INK)
    handles = [Patch(fc=RESIN, ec=INK2, lw=0.5, label="patch"), Patch(fc=LIDC, ec=INK2, lw=0.5, label="lid"),
               Patch(fc=SWEAT, ec=INK2, lw=0.4, label="sweat path (printed size)"),
               Patch(fc="white", ec=INK2, lw=0.5, label="CAD allowance for sideways over-cure")]
    a0.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.25), ncol=4, frameon=False, fontsize=8)
    t, ce, top = P["DevThick"], P["Ceiling"], P["LidTop"]
    callout(a1, (10.0, P["GrooveDepth"] / 2), (9.0, -0.38),
            f"rectangular groove, {P['GrooveDepth']:g} mm deep, open to the skin", "left")
    callout(a1, (P["ViaRadialPos"], 0.45), (6.5, 1.3), "via straight up into the chamber", "left")
    callout(a1, (P["ViaRadialPos"] + 0.3, t - P["PlateDepth"] / 2), (6.5, 1.6),
            "via mouth, widened at the face printed on the build plate", "left")
    callout(a1, (0.0, top - 0.1), (6.5, 1.9), "vent into the absorbent pad", "left")
    callout(a1, (-2.9, (t + ce) / 2), (-6.0, -0.38), f"chamber {P['ChamberDepth']:g} mm high, recessed in the lid",
            "right")
    callout(a1, (-5.8, (t + top) / 2), (-6.6, 1.9), "lid", "right")
    callout(a1, (-P["WireRadialPos"], (ce + top) / 2), (-6.6, 1.65), "electrode wire hole", "right")
    callout(a1, (-0.9, ce + P["RecessDepth"] / 2), (-6.6, 1.4), "electrode pocket (chamber ceiling)", "right")
    callout(a1, (-(P["GlueInnerR"] + P["GlueOuterR"]) / 2, t + 0.06), (-6.6, 1.15), "glue groove", "right")
    fig.savefig(OUT / "V1_vs_V2_cross_section.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def coupon():
    c = D["coupon"]
    W, H, T = c["size"]
    fig, ax = plt.subplots(figsize=(11.0, 6.6))
    ax.set_xlim(-14, W + 14)
    ax.set_ylim(-2.5, H + 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    top, mid = loops(c["top"]), loops(c["mid"])
    fill(ax, [max(top, key=size)], fc=RESIN, ec=INK, lw=1.0, zorder=1)
    fill(ax, [l for l in top if size(l) < 0.95 * max(size(m) for m in top)], fc=SWEAT, lw=0, zorder=2)
    ids = {f["id"]: f for f in FEAT}
    xy = lambda i: (float(ids[i]["x_mm"]), float(ids[i]["y_mm"]))
    pegs = [l for l in mid if any(np.hypot(*(centre(l) - xy(f"P{k}"))) < 0.3 for k in range(1, 6))]
    through = [l for l in mid if size(l) < 2.0 and not any(l is p for p in pegs)]
    fill(ax, through, fc=INK, lw=0, zorder=3)
    outline(ax, pegs, color=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=3)
    group = lambda g: [f for f in FEAT if f["group"] == g]
    box = lambda g: (min(float(f["x_mm"]) for f in group(g)), max(float(f["x_mm"]) for f in group(g)),
                     min(float(f["y_mm"]) for f in group(g)), max(float(f["y_mm"]) for f in group(g)))
    sizes = lambda g: ", ".join(str(s) for s in sorted({int(f["printed_px"]) for f in group(g)}))
    x0, x1, y0, y1 = box("groove matrix")
    callout(ax, (x0, y1 + 2.0), (-1.5, H - 1.0), "Groove matrix: 5 blocks, labelled with the depth in um\n"
            f"(75-200); in every block the widths go\n{sizes('groove matrix')} px from left to right", "right")
    callout(ax, (2.6, 17.5), (-1.5, 17.5), "One collection tree of the patch\n(trunk, via, two splits, four branches)",
            "right")
    x0, x1, y0, y1 = box("ribs")
    callout(ax, (x0, y0 - 1.5), (-1.5, 4.0), f"Rib set: printed ribs of {sizes('ribs')} px\nbetween two of the "
            "patch's grooves", "right")
    x0, x1, y0, y1 = box("through-holes")
    callout(ax, (x1, y1), (W + 1.5, 20.5), "Through-holes 7-14 px: row M with the plate-face\n"
            "mouth, row S without (black = open)", "left")
    callout(ax, xy("T05"), (W + 1.5, 14.5), "Engraved text 0.05 / 0.10 / 0.20 mm deep\n(the number is its own depth)",
            "left")
    x0, x1, y0, y1 = box("peg holes")
    callout(ax, (x1, y0), (W + 1.5, 9.0), "Blind peg holes from the plate side (dashed),\nclearance 1-5 px per side: "
            "try the peg key", "left")
    x0, x1, y0, y1 = box("direction fan")
    callout(ax, (x1, y0), (W + 1.5, 3.0), "The patch's groove in 5 directions\n(0 to 90 deg)", "left")
    ax.set_title(f"SL1 test coupon, groove side up ({W:g} x {H:g} x {T:g} mm; green = cavities open at the top, "
                 "black = through-holes)", loc="left", fontsize=10, fontweight="bold", color=INK)
    fig.savefig(OUT / "SL1_test_coupon.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    top_view()
    skin_view()
    cross_section()
    coupon()
