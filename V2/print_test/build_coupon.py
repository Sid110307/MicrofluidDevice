"""SL1 test coupon and peg key: print_test/SL1_test_coupon.* and SL1_test_pegkey.* (STEP AP214, STL, 3MF) plus
coupon_features.csv; checks in cad/coupon_report.json. Sizes and compensation come from the Params sheet of
cad/MFD_V2.FCStd, and the tree is cut out of the patch itself, so the coupon prints exactly like the patch.
Frame = print frame: z = 0 is the face on the build plate, the grooves open at the top (vat side), as on the patch.
Labels give printed sizes in SL1 pixels (1 px = 0.04725 mm), depths in um, peg clearance in px per side.
Run: set V2_DIR, then  FreeCADCmd -c "exec(open(r'<V2>/print_test/build_coupon.py').read())" """
import csv
import json
import math
import os

import FreeCAD as App
import Draft
import Import
import MeshPart
import Part

V = App.Vector
V2 = os.environ["V2_DIR"]
OUT = os.path.join(V2, "print_test")
FONT = os.path.join(os.path.dirname(V2), "Misc", "DejaVuSans.ttf")
W, H = 44.0, 32.0                            # coupon size [mm]
TEXT_H, TEXT_D = 1.8, 0.15                   # label height and engraving depth [mm]
DEPTHS = [0.075, 0.10, 0.125, 0.15, 0.20]    # groove matrix rows (3, 4, 5, 6, 8 layers)
WIDTHS = [6, 7, 8, 10, 12, 14]               # groove widths [px], left to right in every block
HOLES = [7, 8, 9, 10, 11, 12, 14]            # through-hole diameters [px]
RIBS = [3, 4, 5, 6, 8]                       # printed rib between two grooves [px]
CLEAR = [1, 2, 3, 4, 5]                      # peg clearance per side [px]
FAN = [0.0, 22.5, 45.0, 67.5, 90.0]          # groove directions [deg]
TEXT_TEST = [("05", 0.05), ("10", 0.10), ("20", 0.20)]


def params():
    doc = App.openDocument(os.path.join(V2, "cad", "MFD_V2.FCStd"))
    sh = doc.getObject("Params")
    v, r = {}, 2
    while sh.getContents(f"A{r}"):
        v[sh.getContents(f"A{r}").lstrip("'")] = float(sh.get(f"B{r}"))
        r += 1
    feats = {o.Name: o for o in doc.getObject("Device").Group}
    cav = feats["Disc"].Shape.cut(feats["BranchPattern"].Shape)       # grooves, vias and via mouths, no peg holes
    a = v["UnitAngle"]
    wedge = Part.makeCylinder(20.0, 3.0, V(0, 0, -1), V(0, 0, 1), a)
    wedge.rotate(V(0, 0, 0), V(0, 0, 1), -a / 2)
    tree = cav.common(wedge)
    ends = [f.extrude(V(0, 0, v["Eps"] if f.BoundBox.ZMin > 0.5 else -v["Eps"])) for f in tree.Faces
            if f.Surface.TypeId == "Part::GeomPlane" and f.BoundBox.ZLength < 1e-9
            and min(abs(f.BoundBox.ZMin), abs(f.BoundBox.ZMin - v["DevThick"])) < 1e-9]
    tree = tree.fuse(ends).removeSplitter()            # openings run Eps past the coupon faces
    App.closeDocument(doc.Name)
    return v, tree


def main():
    v, tree = params()
    px, xc, eps, T = v["Pixel"], v["XYComp"], v["Eps"], v["DevThick"]
    rows, tools, labels, open_pts, rib_pts = [], [], [], [], []
    tdoc = App.newDocument("CouponText")

    def row(fid, group, tests, size_px, size_cad, depth, x, y, note=""):
        rows.append({"id": fid, "group": group, "tests": tests, "printed_px": size_px,
                     "printed_mm": round(size_px * px, 4) if size_px != "" else "",
                     "cad_mm": round(size_cad, 4) if size_cad != "" else "", "depth_mm": depth,
                     "x_mm": round(x, 3), "y_mm": round(y, 3), "note": note})

    def groove(x0, y0, length, w_cad, d, ang=0.0):
        b = Part.makeBox(length, w_cad, d + eps, V(0, -w_cad / 2, T - d))
        b.rotate(V(0, 0, 0), V(0, 0, 1), ang)
        b.translate(V(x0, y0, 0))
        return b

    def hole(x, y, d_cad, z1, mouth_cad):
        s = Part.makeCylinder(d_cad / 2, z1 + eps, V(x, y, -eps))
        if mouth_cad:
            s = s.fuse(Part.makeCylinder(mouth_cad / 2, v["PlateDepth"] + eps, V(x, y, -eps)))
        return s

    def text(s, x, y, depth=TEXT_D, size=TEXT_H):
        ss = Draft.make_shapestring(String=s, FontFile=FONT, Size=size, Tracking=0)
        tdoc.recompute()
        f = ss.Shape.copy()
        bb = f.BoundBox
        f.translate(V(x - (bb.XMin + bb.XMax) / 2, y - (bb.YMin + bb.YMax) / 2, T + eps))
        labels.append(f.extrude(V(0, 0, -(depth + eps))))

    # groove matrix: one block per depth, widths 6..14 px left to right
    for i, d in enumerate(DEPTHS):
        cx = W / 2 + (i - 2) * 8.4
        for j, wpx in enumerate(WIDTHS):
            x = cx + (j - 2.5) * 1.1
            wc = wpx * px + 2 * xc
            tools.append(groove(x, 23.5, 5.0, wc, d, 90.0))
            open_pts.append(V(x, 26.0, T - d / 2))
            row(f"G{round(d * 1000)}-{wpx}", "groove matrix", "open groove: width / depth limit, XYComp",
                wpx, wc, d, x, 26.0)
        text(f"{round(d * 1000)}", cx, 30.0)

    # one collection tree of the patch (trunk, via with plate-face mouth, two splits, four branches)
    t = tree.copy()
    t.transformShape(App.Placement(V(0, 0, T), App.Rotation(V(1, 0, 0), 180)).toMatrix())
    t.translate(V(0.5, 17.5, 0))
    tools.append(t)
    row("TREE", "patch tree", "junctions open, via open after washing (the patch's own geometry)",
        round(v["GrooveWidth"] / px), v["GrooveCAD"], v["GrooveDepth"], 0.5 + v["ViaRadialPos"], 17.5,
        f"trunk {round(v['TrunkWidth'] / px)} px, via {round(v['ViaDiameter'] / px)} px at x = "
        f"{0.5 + v['ViaRadialPos']:.2f}")

    # through-holes, with (M) and without (S) the widened mouth on the plate face
    for k, dpx in enumerate(HOLES):
        x = 19.2 + 3.0 * k
        dc = dpx * px + 2 * xc
        for lab, y, mouth in (("M", 19.0, dc + 2 * v["PlateGrow"]), ("S", 15.5, 0.0)):
            tools.append(hole(x, y, dc, T, mouth))
            open_pts += [V(x, y, z) for z in (0.01, T / 2, T - 0.01)]
            row(f"H{lab}{dpx}", "through-holes", "via / vent / wire hole: open, wire fit" +
                (", plate-face mouth (PlateGrow)" if mouth else ", no mouth"), dpx, dc, T, x, y)
        text(str(dpx), x, 21.7, size=1.6)
    text("M", 17.3, 19.0)
    text("S", 17.3, 15.5)

    # ribs between two grooves of the patch's branch width and depth
    wc = v["GrooveCAD"]
    for k, rpx in enumerate(RIBS):
        cx = 4.0 + 3.0 * k
        rc = rpx * px - 2 * xc
        for s in (-1, 1):
            tools.append(groove(cx + s * (wc + rc) / 2, 3.5, 5.0, wc, v["GrooveDepth"], 90.0))
            open_pts.append(V(cx + s * (wc + rc) / 2, 6.0, T - v["GrooveDepth"] / 2))
        rib_pts.append(V(cx, 6.0, T - v["GrooveDepth"] / 2))
        row(f"R{rpx}", "ribs", "thinnest resin rib between two grooves", rpx, rc, v["GrooveDepth"], cx, 6.0)
        text(str(rpx), cx, 9.9)

    # blind peg holes from the plate face (as in the patch), clearance per side 1..5 px
    for k, cpx in enumerate(CLEAR):
        x = 21.0 + 2.6 * k
        hd = v["PegDiameter"] + 2 * cpx * px
        dc = hd + 2 * xc
        tools.append(hole(x, 6.0, dc, v["PegHoleDepth"], dc + 2 * v["PlateGrow"]))
        open_pts += [V(x, 6.0, 0.01), V(x, 6.0, v["PegHoleDepth"] - 0.01)]
        rib_pts.append(V(x, 6.0, v["PegHoleDepth"] + 0.01))
        row(f"P{cpx}", "peg holes", "lid peg fit (FitClearance); hole floor printed over the hole (Z over-cure)",
            round(hd / px), dc, v["PegHoleDepth"], x, 6.0, f"clearance {cpx} px per side; open on the plate face")
        text(str(cpx), x, 8.9)

    # branch-width grooves in five directions (pixel staircase on slanted grooves)
    ox, oy = 35.5, 2.0
    for a in FAN:
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        tools.append(groove(ox + 2.5 * c, oy + 2.5 * s, 3.5, wc, v["GrooveDepth"], a))
        open_pts.append(V(ox + 4.25 * c, oy + 4.25 * s, T - v["GrooveDepth"] / 2))
        row(f"F{a:g}", "direction fan", "groove width vs direction", round(v["GrooveWidth"] / px), wc,
            v["GrooveDepth"], ox + 4.25 * c, oy + 4.25 * s)

    # engraving depth test: the number is its own depth in hundredths of a mm
    for k, (s, d) in enumerate(TEXT_TEST):
        y = 20.5 - 3.0 * k
        text(s, 41.0, y, depth=d, size=2.0)
        row(f"T{s}", "text depth", "legibility of engraved text", "", "", d, 41.0, y)

    plate = Part.makeBox(W, H, T)
    plate = plate.makeFillet(1.0, [e for e in plate.Edges if abs(e.BoundBox.ZLength - T) < 1e-9])
    tool = Part.makeCompound(tools + labels)
    coupon = plate.cut(tool).removeSplitter()

    key = Part.makeBox(8.0, 5.0, v["LidThick"])
    key = key.makeFillet(1.0, [e for e in key.Edges if abs(e.BoundBox.ZLength - v["LidThick"]) < 1e-9])
    key = key.fuse(Part.makeCylinder(v["PegCAD"] / 2, v["PegLength"] + eps, V(2.5, 2.5, v["LidThick"] - eps)))
    key = key.removeSplitter()
    row("KEY", "peg key", "one lid peg, printed like the lid", round(v["PegDiameter"] / px), v["PegCAD"],
        v["PegLength"], 2.5, 2.5, "separate part SL1_test_pegkey")
    App.closeDocument(tdoc.Name)

    R = {"coupon": {}, "pegkey": {}}
    for name, sh in (("coupon", coupon), ("pegkey", key)):
        bb = sh.BoundBox
        try:
            sh.check(True)
            bop = "ok"
        except Exception as e:
            bop = str(e)[:300]
        R[name] = {"valid": sh.isValid(), "solids": len(sh.Solids), "volume": sh.Volume, "faces": len(sh.Faces),
                   "bbox": [bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax], "bop": bop}
    R["removed_volume"] = plate.Volume - coupon.Volume
    R["tool_volume_in_plate"] = plate.common(tool).Volume
    open_pts += [V(0.5 + v["ViaRadialPos"], 17.5, z) for z in (0.01, T / 2, T - 0.01)]          # tree via
    R["open_points"] = [len(open_pts), sum(not coupon.isInside(p, 1e-7, True) for p in open_pts)]
    R["solid_points"] = [len(rib_pts), sum(coupon.isInside(p, 1e-7, False) for p in rib_pts)]   # ribs, hole floors
    R["sizes"] = {"coupon_mm": [W, H, T], "params_from": "cad/MFD_V2.FCStd",
                  "XYComp": xc, "PlateGrow": v["PlateGrow"], "PlateDepth": v["PlateDepth"]}

    edoc = App.newDocument("CouponExport")
    for stem, sh in (("SL1_test_coupon", coupon), ("SL1_test_pegkey", key)):
        o = edoc.addObject("Part::Feature", stem)
        o.Label = stem
        o.Shape = sh
        edoc.recompute()
        Import.export([o], os.path.join(OUT, f"{stem}.step"))
        m = MeshPart.meshFromShape(Shape=sh, LinearDeflection=0.002, AngularDeflection=0.15, Relative=False)
        for ext, fmt in (("stl", "STL"), ("3mf", "3MF")):
            m.write(Filename=os.path.join(OUT, f"{stem}.{ext}"), Format=fmt)
        R[stem + "_mesh"] = {"facets": m.CountFacets, "solid": m.isSolid(), "nonmanifold": m.hasNonManifolds(),
                             "components": m.countComponents(), "volume": m.Volume}
    App.closeDocument(edoc.Name)
    with open(os.path.join(OUT, "coupon_features.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(V2, "cad", "coupon_report.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)


try:
    main()
except Exception:
    import traceback
    with open(os.path.join(V2, "cad", "coupon_error.txt"), "w") as fh:
        fh.write(traceback.format_exc())
