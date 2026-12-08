"""Slice the V2 model (cad/*.FCStd) and the V1 model (CAD/MFD.FCStd, read from the archive, not opened or changed) into
2D outlines for make_images.py.  Run like build_v2.py (FreeCADCmd, V2_DIR set); writes cad/image_data.json."""
import json
import math
import os
import zipfile

import FreeCAD as App
import Part

V2 = os.environ["V2_DIR"]
CAD = os.path.join(V2, "cad")
V1_FCSTD = os.path.join(os.path.dirname(V2), "CAD", "MFD.FCStd")
CUT_V1 = 90.0          # section plane of V1 through the centre [deg]


def pts(w, xy):
    return [[round(c, 5) for c in xy(p)] for p in w.discretize(QuasiDeflection=0.0005)]


def plan(wires):
    return [pts(w, lambda p: (p.x, p.y)) for w in wires]


def hslice(sh, z):
    return plan(sh.slice(App.Vector(0, 0, 1), z))


def vsection(sh, ang):
    a = math.radians(ang)
    u = (math.cos(a), math.sin(a))
    ws = sh.slice(App.Vector(-u[1], u[0], 0), 0.0)
    return [pts(w, lambda p: (p.x * u[0] + p.y * u[1], p.z)) for w in ws]


def skin_faces(flu):
    out = []
    for f in flu.Faces:
        bb = f.BoundBox
        if abs(bb.ZMin) < 1e-6 and abs(bb.ZMax) < 1e-6:
            out += plan(f.Wires)
    return out


def v1_shapes():
    """V1 device (Body) and its sweat path: plain disc - Body - the ring the edge fillet removed."""
    sh = {}
    with zipfile.ZipFile(V1_FCSTD) as z:
        for name in ("Body", "Pad", "Pocket001", "Fillet"):
            s = Part.Shape()
            s.importBrepFromString(z.read(f"{name}.Shape.brp").decode("latin-1"))
            sh[name] = s
    rim = sh["Pocket001"].cut(sh["Fillet"])
    return sh["Body"], sh["Pad"].cut(sh["Body"]).cut(rim).removeSplitter()


def main():
    doc = App.openDocument(os.path.join(CAD, "MFD_V2.FCStd"))
    v = {a: float(doc.getObject("Params").get(a)) for a in (
        "DevThick", "ChamberDepth", "Ceiling", "RecessDepth", "LidBase", "LidTop", "UnitAngle", "PegLength", "Units",
        "PegRadialPos", "PegAngle", "WireRadialPos", "RecessRotation", "ViaRadialPos", "ChamberRadius", "LidRadius",
        "GlueInnerR", "GlueOuterR", "GrooveEnd", "GrooveDepth", "RecessRadius", "PlateDepth")}
    dev, lid, flu = (doc.getObject(n).Shape.copy() for n in ("Device", "Lid", "FluidDomain"))
    App.closeDocument(doc.Name)
    cut_v2 = 90.0 + v["UnitAngle"] / 8          # along a second-level branch, through a trunk, via and wire hole
    D = {"cut": {"v1": CUT_V1, "v2": cut_v2}, "z": v}
    D["v2"] = {"skin": skin_faces(flu), "vias": hslice(flu, v["DevThick"] / 2),
               "chamber": hslice(flu, v["DevThick"] + v["ChamberDepth"] / 2),
               "pockets": hslice(flu, v["Ceiling"] + v["RecessDepth"] / 2),
               "lid_mid": hslice(lid, (v["Ceiling"] + v["RecessDepth"] + v["LidTop"]) / 2),
               "lid_glue": hslice(lid, v["LidBase"] + 0.05), "pegs": hslice(lid, v["LidBase"] - v["PegLength"] / 2),
               "dev_top": hslice(dev, v["DevThick"] - 0.3),
               "sec_dev": vsection(dev, cut_v2), "sec_flu": vsection(flu, cut_v2), "sec_lid": vsection(lid, cut_v2)}
    dev1, flu1 = v1_shapes()
    D["v1"] = {"skin": skin_faces(flu1), "sec_dev": vsection(dev1, CUT_V1), "sec_flu": vsection(flu1, CUT_V1),
               "fluid_volume": flu1.Volume, "fluid_solids": len(flu1.Solids)}
    c = Part.read(os.path.join(V2, "print_test", "SL1_test_coupon.step"))
    bb = c.BoundBox
    D["coupon"] = {"size": [bb.XMax, bb.YMax, bb.ZMax], "top": hslice(c, bb.ZMax - 0.02), "mid": hslice(c, bb.ZMax / 2)}
    with open(os.path.join(CAD, "image_data.json"), "w", encoding="utf-8") as fh:
        json.dump(D, fh)


try:
    main()
except Exception:
    import traceback
    with open(os.path.join(CAD, "image_data_error.txt"), "w") as fh:
        fh.write(traceback.format_exc())
