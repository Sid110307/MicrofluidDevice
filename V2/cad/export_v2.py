"""Export the V2 parts to V2/export and read every file back (cad/export_report.json):
STEP AP214 and IGES of all parts in the assembly frame (skin face z = 0); print-ready STL and 3MF of the printed parts,
turned so the face that goes on the SL1 build plate lies at z = 0; STL and 3MF of the fluid domain in the assembly
frame; parameters.csv.  Run like build_v2.py (FreeCADCmd, V2_DIR set)."""
import collections
import csv
import json
import os
import time

import FreeCAD as App

# IGES B-rep mode (type 186 solids) is read once when the Part module loads, so set it before importing Part
PG = App.ParamGet("User parameter:BaseApp/Preferences/Mod/Part/IGES")
HAD, OLD = "BrepMode" in PG.GetBools(), PG.GetBool("BrepMode", False)
PG.SetBool("BrepMode", True)
import Import  # noqa: E402
import Mesh  # noqa: E402
import MeshPart  # noqa: E402
import Part  # noqa: E402

V2 = os.environ["V2_DIR"]
CAD, EXP = os.path.join(V2, "cad"), os.path.join(V2, "export")
LD, AD = 0.002, 0.15
V = App.Vector
# stem, file, body, face on the build plate (z in the assembly frame), turned over for printing
PARTS = [("MFD_V2_device", "MFD_V2.FCStd", "Device", "DevThick", True),
         ("MFD_V2_lid", "MFD_V2.FCStd", "Lid", "LidTop", True),
         ("MFD_V2_mask", "Mask_V2.FCStd", "Mask", "MaskBottom", False),
         ("MFD_V2_fluid_domain", "MFD_V2.FCStd", "FluidDomain", None, False)]
T0 = time.time()


def metrics(sh, bop=True):
    ob = sh.optimalBoundingBox(True, False)
    d = dict(valid=sh.isValid(), solids=len(sh.Solids), closed=all(s.isClosed() for s in sh.Shells),
             faces=len(sh.Faces), volume=sh.Volume if sh.Solids else 0.0, area=sh.Area,
             bbox=[round(x, 6) for x in (ob.XMin, ob.YMin, ob.ZMin, ob.XMax, ob.YMax, ob.ZMax)])
    if bop:
        try:
            sh.check(True)
            d["bop"] = "ok"
        except Exception as e:
            d["bop"] = str(e)[:300]
    return d


def plate_area(m):
    """Area of the mesh facets lying in z = 0 with the outward normal pointing down (contact with the build plate)."""
    return sum(f.Area for f in m.Facets if f.Normal.z < -0.999 and max(abs(p[2]) for p in f.Points) < 1e-6)


def main():
    os.makedirs(EXP, exist_ok=True)
    R = {"LD": LD, "AD": AD, "source": {}, "files": {}, "print": {}}
    docs, shapes, vals = {}, {}, {}
    for stem, fc, body, _, _ in PARTS:
        if fc not in docs:
            docs[fc] = App.openDocument(os.path.join(CAD, fc))
            sh = docs[fc].getObject("Params")
            r = 2
            while sh.getContents(f"A{r}"):
                vals.setdefault(sh.getContents(f"A{r}").lstrip("'"), float(sh.get(f"B{r}")))
                r += 1
        shapes[stem] = docs[fc].getObject(body).Shape.copy()
        R["source"][stem] = metrics(shapes[stem])
    vals["MaskBottom"] = vals["LidBase"] - vals["FlapThick"]

    rows = [("Name", "Unit", "Expression", "Comment", "Document")]
    for fc, d in docs.items():
        sh = d.getObject("Params")
        r = 2
        while sh.getContents(f"A{r}"):
            name = sh.getContents(f"A{r}").lstrip("'")
            if fc == "MFD_V2.FCStd" or not any(x[0] == name for x in rows):
                rows.append((name, sh.getContents(f"C{r}").lstrip("'"), sh.getContents(f"B{r}").lstrip("="),
                             sh.getContents(f"D{r}").lstrip("'"), fc))
            r += 1
    with open(os.path.join(EXP, "parameters.csv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    for fn in os.listdir(EXP):
        if fn.rsplit(".", 1)[-1].lower() in ("step", "igs", "stl", "3mf"):
            os.remove(os.path.join(EXP, fn))
    edoc = App.newDocument("ExportV2")
    for stem, _, _, plate, flip in PARTS:
        sh = shapes[stem]
        o = edoc.addObject("Part::Feature", stem)
        o.Label = stem
        o.Shape = sh
        edoc.recompute()
        for ext in ("step", "igs"):
            Import.export([o], os.path.join(EXP, f"{stem}.{ext}"))
        out = sh
        name = stem
        if plate:
            z = vals[plate]
            pl = App.Placement(V(0, 0, z), App.Rotation(V(1, 0, 0), 180)) if flip else App.Placement(V(0, 0, -z), App.Rotation())
            out = sh.copy()
            out.transformShape(pl.toMatrix())
            name = stem + "_print"
            R["print"][name] = {"plate_face_z_assembly": z, "turned_over": flip}
        m = MeshPart.meshFromShape(Shape=out, LinearDeflection=LD, AngularDeflection=AD, Relative=False)
        for ext, fmt in (("stl", "STL"), ("3mf", "3MF")):
            m.write(Filename=os.path.join(EXP, f"{name}.{ext}"), Format=fmt)

    for fn in sorted(os.listdir(EXP)):
        p = os.path.join(EXP, fn)
        ext = fn.rsplit(".", 1)[-1].lower()
        if ext in ("step", "igs"):
            d = metrics(Part.read(p))
            if ext == "igs":
                c = collections.Counter()
                lines = [l for l in open(p, errors="replace").readlines() if len(l) >= 73 and l[72] == "D"]
                for i in range(0, len(lines), 2):
                    c[int(lines[i][0:8])] += 1
                d["iges_entity_types"] = dict(sorted(c.items()))
            else:
                txt = open(p, errors="replace").read()
                d["schema_ap214"] = "AUTOMOTIVE_DESIGN" in txt[:6000]
                d["unit_mm"] = "SI_UNIT(.MILLI.,.METRE.)" in txt.replace(" ", "")
                d["product_named"] = f"PRODUCT('{fn[:-5]}'" in txt.replace(" ", "")
        elif ext in ("stl", "3mf"):
            m = Mesh.Mesh(p)
            bb = m.BoundBox
            d = dict(facets=m.CountFacets, solid=m.isSolid(), nonmanifold=m.hasNonManifolds(),
                     components=m.countComponents(), volume=m.Volume,
                     bbox=[bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax])
            if fn.rsplit(".", 1)[0] in R["print"]:
                d["plate_contact_mm2"] = plate_area(m)
        else:
            continue
        d["bytes"] = os.path.getsize(p)
        R["files"][fn] = d
    R["elapsed_s"] = time.time() - T0
    with open(os.path.join(CAD, "export_report.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1, default=str)


try:
    main()
except Exception:
    import traceback
    with open(os.path.join(CAD, "export_error.txt"), "w") as fh:
        fh.write(traceback.format_exc())
finally:
    if HAD:
        PG.SetBool("BrepMode", OLD)
    else:
        PG.RemBool("BrepMode")
