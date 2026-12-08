"""Compose V2/export/VALIDATION.txt from cad_report.json, export_report.json, coupon_report.json and trimesh checks of
the meshes.  Run with the simulation Python (needs trimesh):  python make_validation.py"""
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
EXP, PT = V2 / "export", V2 / "print_test"
sys.path.insert(0, str(V2 / "sim"))
from config import v2_params  # noqa: E402
from geometry import derived  # noqa: E402

CR = json.loads((HERE / "cad_report.json").read_text(encoding="utf-8"))
ER = json.loads((HERE / "export_report.json").read_text(encoding="utf-8"))
KR = json.loads((HERE / "coupon_report.json").read_text(encoding="utf-8"))
STEMS = ["MFD_V2_device", "MFD_V2_lid", "MFD_V2_mask", "MFD_V2_fluid_domain"]
MESHES = ["MFD_V2_device_print", "MFD_V2_lid_print", "MFD_V2_mask_print", "MFD_V2_fluid_domain"]
OUT = []
P = OUT.append


def read_3mf(p):
    with zipfile.ZipFile(p) as z:
        model = next(n for n in z.namelist() if n.lower().endswith(".model"))
        root = ET.fromstring(z.read(model))
    ns = root.tag.split("}")[0].strip("{")
    q = lambda t: f"{{{ns}}}{t}"
    parts = []
    for obj in root.iter(q("object")):
        mesh = obj.find(q("mesh"))
        V = np.array([[float(v.get(c)) for c in "xyz"] for v in mesh.find(q("vertices"))])
        F = np.array([[int(t.get(c)) for c in ("v1", "v2", "v3")] for t in mesh.find(q("triangles"))])
        parts.append(trimesh.Trimesh(V, F, process=True))
    return trimesh.util.concatenate(parts), root.get("unit")


def iges_units(path):
    """Unit flag and unit name (global parameters 14 and 15) of an IGES file."""
    g = "".join(l[:72] for l in open(path, errors="replace") if len(l) > 72 and l[72] == "G")
    out, i = [], 0
    while i < len(g) and len(out) < 15:
        j = i
        while j < len(g) and g[j].isdigit():
            j += 1
        if j > i and j < len(g) and g[j] == "H":
            n = int(g[i:j])
            out.append(g[j + 1:j + 1 + n])
            i = j + 1 + n
        else:
            k = min([x for x in (g.find(",", i), g.find(";", i)) if x >= 0] or [len(g)])
            out.append(g[i:k].strip())
            i = k
        i += 1
    return out[13], out[14]


def bbox_txt(b):
    x0, y0, z0, x1, y1, z1 = (round(c, 6) + 0.0 for c in b)
    if abs(x0 + x1) < 1e-3 and abs(y0 + y1) < 1e-3 and abs(x1 - y1) < 1e-3:
        return f"XY +-{x1:.4g}, Z {z0:.4g}..{z1:.4g}"
    return f"X {x0:.3f}..{x1:.3f} Y {y0:.3f}..{y1:.3f} Z {z0:.4g}..{z1:.4g}"


def mesh_row(path, ref_volume):
    if path.suffix == ".stl":
        m = trimesh.load(path, force="mesh")
        with open(path, "rb") as f:
            hdr = f.read(84)
        unit = "binary STL (mm)" if path.stat().st_size == 84 + 50 * int.from_bytes(hdr[80:84], "little") else "ASCII STL"
    else:
        m, u = read_3mf(path)
        unit = f'3MF unit="{u}"'
    genus = (2 * m.body_count - m.euler_number) // 2
    ok = m.is_watertight and m.is_winding_consistent and m.body_count == 1
    return ok, genus, (f"{path.name:<31}{path.stat().st_size:>9} {len(m.faces):>9} {'yes' if m.is_watertight else 'NO':>10}"
                       f" {'yes' if m.is_winding_consistent else 'NO':>7} {m.body_count:>6} {genus:>5} {m.volume:>12.6f}"
                       f"  {100 * (m.volume / ref_volume - 1):+.4f}%  {unit}")


def main():
    p = v2_params()
    g = derived(p)
    F, src, prn = ER["files"], ER["source"], ER["print"]
    v = CR["params"]
    n = int(v["Units"])
    P("MFD V2 for the Original Prusa SL1 - CAD export validation")
    P(f"FreeCAD 1.1 / OpenCASCADE for the B-rep build and re-import, trimesh {trimesh.__version__} for the meshes. "
      "Units: mm, mm2, mm3 (1 mm3 = 1 uL).")
    P("Every file below was read back from disk after export. Source: V2/cad/MFD_V2.FCStd and Mask_V2.FCStd, built by")
    P("V2/cad/build_v2.py and exported by V2/cad/export_v2.py; test coupon built by V2/print_test/build_coupon.py.")
    P("")
    P("1  B-rep files, assembly frame (skin face z = 0, patch top face z = 1, lid on top), re-imported")
    P(f"{'file':<26}{'bytes':>9} valid solids closed faces {'volume':>12} {'source':>12}  {'bounding box':<34}BOP check")
    bops = []
    for s in STEMS:
        for ext in ("step", "igs"):
            fn = f"{s}.{ext}"
            d = F[fn]
            bops.append(d["bop"] == "ok")
            P(f"{fn:<26}{d['bytes']:>9} {'yes' if d['valid'] else 'NO':>5} {d['solids']:>6} {'yes' if d['closed'] else 'NO':>6}"
              f" {d['faces']:>5} {d['volume']:>12.6f} {src[s]['volume']:>12.6f}  {bbox_txt(d['bbox']):<34}"
              f"{'ok' if d['bop'] == 'ok' else 'FLAGGED'}")
    steps = [F[f"{s}.step"] for s in STEMS]
    P("STEP headers: " + ("all files FILE_SCHEMA AUTOMOTIVE_DESIGN (AP214), length unit SI_UNIT(.MILLI.,.METRE.), "
                          "one PRODUCT named after the file" if all(d["schema_ap214"] and d["unit_mm"] and d["product_named"]
                                                                   for d in steps) else "CHECK FAILED"))
    ig = [F[f"{s}.igs"]["iges_entity_types"] for s in STEMS]
    units = {iges_units(EXP / f"{s}.igs") for s in STEMS}
    P("IGES: global units " + ", ".join(f"flag {u} ({nm})" for u, nm in sorted(units)) + "; "
      + ("one type-186 manifold solid B-rep entity per file" if all(t.get("186") == 1 for t in ig) else f"entity types {ig}"))
    dvol = max(abs(F[f"{s}.{e}"]["volume"] - src[s]["volume"]) for s in STEMS for e in ("step", "igs"))
    P(f"Largest volume change through STEP/IGES: {dvol:.1e} mm3. OCC strict BOP check after re-import: "
      + ("passes for every file." if all(bops) else "see the flags above."))
    P("Fusion 360 / Inventor: open the .step files (IGES as fallback); they come in as one solid each, in mm.")
    P("")
    P(f"2  Meshes (FreeCAD MeshPart, linear deflection {ER['LD']} mm, angular deflection {ER['AD']} rad)")
    P("Print files (*_print) are turned so that the face printed on the SL1 build plate lies at z = 0: patch top")
    P("face down (skin side up, towards the vat), lid top face down, mask flap down. The fluid domain is in the")
    P("assembly frame.")
    P(f"{'file':<31}{'bytes':>9} {'triangles':>9} watertight winding bodies genus {'volume':>12}  vs B-rep  unit")
    genus, oks = {}, []
    for s in MESHES:
        ref = src[s.replace("_print", "")]["volume"]
        for ext in ("stl", "3mf"):
            ok, gen, line = mesh_row(EXP / f"{s}.{ext}", ref)
            oks.append(ok)
            genus[s] = gen
            P(line)
    fc_ok = all(F[f"{s}.stl"]["solid"] and not F[f"{s}.stl"]["nonmanifold"] and F[f"{s}.stl"]["components"] == 1
                for s in MESHES)
    P("FreeCAD Mesh check on all STL files: " + ("solid, no non-manifold edges, 1 component." if fc_ok else "FAILED"))
    P(f"Genus (through-holes): patch {genus['MFD_V2_device_print']} = {n} vias (peg holes are blind); lid "
      f"{genus['MFD_V2_lid_print']} = vent + 2 wire holes; mask {genus['MFD_V2_mask_print']} = 2 windows + 2 peg "
      f"clearance holes; fluid domain {genus['MFD_V2_fluid_domain']} = tree-shaped, no closed loops.")
    for s in MESHES[:3]:
        d = F[f"{s}.stl"]
        P(f"  {s}: z {d['bbox'][2]:.4f}..{d['bbox'][5]:.4f} mm, contact with the build plate {d['plate_contact_mm2']:.2f} mm2 "
          f"(plate face at z = {prn[s]['plate_face_z_assembly']:g} in the assembly frame"
          f"{', turned over' if prn[s]['turned_over'] else ''})")
    P("")
    b, o, a = CR["breakdown"], CR["openings"], CR["breakdown"]["analytic"]
    P("3  Fluid domain (MFD_V2_fluid_domain): printed sizes, built additively from the same parameters")
    P(f"{'region':<44}{'CAD volume':>12}  analytic / check")
    rows = [("grooves (z < GrooveDepth)", b["V_grooves"], f"{n} x {g['V_groove']:.6f} = {n * g['V_groove']:.6f} "
             f"(planform raster, sim; {100 * (n * g['V_groove'] / b['V_grooves'] - 1):+.3f}%)"),
            ("vias incl. widened mouths", b["V_vias"], f"{a['V_vias']:.6f}"),
            ("sensing chamber (in the lid)", b["V_chamber"], f"{a['V_chamber']:.6f}"),
            ("electrode pockets (2 half-discs)", b["V_recess"], f"{a['V_recess']:.6f}"),
            ("vent incl. mouth", b["V_vent"], f"{a['V_vent']:.6f}"),
            ("total", b["V_total"], f"1 solid, {CR['fluid']['faces']} faces, valid, BOP {CR['fluid']['bop']}")]
    for name, val, note in rows:
        P(f"{name:<44}{val:>12.6f}  {note}")
    P(f"Sweat path to the electrode (grooves + vias + chamber ring outside the pockets): CAD "
      f"{b['V_grooves'] + b['V_vias'] + g['V_ring_el']:.4f} uL, sim {g['V_dead']:.4f} uL.")
    P(f"Openings (planar faces of the solid): skin z = 0: {o['skin_faces']} faces (one per tree), "
      f"{o['A_skin_open']:.4f} mm2; sim planform {g['A_open']:.4f} mm2 ({100 * (g['A_open'] / o['A_skin_open'] - 1):+.3f}%).")
    P(f"  lid top z = {v['LidTop']:g}: vent mouth {', '.join(f'{x:.4f}' for x in o['vent_top'])} mm2. No other openings.")
    P("")
    bal, j, pf = CR["balance"], CR["junctions"], CR["peg_fit"]
    P("4  Patch, lid, mask")
    for k, lab in (("device", "Patch (MFD_V2_device)"), ("lid", "Lid (MFD_V2_lid)"), ("mask", "Mask (MFD_V2_mask)")):
        d = CR[k]
        P(f"{lab}: {d['volume']:.6f} mm3, {d['faces']} faces, valid {d['valid']}, {d['solids']} solid, BOP {d['bop']}.")
    P(f"Rounded disc {bal['disc_rounded']:.6f} = patch {bal['device']:.6f} + CAD cavities {bal['device_cavities']:.6f} "
      f"(cavities include the over-cure compensation and the peg holes).")
    P(f"Fluid domain outside the patch cavities: {bal['fluid_outside_cavities']:.2g} mm3 (the printed-size sweat path "
      "lies inside the CAD cavities).")
    P(f"Overlaps: patch/fluid {bal['device_fluid_overlap']:.2g}, lid/fluid {bal['lid_fluid_overlap']:.2g}, "
      f"patch/lid {bal['device_lid_overlap']:.2g}, mask/lid {bal['mask_lid_overlap']:.2g} mm3.")
    worst = min(u["wall_clearance_mm"] for u in j["units"])
    P(f"Junctions: a polyline through every groove of every tree (4 branch ends -> splits -> trunk -> via -> chamber ->")
    P(f"  centre -> vent) stays inside the fluid and never touches the patch or the lid: {j['units_open']}/{len(j['units'])} "
      f"trees open, smallest clearance {worst:.3f} mm (path at mid groove depth).")
    P(f"  Wire holes: open from the pocket to the lid top, clearance {min(j['wire_clearance_mm']):.3f} mm around the axis.")
    P(f"Lid pegs: {len(pf['pegs'])} pegs, coaxial with the patch holes within {pf['axis_offset_mm']:.1e} mm; radial gap "
      f"{pf['radial_gap_cad_mm']:.4f} mm in the CAD (= FitClearance + 2 x XYComp); peg tip "
      f"{pf['tip_to_hole_floor_mm']:.2f} mm above the hole floor.")
    P("")
    P("5  FreeCAD files")
    errs = [v_ for k_, v_ in CR.items() if k_.startswith("feature_errors")]
    flat = [x for e in errs for x in (e.values() if all(isinstance(y, dict) for y in e.values()) else [e])]
    P("Feature errors after the build and after re-open: " + ("none." if not any(flat) else json.dumps(errs)))
    P("Re-open + recompute of every feature: " + "; ".join(
        f"{k} {'identical' if r['same'] else 'CHANGED'} ({r['after'][0]:.6f} mm3, {r['after'][1]} faces)"
        for k, r in CR["reopen"].items()) + ".")
    P("All positions and sizes are expressions on the Params spreadsheet (sizes as printed; the CAD adds XYComp to")
    P("every cavity and takes it off every peg); every feature is attached to its body's origin planes. Patterned")
    P("bars are sketch-based so that the polar patterns copy them exactly.")
    P("")
    P("6  SL1 test coupon (V2/print_test)")
    for k, lab in (("coupon", "SL1_test_coupon"), ("pegkey", "SL1_test_pegkey")):
        d = KR[k]
        bb = d["bbox"]
        P(f"{lab}: {d['volume']:.4f} mm3, valid {d['valid']}, {d['solids']} solid, BOP {d['bop']}, "
          f"{bb[3] - bb[0]:.2f} x {bb[4] - bb[1]:.2f} x {bb[5] - bb[2]:.2f} mm, z from {bb[2]:.3f}.")
    P(f"Probe points inside every groove, hole and the tree's via: {KR['open_points'][1]}/{KR['open_points'][0]} open; "
      f"probe points in every rib and above every peg-hole floor: {KR['solid_points'][1]}/{KR['solid_points'][0]} in resin.")
    pt_ok = []
    for s in ("SL1_test_coupon", "SL1_test_pegkey"):
        for ext in ("stl", "3mf"):
            ok, gen, line = mesh_row(PT / f"{s}.{ext}", KR["coupon" if "coupon" in s else "pegkey"]["volume"])
            pt_ok.append(ok)
            P(line)
    (EXP / "VALIDATION.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))
    print("meshes ok:", all(oks) and all(pt_ok))


if __name__ == "__main__":
    main()
