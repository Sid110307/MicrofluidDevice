"""Build MFD_V2.FCStd (Params sheet; Device, Lid, FluidDomain bodies) and Mask_V2.FCStd, check them, write cad_report.json.
Run:  set V2_DIR=<repo>/V2  then  FreeCADCmd -c "exec(open(r'<repo>/V2/cad/build_v2.py').read())"
Every feature is attached to its body's origin planes; positions and sizes are expressions on the Params sheet.
Sizes on the sheet are as printed; the CAD adds XYComp to every cavity and takes it off every peg."""
import json
import math
import os
import re
import time

import FreeCAD as App
import Part
import Sketcher

V = App.Vector
V2 = os.environ["V2_DIR"]
CAD = os.path.join(V2, "cad")
LOG = open(os.environ.get("OUTF", os.path.join(CAD, "build_log.txt")), "w", encoding="utf-8")
T0 = time.time()


def log(*a):
    LOG.write(f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a) + "\n")
    LOG.flush()


# alias, value or =expression, unit, meaning
PARAMS = [
    ("Pixel", "0.04725", "mm", "Original Prusa SL1 LCD pixel (120.96 mm / 2560)"),
    ("Layer", "0.025", "mm", "print layer height"),
    ("XYComp", "=Pixel", "mm", "sideways over-cure per side: added to every cavity, taken off every peg (test coupon)"),
    ("FitClearance", "=2 * Pixel", "mm", "printed gap per side between a lid peg and its hole in the patch (test coupon)"),
    ("PlateGrow", "=4 * Pixel", "mm", "extra widening per side where a hole reaches the face printed on the build plate"),
    ("PlateDepth", "=6 * Layer", "mm", "depth of that widening (the over-exposed first layers)"),
    ("Eps", "0.05", "mm", "cutting tools run this far past the faces they open"),
    ("DevRadius", "15", "mm", "device radius (diameter 30)"),
    ("DevThick", "1", "mm", "device thickness; skin face z = 0, top face z = DevThick"),
    ("DevFillet", "0.5", "mm", "rounded skin-side edge"),
    ("Units", "16", "count", "identical collection trees"),
    ("UnitAngle", "=360 / Units", "deg", "angle per tree"),
    ("GrooveWidth", "=12 * Pixel", "mm", "branch groove width, printed"),
    ("TrunkWidth", "=12 * Pixel", "mm", "trunk groove width, printed"),
    ("GrooveDepth", "0.1", "mm", "depth of every groove, open to the skin (whole layers)"),
    ("GrooveCAD", "=GrooveWidth + 2 * XYComp", "mm", "branch groove width in the CAD"),
    ("TrunkCAD", "=TrunkWidth + 2 * XYComp", "mm", "trunk groove width in the CAD"),
    ("TrunkStart", "2", "mm", "inner end of each trunk"),
    ("Split1Radius", "3.95", "mm", "trunk splits into 2 branches here"),
    ("Split2Radius", "7.85", "mm", "each branch splits into 2 here"),
    ("GrooveEnd", "14", "mm", "outer end of the grooves (0.5 mm inside the rounded edge)"),
    ("Branch1Angle", "=UnitAngle / 4", "deg", "first-level branch angle from its trunk"),
    ("Branch2Angle", "=UnitAngle / 8", "deg", "second-level branch angle from its parent"),
    ("Arc1Half", "=Branch1Angle + GrooveCAD / 4 / Split1Radius * 180 / pi", "deg", "half span of the first split arc (CAD)"),
    ("Arc2Half", "=Branch2Angle + GrooveCAD / 4 / Split2Radius * 180 / pi", "deg", "half span of the second split arc (CAD)"),
    ("Arc1HalfP", "=Branch1Angle + GrooveWidth / 4 / Split1Radius * 180 / pi", "deg", "the same, printed size (fluid)"),
    ("Arc2HalfP", "=Branch2Angle + GrooveWidth / 4 / Split2Radius * 180 / pi", "deg", "the same, printed size (fluid)"),
    ("ViaDiameter", "=10 * Pixel", "mm", "via diameter, printed: straight hole from the trunk floor to the top face"),
    ("ViaCAD", "=ViaDiameter + 2 * XYComp", "mm", "via diameter in the CAD"),
    ("ViaExit", "=ViaDiameter + 2 * PlateGrow", "mm", "via end at the top face, printed"),
    ("ViaExitCAD", "=ViaExit + 2 * XYComp", "mm", "the same in the CAD"),
    ("ViaRadialPos", "3.1", "mm", "via position on each trunk"),
    ("PegDiameter", "=13 * Pixel", "mm", "lid centring peg diameter, printed"),
    ("PegCAD", "=PegDiameter - 2 * XYComp", "mm", "peg diameter in the CAD"),
    ("PegLength", "0.3", "mm", "peg length below the lid underside"),
    ("PegRadialPos", "4.6", "mm", "peg position (between the chamber and the glue groove)"),
    ("PegAngle", "=UnitAngle / 2", "deg", "first peg direction, midway between two trees; the second is opposite"),
    ("PegHole", "=PegDiameter + 2 * FitClearance", "mm", "peg hole diameter in the device top face, printed"),
    ("PegHoleCAD", "=PegHole + 2 * XYComp", "mm", "the same in the CAD"),
    ("PegHoleExitCAD", "=PegHoleCAD + 2 * PlateGrow", "mm", "peg hole mouth at the top face, CAD"),
    ("PegHoleDepth", "0.6", "mm", "blind peg hole depth (room for resin cured into the hole floor)"),
    ("LidRadius", "6", "mm", "lid radius"),
    ("LidThick", "0.8", "mm", "lid thickness"),
    ("LidBase", "=DevThick", "mm", "lid underside height (rests on the device top face)"),
    ("LidTop", "=LidBase + LidThick", "mm", "lid top (wick side)"),
    ("ChamberRadius", "3.75", "mm", "sensing chamber radius (recess in the lid underside)"),
    ("ChamberDepth", "0.2", "mm", "sensing chamber height"),
    ("ChamberCAD", "=ChamberRadius + XYComp", "mm", "chamber radius in the CAD"),
    ("Ceiling", "=LidBase + ChamberDepth", "mm", "chamber ceiling height"),
    ("RecessRadius", "2.25", "mm", "electrode pocket radius (two half-discs in the chamber ceiling)"),
    ("RecessDepth", "0.05", "mm", "electrode pocket depth above the ceiling"),
    ("RecessRib", "=20 * Pixel", "mm", "rib between the two electrode pockets (carries the vent)"),
    ("RecessRotation", "90", "deg", "direction pocket A faces"),
    ("RecessCAD", "=RecessRadius + XYComp", "mm", "pocket radius in the CAD"),
    ("RibCAD", "=RecessRib - 2 * XYComp", "mm", "rib width in the CAD"),
    ("VentDiameter", "=12 * Pixel", "mm", "central vent / outlet into the wick, printed"),
    ("VentCAD", "=VentDiameter + 2 * XYComp", "mm", "vent diameter in the CAD"),
    ("VentExit", "=VentDiameter + 2 * PlateGrow", "mm", "vent mouth at the lid top, printed"),
    ("VentExitCAD", "=VentExit + 2 * XYComp", "mm", "the same in the CAD"),
    ("WireDiameter", "=9 * Pixel", "mm", "electrode wire hole, printed (wire up to 0.25 mm)"),
    ("WireCAD", "=WireDiameter + 2 * XYComp", "mm", "wire hole diameter in the CAD"),
    ("WireExitCAD", "=WireCAD + 2 * PlateGrow", "mm", "wire hole mouth at the lid top, CAD"),
    ("WireRadialPos", "1.4", "mm", "wire hole position on each pocket axis"),
    ("GlueInnerR", "5", "mm", "glue groove inner radius (lid underside), printed"),
    ("GlueOuterR", "5.5", "mm", "glue groove outer radius, printed"),
    ("GlueDepth", "0.15", "mm", "glue groove depth"),
]
MASK_COPY = ["Pixel", "Layer", "XYComp", "Eps", "DevThick", "LidBase", "LidRadius", "ChamberRadius", "ChamberDepth",
             "RecessRadius", "RecessRib", "RecessRotation", "RecessCAD", "RibCAD", "Units", "UnitAngle", "PegDiameter",
             "PegRadialPos", "PegAngle", "PegLength"]
MASK_PARAMS = [p for p in PARAMS if p[0] in MASK_COPY] + [
    ("MaskClear", "=2 * Pixel", "mm", "printed gap per side, mask plug in the lid chamber"),
    ("PlugCAD", "=ChamberRadius - MaskClear - XYComp", "mm", "plug radius in the CAD"),
    ("FlapThick", "0.5", "mm", "flap thickness (rests on the lid underside)"),
    ("PegClearCAD", "=PegDiameter + 6 * Pixel + 2 * XYComp", "mm", "flap holes for the lid pegs, CAD"),
]


def X(e):
    return re.sub(r"\b([A-Z]\w*)", r"Params.\1", e)


def evaluate(params):
    vals = {}
    for a, v, _, _ in params:
        vals[a] = eval(v[1:], {"pi": math.pi}, vals) if v.startswith("=") else float(v)
    return vals


def make_sheet(doc, params):
    sh = doc.addObject("Spreadsheet::Sheet", "Params")
    for col, head in zip("ABCD", ("Parameter", "Value", "Unit", "Meaning")):
        sh.set(f"{col}1", head)
    for i, (a, v, u, m) in enumerate(params, 2):
        sh.set(f"A{i}", a)
        sh.set(f"B{i}", v)
        sh.setAlias(f"B{i}", a)
        sh.set(f"C{i}", "'" + u)
        sh.set(f"D{i}", "'" + m)
    return sh


class Builder:
    def __init__(self, body, vals, prefix=""):
        self.b, self.v, self.p = body, vals, prefix

    def num(self, e):
        f = {"pi": math.pi, "cos": lambda a: math.cos(math.radians(a)), "sin": lambda a: math.sin(math.radians(a))}
        return float(eval(e, f, self.v))

    def org(self, role):
        return next(o for o in self.b.Origin.OriginFeatures if o.Role == role)

    def _set(self, f, prop, e):
        try:
            setattr(f, prop, float(e))
        except ValueError:
            f.setExpression(prop, X(e))

    def _place(self, f, base, yaw=None):
        f.AttachmentSupport = [(self.org("XY_Plane"), "")]
        f.MapMode = "FlatFace"
        f.AttachmentOffset = App.Placement(V(*[self.num(e) for e in base]),
                                           App.Rotation(V(0, 0, 1), self.num(yaw) if yaw else 0.0))
        for ax, e in zip("xyz", base):
            try:
                float(e)
            except ValueError:
                f.setExpression(f".AttachmentOffset.Base.{ax}", X(e))
        if yaw:
            f.setExpression(".AttachmentOffset.Rotation.Angle", X(yaw))

    def _new(self, kind, add, name, label):
        f = self.b.newObject(f"PartDesign::{'Additive' if add else 'Subtractive'}{kind}", self.p + name)
        f.Label = label
        return f

    @staticmethod
    def polar(r, ang):
        return f"({r}) * cos({ang})", f"({r}) * sin({ang})"

    def box(self, name, label, add, L, W, H, base, yaw=None):
        f = self._new("Box", add, name, label)
        self._place(f, base, yaw)
        for p, e in (("Length", L), ("Width", W), ("Height", H)):
            self._set(f, p, e)
        return f

    def radial(self, name, label, add, s0, s1, hw, z0, z1):
        """Straight groove along +X from radius s0 to s1, half width hw, z0..z1."""
        return self.box(name, label, add, f"({s1}) - ({s0})", f"2 * ({hw})", f"({z1}) - ({z0})", (s0, f"-({hw})", z0))

    def bar(self, name, label, add, ang, s0, s1, hw):
        """Groove bar along direction ang (sketch + Pocket/Pad, so it keeps the body placement and patterns exactly)."""
        sk = self.b.newObject("Sketcher::SketchObject", self.p + name + "Sketch")
        sk.AttachmentSupport = [(self.org("XY_Plane"), "")]
        sk.MapMode = "FlatFace"
        z = "0" if add else "GrooveDepth"
        sk.AttachmentOffset = App.Placement(V(0, 0, self.num(z)), App.Rotation(V(0, 0, 1), self.num(ang)))
        if not add:
            sk.setExpression(".AttachmentOffset.Base.z", X(z))
        sk.setExpression(".AttachmentOffset.Rotation.Angle", X(ang))
        x0, x1, h = self.num(s0), self.num(s1), self.num(hw)
        pts = [V(x0, -h, 0), V(x1, -h, 0), V(x1, h, 0), V(x0, h, 0)]
        sk.addGeometry([Part.LineSegment(pts[i], pts[(i + 1) % 4]) for i in range(4)], False)
        C = Sketcher.Constraint
        sk.addConstraint([C("Coincident", i, 2, (i + 1) % 4, 1) for i in range(4)]
                         + [C("Horizontal", 0), C("Horizontal", 2), C("Vertical", 1), C("Vertical", 3)])
        self._dim(sk, C("DistanceX", -1, 1, 0, 1, x0), s0)
        self._dim(sk, C("DistanceX", 0, 1, 0, 2, x1 - x0), f"({s1}) - ({s0})")
        self._dim(sk, C("DistanceY", 0, 1, -1, 1, h), hw)
        self._dim(sk, C("DistanceY", 1, 1, 1, 2, 2 * h), f"2 * ({hw})")
        return self.extrude(name, label, add, sk, "GrooveDepth" if add else "GrooveDepth + Eps")

    def extrude(self, name, label, add, sk, length):
        f = self.b.newObject("PartDesign::Pad" if add else "PartDesign::Pocket", self.p + name)
        f.Label = label
        f.Profile = sk
        f.Type = "Length"
        self._set(f, "Length", length)
        sk.Visibility = False
        return f

    def cyl(self, name, label, add, D, z0, z1, at=("0", "0"), angle=None, yaw=None):
        """Cylinder of diameter D from z0 to z1 (angle 180: half cylinder turned by yaw)."""
        f = self._new("Cylinder", add, name, label)
        self._place(f, (at[0], at[1], z0), yaw)
        self._set(f, "Radius", f"({D}) / 2")
        self._set(f, "Height", f"({z1}) - ({z0})")
        if angle:
            f.Angle = angle
        return f

    def _dim(self, sk, c, e):
        i = sk.addConstraint(c)
        try:
            float(e)
        except ValueError:
            sk.setExpression(f"Constraints[{i}]", X(e))

    def _xz_sketch(self, name, rot=None):
        sk = self.b.newObject("Sketcher::SketchObject", self.p + name)
        sk.AttachmentSupport = [(self.org("XZ_Plane"), "")]
        sk.MapMode = "FlatFace"
        if rot:
            sk.AttachmentOffset = App.Placement(V(), App.Rotation(V(0, 1, 0), self.num(rot)))
            sk.setExpression(".AttachmentOffset.Rotation.Angle", X(rot))
        return sk

    def rect(self, name, x0, y0, w, h, rot=None):
        """Rectangle in a radial (XZ-plane) sketch: x = radius, y = height; rot turns the plane about Z."""
        sk = self._xz_sketch(name, rot)
        x, y, ww, hh = (self.num(e) for e in (x0, y0, w, h))
        pts = [V(x, y, 0), V(x + ww, y, 0), V(x + ww, y + hh, 0), V(x, y + hh, 0)]
        sk.addGeometry([Part.LineSegment(pts[i], pts[(i + 1) % 4]) for i in range(4)], False)
        C = Sketcher.Constraint
        sk.addConstraint([C("Coincident", i, 2, (i + 1) % 4, 1) for i in range(4)]
                         + [C("Horizontal", 0), C("Horizontal", 2), C("Vertical", 1), C("Vertical", 3)])
        self._dim(sk, C("DistanceX", -1, 1, 0, 1, x), x0)
        self._dim(sk, C("DistanceX", 0, 1, 0, 2, ww), w)
        if abs(y) < 1e-12:
            sk.addConstraint(C("PointOnObject", 0, 1, -1))
        elif y > 0:
            self._dim(sk, C("DistanceY", -1, 1, 0, 1, y), y0)
        else:
            self._dim(sk, C("DistanceY", 0, 1, -1, 1, -y), f"-({y0})")
        self._dim(sk, C("DistanceY", 1, 1, 1, 2, hh), h)
        return sk

    def disc_profile(self):
        sk = self._xz_sketch("DiscProfile")
        R, t, f = self.v["DevRadius"], self.v["DevThick"], self.v["DevFillet"]
        sk.addGeometry([Part.LineSegment(V(0, 0, 0), V(R - f, 0, 0)),
                        Part.ArcOfCircle(Part.Circle(V(R - f, f, 0), V(0, 0, 1), f), -math.pi / 2, 0.0),
                        Part.LineSegment(V(R, f, 0), V(R, t, 0)),
                        Part.LineSegment(V(R, t, 0), V(0, t, 0)),
                        Part.LineSegment(V(0, t, 0), V(0, 0, 0))], False)
        C = Sketcher.Constraint
        sk.addConstraint([C("Coincident", 0, 1, -1, 1), C("Horizontal", 0), C("Tangent", 0, 2, 1, 1),
                          C("Tangent", 1, 2, 2, 1), C("Vertical", 2), C("Coincident", 2, 2, 3, 1),
                          C("Horizontal", 3), C("Coincident", 3, 2, 4, 1), C("Coincident", 4, 2, 0, 1),
                          C("PointOnObject", 3, 2, -2)])
        self._dim(sk, C("DistanceX", -1, 1, 2, 1, R), "DevRadius")
        self._dim(sk, C("DistanceY", -1, 1, 3, 1, t), "DevThick")
        self._dim(sk, C("Radius", 1, f), "DevFillet")
        return sk

    def revolve(self, name, label, add, sk, half=None):
        f = self.b.newObject("PartDesign::Revolution" if add else "PartDesign::Groove", self.p + name)
        f.Label = label
        f.Profile = sk
        f.ReferenceAxis = (sk, ["V_Axis"])
        if half:
            f.Midplane = True
            f.setExpression("Angle", X(f"2 * ({half})"))
        else:
            f.Angle = 360.0
        sk.Visibility = False
        return f

    def pattern(self, name, label, feats, n, angle="360"):
        prev = self.b.Tip
        f = self.b.newObject("PartDesign::PolarPattern", self.p + name)
        f.Label = label
        f.Originals = feats
        if f.BaseFeature is None:
            f.BaseFeature = prev
        self.b.Tip = f
        f.Axis = (self.org("Z_Axis"), [""])
        self._set(f, "Angle", angle)
        try:
            f.Occurrences = int(n)
        except ValueError:
            f.setExpression("Occurrences", X(n))
        for o in feats:
            o.Visibility = False
        return f


def pockets(g, add, R, rib, z0, z1, prefix=""):
    """The two electrode pockets: half-discs of radius R, flat sides rib apart, facing RecessRotation and +180."""
    for nm, lab, s in (("RecessA", "Electrode pocket A", "RecessRotation"),
                       ("RecessB", "Electrode pocket B", "RecessRotation + 180")):
        g.cyl(prefix + nm, lab, add, f"2 * ({R})", z0, z1, at=g.polar(f"({rib}) / 2", s), angle=180.0, yaw=f"{s} - 90")


def groove_network(g, add, printed):
    """Trunks, vias (with the widened top-face end) and two levels of branches, patterned over the units."""
    w, wt, via, exit_, a1, a2 = (("GrooveWidth", "TrunkWidth", "ViaDiameter", "ViaExit", "Arc1HalfP", "Arc2HalfP")
                                 if printed else ("GrooveCAD", "TrunkCAD", "ViaCAD", "ViaExitCAD", "Arc1Half", "Arc2Half"))
    z0, top = ("0", "DevThick + Eps") if printed else ("-Eps", "DevThick + Eps")
    via_f = g.cyl("Via", "Via (trunk floor to top face)", add, via, "GrooveDepth - Eps", top, at=("ViaRadialPos", "0"))
    exit_f = g.cyl("ViaExit", "Via end widened at the top face", add, exit_, "DevThick - PlateDepth", top,
                   at=("ViaRadialPos", "0"))
    trunk = g.radial("Trunk", "Trunk groove", add, "TrunkStart", "Split1Radius", f"{wt} / 2", z0, "GrooveDepth")
    sk1 = g.rect("Split1Sketch", f"Split1Radius - {w} / 2", z0, w, f"GrooveDepth - ({z0})")
    arc1 = g.revolve("Split1", "First split arc", add, sk1, a1)
    g.pattern("TreePattern", "Trunks, vias, first splits x Units", [via_f, exit_f, trunk, arc1], "Units")
    l1 = g.bar("Branch1", "First-level branch", add, "Branch1Angle", "Split1Radius", "Split2Radius", f"{w} / 2")
    sk2 = g.rect("Split2Sketch", f"Split2Radius - {w} / 2", z0, w, f"GrooveDepth - ({z0})", rot="Branch1Angle")
    arc2 = g.revolve("Split2", "Second split arc", add, sk2, a2)
    l2a = g.bar("Branch2a", "Second-level branch a", add, "Branch1Angle - Branch2Angle", "Split2Radius", "GrooveEnd",
                f"{w} / 2")
    l2b = g.bar("Branch2b", "Second-level branch b", add, "Branch1Angle + Branch2Angle", "Split2Radius", "GrooveEnd",
                f"{w} / 2")
    g.pattern("BranchPattern", "Branches x 2 Units", [l1, arc2, l2a, l2b], "2 * Units")


def build_device(doc, vals):
    body = doc.addObject("PartDesign::Body", "Device")
    g = Builder(body, vals)
    g.revolve("Disc", "Disc with rounded skin edge", True, g.disc_profile())
    groove_network(g, False, printed=False)
    at = g.polar("PegRadialPos", "PegAngle")
    hole = g.cyl("PegHole", "Lid peg hole", False, "PegHoleCAD", "DevThick - PegHoleDepth", "DevThick + Eps", at=at)
    mouth = g.cyl("PegHoleMouth", "Peg hole mouth at the top face", False, "PegHoleExitCAD", "DevThick - PlateDepth",
                  "DevThick + Eps", at=at)
    g.pattern("PegHolePattern", "Second peg hole (opposite)", [hole, mouth], "2")
    return body


def build_lid(doc, vals):
    body = doc.addObject("PartDesign::Body", "Lid")
    g = Builder(body, vals, "Lid")
    g.cyl("Disc", "Lid", True, "2 * LidRadius", "LidBase", "LidTop")
    g.cyl("Chamber", "Sensing chamber (recess in the underside)", False, "2 * ChamberCAD", "LidBase - Eps", "Ceiling")
    pockets(g, False, "RecessCAD", "RibCAD", "Ceiling - Eps", "Ceiling + RecessDepth")
    g.cyl("Vent", "Vent / outlet into the wick", False, "VentCAD", "Ceiling - Eps", "LidTop + Eps")
    g.cyl("VentMouth", "Vent mouth at the lid top", False, "VentExitCAD", "LidTop - PlateDepth", "LidTop + Eps")
    at = g.polar("WireRadialPos", "RecessRotation")
    wire = g.cyl("Wire", "Electrode wire hole A", False, "WireCAD", "Ceiling + RecessDepth - Eps", "LidTop + Eps", at=at)
    mouth = g.cyl("WireMouth", "Wire hole A mouth at the lid top", False, "WireExitCAD", "LidTop - PlateDepth",
                  "LidTop + Eps", at=at)
    g.pattern("WirePattern", "Wire hole B (opposite, in pocket B)", [wire, mouth], "2")
    sk = g.rect("GlueSketch", "GlueInnerR - XYComp", "LidBase - Eps", "GlueOuterR - GlueInnerR + 2 * XYComp",
                "GlueDepth + Eps")
    g.revolve("GlueGroove", "Glue groove (underside)", False, sk)
    peg = g.cyl("Peg", "Centring peg", True, "PegCAD", "LidBase - PegLength", "LidBase + Eps",
                at=g.polar("PegRadialPos", "PegAngle"))
    g.pattern("PegPattern", "Second peg (opposite)", [peg], "2")
    return body


def build_fluid(doc, vals):
    body = doc.addObject("PartDesign::Body", "FluidDomain")
    g = Builder(body, vals, "Fluid")
    g.cyl("Chamber", "Sensing chamber", True, "2 * ChamberRadius", "DevThick", "Ceiling")
    pockets(g, True, "RecessRadius", "RecessRib", "Ceiling - Eps", "Ceiling + RecessDepth")
    g.cyl("Vent", "Vent", True, "VentDiameter", "Ceiling - Eps", "LidTop")
    g.cyl("VentMouth", "Vent mouth", True, "VentExit", "LidTop - PlateDepth", "LidTop")
    groove_network(g, True, printed=True)
    return body


def build_mask(doc, vals):
    """Electrode deposition mask: plug into the lid chamber (lid upside down), windows over the two pockets."""
    body = doc.addObject("PartDesign::Body", "Mask")
    g = Builder(body, vals)
    g.cyl("Plug", "Plug (touches the chamber ceiling)", True, "2 * PlugCAD", "LidBase - Eps", "LidBase + ChamberDepth")
    g.cyl("Flap", "Flap (rests on the lid underside)", True, "2 * LidRadius", "LidBase - FlapThick", "LidBase")
    for nm, lab, s in (("WindowA", "Window over pocket A", "RecessRotation"),
                       ("WindowB", "Window over pocket B", "RecessRotation + 180")):
        g.cyl(nm, lab, False, "2 * RecessCAD", "LidBase - FlapThick - Eps", "LidBase + ChamberDepth + Eps",
              at=g.polar("RibCAD / 2", s), angle=180.0, yaw=f"{s} - 90")
    hole = g.cyl("PegClear", "Clearance hole for lid peg", False, "PegClearCAD", "LidBase - FlapThick - Eps",
                 "LidBase + Eps", at=g.polar("PegRadialPos", "PegAngle"))
    g.pattern("PegClearPattern", "Second peg clearance hole", [hole], "2")
    return body


# ------------------------------------------------------------------------------------------------ checks
def info(s, bop=True):
    ob = s.optimalBoundingBox(True, False)
    d = dict(valid=s.isValid(), solids=len(s.Solids), shells=len(s.Shells),
             closed=all(x.isClosed() for x in s.Shells), faces=len(s.Faces), volume=s.Volume, area=s.Area,
             bbox=[round(x, 6) for x in (ob.XMin, ob.YMin, ob.ZMin, ob.XMax, ob.YMax, ob.ZMax)])
    if bop:
        try:
            s.check(True)
            d["bop"] = "ok"
        except Exception as e:
            d["bop"] = str(e)[:300]
    return d


def feature_errors(doc):
    return {o.Name: list(o.State) for o in doc.Objects if any(s in ("Invalid", "Error") for s in o.State)}


def unit_paths(v, k):
    """Polyline through every groove of tree k, down the via into the chamber, to the centre and up the vent."""
    F = 360.0 / v["Units"]
    th = k * F

    def P(r, a, z=v["GrooveDepth"] / 2):
        return V(r * math.cos(math.radians(th + a)), r * math.sin(math.radians(th + a)), z)

    zc = v["DevThick"] + v["ChamberDepth"] / 2
    segs = [[P(v["TrunkStart"] + 0.05, 0), P(v["Split1Radius"], 0)],
            [P(v["ViaRadialPos"], 0), P(v["ViaRadialPos"], 0, zc)],
            [P(v["ViaRadialPos"], 0, zc), V(0, 0, zc), V(0, 0, v["LidTop"] - 0.01)]]
    for s1 in (-1, 1):
        a1 = s1 * F / 4
        segs.append([P(v["Split1Radius"], a1 * j / 6) for j in range(7)])
        segs.append([P(v["Split1Radius"], a1), P(v["Split2Radius"], a1)])
        for s2 in (-1, 1):
            a2 = a1 + s2 * F / 8
            segs.append([P(v["Split2Radius"], a1 + (a2 - a1) * j / 4) for j in range(5)])
            segs.append([P(v["Split2Radius"], a2), P(v["GrooveEnd"] - 0.05, a2)])
    return segs


def wire_paths(v):
    out = []
    for a in (v["RecessRotation"], v["RecessRotation"] + 180):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        r = v["WireRadialPos"]
        out.append([V(r * c, r * s, v["Ceiling"] + 0.01), V(r * c, r * s, v["LidTop"] - 0.01)])
    return out


def path_check(solid, flu, paths):
    comp = Part.Compound([Part.makePolygon(p) for p in paths])
    clearance = solid.distToShape(comp)[0]
    inside = all(flu.isInside(q, 1e-7, True) for p in paths for q in p) if flu is not None else None
    return clearance, inside


def breakdown(flu, v):
    d, top, ceil = v["GrooveDepth"], v["DevThick"], v["Ceiling"]
    n = int(v["Units"])
    big = 20.0
    slab = lambda z0, z1: Part.makeCylinder(big, z1 - z0, V(0, 0, z0))
    above = flu.common(slab(ceil, v["LidTop"] + 1))
    zp = ceil + v["RecessDepth"] + 0.01
    vent = above.common(Part.makeCylinder(v["VentDiameter"] / 2 + 0.05, zp - ceil, V(0, 0, ceil)).fuse(
        Part.makeCylinder(v["VentExit"] / 2 + 0.05, 5, V(0, 0, zp))))
    out = {"V_grooves": flu.common(slab(-1, d)).Volume, "V_vias": flu.common(slab(d, top)).Volume,
           "V_chamber": flu.common(slab(top, ceil)).Volume, "V_vent": vent.Volume,
           "V_recess": above.Volume - vent.Volume}
    out["V_total"] = flu.Volume
    r, re_ = v["ViaDiameter"] / 2, v["ViaExit"] / 2
    out["analytic"] = {
        "V_vias": n * (math.pi * r ** 2 * (top - d) + math.pi * (re_ ** 2 - r ** 2) * v["PlateDepth"]),
        "V_chamber": math.pi * v["ChamberRadius"] ** 2 * v["ChamberDepth"],
        "V_recess": math.pi * v["RecessRadius"] ** 2 * v["RecessDepth"],
        "V_vent": math.pi * (v["VentDiameter"] / 2) ** 2 * (v["LidThick"] - v["ChamberDepth"])
        + math.pi * ((v["VentExit"] / 2) ** 2 - (v["VentDiameter"] / 2) ** 2) * v["PlateDepth"],
    }
    return out


def openings(flu, v):
    skin, vent = [], []
    for f in flu.Faces:
        if f.Surface.TypeId != "Part::GeomPlane":
            continue
        bb = f.BoundBox
        if bb.ZLength > 1e-9:
            continue
        if abs(bb.ZMax) < 1e-9:
            skin.append(f.Area)
        elif abs(bb.ZMax - v["LidTop"]) < 1e-9:
            vent.append(f.Area)
    return {"skin_faces": len(skin), "A_skin_open": sum(skin), "vent_top": vent}


def snapshot(doc):
    return {o.Name: (o.Shape.Volume, len(o.Shape.Faces)) for o in doc.Objects if o.TypeId == "PartDesign::Body"}


def main():
    vals, mvals = evaluate(PARAMS), evaluate(MASK_PARAMS)
    R = {"params": vals}
    doc = App.newDocument("MFD_V2")
    make_sheet(doc, PARAMS)
    doc.recompute()
    dev_body = build_device(doc, vals)
    lid_body = build_lid(doc, vals)
    flu_body = build_fluid(doc, vals)
    doc.recompute()
    log("built MFD_V2; errors:", feature_errors(doc))
    mdoc = App.newDocument("Mask_V2")
    make_sheet(mdoc, MASK_PARAMS)
    mdoc.recompute()
    mask_body = build_mask(mdoc, mvals)
    mdoc.recompute()
    log("built Mask_V2; errors:", feature_errors(mdoc))
    R["feature_errors"] = {"MFD_V2": feature_errors(doc), "Mask_V2": feature_errors(mdoc)}

    dev, lid, flu, msk = dev_body.Shape, lid_body.Shape, flu_body.Shape, mask_body.Shape
    R["device"], R["lid"], R["fluid"], R["mask"] = info(dev), info(lid), info(flu), info(msk)
    log("info done", {k: (R[k]["volume"], R[k]["valid"], R[k]["solids"], R[k]["bop"]) for k in ("device", "lid", "fluid", "mask")})

    disc = {o.Name: o for o in dev_body.Group}["Disc"].Shape
    cavity = disc.cut(dev)
    R["balance"] = {"disc_rounded": disc.Volume, "device": dev.Volume, "device_cavities": cavity.Volume,
                    "fluid_in_device": flu.common(disc).Volume, "fluid_outside_cavities": flu.common(disc).cut(cavity).Volume,
                    "device_fluid_overlap": dev.common(flu).Volume, "lid_fluid_overlap": lid.common(flu).Volume,
                    "device_lid_overlap": dev.common(lid).Volume, "mask_lid_overlap": msk.common(lid).Volume}
    log("balance", R["balance"])

    R["breakdown"] = breakdown(flu, vals)
    R["openings"] = openings(flu, vals)
    log("breakdown", R["breakdown"], R["openings"]["A_skin_open"])

    solid = dev.fuse(lid)
    units = []
    for k in range(int(vals["Units"])):
        c, ins = path_check(solid, flu, unit_paths(vals, k))
        units.append({"unit": k, "wall_clearance_mm": c, "path_in_fluid": ins, "open": c > 1e-4 and ins})
    wires = [path_check(lid, None, [p])[0] for p in wire_paths(vals)]
    R["junctions"] = {"units": units, "units_open": sum(u["open"] for u in units), "wire_clearance_mm": wires}
    log("junctions open", R["junctions"]["units_open"], "of", len(units), wires)

    at_peg_r = lambda f: abs(math.hypot(f.Surface.Center.x, f.Surface.Center.y) - vals["PegRadialPos"]) < 1e-6
    pegs = [f for f in lid.Faces if f.Surface.TypeId == "Part::GeomCylinder"
            and abs(f.Surface.Radius - vals["PegCAD"] / 2) < 1e-9 and at_peg_r(f)]
    holes = [f for f in dev.Faces if f.Surface.TypeId == "Part::GeomCylinder"
             and abs(f.Surface.Radius - vals["PegHoleCAD"] / 2) < 1e-9 and at_peg_r(f)]
    pc = [(f.Surface.Center.x, f.Surface.Center.y) for f in pegs]
    hc = [(f.Surface.Center.x, f.Surface.Center.y) for f in holes]
    R["peg_fit"] = {"pegs": pc, "holes": hc,
                    "axis_offset_mm": max(min(math.hypot(a[0] - b[0], a[1] - b[1]) for b in hc) for a in pc) if pc and hc else None,
                    "radial_gap_cad_mm": (vals["PegHoleCAD"] - vals["PegCAD"]) / 2,
                    "tip_to_hole_floor_mm": vals["PegHoleDepth"] - vals["PegLength"]}

    out_fc, out_mask = os.path.join(CAD, "MFD_V2.FCStd"), os.path.join(CAD, "Mask_V2.FCStd")
    for p in (out_fc, out_mask):
        if os.path.exists(p):
            os.remove(p)
    before = {**snapshot(doc), **snapshot(mdoc)}
    doc.saveAs(out_fc)
    mdoc.saveAs(out_mask)
    App.closeDocument(doc.Name)
    App.closeDocument(mdoc.Name)
    after = {}
    for p in (out_fc, out_mask):
        d2 = App.openDocument(p)
        for o in d2.Objects:
            o.touch()
        d2.recompute()
        after.update(snapshot(d2))
        R["feature_errors_after_reopen_" + d2.Name] = feature_errors(d2)
        App.closeDocument(d2.Name)
    R["reopen"] = {k: {"before": before[k], "after": after.get(k),
                       "same": after.get(k) is not None and abs(before[k][0] - after[k][0]) < 1e-9 and before[k][1] == after[k][1]}
                   for k in before}
    log("reopen", R["reopen"])
    R["elapsed_s"] = time.time() - T0
    with open(os.path.join(CAD, "cad_report.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1, default=str)
    log("done")


try:
    main()
except Exception:
    import traceback
    log(traceback.format_exc())
LOG.close()
