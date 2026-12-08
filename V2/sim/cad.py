import math
import shutil
import tempfile
import zipfile
from pathlib import Path

from config import FCSTD, V2_CAD_JSON, V2_FLUID_STEP

FEATURES = ["Pad", "Pocket", "Pocket001", "Fillet", "Groove", "PolarPattern", "Pocket002",
            "PolarPattern001", "SubtractivePipe", "Mirrored", "Pad001", "SubtractivePipe001"]


def _load(gmsh, path):
    gmsh.model.add(path.stem)
    ents = gmsh.model.occ.importShapes(str(path))
    gmsh.model.occ.synchronize()
    return sum(gmsh.model.occ.getMass(3, t) for d, t in ents if d == 3)


def cad_measurements(fcstd=FCSTD):
    """Volumes by successive feature differencing of the FreeCAD BREP history + skin-face areas."""
    try:
        import gmsh
    except ImportError:
        return None
    if not Path(fcstd).exists():
        return None
    tmp = Path(tempfile.mkdtemp())
    try:
        with zipfile.ZipFile(fcstd) as z:
            for f in FEATURES + ["Body"]:
                (tmp / f"{f}.brep").write_bytes(z.read(f"{f}.Shape.brp"))
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        vol = {}
        for f in FEATURES:
            vol[f] = _load(gmsh, tmp / f"{f}.brep")
            gmsh.model.remove()
        _load(gmsh, tmp / "Body.brep")
        skin_resin, groove_faces = 0.0, []
        for _, t in gmsh.model.getEntities(2):
            typ = gmsh.model.getType(2, t)
            area = gmsh.model.occ.getMass(2, t)
            if typ == "Plane" and abs(gmsh.model.occ.getCenterOfMass(2, t)[2]) < 1e-6:
                skin_resin += area
            if typ == "Cylinder" and 4.0 < area < 5.0:
                c = gmsh.model.occ.getCenterOfMass(2, t)
                groove_faces.append(math.degrees(math.atan2(c[1], c[0])) % 360.0)
        gmsh.model.remove()
        gmsh.finalize()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    d = lambda a, b: vol[b] - vol[a]
    angles = sorted(groove_faces)
    gaps = [(angles[(i + 1) % len(angles)] - angles[i]) % 360.0 for i in range(len(angles))]
    return {
        "V_reservoir": -d("Pad", "Pocket"),
        "V_recess": -d("Pocket", "Pocket001"),
        "V_groove_1": -d("Fillet", "Groove"),
        "V_grooves_all": -d("Fillet", "PolarPattern"),
        "V_inner_1": -d("PolarPattern", "Pocket002"),
        "V_inner_all": -d("PolarPattern", "PolarPattern001"),
        "V_pipes": -d("PolarPattern001", "Mirrored"),
        "V_support_fill": d("Mirrored", "Pad001"),
        "V_connector": -d("Pad001", "SubtractivePipe001"),
        "A_skin_resin": skin_resin,
        "n_groove_faces": len(angles),
        "groove_pitch_deg": sorted(gaps)[len(gaps) // 2] if gaps else float("nan"),
        "groove_gap_deg": max(gaps) if gaps else float("nan"),
    }


def v2_cad():
    """V2 volumes from the FreeCAD build report; fluid-domain STEP volume re-measured with gmsh (OCC) if present."""
    if not Path(V2_CAD_JSON).exists():
        return None
    import json
    rep = json.loads(Path(V2_CAD_JSON).read_text(encoding="utf-8"))
    out = {k: rep["breakdown"][k] for k in ("V_grooves", "V_vias", "V_chamber", "V_recess", "V_vent")}
    out["V_fluid"] = rep["breakdown"]["V_total"]
    out["A_skin_open"] = rep["openings"]["A_skin_open"]
    try:
        import gmsh
    except ImportError:
        return out
    if Path(V2_FLUID_STEP).exists():
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        out["V_fluid_step_gmsh"] = _load(gmsh, Path(V2_FLUID_STEP))
        gmsh.finalize()
    return out
