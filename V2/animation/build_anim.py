"""Blender scene + per-frame render of sweat filling the V2 (Original Prusa SL1) sweat-Na+ patch (data: prep_data.py).

blender -b -P build_anim.py -- [--frames 0-1154|a,b,c] [--scale 0.8333] [--samples 32] [--out DIR]
                              [--save-blend PATH] [--no-render] [--overwrite]
Units: 1 Blender unit = 1 mm; assembled patch with its skin face at z = 0. Frames are written as PNG at
scale x 1920x1080 (default 1600x900); compose.py scales them to 1920x1080, adds the HUD and encodes the video.
"""
import json
import math
import os
import sys
import tempfile
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
FLUID_STL = os.path.join(V2, "export", "MFD_V2_fluid_domain.stl")
DATA = os.path.join(HERE, "data")

D = np.load(os.path.join(DATA, "anim_data.npz"))
M = json.load(open(os.path.join(DATA, "meta.json")))
G = M["geom"]
FPS, NF = M["fps"], M["n_frames"]
T_MIN, TAU = D["t_min"], D["tau"]
NCH = G["n_ch"]
FU = 2 * math.pi / NCH
INS = M["inset"]
SKIN_Z = -0.002
ZB = -0.0006                                   # liquid floor on the skin
ZG = G["d_g"] - INS                            # groove liquid top
T_DEV, H_RES, H_EL = G["t_dev"], G["h_res"], G["h_el"]
Z_CEIL = T_DEV + H_RES
Z_CB, Z_CT, Z_PT = T_DEV + INS, Z_CEIL - INS, Z_CEIL + H_EL - INS
Z_EXIT = T_DEV - G["via_exit_h"]
Z_LID = T_DEV + G["lid_t"]
Z_VEXIT = Z_CEIL + G["vent_L"] - G["vent_exit_h"]
RIB2 = G["rib"] / 2
NA0, NA1, T_STEP = M["na0"], M["na1"], M["t_step"]
TH_C = math.radians(M["theta_c"])
SLICE = dict(th0=M["theta_c"], th1=M["theta_c"] + 40.0, r0=6.5, r1=16.5)
N_C = np.array([-math.sin(TH_C), math.cos(TH_C)])          # cut-plane normal, toward the lifted slice
PAD_Z0, PAD_Z1 = Z_LID + 0.001, Z_LID + 0.25
N_VIA = 32
# Na+ colour ramp (single-hue sequential, 50 -> 80 mM), shared with compose.py
NA_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]


def srgb_to_lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


def frame_of(tau):
    return int(round(tau * FPS))


def opts():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    o = dict(frames=f"0-{NF - 1}", scale=5 / 6, samples=32, out=os.path.join(tempfile.gettempdir(), "mfd_v2_frames"),
             save_blend=None, render=True, overwrite=False)
    i = 0
    while i < len(a):
        k = a[i]
        if k == "--no-render":
            o["render"] = False
        elif k == "--overwrite":
            o["overwrite"] = True
        else:
            o[k[2:].replace("-", "_")] = a[i + 1]
            i += 1
        i += 1
    fr = o["frames"]
    if "-" in fr and "," not in fr:
        lo, hi = map(int, fr.split("-"))
        o["frames"] = list(range(lo, hi + 1))
    else:
        o["frames"] = [int(x) for x in fr.split(",")]
    o["scale"], o["samples"] = float(o["scale"]), int(o["samples"])
    return o


# ---------------------------------------------------------------- mesh helpers
class Buf:
    """Triangle soup; per vertex a colour source (kind, a, b), per face a material index."""

    def __init__(self):
        self.V, self.F, self.S, self.M, self.n = [], [], [], [], 0

    def add(self, V, F, S=(4, 0, 0), mat=0):
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, int).reshape(-1, 3)
        self.V.append(V)
        self.F.append(F + self.n)
        self.S.append(np.broadcast_to(np.asarray(S, float), (len(V), 3)).copy())
        self.M.append(np.broadcast_to(np.asarray(mat, int), (len(F),)).copy())
        self.n += len(V)

    def arrays(self):
        if not self.V:
            return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), np.zeros(0, int)
        return np.concatenate(self.V), np.concatenate(self.F), np.concatenate(self.S), np.concatenate(self.M)


def write_mesh(me, V, F, C=None, MI=None, attr="na", smooth=True):
    me.clear_geometry()
    if len(F) == 0:
        return
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(F), smooth))
    if MI is not None:
        me.polygons.foreach_set("material_index", MI.astype(np.int32))
    if C is not None:
        at = me.attributes.get(attr) or me.attributes.new(attr, "FLOAT", "POINT")
        at.data.foreach_set("value", C.astype(np.float32))
    me.update()


def set_attr(me, C, attr="na"):
    at = me.attributes.get(attr)
    if at is not None and len(at.data) == len(C):
        at.data.foreach_set("value", C.astype(np.float32))
        me.update()


def grid_faces(n, m, closed):
    i = np.arange(n - 1)[:, None]
    j = np.arange(m if closed else m - 1)[None, :]
    j1 = (j + 1) % m
    a, b, c, d = i * m + j, i * m + j1, (i + 1) * m + j1, (i + 1) * m + j
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def sweep(buf, P, N, U, sc, prof, S, closed=False, mat=0):
    """Profile (m,2) in (N,U) coordinates swept along rings P (n,3)."""
    V = P[:, None, :] + sc[:, None, None] * (prof[None, :, 0, None] * N[:, None, :] + prof[None, :, 1, None] * U[:, None, :])
    S = np.broadcast_to(np.asarray(S, float), (len(P), 3))
    buf.add(V, grid_faces(len(P), len(prof), closed), np.repeat(S, len(prof), axis=0), mat)


def cap(buf, P, N, U, T, loop, centre, S, sign, sag=0.0, k=4):
    rings = []
    for i in range(k):
        f = 1 - i / k
        q = centre + (loop - centre) * f
        off = -sign * sag * (1 - f * f)
        rings.append(P + q[:, 0, None] * N + q[:, 1, None] * U + off * T)
    tip = P + centre[0] * N + centre[1] * U - sign * sag * T
    m = len(loop)
    V = np.concatenate(rings + [tip[None]])
    F = grid_faces(k, m, True)
    jj = np.arange(m)
    F = np.concatenate([F, np.stack([np.full(m, k * m), (k - 1) * m + jj, (k - 1) * m + (jj + 1) % m], 1)])
    if sign < 0:
        F = F[:, ::-1]
    buf.add(V, F, S)


def lathe(prof, tags, nseg, centre=(0.0, 0.0), phase=0.0):
    """Closed (r, z) polygon revolved about the vertical axis through centre; points with r = 0 collapse to one
    vertex. tags[i] is the material of segment i -> i+1 (-1 drops it). Faces point outward."""
    prof = np.asarray(prof, float)
    th = phase + np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    cx, cy = centre
    V, idx = [], []
    for r, z in prof:
        if r < 1e-9:
            idx.append(np.full(nseg, len(V)))
            V.append((cx, cy, z))
        else:
            idx.append(len(V) + np.arange(nseg))
            V += list(zip(cx + r * np.cos(th), cy + r * np.sin(th), np.full(nseg, z)))
    F, T = [], []
    j = np.arange(nseg)
    j1 = (j + 1) % nseg
    for i in range(len(prof)):
        a, b = idx[i], idx[(i + 1) % len(prof)]
        if a[0] == a[1] and b[0] == b[1]:
            continue
        q = np.stack([a[j], b[j], b[j1], a[j1]], 1)
        tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
        F.append(tri)
        T.append(np.full(len(tri), tags[i]))
    V, F, T = np.array(V), np.concatenate(F), np.concatenate(T)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    if vol < 0:
        F = F[:, ::-1]
    keep = T >= 0
    return V, F[keep], T[keep]


def frames(pts):
    """Tangents and parallel-transported normal frames along a polyline (no twist flips)."""
    T = np.gradient(pts, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-15
    n = np.cross([0, 0, 1.0] if abs(T[0, 2]) < 0.9 else [1.0, 0, 0], T[0])
    N = np.empty_like(T)
    for i in range(len(T)):
        n = n - np.dot(n, T[i]) * T[i]
        n /= np.linalg.norm(n)
        N[i] = n
    return T, N, np.cross(T, N)


def tube_path(pts, radius, nseg=10, S=(4, 0, 0)):
    T, N, U = frames(pts)
    th = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    prof = np.stack([radius * np.cos(th), radius * np.sin(th)], 1)
    buf = Buf()
    sweep(buf, pts, N, U, np.ones(len(pts)), prof, S, closed=True)
    cap(buf, pts[0], N[0], U[0], T[0], prof, np.zeros(2), S, -1)
    cap(buf, pts[-1], N[-1], U[-1], T[-1], prof, np.zeros(2), S, 1)
    return buf


def rot2(P, a):
    c, s = math.cos(a), math.sin(a)
    return np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c], 1)


def circle(c, r, n, phase=0.0):
    th = phase + np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1)


def bilinear(img, x0, h, x, y):
    """img[i, j] at cell centres (x0 + (i + 0.5) h, x0 + (j + 0.5) h)."""
    fi = np.clip((np.asarray(x) - x0) / h - 0.5, 0, img.shape[0] - 1.001)
    fj = np.clip((np.asarray(y) - x0) / h - 0.5, 0, img.shape[1] - 1.001)
    i, j = fi.astype(int), fj.astype(int)
    u, v = fi - i, fj - j
    return (img[i, j] * (1 - u) * (1 - v) + img[i + 1, j] * u * (1 - v) + img[i, j + 1] * (1 - u) * v
            + img[i + 1, j + 1] * u * v)


def signed_area(P, F):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def cdt(loops, segs, pts):
    """Constrained Delaunay triangulation of the union of the loops (constraint faces), with extra constraint
    segments and loose interior points. Returns V (n,2), CCW F (m,3), original-face ids per triangle."""
    verts, faces, edges, off = [], [], [], 0
    for L in loops:
        verts.append(L)
        faces.append(list(range(off, off + len(L))))
        off += len(L)
    for a, b in segs:
        verts.append(np.array([a, b]))
        edges.append((off, off + 1))
        off += 2
    verts.append(pts)
    V = np.concatenate(verts)
    out = delaunay_2d_cdt([Vector(v) for v in V], edges, faces, 1, 1e-7, True)
    Vo = np.array([tuple(v) for v in out[0]])
    F = np.array([f for f in out[2]], int)
    orig = [set(o) for o in out[5]]
    neg = signed_area(Vo, F) < 0
    F[neg] = F[neg][:, ::-1]
    return Vo, F, orig


def hexgrid(x0, x1, y0, y1, s):
    out = []
    for k, y in enumerate(np.arange(y0, y1, s * math.sqrt(3) / 2)):
        xs = np.arange(x0 + (s / 2 if k % 2 else 0), x1, s)
        out.append(np.stack([xs, np.full(len(xs), y)], 1))
    return np.concatenate(out)


def boundary_edges(F):
    """Directed boundary edges of a CCW triangle set (interior on the left)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    key = E[:, 0] * n + E[:, 1]
    rev = E[:, 1] * n + E[:, 0]
    return E[~np.isin(rev, key)]


# ---------------------------------------------------------------- colour sources
RES_RC, RES_ZC = D["na_rc"], D["na_zc"]
Z_FLOOR_M, N_REC = M["z_floor_model"], M["n_rec"]


def res_fi(r):
    return np.interp(r, RES_RC, np.arange(len(RES_RC)))


def res_fk(z, pocket):
    """Model layer index: chamber gap (floor -> ceiling); pockets map onto the model's electrode recess."""
    zm = np.where(pocket, Z_FLOOR_M - (z - Z_CEIL), Z_FLOOR_M + (z - T_DEV))
    return np.interp(zm, RES_ZC, np.arange(len(RES_ZC)))


def pipe_idx(z):
    n = D["na_pipe"].shape[1]
    return np.clip((z - G["d_g"]) / (T_DEV - G["d_g"]) * n - 0.5, 0, n - 1)


def na_norm(c):
    return np.clip((np.asarray(c, float) - NA0) / (NA1 - NA0), 0, 1)


def na_values(f, S):
    out = np.full(len(S), NA0)
    if T_MIN[f] <= T_STEP or not len(S):
        return na_norm(out)
    k = S[:, 0].astype(int)
    g = D["na_groove"][f].astype(float)
    m = k == 0
    out[m] = np.interp(S[m, 1], np.arange(len(g)), g)
    p = D["na_pipe"][f].astype(float)
    m = k == 1
    out[m] = np.interp(S[m, 1], np.arange(len(p)), p)
    m = k == 2
    if m.any():
        r = D["na_res"][f].astype(float)
        fi = np.clip(S[m, 1], 0, r.shape[0] - 1.001)
        fk = np.clip(S[m, 2], 0, r.shape[1] - 1.001)
        i, j = fi.astype(int), fk.astype(int)
        u, v = fi - i, fk - j
        out[m] = (r[i, j] * (1 - u) * (1 - v) + r[i + 1, j] * u * (1 - v) + r[i, j + 1] * (1 - u) * v
                  + r[i + 1, j + 1] * u * v)
    out[k == 3] = float(D["c_out"][f])
    return na_norm(out)


# ---------------------------------------------------------------- planforms
def unit_of(x, y):
    return np.round(np.arctan2(y, x) / FU).astype(int) % NCH


def groove_planform():
    ring = D["unit_ring"]
    s = 0.045
    xs, ys = D["unit_x"], D["unit_y"]
    mask = np.unpackbits(D["unit_mask"])[:len(xs) * len(ys)].reshape(len(xs), len(ys)).astype(bool)
    h = xs[1] - xs[0]
    kd = KDTree(len(ring))
    for i, (x, y) in enumerate(ring):
        kd.insert((x, y, 0.0), i)
    kd.balance()
    cand = hexgrid(xs[0], xs[-1], ys[0], ys[-1], s)
    ii = np.clip(((cand[:, 0] - xs[0]) / h + 0.5).astype(int), 0, len(xs) - 1)
    jj = np.clip(((cand[:, 1] - ys[0]) / h + 0.5).astype(int), 0, len(ys) - 1)
    cand = cand[mask[ii, jj]]
    dist = np.array([kd.find((x, y, 0.0))[2] for x, y in cand])
    vc = np.array([G["r_v"], 0.0])
    rvia = G["via_r"] - INS
    dvia = np.abs(np.hypot(cand[:, 0] - vc[0], cand[:, 1] - vc[1]) - rvia)
    cand = cand[(dist > 0.55 * s) & (dvia > 0.5 * s)]
    loops, vias, pts = [], [], []
    for k in range(NCH):
        loops.append(rot2(ring, k * FU))
        vias.append(rot2(circle(vc, rvia, 24, 0.0), k * FU))
        pts.append(rot2(cand, k * FU))
    segs = []
    a0, a1 = math.radians(SLICE["th0"]), math.radians(SLICE["th1"])
    for a in (a0, a1):
        segs.append(((SLICE["r0"] * math.cos(a), SLICE["r0"] * math.sin(a)),
                     (SLICE["r1"] * math.cos(a), SLICE["r1"] * math.sin(a))))
    th = np.linspace(a0, a1, 81)
    for p, q in zip(th[:-1], th[1:]):
        segs.append(((SLICE["r0"] * math.cos(p), SLICE["r0"] * math.sin(p)),
                     (SLICE["r0"] * math.cos(q), SLICE["r0"] * math.sin(q))))
    V, F, orig = cdt(loops + vias, segs, np.concatenate(pts))
    under_via = np.array([any(NCH <= o < 2 * NCH for o in og) for og in orig])
    C = V[F].mean(1)
    rc = np.hypot(C[:, 0], C[:, 1])
    tc = np.degrees(np.arctan2(C[:, 1], C[:, 0])) % 360
    in_slice = (rc > SLICE["r0"]) & (tc > SLICE["th0"]) & (tc < SLICE["th1"])
    T = bilinear(D["Tg"].astype(np.float64), -M["raster"]["ext_g"], M["raster"]["HG"], V[:, 0], V[:, 1])
    k = unit_of(V[:, 0], V[:, 1])
    loc = np.stack([V[:, 0] * np.cos(-k * FU) - V[:, 1] * np.sin(-k * FU),
                    V[:, 0] * np.sin(-k * FU) + V[:, 1] * np.cos(-k * FU)], 1)
    dvl = D["dv_local"].astype(np.float64)
    dv = (bilinear(dvl.T.T, 0.0, 1.0, (loc[:, 0] - xs[0]) / h + 0.5, (loc[:, 1] - ys[0]) / h + 0.5))
    ng = D["na_groove"].shape[1]
    gidx = np.clip((G["L_groove"] - dv) / G["L_groove"] * ng - 0.5, 0, ng - 1)
    S = np.stack([V[:, 0], V[:, 1], gidx, np.zeros(len(V))], 1)
    parts = {"all": np.ones(len(F), bool), "main": ~in_slice, "slice": in_slice}
    edges = {name: boundary_edges(F[m]) for name, m in parts.items()}
    print(f"groove planform: {len(V)} vertices, {len(F)} triangles")
    return dict(V=V, F=F, S=S, T=T, under_via=under_via, parts=parts, edges=edges)


def pocket_of(P):
    """0 = thin chamber, 1 = pocket A (+y), 2 = pocket B (-y) for liquid-planform points."""
    x, y = P[:, 0], P[:, 1]
    R = G["R_el"] - INS
    a = (x ** 2 + (y - RIB2) ** 2 <= R ** 2) & (y >= RIB2 + INS)
    b = (x ** 2 + (y + RIB2) ** 2 <= R ** 2) & (y <= -RIB2 - INS)
    return np.where(a, 1, np.where(b, 2, 0))


def pocket_outline(sign, step=0.03):
    R = G["R_el"] - INS
    y0 = RIB2 + INS
    a0 = math.asin(INS / R)
    n = int(math.pi * R / step)
    th = np.linspace(a0, math.pi - a0, n)
    arc = np.stack([R * np.cos(th), RIB2 + R * np.sin(th)], 1)
    xe = R * math.cos(a0)
    line = np.stack([np.linspace(-xe, xe, int(2 * xe / step) + 1)[1:-1], np.full(int(2 * xe / step) - 1, y0)], 1)
    P = np.concatenate([arc, line])
    if sign < 0:
        P = P * [1, -1]
        P = P[::-1]
    return P


def chamber_planform():
    s = 0.04
    R = G["R_res"] - INS
    disc = circle((0, 0), R, 720)
    pa, pb = pocket_outline(1), pocket_outline(-1)
    rex = G["via_exit_r"] - INS
    vias = [circle((G["r_v"] * math.cos(k * FU), G["r_v"] * math.sin(k * FU)), rex, N_VIA) for k in range(NCH)]
    vent = circle((0, 0), G["vent_r"] - INS, 24)
    cand = hexgrid(-R, R, -R, R, s)
    r = np.hypot(cand[:, 0], cand[:, 1])
    keep = r < R - 0.55 * s
    Rp = G["R_el"] - INS
    for sg in (1, -1):
        d = np.hypot(cand[:, 0], cand[:, 1] - sg * RIB2)
        near_arc = np.abs(d - Rp) < 0.55 * s
        near_line = (np.abs(cand[:, 1] - sg * (RIB2 + INS)) < 0.55 * s) & (np.abs(cand[:, 0]) < Rp + 0.05)
        keep &= ~(near_arc & (sg * cand[:, 1] > RIB2 - 0.05)) & ~near_line
    for k in range(NCH):
        c = (G["r_v"] * math.cos(k * FU), G["r_v"] * math.sin(k * FU))
        keep &= np.abs(np.hypot(cand[:, 0] - c[0], cand[:, 1] - c[1]) - rex) > 0.5 * s
    keep &= np.abs(r - (G["vent_r"] - INS)) > 0.5 * s
    V, F, _ = cdt([disc, pa, pb] + vias + [vent], [], cand[keep])
    C = V[F].mean(1)
    pk = pocket_of(C)
    exit_id = -np.ones(len(F), int)
    for k in range(NCH):
        c = (G["r_v"] * math.cos(k * FU), G["r_v"] * math.sin(k * FU))
        exit_id[np.hypot(C[:, 0] - c[0], C[:, 1] - c[1]) < rex] = k
    under_vent = np.hypot(C[:, 0], C[:, 1]) < G["vent_r"] - INS
    out = {}
    for name, sel in (("thin", pk == 0), ("pocket", pk > 0)):
        Fs = F[sel]
        used, inv = np.unique(Fs, return_inverse=True)
        Vs = V[used]
        Fs = inv.reshape(-1, 3)
        if name == "thin":
            T = bilinear(D["Tc_thin"], -G["R_res"], M["raster"]["HC"], Vs[:, 0], Vs[:, 1])
            fi = res_fi(np.hypot(Vs[:, 0], Vs[:, 1]))
        else:
            T = bilinear(D["Tc_pk"], -G["R_res"], M["raster"]["HC"], Vs[:, 0], Vs[:, 1])
            fi = res_fi(np.hypot(Vs[:, 0], np.abs(Vs[:, 1]) - RIB2))
        S = np.stack([Vs[:, 0], Vs[:, 1], fi, np.zeros(len(Vs))], 1)
        E = boundary_edges(Fs)
        mid = 0.5 * (Vs[E[:, 0]] + Vs[E[:, 1]])
        outer = np.hypot(mid[:, 0], mid[:, 1]) > R - 1e-3
        out[name] = dict(V=Vs, F=Fs, S=S, T=T, exit_id=exit_id[sel], under_vent=under_vent[sel],
                         e_outer=E[outer], e_pocket=E[~outer])
    print(f"chamber planform: {len(V)} vertices, {len(F)} triangles")
    return out


# ---------------------------------------------------------------- marching + prisms
def lerp_rows(S, f, i, j):
    u = (f[i] / (f[i] - f[j]))[:, None]
    return S[i] + (S[j] - S[i]) * u


def march(F, f, S):
    """Wet part (f <= 0) of a CCW triangle set: triangles into the extended row array X, their source triangle,
    and the front segments (wet side on the left)."""
    fv = f[F]
    w = fv <= 0
    nw = w.sum(1)
    X, tris, src, segs = [S], [], [], []
    n = len(S)
    full = np.flatnonzero(nw == 3)
    tris.append(F[full])
    src.append(full)
    one = np.flatnonzero(nw == 1)
    if len(one):
        r = np.argmax(w[one], 1)
        a, b, c = F[one, r], F[one, (r + 1) % 3], F[one, (r + 2) % 3]
        k = len(one)
        X += [lerp_rows(S, f, a, b), lerp_rows(S, f, c, a)]
        i_ab, i_ca = n + np.arange(k), n + k + np.arange(k)
        n += 2 * k
        tris.append(np.stack([a, i_ab, i_ca], 1))
        src.append(one)
        segs.append(np.stack([i_ab, i_ca], 1))
    two = np.flatnonzero(nw == 2)
    if len(two):
        r = np.argmin(w[two], 1)
        a, b, c = F[two, (r + 1) % 3], F[two, (r + 2) % 3], F[two, r]
        k = len(two)
        X += [lerp_rows(S, f, b, c), lerp_rows(S, f, c, a)]
        i_bc, i_ca = n + np.arange(k), n + k + np.arange(k)
        n += 2 * k
        tris += [np.stack([a, b, i_bc], 1), np.stack([a, i_bc, i_ca], 1)]
        src += [two, two]
        segs.append(np.stack([i_bc, i_ca], 1))
    segs = np.concatenate(segs) if segs else np.zeros((0, 2), int)
    return np.concatenate(X), np.concatenate(tris), np.concatenate(src), segs


def edge_wet(E, f, S):
    """Wet portions of directed edges: rows (A0, A1), keeping the direction."""
    fa, fb = f[E[:, 0]], f[E[:, 1]]
    A0, A1 = S[E[:, 0]].copy(), S[E[:, 1]].copy()
    both = (fa <= 0) & (fb <= 0)
    first = (fa <= 0) & (fb > 0)
    last = (fa > 0) & (fb <= 0)
    if first.any():
        A1[first] = lerp_rows(S, f, E[first, 0], E[first, 1])
    if last.any():
        A0[last] = lerp_rows(S, f, E[last, 0], E[last, 1])
    m = both | first | last
    return A0[m], A1[m]


def edge_dry(E, f, S):
    return edge_wet(E, -f + 1e-12, S)


def src_rows(A, kind, z, pocket=False):
    """Colour sources for planform rows A (x, y, a, b) at heights z."""
    z = np.broadcast_to(np.asarray(z, float), (len(A),))
    if kind == 2:
        return np.stack([np.full(len(A), 2.0), A[:, 2], res_fk(z, pocket)], 1)
    return np.stack([np.full(len(A), float(kind)), A[:, 2], np.zeros(len(A))], 1)


def emit_layer(buf, X, tri, z, kind, mats, pocket=False, flip=False):
    if not len(tri):
        return
    used, inv = np.unique(tri, return_inverse=True)
    P = X[used]
    F = inv.reshape(-1, 3)
    buf.add(np.c_[P[:, :2], np.full(len(P), z)], F[:, ::-1] if flip else F, src_rows(P, kind, z, pocket), mats)


def emit_walls(buf, A0, A1, z0, z1, kind, sag=0.0, pocket=False, mat=0, nz=5):
    """Walls along A0 -> A1 (liquid on the left) from z0 to z1; sag > 0 bows them into the liquid (meniscus)."""
    if not len(A0):
        return
    d = A1[:, :2] - A0[:, :2]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    nl = np.stack([-d[:, 1], d[:, 0]], 1) / L[:, None]
    lv = nz if sag > 0 else 2
    u = np.linspace(0, 1, lv)
    z = z0 + (z1 - z0) * u
    off = sag * (1 - (2 * u - 1) ** 2)
    s = len(A0)
    P0 = A0[:, None, :2] + nl[:, None, :] * off[None, :, None]
    P1 = A1[:, None, :2] + nl[:, None, :] * off[None, :, None]
    Vt = np.concatenate([np.concatenate([P0, np.broadcast_to(z[None, :, None], (s, lv, 1))], 2),
                         np.concatenate([P1, np.broadcast_to(z[None, :, None], (s, lv, 1))], 2)], 1)
    k = np.arange(lv - 1)
    a, b, c, dd = k, lv + k, lv + k + 1, k + 1
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, dd], 1)])
    F = (np.arange(s)[:, None, None] * 2 * lv + tri[None]).reshape(-1, 3)
    Arows = np.concatenate([np.repeat(A0[:, None, :], lv, 1), np.repeat(A1[:, None, :], lv, 1)], 1).reshape(-1, 4)
    buf.add(Vt.reshape(-1, 3), F, src_rows(Arows, kind, Vt.reshape(-1, 3)[:, 2], pocket), mat)


# ---------------------------------------------------------------- liquid pieces
def groove_liquid(main, sl, t, cut, via_wet):
    P = GP
    f = P["T"] - t
    if np.min(f) > 0:
        return
    for part, buf in ((("main", main), ("slice", sl)) if cut else (("all", main),)):
        sel = P["parts"][part]
        Fp = P["F"][sel]
        X, tri, src, segs = march(Fp, f, P["S"])
        if not len(tri):
            continue
        uv = P["under_via"][sel][src]
        emit_layer(buf, X, tri, ZG, 0, np.where(uv & via_wet, 1, 0))
        emit_layer(buf, X, tri, ZB, 0, 0, flip=True)
        A0, A1 = edge_wet(P["edges"][part], f, P["S"])
        emit_walls(buf, A0, A1, ZB, ZG, 0)
        emit_walls(buf, X[segs[:, 0]], X[segs[:, 1]], ZB, ZG, 0, sag=0.2 * G["d_g"])


def chamber_liquid(buf, t, via_full, vent_wet):
    contact = t >= M["t_contact"]
    for name in ("thin", "pocket"):
        P = CP[name]
        f = P["T"] - t
        top = Z_CT if name == "thin" else Z_PT
        pk = name == "pocket"
        X, tri, src, segs = march(P["F"], f, P["S"])
        if len(tri):
            emit_layer(buf, X, tri, top, 2, np.where(P["under_vent"][src] & vent_wet, 1, 0), pocket=pk)
            emit_layer(buf, X, tri, Z_CB, 2, np.where(P["exit_id"][src] >= 0, 1, 0), flip=True)
            emit_walls(buf, X[segs[:, 0]], X[segs[:, 1]], Z_CB, top, 2, sag=0.2 * (top - Z_CB), pocket=pk)
        if name == "thin":
            A0, A1 = edge_wet(P["e_outer"], f, P["S"])
            emit_walls(buf, A0, A1, Z_CB, Z_CT, 2)
            if not contact:
                A0, A1 = edge_wet(P["e_pocket"], f, P["S"])
                emit_walls(buf, A0, A1, Z_CB, Z_CT, 2, sag=0.2 * (Z_CT - Z_CB))
        elif contact:
            A0, A1 = edge_wet(P["e_pocket"], f, P["S"])
            emit_walls(buf, A0, A1, Z_CT, Z_PT, 2, pocket=True)
            A0, A1 = edge_dry(P["e_pocket"], f, P["S"])
            emit_walls(buf, A1, A0, Z_CB, Z_CT, 2, sag=0.2 * (Z_CT - Z_CB))
        if via_full:
            sel = np.flatnonzero(P["exit_id"] >= 0)
            Xd, trid, _, _ = march(P["F"][sel], -f + 1e-12, P["S"])
            emit_layer(buf, Xd, trid, Z_CB, 1, 0)


def via_liquid(buf, level, full):
    if level <= G["d_g"]:
        return
    rv, re = G["via_r"] - INS, G["via_exit_r"] - INS
    top = Z_CB if full else level
    prof, tags = [(0.0, ZG), (rv, ZG)], [1, 0]
    if top > Z_EXIT:
        prof += [(rv, Z_EXIT), (re, Z_EXIT), (re, top)]
        tags += [0, 0, 0]
        rt = re
    else:
        prof += [(rv, top)]
        tags += [0]
        rt = rv
    if full:
        prof += [(0.0, top)]
        tags += [-1]
    else:
        sag = min(0.6 * rt, 0.06) * min(1.0, (top - ZG) / 0.08)
        u = np.linspace(1, 0, 9)[1:]
        for x in u:
            prof.append((rt * x, top - sag * (1 - x * x)))
            tags.append(0)
        tags[-1] = 0
    tags = tags[:len(prof)]
    for k in range(NCH):
        c = (G["r_v"] * math.cos(k * FU), G["r_v"] * math.sin(k * FU))
        V, F, T = lathe(prof, tags, N_VIA, c)
        buf.add(V, F, np.stack([np.ones(len(V)), pipe_idx(V[:, 2]), np.zeros(len(V))], 1), T)


def vent_liquid(buf, level):
    if level <= Z_CEIL:
        return
    rv, re = G["vent_r"] - INS, G["vent_exit_r"] - INS
    top = min(level, Z_LID - INS)
    prof, tags = [(0.0, Z_CT), (rv, Z_CT)], [1, 0]
    if top > Z_VEXIT:
        prof += [(rv, Z_VEXIT), (re, Z_VEXIT), (re, top)]
        tags += [0, 0, 0]
        rt = re
    else:
        prof += [(rv, top)]
        tags += [0]
        rt = rv
    sag = 0.0 if top >= Z_LID - INS - 1e-6 else min(0.5 * rt, 0.06)
    for x in np.linspace(1, 0, 9)[1:]:
        prof.append((rt * x, top - sag * (1 - x * x)))
        tags.append(0)
    V, F, T = lathe(prof, tags[:len(prof)], 40)
    buf.add(V, F, (3, 0, 0), T)


def drop_mesh(buf, x, y, vol, side=0, nr=7, na=28):
    th = math.radians(M["theta_skin"])
    kk = 2 - 3 * math.cos(th) + math.cos(th) ** 3
    R = (3 * vol / (math.pi * kk)) ** (1 / 3)
    b = R * math.sin(th)
    h = min(R * (1 - math.cos(th)), ZG - ZB - 0.002)
    if side == 0:
        ph = np.linspace(0, 2 * np.pi, na, endpoint=False)
    else:
        a0 = math.atan2(N_C[1], N_C[0]) + (0 if side > 0 else np.pi)
        ph = a0 - np.pi / 2 + np.linspace(0, np.pi, na // 2 + 1)
    Rs = (b * b + h * h) / (2 * h)
    zc = ZB + h - Rs
    z = np.linspace(ZB, ZB + h, nr + 1)
    rr = np.sqrt(np.clip(Rs * Rs - (z - zc) ** 2, 0, None))
    rr[-1] = 0.0
    V = np.stack([x + rr[:, None] * np.cos(ph)[None], y + rr[:, None] * np.sin(ph)[None],
                  np.repeat(z[:, None], len(ph), 1)], -1).reshape(-1, 3)
    buf.add(V, grid_faces(nr + 1, len(ph), side == 0))
    base = np.concatenate([V[:len(ph)], [[x, y, ZB]]])
    jj = np.arange(len(ph) if side == 0 else len(ph) - 1)
    buf.add(base, np.stack([np.full(len(jj), len(ph)), (jj + 1) % len(ph), jj], 1))
    if side != 0:
        e0 = np.array([x + rr * np.cos(ph[0]), y + rr * np.sin(ph[0]), z]).T
        e1 = np.array([x + rr * np.cos(ph[-1]), y + rr * np.sin(ph[-1]), z]).T
        poly = np.concatenate([e1, e0[::-1]])
        cen = np.array([x, y, ZB + h / 3])
        n = len(poly)
        F2 = np.stack([np.full(n, n), np.arange(n), (np.arange(n) + 1) % n], 1)
        nrm = np.cross(poly[1] - cen, poly[0] - cen)
        want = np.array([math.cos(ph[0] - np.pi / 2), math.sin(ph[0] - np.pi / 2), 0])
        if np.dot(nrm, want) < 0:
            F2 = F2[:, ::-1]
        buf.add(np.concatenate([poly, [cen]]), F2)


def drops(main, sl, t, cut):
    act = PORES["active_until"] > t
    for i in np.flatnonzero(act):
        vol = PORES["q"][i] * t
        if vol < 2e-6:
            continue
        x, y = PORES["dx"][i], PORES["dy"][i]
        if cut and PORES["section"][i]:
            drop_mesh(main, x, y, vol, side=-1)
            drop_mesh(sl, x, y, vol, side=+1)
        elif cut and PORES["in_slice"][i]:
            drop_mesh(sl, x, y, vol)
        else:
            drop_mesh(main, x, y, vol)


# ---------------------------------------------------------------- materials
def mat(name):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out


def principled(nt, out, **kw):
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    for k, v in kw.items():
        b.inputs[k].default_value = v
    if out is not None:
        nt.links.new(b.outputs[0], out.inputs[0])
    return b


def clear_shadow(nt, out, bsdf, tint=(1, 1, 1, 1)):
    """Shadow rays pass straight through (thin clear parts would otherwise need refractive caustics to light the skin)."""
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs[0].default_value = tint
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
    nt.links.new(bsdf.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs[0])
    return tr


def math_node(nt, op, a, b=None, c=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def value_node(nt, name, v=0.0):
    n = nt.nodes.new("ShaderNodeValue")
    n.name = name
    n.outputs[0].default_value = v
    return n.outputs[0]


def raster_image(name, arr):
    """Float image whose pixel (i, j) holds arr[i, j] (i along x, j along y)."""
    nx, ny = arr.shape
    img = bpy.data.images.new(name, nx, ny, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    px = np.repeat(arr.T.astype(np.float32)[:, :, None], 4, axis=2)
    px[:, :, 3] = 1.0
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def tex_lookup(nt, img, x, y, x0, size):
    M_ = lambda op, a, b=None: math_node(nt, op, a, b)  # noqa: E731
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(M_("DIVIDE", M_("SUBTRACT", x, x0), size), comb.inputs[0])
    nt.links.new(M_("DIVIDE", M_("SUBTRACT", y, x0), size), comb.inputs[1])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    nt.links.new(comb.outputs[0], tex.inputs[0])
    return tex.outputs["Color"]


def wet_material(img_g, img_c):
    """Resin faces bounding the sweat path: refractive while dry, index-matched (transparent) once wetted.
    Wetness from the arrival-time rasters (grooves, chamber) and the via / vent levels."""
    mm, nt, out = mat("ResinInner")
    glass = principled(nt, None, **{"Base Color": (0.96, 0.98, 1.0, 1), "Transmission Weight": 1.0,
                                     "Roughness": 0.035, "IOR": 1.50})
    wet = nt.nodes.new("ShaderNodeBsdfTransparent")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    x, y, z = sep.outputs[0], sep.outputs[1], sep.outputs[2]

    def Mx(op, a, b=None):
        return math_node(nt, op, a, b)

    t_now = value_node(nt, "t_now")
    via_lv = value_node(nt, "via_level")
    vent_lv = value_node(nt, "vent_level")
    r = Mx("SQRT", Mx("ADD", Mx("MULTIPLY", x, x), Mx("MULTIPLY", y, y)))
    ext = M["raster"]["ext_g"]
    Tg = tex_lookup(nt, img_g, x, y, -ext, 2 * ext)
    Tc = tex_lookup(nt, img_c, x, y, -G["R_res"], 2 * G["R_res"])
    groove = Mx("LESS_THAN", z, G["d_g"] + 0.002)
    chamber = Mx("MULTIPLY", Mx("MULTIPLY", Mx("GREATER_THAN", z, T_DEV - 0.002),
                                Mx("LESS_THAN", z, Z_CEIL + H_EL + 0.002)), Mx("LESS_THAN", r, G["R_res"] + 0.02))
    vent = Mx("MULTIPLY", Mx("GREATER_THAN", z, Z_CEIL + H_EL + 0.002), Mx("LESS_THAN", r, 0.6))
    via = Mx("MULTIPLY", Mx("MULTIPLY", Mx("SUBTRACT", 1.0, groove), Mx("SUBTRACT", 1.0, chamber)),
             Mx("SUBTRACT", 1.0, vent))
    w = Mx("ADD", Mx("ADD", Mx("MULTIPLY", groove, Mx("LESS_THAN", Mx("SUBTRACT", Tg, t_now), 0.0)),
                     Mx("MULTIPLY", chamber, Mx("LESS_THAN", Mx("SUBTRACT", Tc, t_now), 0.0))),
           Mx("ADD", Mx("MULTIPLY", via, Mx("LESS_THAN", z, Mx("ADD", via_lv, 0.002))),
              Mx("MULTIPLY", vent, Mx("LESS_THAN", z, Mx("ADD", vent_lv, 0.002)))))
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(Mx("MINIMUM", w, 1.0), mx.inputs[0])
    nt.links.new(glass.outputs[0], mx.inputs[1])
    nt.links.new(wet.outputs[0], mx.inputs[2])
    clear_shadow(nt, out, mx, (0.97, 0.97, 0.97, 1))
    return mm


def pulse_material(name, col, strength, base, gated):
    """Emission dashes moving along attribute tt (travel time) with the value node t_now."""
    mm, nt, out = mat(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "tt"
    t_now = value_node(nt, "t_now")
    sub = math_node(nt, "SUBTRACT", at.outputs["Fac"], t_now)
    per = nt.nodes.new("ShaderNodeMath")
    per.operation = "DIVIDE"
    per.name = "period"
    per.inputs[1].default_value = 1.0
    nt.links.new(sub, per.inputs[0])
    fr = math_node(nt, "FRACT", per.outputs[0])
    r1 = nt.nodes.new("ShaderNodeMapRange")
    r1.interpolation_type = "SMOOTHSTEP"
    r1.inputs["From Min"].default_value = 0.0
    r1.inputs["From Max"].default_value = 0.3
    nt.links.new(fr, r1.inputs["Value"])
    r2 = nt.nodes.new("ShaderNodeMapRange")
    r2.inputs["From Min"].default_value = 0.3
    r2.inputs["From Max"].default_value = 0.34
    r2.inputs["To Min"].default_value = 1.0
    r2.inputs["To Max"].default_value = 0.0
    nt.links.new(fr, r2.inputs["Value"])
    lift = math_node(nt, "MULTIPLY_ADD", math_node(nt, "MULTIPLY", r1.outputs[0], r2.outputs[0]), 1.0 - base, base)
    if gated:
        st = nt.nodes.new("ShaderNodeAttribute")
        st.attribute_name = "stage"
        s = st.outputs["Fac"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        z = sep.outputs[2]
        g = [value_node(nt, f"vis{i}") for i in range(4)]
        via_lv = value_node(nt, "via_level")
        vent_lv = value_node(nt, "vent_level")

        def band(lo, hi):
            return math_node(nt, "MULTIPLY", math_node(nt, "GREATER_THAN", s, lo), math_node(nt, "LESS_THAN", s, hi))

        v = math_node(nt, "MULTIPLY", band(-0.5, 0.5), g[0])
        v = math_node(nt, "MULTIPLY_ADD", math_node(nt, "MULTIPLY", band(0.5, 1.5), g[1]),
                      math_node(nt, "LESS_THAN", z, via_lv), v)
        v = math_node(nt, "MULTIPLY_ADD", band(1.5, 2.5), g[2], v)
        v = math_node(nt, "MULTIPLY_ADD", math_node(nt, "MULTIPLY", band(2.5, 3.5), g[3]),
                      math_node(nt, "LESS_THAN", z, vent_lv), v)
        lift = math_node(nt, "MULTIPLY", lift, v)
    else:
        vis = nt.nodes.new("ShaderNodeMath")
        vis.operation = "MULTIPLY"
        vis.name = "vis"
        vis.inputs[1].default_value = 1.0
        nt.links.new(lift, vis.inputs[0])
        lift = vis.outputs[0]
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = col
    e.inputs[1].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lift, mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(e.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs[0])
    return mm


def make_materials():
    m = {}
    for name, key, base, rough, trans, ior, em in (
            ("Resin", "resin", (0.96, 0.98, 1.0, 1), 0.035, 1.0, 1.50, 0.0),
            ("ResinSection", "section", (0.80, 0.88, 0.96, 1), 0.55, 0.0, 1.50, 0.2)):
        mm, nt, out = mat(name)
        b = principled(nt, out, **{"Base Color": base, "Transmission Weight": trans, "Roughness": rough, "IOR": ior,
                                   "Emission Color": base, "Emission Strength": em})
        clear_shadow(nt, out, b, (0.97, 0.97, 0.97, 1))
        m[key] = mm
    ext, hg = M["raster"]["ext_g"], M["raster"]["HG"]
    m["img_g"] = raster_image("ArrivalGrooves", D["Tg"].astype(np.float32))
    m["img_c"] = raster_image("ArrivalChamber", D["Tc"].astype(np.float32))
    m["inner"] = wet_material(m["img_g"], m["img_c"])
    assert abs(D["Tg"].shape[0] * hg - 2 * ext) < hg

    mm, nt, out = mat("Liquid")
    b = principled(nt, out, **{"Transmission Weight": 1.0, "Roughness": 0.015, "IOR": 1.333,
                               "Emission Strength": 0.0})
    clear_shadow(nt, out, b, (0.85, 0.92, 1.0, 1))
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "na"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    while len(els) < len(NA_RAMP):
        els.new(0.5)
    for i, hx in enumerate(NA_RAMP):
        els[i].position = i / (len(NA_RAMP) - 1)
        els[i].color = srgb_to_lin(hx)
    tint = nt.nodes.new("ShaderNodeGamma")
    tint.inputs["Gamma"].default_value = 0.7
    nt.links.new(at.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], tint.inputs[0])
    nt.links.new(tint.outputs[0], b.inputs["Base Color"])
    em = nt.nodes.new("ShaderNodeMixRGB")
    em.blend_type = "MULTIPLY"
    em.inputs[0].default_value = 1.0
    em.inputs[2].default_value = (0.35, 0.35, 0.35, 1)
    nt.links.new(ramp.outputs[0], em.inputs[1])
    nt.links.new(em.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 0.55
    m["liquid"] = mm
    mm, nt, out = mat("LiquidInterface")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr.outputs[0], out.inputs[0])
    m["interface"] = mm

    mm, nt, out = mat("Skin")
    b = principled(nt, out, **{"Roughness": 0.48, "Subsurface Weight": 0.85, "Subsurface Scale": 0.35,
                               "Subsurface Radius": (1.0, 0.42, 0.25), "Coat Weight": 0.15, "Coat Roughness": 0.25})
    b.subsurface_method = "BURLEY"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    layers = [(0.0, (0.80, 0.60, 0.34)), (0.30, (0.80, 0.60, 0.34)), (0.36, (0.66, 0.27, 0.24)),
              (0.965, (0.72, 0.38, 0.32)), (0.985, (0.66, 0.42, 0.31)), (1.0, (0.62, 0.38, 0.27))]
    while len(els) < len(layers):
        els.new(0.5)
    for e, (pos, c) in zip(els, layers):
        e.position, e.color = pos, c + (1,)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -3.2
    mr.inputs["From Max"].default_value = SKIN_Z
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], ramp.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.9
    noise.inputs["Detail"].default_value = 6
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "OVERLAY"
    mix.inputs[0].default_value = 0.18
    nt.links.new(ramp.outputs[0], mix.inputs[1])
    nt.links.new(noise.outputs["Color"], mix.inputs[2])
    nt.links.new(mix.outputs[0], b.inputs["Base Color"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 1.3
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 6.0
    n2.inputs["Detail"].default_value = 8
    add = math_node(nt, "MULTIPLY_ADD", n2.outputs["Fac"], 0.35, vor.outputs["Distance"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(add, bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    m["skin"] = mm

    mm, nt, out = mat("DuctWall")
    principled(nt, out, **{"Base Color": (0.55, 0.16, 0.18, 1), "Roughness": 0.4, "Subsurface Weight": 0.3,
                           "Subsurface Scale": 0.1})
    m["duct"] = mm
    mm, nt, out = mat("Pore")
    principled(nt, out, **{"Base Color": (0.20, 0.08, 0.06, 1), "Roughness": 0.35})
    m["pore"] = mm
    for name, base, metal, rough in (("ElectrodeAg", (0.62, 0.62, 0.60, 1), 1.0, 0.40),
                                     ("ElectrodeISE", (0.07, 0.055, 0.05, 1), 0.0, 0.25)):
        mm, nt, out = mat(name)
        b = principled(nt, None, **{"Base Color": base, "Metallic": metal, "Roughness": rough,
                                    "Emission Color": (1.0, 0.78, 0.35, 1), "Emission Strength": 0.0})
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.name = "ghost"
        mx.inputs[0].default_value = 0.68
        nt.links.new(b.outputs[0], mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        clear_shadow(nt, out, mx)
        m[name] = mm
    mm, nt, out = mat("Wire")
    principled(nt, out, **{"Base Color": (0.80, 0.78, 0.74, 1), "Metallic": 1.0, "Roughness": 0.3})
    m["wire"] = mm

    mm, nt, out = mat("Pad")
    b = principled(nt, out, **{"Base Color": (0.93, 0.93, 0.91, 1), "Roughness": 0.85, "Subsurface Weight": 0.25,
                               "Subsurface Scale": 0.15, "Subsurface Radius": (1.0, 1.0, 1.0)})
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    r = math_node(nt, "SQRT", math_node(nt, "ADD", math_node(nt, "MULTIPLY", sep.outputs[0], sep.outputs[0]),
                                        math_node(nt, "MULTIPLY", sep.outputs[1], sep.outputs[1])))
    wet_r = value_node(nt, "wet_r")
    wmask = nt.nodes.new("ShaderNodeMapRange")
    wmask.interpolation_type = "SMOOTHSTEP"
    nt.links.new(math_node(nt, "SUBTRACT", wet_r, r), wmask.inputs["Value"])
    wmask.inputs["From Min"].default_value = -0.05
    wmask.inputs["From Max"].default_value = 0.25
    fib = nt.nodes.new("ShaderNodeTexNoise")
    fib.inputs["Scale"].default_value = 14.0
    fib.inputs["Detail"].default_value = 10
    fib.inputs["Distortion"].default_value = 2.5
    col = nt.nodes.new("ShaderNodeMixRGB")
    nt.links.new(wmask.outputs[0], col.inputs[0])
    col.inputs[1].default_value = (0.93, 0.93, 0.91, 1)
    col.inputs[2].default_value = (0.22, 0.42, 0.72, 1)
    tex = nt.nodes.new("ShaderNodeMixRGB")
    tex.blend_type = "MULTIPLY"
    tex.inputs[0].default_value = 0.12
    nt.links.new(col.outputs[0], tex.inputs[1])
    nt.links.new(fib.outputs["Color"], tex.inputs[2])
    nt.links.new(tex.outputs[0], b.inputs["Base Color"])
    nt.links.new(math_node(nt, "MULTIPLY_ADD", wmask.outputs[0], -0.5, 0.85), b.inputs["Roughness"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(fib.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    m["pad"] = mm

    m["flow"] = pulse_material("Flow", (0.78, 0.93, 1.0, 1), 2.2, 0.0, True)
    m["ductflow"] = pulse_material("DuctFlow", (0.25, 0.55, 1.0, 1), 2.5, 0.1, False)
    return m


# ---------------------------------------------------------------- objects
def new_obj(name, me=None, mats=(), parent=None):
    me = me or bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m_ in mats:
        me.materials.append(m_)
    if parent is not None:
        ob.parent = parent
    return ob


def obj_from_buf(name, buf, mats, smooth=True, parent=None, attr="na"):
    V, F, S, MI = buf.arrays()
    ob = new_obj(name, mats=mats, parent=parent)
    write_mesh(ob.data, V, F, S[:, 1], MI, attr=attr, smooth=smooth)
    return ob


def merge(ob, dist=1e-6):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bm.to_mesh(ob.data)
    bm.free()


def boolean(target, cutter, op, name):
    md = target.modifiers.new("b", "BOOLEAN")
    md.operation = op
    md.object = cutter
    md.solver = "EXACT"
    md.material_mode = "TRANSFER"
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(target.evaluated_get(dg))
    target.modifiers.remove(md)
    ob = new_obj(name, me)
    ob.matrix_world = target.matrix_world.copy()
    return ob


def solid(name, V, F, mats, smooth=False):
    ob = new_obj(name, mats=mats)
    write_mesh(ob.data, np.asarray(V), np.asarray(F), smooth=smooth)
    return ob


def sector_solid(th0, th1, r0, r1, z0, z1, n=48):
    th = np.radians(np.linspace(th0, th1, n))
    prof = np.array([[r0, z0], [r1, z0], [r1, z1], [r0, z1]])
    V = np.array([[r * math.cos(t), r * math.sin(t), z] for t in th for r, z in prof])
    F = []
    for i in range(n - 1):
        for j in range(4):
            a, b = i * 4 + j, i * 4 + (j + 1) % 4
            F += [(a, b, b + 4), (a, b + 4, a + 4)]
    F += [(0, 2, 1), (0, 3, 2)]
    e = (n - 1) * 4
    F += [(e, e + 1, e + 2), (e, e + 2, e + 3)]
    F = np.array(F)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    return V, (F[:, ::-1] if vol < 0 else F)


def box_solid(x0, x1, y0, y1, z0, z1):
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    F = np.array([(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7),
                  (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)])
    return V, F


def device_hull(mats):
    R, f = G["R_dev"], G["fillet"]
    arc = [(R - f + f * math.cos(a), f + f * math.sin(a)) for a in np.linspace(-np.pi / 2, 0, 16)]
    prof = [(0.0, 0.0)] + arc + [(R, T_DEV), (G["lid_R"], T_DEV), (G["lid_R"], Z_LID), (0.0, Z_LID)]
    V, F, _ = lathe(prof, [0] * len(prof), 720)
    hull = solid("Hull", V, F, [mats["resin"]])
    bpy.ops.wm.stl_import(filepath=FLUID_STL)
    fl = bpy.context.selected_objects[0]
    fl.name = "FluidCutter"
    merge(fl, 1e-5)
    co = np.zeros(len(fl.data.vertices) * 3)
    fl.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[co[:, 2] < 1e-5, 2] = -0.05
    co[co[:, 2] > Z_LID - 1e-5, 2] = Z_LID + 0.05
    fl.data.vertices.foreach_set("co", co.ravel())
    fl.data.update()
    fl.data.materials.append(mats["inner"])
    cutters = [fl]
    pg = G["plate_grow"]
    for k in range(2):
        a = math.radians(G["peg_ang"] + 180 * k)
        c = (G["peg_pos"] * math.cos(a), G["peg_pos"] * math.sin(a))
        rh, rm, rp = G["peg_hole_r"], G["peg_hole_r"] + pg, G["peg_r"]
        zb, zm, zp = T_DEV - G["peg_hole_d"], T_DEV - G["plate_depth"], T_DEV - G["peg_L"]
        prof = [(0, zb), (rh, zb), (rh, zm), (rm, zm), (rm, T_DEV), (rp, T_DEV), (rp, zp), (0, zp)]
        V, F, _ = lathe(prof, [0] * len(prof), 48, c)
        cutters.append(solid(f"PegAir{k}", V, F, [mats["resin"]]))
    for sg in (1, -1):
        rw, re = G["wire_r"], G["wire_r"] + pg
        zm = Z_LID - G["plate_depth"]
        prof = [(0, Z_CEIL + H_EL - 0.01), (rw, Z_CEIL + H_EL - 0.01), (rw, zm), (re, zm), (re, Z_LID + 0.05),
                (0, Z_LID + 0.05)]
        V, F, _ = lathe(prof, [0] * len(prof), 32, (0.0, sg * G["wire_pos"]))
        cutters.append(solid(f"WireHole{sg}", V, F, [mats["resin"]]))
    cur = hull
    for i, cobj in enumerate(cutters):
        nxt = boolean(cur, cobj, "DIFFERENCE", f"Device{i}")
        if cur is not hull:
            bpy.data.objects.remove(cur, do_unlink=True)
        cur = nxt
    for ob in [hull] + cutters:
        bpy.data.objects.remove(ob, do_unlink=True)
    cur.name = "Device"
    cur.data.shade_smooth()
    cur.data.set_sharp_from_angle(angle=math.radians(35))
    print("device:", len(cur.data.polygons), "faces; materials", [m_.name for m_ in cur.data.materials])
    return cur


def duct_paths(z_coil=-1.9, R=0.05, half=0.14, rows=5):
    """Schematic eccrine glands in the cut plane: wavy duct from each section pore down to a secretory coil."""
    out = []
    for i, x0 in enumerate(M["section_r"]):
        u = np.linspace(0, 1, 60)
        z = SKIN_Z + (z_coil + R - SKIN_Z) * u
        pts = list(np.stack([x0 + 0.035 * np.sin(3 * np.pi * u) * (1 if i % 2 else -1), 0 * u, z], 1))
        th = np.linspace(np.pi, 1.5 * np.pi, 8)[1:]
        pts += [(x0 + R + R * math.cos(t), 0, z_coil + R + R * math.sin(t)) for t in th]
        xs = x0 + R
        for k in range(rows):
            zk = z_coil - 2 * R * k
            sgn = 1 if k % 2 == 0 else -1
            a0, a1 = (xs, xs + 2 * half) if sgn > 0 else (xs + 2 * half, xs)
            pts += [(x, 0, zk) for x in np.linspace(a0, a1, 10)[1:]]
            if k < rows - 1:
                pts += [(a1 + sgn * R * math.cos(t), 0, zk - R + R * math.sin(t))
                        for t in np.linspace(np.pi / 2, -np.pi / 2, 12)[1:]]
        P = np.array(pts, float)
        P[:, :2] = rot2(P[:, :2], TH_C)
        out.append(P)
    return out


def pad_halves(mats):
    V, F, _ = lathe([(0, PAD_Z0), (M["pad_R"], PAD_Z0), (M["pad_R"], PAD_Z1), (0, PAD_Z1)], [0] * 4, 256)
    pad = solid("PadFull", V, F, [mats["pad"]], smooth=False)
    out = []
    for name, x0, x1 in (("PadBack", -10, 0), ("PadFront", 0, 10)):
        bx = solid("PadBox", *box_solid(x0, x1, -10, 10, PAD_Z0 - 1, PAD_Z1 + 1), [mats["pad"]])
        ob = boolean(pad, bx, "INTERSECT", name)
        bpy.data.objects.remove(bx, do_unlink=True)
        out.append(ob)
    bpy.data.objects.remove(pad, do_unlink=True)
    fm = mats["pad"].copy()
    fm.name = "PadFront"
    nt = fm.node_tree
    o_ = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    sh = o_.inputs[0].links[0].from_socket
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.name = "fade"
    mx.inputs[0].default_value = 0.0
    nt.links.new(sh, mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], o_.inputs[0])
    out[1].data.materials[0] = fm
    mats["pad_front"] = fm
    return out


def electrodes(mats):
    out = []
    R = G["R_el"] - 0.004
    for name, sg, mname in (("ElectrodeISE", 1, "ElectrodeISE"), ("ElectrodeRef", -1, "ElectrodeAg")):
        th = np.linspace(0, np.pi, 96)
        poly = np.stack([R * np.cos(th), sg * (RIB2 + 0.004 + R * np.sin(th))], 1)
        n = len(poly)
        z0, z1 = Z_CEIL + H_EL - 0.001, Z_CEIL + H_EL + 0.006
        V = np.concatenate([np.c_[poly, np.full(n, z0)], np.c_[poly, np.full(n, z1)]])
        c0 = poly.mean(0)
        V = np.concatenate([V, [[c0[0], c0[1], z0], [c0[0], c0[1], z1]]])
        j = np.arange(n)
        j1 = (j + 1) % n
        F = np.concatenate([np.stack([np.full(n, 2 * n), j1, j], 1), np.stack([np.full(n, 2 * n + 1), j + n, j1 + n], 1),
                            np.stack([j, j1, j1 + n], 1), np.stack([j, j1 + n, j + n], 1)])
        vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
        out.append(solid(name, V, F[:, ::-1] if vol < 0 else F, [mats[mname]]))
        u = np.linspace(0, 1, 40)
        y = sg * G["wire_pos"]
        P = [(0, y, z0 + 0.003 + (2.4 - z0) * x) for x in u]
        phi, rb = math.radians(40), 1.6
        for a in np.linspace(0, phi, 20)[1:]:
            P.append((0, y + sg * rb * (1 - math.cos(a)), 2.4 + rb * math.sin(a)))
        y1, z1 = P[-1][1], P[-1][2]
        P += [(0, y1 + sg * d * math.sin(phi), z1 + d * math.cos(phi)) for d in np.linspace(0, 30, 40)[1:]]
        V, F, S, MI = tube_path(np.array(P), 0.1, 14).arrays()
        out.append(solid(f"Wire{sg}", V, F, [mats["wire"]], smooth=True))
    return out


def flow_lines(mats):
    """Schematic flow dashes (tt = travel time along the model velocities): tree centre lines, vias, chamber
    streamlines from the vent-mode Stokes stream function, vent."""
    buf = Buf()
    th6 = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    t_end = 0.0

    def tube(pts, tt, stage, r=0.009):
        _, Nn, Un = frames(pts)
        prof = np.stack([r * np.cos(th6), r * np.sin(th6)], 1)
        sweep(buf, pts, Nn, Un, np.ones(len(pts)), prof, np.stack([np.full(len(pts), stage), tt, 0 * tt], 1), True)

    for i in range(M["n_paths"]):
        p = D[f"path{i}"]
        via = np.ptp(p[:, 2]) > 0.1
        for k in range(NCH):
            xy = rot2(p[:, :2], k * FU)
            z = p[:, 2] if via else np.full(len(p), G["d_g"] / 2)
            tube(np.c_[xy, z], p[:, 3], 1.0 if via else 0.0)
    for i in range(M["n_stream"]):
        line = D[f"stream{i}"]
        sel = np.linspace(0, len(line) - 1, min(len(line), 80)).astype(int)
        line = line[sel]
        t_end = max(t_end, line[-1, 2])
        for k in range(NCH):
            ph = k * FU
            pts = np.stack([line[:, 0] * math.cos(ph), line[:, 0] * math.sin(ph), line[:, 1]], 1)
            tube(pts, line[:, 2], 2.0, 0.007)
    z = np.linspace(Z_CEIL, Z_LID, 20)
    u = M["Q_uL_min"] / (math.pi * G["vent_r"] ** 2)
    tube(np.stack([0 * z, 0 * z, z], 1), t_end + (z - Z_CEIL) / u, 3.0, 0.012)
    V, F, S, MI = buf.arrays()
    ob = new_obj("FlowLines", mats=[mats["flow"]])
    write_mesh(ob.data, V, F, S[:, 1], attr="tt")
    at = ob.data.attributes.new("stage", "FLOAT", "POINT")
    at.data.foreach_set("value", S[:, 0].astype(np.float32))
    return ob


def build_scene(o):
    sc = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    us = sc.unit_settings
    us.system, us.scale_length, us.length_unit = "METRIC", 0.001, "MILLIMETERS"
    mats = make_materials()
    objs = {"mats": mats}

    dev = device_hull(mats)
    objs["device"] = dev
    Vs, Fs = sector_solid(SLICE["th0"], SLICE["th1"], SLICE["r0"], SLICE["r1"], -3.6, 1.6)
    cutter = solid("SliceCutter", Vs, Fs, [mats["section"]])
    objs["device_cut"] = boolean(dev, cutter, "DIFFERENCE", "DeviceCut")
    objs["device_slice"] = boolean(dev, cutter, "INTERSECT", "DeviceSlice")

    skin = new_obj("Skin", mats=[mats["skin"]])
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=256, radius1=150.0, radius2=150.0, depth=3.2 - abs(SKIN_Z))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, -(3.2 - abs(SKIN_Z)) / 2 + SKIN_Z))
    bm.to_mesh(skin.data)
    bm.free()
    objs["skin"] = skin
    ducts = duct_paths()
    carve = Buf()
    for pth in ducts:
        V_, F_, _, _ = tube_path(np.concatenate([pth[:1] + [0, 0, 0.05], pth]), 0.032).arrays()
        carve.add(V_, F_)
    carver = obj_from_buf("DuctCarver", carve, [mats["duct"]])
    merge(carver)
    cutter_skin = solid("SliceCutterSkin", *sector_solid(SLICE["th0"], SLICE["th1"], SLICE["r0"], SLICE["r1"],
                                                         -2.6, 1.6), [mats["skin"]])
    sk_cut0 = boolean(skin, cutter_skin, "DIFFERENCE", "SkinCut0")
    objs["skin_cut"] = boolean(sk_cut0, carver, "DIFFERENCE", "SkinCut")
    bpy.data.objects.remove(sk_cut0, do_unlink=True)
    objs["skin_slice"] = boolean(skin, cutter_skin, "INTERSECT", "SkinSlice")
    for ob in (cutter, cutter_skin, carver):
        bpy.data.objects.remove(ob, do_unlink=True)

    rig = bpy.data.objects.new("SliceRig", None)
    sc.collection.objects.link(rig)
    for k in ("device_slice", "skin_slice"):
        objs[k].parent = rig
    objs["rig"] = rig

    duct_liq = Buf()
    for pth in ducts:
        T = np.gradient(pth, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        Uv = np.tile([N_C[0], N_C[1], 0.0], (len(pth), 1))
        Nv = np.cross(Uv, T)
        th = np.linspace(np.pi, 2 * np.pi, 9)
        prof = np.stack([0.026 * np.cos(th), 0.026 * np.sin(th)], 1)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=1))])
        tt = (arc[-1] - arc) / 0.35
        S = np.stack([np.zeros(len(tt)), tt, 0 * tt], 1)
        sweep(duct_liq, pth, Nv, Uv, np.ones(len(pth)), prof, S)
        sweep(duct_liq, pth, Nv, Uv, np.ones(len(pth)), np.array([[0.026, 0.0], [-0.026, 0.0]]), S)
    objs["ducts"] = obj_from_buf("DuctSweat", duct_liq, [mats["ductflow"]], attr="tt")

    pores, pores_sl = Buf(), Buf()
    ring = np.stack([0.03 * np.cos(np.linspace(0, 2 * np.pi, 9)[:-1]), 0.03 * np.sin(np.linspace(0, 2 * np.pi, 9)[:-1])], 1)
    for x, y, insl in zip(PORES["x"], PORES["y"], PORES["in_slice"]):
        V_ = np.concatenate([[[x, y, SKIN_Z + 0.0004]], np.stack([x + ring[:, 0], y + ring[:, 1],
                                                                  np.full(8, SKIN_Z + 0.0004)], 1)])
        F_ = np.stack([np.zeros(8, int), np.arange(1, 9), np.r_[np.arange(2, 9), 1]], 1)
        (pores_sl if insl else pores).add(V_, F_)
    objs["pores"] = obj_from_buf("Pores", pores, [mats["pore"]], smooth=False)
    objs["pores_slice"] = obj_from_buf("PoresSlice", pores_sl, [mats["pore"]], smooth=False, parent=rig)

    objs["pad_back"], objs["pad_front"] = pad_halves(mats)
    for ob in electrodes(mats):
        objs[ob.name] = ob
    objs["flow"] = flow_lines(mats)
    objs["liquid"] = new_obj("Liquid", mats=[mats["liquid"], mats["interface"]])
    objs["liquid_slice"] = new_obj("LiquidSlice", mats=[mats["liquid"], mats["interface"]], parent=rig)
    setup_render(o)
    setup_world()
    setup_lights()
    setup_camera(objs)
    setup_rig(rig, objs["pad_front"])
    return objs


def setup_render(o):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    gpu = False
    try:
        pr = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            pr.compute_device_type = kind
            pr.get_devices()
            devs = [d for d in pr.devices if d.type == kind]
            if devs:
                for d in pr.devices:
                    d.use = d.type == kind
                gpu = True
                break
    except Exception as e:  # noqa: BLE001
        print("GPU setup failed:", e)
    cy.device = "GPU" if gpu else "CPU"
    print("Cycles device:", cy.device)
    cy.samples = o["samples"]
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.05
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_use_gpu = gpu
    cy.max_bounces = 16
    cy.transmission_bounces = 16
    cy.transparent_max_bounces = 24
    cy.glossy_bounces = 8
    cy.diffuse_bounces = 2
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    cy.sample_clamp_indirect = 8.0
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = round(1920 * o["scale"]), round(1080 * o["scale"])
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            pass
    sc.view_settings.exposure = -0.45
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 0, NF - 1


def setup_world():
    w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els.new(0.5)
    for e, pos, c in zip(els, (0.0, 0.5, 1.0), ((0.012, 0.013, 0.016), (0.07, 0.075, 0.085), (0.26, 0.27, 0.29))):
        e.position, e.color = pos, c + (1,)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.2
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], ramp.inputs[0])
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(tc.outputs["Generated"], dot.inputs[0])
    dot.inputs[1].default_value = Vector((-55, -40, 75)).normalized()
    box = nt.nodes.new("ShaderNodeMapRange")
    box.interpolation_type = "SMOOTHSTEP"
    box.inputs["From Min"].default_value = 0.90
    box.inputs["From Max"].default_value = 0.985
    nt.links.new(dot.outputs["Value"], box.inputs["Value"])
    add = nt.nodes.new("ShaderNodeMixRGB")
    add.blend_type = "ADD"
    nt.links.new(box.outputs[0], add.inputs[0])
    nt.links.new(ramp.outputs[0], add.inputs[1])
    add.inputs[2].default_value = (1.3, 1.26, 1.2, 1)
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(add.outputs[0], bg.inputs[0])
    cam_bg = nt.nodes.new("ShaderNodeBackground")
    cam_bg.inputs[0].default_value = (0.010, 0.012, 0.016, 1)
    lp = nt.nodes.new("ShaderNodeLightPath")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
    nt.links.new(bg.outputs[0], mx.inputs[1])
    nt.links.new(cam_bg.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs[0])


def setup_lights():
    sc = bpy.context.scene
    for name, loc, power, size, col in (("Key", (-55, -40, 75), 1.1e5, 60, (1.0, 0.96, 0.9)),
                                        ("Rim", (50, 60, 35), 0.6e5, 40, (0.85, 0.92, 1.0)),
                                        ("Fill", (60, -50, 40), 0.25e5, 70, (1.0, 1.0, 1.0)),
                                        ("Top", (0, 0, 90), 0.35e5, 50, (1.0, 1.0, 1.0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = power, size, col
        ld.shape = "DISK"
        ob = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(ob)
        ob.location = loc
        d = -Vector(loc).normalized()
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        ob.visible_glossy = False


def sph(d, az, el, c=(0, 0, 0)):
    az, el = math.radians(az), math.radians(el)
    return (c[0] + d * math.cos(el) * math.cos(az), c[1] + d * math.cos(el) * math.sin(az), c[2] + d * math.sin(el))


def rotc(p, a=TH_C):
    return (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a), p[2])


CAM_KEYS = [  # (tau s, camera location, target, lens mm)
    (0.0, sph(60, 212, 26), (0, 0, -0.5), 50),
    (4.0, sph(54, 242, 30), (0, 0, -0.5), 50),
    (5.3, sph(40, 345, 30, (6, 2, 0)), (8, 2, -0.5), 50),
    (6.6, rotc((19.5, 11.5, 2.6)), rotc((10.6, 0.0, -0.55)), 50),
    (8.0, rotc((16.4, 8.4, 1.9)), rotc((10.6, 0.0, -0.55)), 50),
    (9.6, rotc((14.4, 6.9, 1.25)), rotc((10.5, 0.0, -0.6)), 50),
    (11.6, sph(50, 335, 55), (0.6, -0.4, 0), 50),
    (14.2, sph(30, 338, 54, (5.0, -2.4, 0.0)), (5.0, -2.4, 0.0), 50),
    (16.4, sph(15.5, 345, 47, (3.0, -1.2, 0.5)), (3.0, -1.2, 0.5), 50),
    (19.2, sph(13.5, 352, 44, (2.6, -0.8, 0.7)), (2.6, -0.8, 0.7), 50),
    (20.4, sph(14.5, 0, 56, (1.4, 0.0, 1.1)), (1.4, 0.0, 1.1), 50),
    (25.6, sph(13.5, 14, 58, (1.2, 0.0, 1.1)), (1.2, 0.0, 1.1), 50),
    (27.4, sph(19, 22, 50, (0.2, 0.0, 1.4)), (0.2, 0.0, 1.4), 50),
    (29.4, sph(40, 340, 52), (0.5, 0, 0.3), 50),
    (31.2, sph(26, 352, 56, (0.8, 0, 0.9)), (0.8, 0, 0.9), 50),
    (33.8, sph(21, 2, 58, (0.7, 0, 1.0)), (0.7, 0, 1.0), 50),
    (38.5, sph(40, 14, 52), (0.5, 0, 0.3), 50),
]


def setup_camera(objs):
    sc = bpy.context.scene
    cd = bpy.data.cameras.new("Camera")
    cd.sensor_width = 36
    cd.clip_start, cd.clip_end = 0.05, 2000
    cam = bpy.data.objects.new("Camera", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = bpy.data.objects.new("CamTarget", None)
    sc.collection.objects.link(tgt)
    con = cam.constraints.new("TRACK_TO")
    con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    for tau, loc, aim, lens in CAM_KEYS:
        f = frame_of(tau)
        cam.location, tgt.location, cd.lens = loc, aim, lens
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)
        cd.keyframe_insert("lens", frame=f)
    objs["camera"], objs["target"] = cam, tgt


RIG_KEYS = [(0.0, 0.0), (4.3, 0.0), (5.9, 1.0), (9.9, 1.0), (11.2, 0.0)]
PAD_KEYS = [(0.0, 0.0), (10.2, 0.0), (11.4, 1.0), (38.5, 1.0)]


def ramp_amount(keys, tau):
    xs, ys = zip(*keys)
    i = max(0, min(len(xs) - 2, int(np.searchsorted(xs, tau, side="right") - 1)))
    u = min(max((tau - xs[i]) / (xs[i + 1] - xs[i]), 0.0), 1.0)
    return ys[i] + (ys[i + 1] - ys[i]) * u * u * (3 - 2 * u)


def rig_amount(tau):
    return ramp_amount(RIG_KEYS, tau)


def rig_matrix(amount):
    lift = Matrix.Translation(rotc((5.5 * amount, 9.0 * amount, 11.0 * amount)))
    ax = TH_C + math.radians(20)
    rot = Matrix.Rotation(math.radians(-25 * amount), 4, Vector((math.cos(ax), math.sin(ax), 0)))
    return lift @ rot


def setup_rig(rig, pad_front):
    for f in range(NF):
        amt = rig_amount(TAU[f])
        if f == 0 or abs(amt - rig_amount(TAU[f - 1])) > 1e-9 or f == NF - 1:
            rig.matrix_world = rig_matrix(amt)
            rig.keyframe_insert("location", frame=f)
            rig.keyframe_insert("rotation_euler", frame=f)
        p = ramp_amount(PAD_KEYS, TAU[f])
        if f == 0 or abs(p - ramp_amount(PAD_KEYS, TAU[f - 1])) > 1e-9 or f == NF - 1:
            pad_front.location = (0.0, 0.0, 2.0 * p)
            pad_front.keyframe_insert("location", frame=f)


# ---------------------------------------------------------------- per-frame update
STATE = {"key": None, "S": None, "S_sl": None}


def liquid_key(f, cut):
    t = T_MIN[f]
    return (cut, "static") if t >= M["t_vent"] + 0.5 else (cut, float(t))


def update(objs, f):
    tau, t = TAU[f], T_MIN[f]
    amt = rig_amount(tau)
    cut = amt > 1e-6
    pad_fade = ramp_amount(PAD_KEYS, tau)
    pad_off = pad_fade > 0.999
    objs["mats"]["pad_front"].node_tree.nodes["fade"].inputs[0].default_value = pad_fade
    for k, show in (("device", not cut), ("skin", not cut), ("device_cut", cut), ("device_slice", cut),
                    ("skin_cut", cut), ("skin_slice", cut), ("ducts", cut), ("pad_front", not pad_off)):
        objs[k].hide_render = not show
    via_lv = float(D["via_level"][f])
    vent_lv = float(D["vent_level"][f])
    key = liquid_key(f, cut)
    if key != STATE["key"]:
        main, sl = Buf(), Buf()
        via_full = t >= M["t_channels"]
        groove_liquid(main, sl, t, cut, via_lv > G["d_g"])
        drops(main, sl, t, cut)
        via_liquid(main, via_lv, via_full)
        if t >= M["t_channels"]:
            chamber_liquid(main, t, via_full, vent_lv > Z_CEIL)
        vent_liquid(main, vent_lv)
        for ob, b, sk in ((objs["liquid"], main, "S"), (objs["liquid_slice"], sl, "S_sl")):
            V, F, S, MI = b.arrays()
            write_mesh(ob.data, V, F, na_values(f, S), MI)
            STATE[sk] = S
        STATE["key"] = key
    elif t > T_STEP:
        set_attr(objs["liquid"].data, na_values(f, STATE["S"]))
        set_attr(objs["liquid_slice"].data, na_values(f, STATE["S_sl"]))

    mats = objs["mats"]
    nt = mats["inner"].node_tree
    nt.nodes["t_now"].outputs[0].default_value = t
    nt.nodes["via_level"].outputs[0].default_value = via_lv if via_lv > 0 else -1.0
    nt.nodes["vent_level"].outputs[0].default_value = vent_lv if vent_lv > 0 else -1.0
    mats["pad"].node_tree.nodes["wet_r"].outputs[0].default_value = float(D["pad_r"][f]) if D["pad_r"][f] > 0 else -1
    nt = mats["flow"].node_tree
    nt.nodes["t_now"].outputs[0].default_value = float(D["t_pulse"][f])
    nt.nodes["period"].inputs[1].default_value = 1.6
    nt.nodes["via_level"].outputs[0].default_value = via_lv
    nt.nodes["vent_level"].outputs[0].default_value = vent_lv
    fade = lambda t0, w=1.5: float(np.clip((t - t0) / w, 0, 1))  # noqa: E731
    for i, t0 in enumerate((M["t_grooves"], M["t_grooves"], M["t_full"], M["t_full"])):
        nt.nodes[f"vis{i}"].outputs[0].default_value = 0.85 * fade(t0)
    objs["flow"].hide_render = bool(t < M["t_grooves"])
    nt = mats["ductflow"].node_tree
    nt.nodes["t_now"].outputs[0].default_value = t
    nt.nodes["period"].inputs[1].default_value = 1.2
    tc = M["t_contact"]
    glow = 0.0
    if t >= tc:
        x = tau - float(np.interp(tc, T_MIN, TAU))
        glow = 4.0 * math.exp(-x / 0.9) * (1 - math.exp(-x / 0.06)) + 0.15
    for name in ("ElectrodeAg", "ElectrodeISE"):
        mats[name].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = glow


# ---------------------------------------------------------------- pores
def pore_table():
    x, y = D["pore_x"], D["pore_y"]
    cap_ = D["pore_captured"].astype(bool)
    r = np.hypot(x, y)
    th = np.degrees(np.arctan2(y, x)) % 360
    sec = D["pore_section"].astype(bool)
    side = x * N_C[0] + y * N_C[1]
    in_slice = (r > SLICE["r0"]) & (r < SLICE["r1"]) & (th > SLICE["th0"]) & (th < SLICE["th1"]) & ~sec & (side > 0.03)
    ring = D["unit_ring"]
    rings = np.concatenate([rot2(ring, k * FU) for k in range(NCH)])
    kd = KDTree(len(rings))
    for i, (a, b) in enumerate(rings):
        kd.insert((a, b, 0.0), i)
    kd.balance()
    dx, dy = x.copy(), y.copy()
    q = D["pore_q"]
    until = np.where(cap_, np.nan_to_num(D["pore_t_end"], nan=0.0), 0.0)
    th_s = math.radians(M["theta_skin"])
    kk = 2 - 3 * math.cos(th_s) + math.cos(th_s) ** 3
    for i in np.flatnonzero(cap_):
        b = (3 * q[i] * until[i] / (math.pi * kk)) ** (1 / 3) * math.sin(th_s) + 0.004
        if sec[i]:
            continue
        co, _, d = kd.find((x[i], y[i], 0.0))
        if d < b:
            v = np.array([x[i] - co[0], y[i] - co[1]])
            v /= max(np.linalg.norm(v), 1e-9)
            dx[i], dy[i] = co[0] + v[0] * b, co[1] + v[1] * b
    return dict(x=x, y=y, dx=dx, dy=dy, q=q, active_until=until, section=sec & cap_, in_slice=in_slice)


PORES = pore_table()
GP = groove_planform()
CP = chamber_planform()


def main():
    o = opts()
    objs = build_scene(o)
    sc = bpy.context.scene
    if o.get("save_blend"):
        f = frame_of(24.0)
        sc.frame_set(f)
        update(objs, f)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(o["save_blend"]), compress=True)
        print("saved", o["save_blend"])
    if not o["render"]:
        return
    os.makedirs(o["out"], exist_ok=True)
    prev = None
    for f in o["frames"]:
        path = os.path.join(o["out"], f"f{f:04d}.png")
        if os.path.exists(path) and not o["overwrite"]:
            continue
        t0 = time.time()
        sc.frame_set(f)
        update(objs, f)
        vis = tuple(ob.hide_render for ob in sc.objects)
        if prev is not None and vis != prev:  # long persistent sessions dropped re-shown objects (the skin)
            sc.render.use_persistent_data = False
            sc.render.use_persistent_data = True
        prev = vis
        t1 = time.time()
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} t={T_MIN[f]:.1f} min  update {t1 - t0:.2f}s  total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
