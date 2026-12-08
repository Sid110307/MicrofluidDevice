"""Blender scene + per-frame render of sweat filling the MFD sweat-Na+ patch (data from prep_data.py).

blender -b -P build_anim.py -- [--frames 0-1109|a,b,c] [--scale 1.0] [--samples 64] [--out DIR]
                              [--save-blend PATH] [--no-render] [--overwrite]
Units: 1 Blender unit = 1 mm. Frames are written as PNG; compose.py adds the HUD and encodes the video.
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGE = os.path.join(ROOT, "Export", "stage")
DATA = os.path.join(HERE, "data")
SCRATCH = os.path.join(os.environ.get("TEMP", HERE), "claude", "s", "694297493686", "scratchpad", "anim", "frames")

D = np.load(os.path.join(DATA, "anim_data.npz"))
M = json.load(open(os.path.join(DATA, "meta.json")))
G = M["geom"]
FPS, NF, NU = M["fps"], M["n_frames"], M["n_units"]
T_MIN = D["t_min"]
TAU = D["tau"]
A, AL = G["a"], G["a"] - 0.0035            # groove radius, liquid radius (inset from the resin)
ZB = -0.0006                               # liquid floor (skin top -0.002, device skin face 0)
SKIN_Z = -0.002
PHI = math.radians(G["phi"])
NA_LO, NA_HI = M["na0"], M["na1"]
SLICE = dict(th0=0.0, th1=40.0, r0=5.5, r1=16.5)
S_CUT = G["r_out"] - SLICE["r0"]           # path position of the cutaway's inner face on a radial groove
SEC_UNIT = M["section_k"] - 1              # unit index of the groove lying in the cut plane
SLICE_UNITS = [k - 1 for k in M["slice_k"]]
# Na+ colour ramp (single-hue sequential, 50 -> 80 mM), shared with compose.py
NA_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]


def srgb_to_lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


def frame_of(tau):
    return int(round(tau * FPS))


def opts():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    o = dict(frames=f"0-{NF - 1}", scale=1.0, samples=64, out=SCRATCH, save_blend=None, render=True,
             overwrite=False)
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
    def __init__(self):
        self.V, self.F, self.C, self.n = [], [], [], 0

    def add(self, V, F, C):
        V = np.asarray(V, float).reshape(-1, 3)
        self.V.append(V)
        self.F.append(np.asarray(F, int).reshape(-1, 3) + self.n)
        self.C.append(np.broadcast_to(np.asarray(C, float), (len(V),)).copy())
        self.n += len(V)

    def arrays(self):
        if not self.V:
            return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0)
        return np.concatenate(self.V), np.concatenate(self.F), np.concatenate(self.C)


def write_mesh(me, V, F, C=None, attr="na", smooth=True):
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
    if C is not None:
        at = me.attributes.get(attr) or me.attributes.new(attr, "FLOAT", "POINT")
        at.data.foreach_set("value", C.astype(np.float32))
    me.update()


def grid_faces(n, m, closed):
    i = np.arange(n - 1)[:, None]
    j = np.arange(m if closed else m - 1)[None, :]
    j1 = (j + 1) % m
    a, b, c, d = i * m + j, i * m + j1, (i + 1) * m + j1, (i + 1) * m + j
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def sweep(buf, P, N, U, sc, prof, col, closed=False):
    """Profile (m,2) in (N,U) coordinates, CCW (outward normals), swept along rings P (n,3)."""
    V = P[:, None, :] + sc[:, None, None] * (prof[None, :, 0, None] * N[:, None, :] + prof[None, :, 1, None] * U[:, None, :])
    col = np.broadcast_to(np.asarray(col, float), (len(P),))
    buf.add(V, grid_faces(len(P), len(prof), closed), np.repeat(col, len(prof)))


def cap(buf, P, N, U, T, loop, centre, col, sign, sag=0.0, k=4):
    """Cap on a closed CCW profile loop; sign +1 faces +T, -1 faces -T; sag>0 dishes it into the liquid."""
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
    fan = np.stack([np.full(m, k * m), (k - 1) * m + jj, (k - 1) * m + (jj + 1) % m], 1)
    F = np.concatenate([F, fan])
    if sign < 0:
        F = F[:, ::-1]
    buf.add(V, F, col)


def half_profile(side=0, m=13):
    """Half-round groove section; side 0 whole, +1 / -1 only the lat>=0 / lat<=0 half (cut face at lat=0)."""
    top = AL + ZB
    if side == 0:
        th = np.linspace(0, np.pi, m)
        arc = np.stack([AL * np.cos(th), AL * np.sin(th) + ZB], 1)
        strips = [arc, np.array([[-AL, ZB], [AL, ZB]])]
        return strips, arc, np.array([0.0, ZB])
    if side > 0:
        th = np.linspace(0, np.pi / 2, m // 2 + 1)
        arc = np.stack([AL * np.cos(th), AL * np.sin(th) + ZB], 1)
        strips = [arc, np.array([[0, top], [0, ZB]]), np.array([[0, ZB], [AL, ZB]])]
        return strips, np.concatenate([arc, [[0, ZB]]]), np.array([AL / 2, ZB])
    th = np.linspace(np.pi / 2, np.pi, m // 2 + 1)
    arc = np.stack([AL * np.cos(th), AL * np.sin(th) + ZB], 1)
    strips = [arc, np.array([[-AL, ZB], [0, ZB]]), np.array([[0, ZB], [0, top]])]
    return strips, np.concatenate([arc, [[0, ZB]]]), np.array([-AL / 2, ZB])


CIRCLE = np.stack([AL * np.cos(np.linspace(0, 2 * np.pi, 17)[:-1]), AL * np.sin(np.linspace(0, 2 * np.pi, 17)[:-1])], 1)


# ---------------------------------------------------------------- unit geometry
UNITS = []
for ui in range(NU):
    P = D[f"u{ui}_path"]
    S = D[f"u{ui}_s"]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    UNITS.append(dict(P=P, S=S, T=T, L=S[-1], kind=M["unit_kind"][ui], grooves=M["unit_grooves"][ui]))
ANG = np.radians(D["groove_angles"])
CHAN = {}
for k in range(40):
    r0 = G["r_tip"] + A * math.sin(PHI)
    P0 = np.array([math.cos(ANG[k]) * r0, math.sin(ANG[k]) * r0, A * math.cos(PHI)])
    d = np.array([-math.cos(ANG[k]) * math.cos(PHI), -math.sin(ANG[k]) * math.cos(PHI), math.sin(PHI)])
    Uc = np.array([0, 0, 1.0]) - d * d[2]
    Uc /= np.linalg.norm(Uc)
    CHAN[k] = (P0, d, Uc, np.cross(Uc, d))
PORE_X, PORE_Y, PORE_M = D["pore_x"], D["pore_y"], D["pore_member"]
PORE_UNIT, PORE_S, PORE_LAT = {}, {}, {}
for pi in np.where(PORE_M >= 0)[0]:
    for ui, un in enumerate(UNITS):
        if PORE_M[pi] in un["grooves"] or (PORE_M[pi] == 40 and un["kind"] == "U"):
            j = int(np.argmin(np.hypot(un["P"][:, 0] - PORE_X[pi], un["P"][:, 1] - PORE_Y[pi])))
            Nv = np.cross([0, 0, 1.0], un["T"][j])
            PORE_UNIT[pi], PORE_S[pi] = ui, un["S"][j]
            PORE_LAT[pi] = float(np.dot([PORE_X[pi] - un["P"][j, 0], PORE_Y[pi] - un["P"][j, 1], 0], Nv))
            break

# Wet map: one row per groove (s from the outer end), per inner channel (l along the axis), connector arc and
# reservoir (r). Channel walls refract as resin/air while dry and turn index-matched (transparent) once wetted.
WET_W, WET_H, ROW_CONN, ROW_RES = 256, 82, 80, 81
R_RES_MAP = G["R_res"] + 0.05
R_CHAN = 4.75
L_RAD = G["r_out"] - G["r_tip"] + A
CH_R0, CH_Z0 = G["r_tip"] + A * math.sin(PHI), A * math.cos(PHI)
STEP = 270.0 / 39
_U = (np.arange(WET_W) + 0.5) / WET_W


def _nearest_s(un, xy):
    return un["S"][np.argmin(np.linalg.norm(un["P"][None, :, :2] - xy[:, None, :], axis=2), axis=1)]


_r = G["r_out"] - _U * L_RAD
WET_S = {k: _nearest_s(UNITS[NU - 1], np.stack([_r * math.cos(ANG[k]), _r * math.sin(ANG[k])], 1)) for k in (0, 39)}
_th = np.radians(180 + 90 * _U)
WET_S["conn"] = _nearest_s(UNITS[NU - 1], np.stack([G["R_conn"] * np.cos(_th), G["R_conn"] * np.sin(_th)], 1))
WET_S["reg"] = _U * L_RAD
TIP_J = int((G["r_out"] - R_CHAN) / L_RAD * WET_W)


def wet_map(f):
    W = np.zeros((WET_H, WET_W), np.float32)
    for ui, un in enumerate(UNITS):
        sl = D["slug"][f, ui]
        sl = sl[np.isfinite(sl[:, 0])]
        icl = float(D["ic_len"][f, ui])

        def cov(s):
            if not len(sl):
                return np.zeros(len(s), bool)
            return ((s[:, None] >= sl[None, :, 0] - 0.01) & (s[:, None] <= sl[None, :, 1] + 0.01)).any(1)

        for k in un["grooves"]:
            W[k] = cov(WET_S[k] if un["kind"] == "U" else WET_S["reg"])
            ch = (_U * G["s_wall"] <= icl) if icl > 0 else np.zeros(WET_W, bool)
            ch[0] = ch[0] or W[k, TIP_J]
            W[40 + k] = ch
        if un["kind"] == "U":
            W[ROW_CONN] = cov(WET_S["conn"])
    if D["V_res"][f] > 1e-6:
        W[ROW_RES] = _U * R_RES_MAP >= float(D["r_front"][f]) - 0.02
    return W


def na_norm(c):
    return np.clip((np.asarray(c, float) - NA_LO) / (NA_HI - NA_LO), 0, 1)


def groove_na(f, ui, s):
    g = D["na_groove"][f]
    un = UNITS[ui]
    L_model = len(g)
    if un["kind"] == "U":
        d_tip = np.minimum(s, un["L"] - s)
        x = np.clip(G["r_out"] - G["r_tip"] - d_tip, 0, None)
    else:
        x = s
    idx = np.clip((x / (G["r_out"] - G["r_tip"]) * L_model).astype(int), 0, L_model - 1)
    return na_norm(g[idx])


def pipe_na(f, l):
    p = D["na_pipe"][f]
    return na_norm(p[np.clip((l / G["s_wall"] * len(p)).astype(int), 0, len(p) - 1)])


def res_na(f, r, z):
    c = D["na_res"][f]
    rc, zc = D["na_rc"], D["na_zc"]
    fr = np.clip(np.interp(r, rc, np.arange(len(rc))), 0, len(rc) - 1.001)
    fz = np.clip(np.interp(z, zc, np.arange(len(zc))), 0, len(zc) - 1.001)
    i, j = fr.astype(int), fz.astype(int)
    wr, wz = fr - i, fz - j
    v = (c[i, j] * (1 - wr) * (1 - wz) + c[i + 1, j] * wr * (1 - wz) + c[i, j + 1] * (1 - wr) * wz
         + c[i + 1, j + 1] * wr * wz)
    return na_norm(v)


def path_at(un, s):
    P = np.stack([np.interp(s, un["S"], un["P"][:, i]) for i in range(3)], 1)
    T = np.stack([np.interp(s, un["S"], un["T"][:, i]) for i in range(3)], 1)
    T /= np.linalg.norm(T, axis=1)[:, None]
    return P, T


def tip_scale(un, s):
    sc = np.ones_like(s)
    e = s - (un["L"] - A)
    m = e > 0
    sc[m] = np.sqrt(np.clip(1 - (e[m] / A) ** 2, 0.04, 1))
    if un["kind"] == "U":
        e = A - s
        m = e > 0
        sc[m] = np.sqrt(np.clip(1 - (e[m] / A) ** 2, 0.04, 1))
    return sc


def slug_mesh(buf, f, ui, a, b, side=0, late=False, flat=(False, False)):
    un = UNITS[ui]
    a, b = max(a, 0.002), min(b, un["L"] - 0.002)
    if b - a < 1e-4:
        return
    inner = un["S"][(un["S"] > a) & (un["S"] < b)][::5]
    s = np.concatenate([[a], inner, [b]])
    P, T = path_at(un, s)
    U = np.tile([0, 0, 1.0], (len(s), 1))
    N = np.cross(U, T)
    sc = tip_scale(un, s)
    col = groove_na(f, ui, s) if late else np.zeros(len(s))
    strips, loop, ctr = half_profile(side)
    for st in strips:
        sweep(buf, P, N, U, sc, st, col)
    for end, sign, fl in ((0, -1, flat[0]), (-1, 1, flat[1])):
        at_wall = (a <= 0.003) if end == 0 else (b >= un["L"] - 0.003)
        sag = 0.0 if (at_wall or fl) else 0.045
        cap(buf, P[end], N[end], U[end], T[end], loop * sc[end] + ctr * (1 - sc[end]), ctr, col[end], sign, sag)


def drop_mesh(buf, pi, vol, side=0, nr=7, na=32):
    ui = PORE_UNIT[pi]
    un = UNITS[ui]
    R = (vol / 1.5545) ** (1 / 3)
    b = min(0.985 * R, AL)
    h = 0.826 * R
    for _ in range(30):
        h -= (np.pi * h * (3 * b * b + h * h) / 6 - vol) / (np.pi * (b * b + h * h) / 2)
    P, T = path_at(un, np.array([PORE_S[pi]]))
    N = np.cross([0, 0, 1.0], T[0])
    lat = float(np.clip(PORE_LAT[pi], -(AL - b), AL - b))
    c = P[0] + N * lat
    Rs = (b * b + h * h) / (2 * h)
    zc = ZB + h - Rs
    if side == 0:
        ph = np.linspace(0, 2 * np.pi, na, endpoint=False)
    else:
        th0 = math.atan2(N[1], N[0]) + (0 if side > 0 else np.pi)
        ph = th0 - np.pi / 2 + np.linspace(0, np.pi, na // 2 + 1)
    z = np.linspace(ZB, ZB + h, nr + 1)
    rr = np.sqrt(np.clip(Rs * Rs - (z - zc) ** 2, 0, None))
    rr[-1] = 0.0
    V = np.stack([c[0] + rr[:, None] * np.cos(ph)[None], c[1] + rr[:, None] * np.sin(ph)[None],
                  np.repeat(z[:, None], len(ph), 1)], -1).reshape(-1, 3)
    F = grid_faces(nr + 1, len(ph), side == 0)
    buf.add(V, F, 0.0)
    base = np.concatenate([V[:len(ph)], [[c[0], c[1], ZB]]])
    jj = np.arange(len(ph) if side == 0 else len(ph) - 1)
    buf.add(base, np.stack([np.full(len(jj), len(ph)), (jj + 1) % len(ph), jj], 1), 0.0)
    if side != 0:
        e0 = np.array([c[0] + rr * np.cos(ph[0]), c[1] + rr * np.sin(ph[0]), z]).T
        e1 = np.array([c[0] + rr * np.cos(ph[-1]), c[1] + rr * np.sin(ph[-1]), z]).T
        poly = np.concatenate([e1, e0[::-1]])
        cen = np.array([c[0], c[1], ZB + h / 3])
        n = len(poly)
        V2 = np.concatenate([poly, [cen]])
        F2 = np.stack([np.full(n, n), np.arange(n), (np.arange(n) + 1) % n], 1)
        nrm = np.cross(poly[1] - cen, poly[0] - cen)
        want = np.array([math.cos(ph[0] - np.pi / 2), math.sin(ph[0] - np.pi / 2), 0])
        if np.dot(nrm, want) < 0:
            F2 = F2[:, ::-1]
        buf.add(V2, F2, 0.0)


def channel_mesh(buf, f, k, l1, late=False, side=0):
    P0, d, Uc, Nc = CHAN[k]
    full = l1 >= G["s_wall"] - 1e-6
    l_end = G["s_wall"] + 0.3 if full else l1
    if l_end < 0.01:
        return
    l = np.linspace(0.0, l_end, max(3, int(l_end / 0.05) + 1))
    P = P0[None] + l[:, None] * d[None]
    n = len(l)
    T = np.tile(d, (n, 1))
    N = np.tile(Nc, (n, 1))
    U = np.tile(Uc, (n, 1))
    col = pipe_na(f, np.minimum(l, G["s_wall"])) if late else np.zeros(n)
    sweep(buf, P, N, U, np.ones(n), CIRCLE, col, closed=True)
    cap(buf, P[0], N[0], U[0], T[0], CIRCLE, np.zeros(2), col[0], -1)
    cap(buf, P[-1], N[-1], U[-1], T[-1], CIRCLE, np.zeros(2), col[-1], 1, 0.0 if full else 0.045)
    for Vb in buf.V[-3:]:
        Vb[:, 2] = np.maximum(Vb[:, 2], 0.0185)
        if full:
            r = np.hypot(Vb[:, 0], Vb[:, 1])
            m = r < G["R_res"] + 0.0025
            Vb[m, :2] *= ((G["R_res"] + 0.0025) / r[m])[:, None]


def revolve(buf, prof, col, nth=256):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    V = np.stack([prof[:, 0, None] * np.cos(th)[None], prof[:, 0, None] * np.sin(th)[None],
                  np.repeat(prof[:, 1, None], nth, 1)], -1).reshape(-1, 3)
    i = np.arange(len(prof) - 1)[:, None]
    j = np.arange(nth)[None, :]
    j1 = (j + 1) % nth
    a, b, c, d = i * nth + j, i * nth + j1, (i + 1) * nth + j1, (i + 1) * nth + j
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    buf.add(V, F, np.repeat(np.broadcast_to(np.asarray(col, float), (len(prof),)), nth))


def reservoir_mesh(buf, f, late):
    if D["V_res"][f] <= 1e-6:
        return
    rf = float(D["r_front"][f])
    zt, zb, zrb, ro, rel = 0.9965, 0.4785, 0.4285, G["R_res"] - 0.0035, G["R_el"] - 0.003
    full = rf <= 1e-6
    deep = rf < G["R_el"] - 0.01
    z_lo = zrb if deep else zb
    strips = []
    if full:
        strips.append(np.array([[ro, zt], [0.0, zt]]))
    else:
        h = zt - z_lo
        mid = 0.5 * (zt + z_lo)
        Rm = h
        rcl = min(max(rf - 0.047 * (h / 0.518), 0.0), ro - 0.004)
        zz = np.linspace(zt, z_lo, 25)
        dl = np.sqrt(Rm * Rm - (zz - mid) ** 2) - math.sqrt(Rm * Rm - (h / 2) ** 2)
        rr = np.minimum(rcl + dl, ro - 0.002)
        strips.append(np.array([[ro, zt], [rcl, zt]]))
        strips.append(np.stack([rr, zz], 1))
    if deep or full:
        r_in = 0.0 if full else min(max(rf - 0.05, 0.0), rel)
        strips.append(np.array([[r_in, zrb], [rel, zrb]]))
        strips.append(np.array([[rel, zrb], [rel, zb]]))
        strips.append(np.array([[rel, zb], [ro, zb]]))
    else:
        strips.append(np.array([[strips[-1][-1, 0], zb], [ro, zb]]))
    strips.append(np.array([[ro, zb], [ro, zt]]))
    for st in strips:
        ln = np.linalg.norm(np.diff(st, axis=0), axis=1).sum()
        if ln < 1e-5:
            continue
        if len(st) == 2 and ln > 0.15:
            nseg = int(ln / 0.12) + 1
            st = np.stack([np.linspace(st[0, 0], st[1, 0], nseg + 1), np.linspace(st[0, 1], st[1, 1], nseg + 1)], 1)
        col = res_na(f, st[:, 0], st[:, 1]) if late else np.zeros(len(st))
        revolve(buf, st, col)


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


def wet_material(img):
    mm, nt, out = mat("ResinInner")
    glass = nt.nodes.new("ShaderNodeBsdfPrincipled")
    for k, v in {"Base Color": (0.96, 0.98, 1.0, 1), "Transmission Weight": 1.0, "Roughness": 0.035,
                 "IOR": 1.50}.items():
        glass.inputs[k].default_value = v
    wet = nt.nodes.new("ShaderNodeBsdfTransparent")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    x, y, z = sep.outputs[0], sep.outputs[1], sep.outputs[2]

    def M(op, a, b=None, c=None):
        return math_node(nt, op, a, b, c)

    r = M("SQRT", M("ADD", M("MULTIPLY", x, x), M("MULTIPLY", y, y)))
    thp = M("FLOORED_MODULO", M("SUBTRACT", M("MULTIPLY", M("ARCTAN2", y, x), 180 / math.pi), 270.0), 360.0)
    thp = M("SUBTRACT", thp, M("MULTIPLY", M("GREATER_THAN", thp, 360.0 - STEP / 2), 360.0))
    k = M("MINIMUM", M("MAXIMUM", M("ROUND", M("DIVIDE", thp, STEP)), 0.0), 39.0)
    res = M("MULTIPLY", M("LESS_THAN", r, R_RES_MAP), M("GREATER_THAN", z, 0.40))
    chan = M("MULTIPLY", M("LESS_THAN", r, R_CHAN), M("SUBTRACT", 1.0, res))
    conn = M("MULTIPLY", M("GREATER_THAN", r, 12.5), M("GREATER_THAN", thp, 270.0 + STEP / 2))
    groove = M("MULTIPLY", M("MULTIPLY", M("SUBTRACT", 1.0, res), M("SUBTRACT", 1.0, chan)), M("SUBTRACT", 1.0, conn))
    l_ch = M("ADD", M("MULTIPLY", M("SUBTRACT", CH_R0, r), math.cos(PHI)),
             M("MULTIPLY", M("SUBTRACT", z, CH_Z0), math.sin(PHI)))
    u_ch = M("DIVIDE", l_ch, G["s_wall"])
    u_gr = M("DIVIDE", M("SUBTRACT", G["r_out"], r), L_RAD)
    u_cn = M("DIVIDE", M("SUBTRACT", thp, 270.0), 90.0)
    u_rs = M("DIVIDE", r, R_RES_MAP)
    u = M("ADD", M("ADD", M("MULTIPLY", res, u_rs), M("MULTIPLY", chan, u_ch)),
          M("ADD", M("MULTIPLY", conn, u_cn), M("MULTIPLY", groove, u_gr)))
    u = M("MINIMUM", M("MAXIMUM", u, 0.0), 0.999)
    row = M("ADD", M("ADD", M("MULTIPLY", res, float(ROW_RES)), M("MULTIPLY", chan, M("ADD", k, 40.0))),
            M("ADD", M("MULTIPLY", conn, float(ROW_CONN)), M("MULTIPLY", groove, k)))
    v = M("DIVIDE", M("ADD", row, 0.5), float(WET_H))
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(u, comb.inputs[0])
    nt.links.new(v, comb.inputs[1])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest"
    tex.extension = "EXTEND"
    nt.links.new(comb.outputs[0], tex.inputs[0])
    lead = M("MULTIPLY", M("MULTIPLY", M("SUBTRACT", 1.0, res), M("GREATER_THAN", thp, 270.0 + STEP / 2)),
             M("LESS_THAN", r, 12.5))  # electrode-lead cavities in the groove-free sector are not on the sweat path
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(M("MULTIPLY", tex.outputs["Color"], M("SUBTRACT", 1.0, lead)), mx.inputs[0])
    nt.links.new(glass.outputs[0], mx.inputs[1])
    nt.links.new(wet.outputs[0], mx.inputs[2])
    clear_shadow(nt, out, mx, (0.97, 0.97, 0.97, 1))
    return mm


def make_materials():
    m = {}
    for name, key, base, rough, trans, ior, em in (
            ("Resin", "resin", (0.96, 0.98, 1.0, 1), 0.035, 1.0, 1.50, 0.0),
            ("ResinSection", "section", (0.80, 0.88, 0.96, 1), 0.55, 0.0, 1.50, 0.2),
            ("Lid", "lid", (0.97, 0.99, 1.0, 1), 0.02, 1.0, 1.45, 0.0)):
        mm, nt, out = mat(name)
        b = principled(nt, out, **{"Base Color": base, "Transmission Weight": trans, "Roughness": rough, "IOR": ior,
                                   "Emission Color": base, "Emission Strength": em})
        clear_shadow(nt, out, b, (0.97, 0.97, 0.97, 1))
        m[key] = mm
    img = bpy.data.images.new("WetMap", WET_W, WET_H, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    m["wetmap"] = img
    m["inner"] = wet_material(img)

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
    for i, h in enumerate(NA_RAMP):
        els[i].position = i / (len(NA_RAMP) - 1)
        els[i].color = srgb_to_lin(h)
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
    b.inputs["Emission Strength"].default_value = 0.8
    m["liquid"] = mm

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
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    nt.links.new(n2.outputs["Fac"], add.inputs[0])
    add.inputs[1].default_value = 0.35
    nt.links.new(vor.outputs["Distance"], add.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(add.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    m["skin"] = mm

    mm, nt, out = mat("DuctWall")
    principled(nt, out, **{"Base Color": (0.55, 0.16, 0.18, 1), "Roughness": 0.4, "Subsurface Weight": 0.3,
                           "Subsurface Scale": 0.1})
    m["duct"] = mm
    mm, nt, out = mat("Pore")
    principled(nt, out, **{"Base Color": (0.20, 0.08, 0.06, 1), "Roughness": 0.35})
    m["pore"] = mm
    for name, base, metal, rough in (("ElectrodeAg", (0.60, 0.60, 0.58, 1), 1.0, 0.42),
                                     ("ElectrodeISE", (0.06, 0.045, 0.04, 1), 0.0, 0.22)):
        mm, nt, out = mat(name)
        b = principled(nt, out, **{"Base Color": base, "Metallic": metal, "Roughness": rough,
                                   "Emission Color": (1.0, 0.78, 0.35, 1), "Emission Strength": 0.0})
        m[name] = mm
    mm, nt, out = mat("Tracer")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (0.85, 0.95, 1.0, 1)
    e.inputs[1].default_value = 3.0
    nt.links.new(e.outputs[0], out.inputs[0])
    m["tracer"] = mm
    for name, col, base, strength in (("Stream", (0.75, 0.92, 1.0, 1), 0.0, 3.0),
                                      ("DuctFlow", (0.25, 0.55, 1.0, 1), 0.1, 2.5)):
        mm, nt, out = mat(name)
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "tt"
        val = nt.nodes.new("ShaderNodeValue")
        val.name = "t_now"
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        nt.links.new(at.outputs["Fac"], sub.inputs[0])
        nt.links.new(val.outputs[0], sub.inputs[1])
        per = nt.nodes.new("ShaderNodeMath")
        per.operation = "DIVIDE"
        per.name = "period"
        per.inputs[1].default_value = 12.0
        nt.links.new(sub.outputs[0], per.inputs[0])
        fr = nt.nodes.new("ShaderNodeMath")
        fr.operation = "FRACT"
        nt.links.new(per.outputs[0], fr.inputs[0])
        r1 = nt.nodes.new("ShaderNodeMapRange")
        r1.interpolation_type = "SMOOTHSTEP"
        r1.inputs["From Min"].default_value = 0.0
        r1.inputs["From Max"].default_value = 0.3
        nt.links.new(fr.outputs[0], r1.inputs["Value"])
        r2 = nt.nodes.new("ShaderNodeMapRange")
        r2.inputs["From Min"].default_value = 0.3
        r2.inputs["From Max"].default_value = 0.34
        r2.inputs["To Min"].default_value = 1.0
        r2.inputs["To Max"].default_value = 0.0
        nt.links.new(fr.outputs[0], r2.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(r1.outputs[0], mul.inputs[0])
        nt.links.new(r2.outputs[0], mul.inputs[1])
        lift = nt.nodes.new("ShaderNodeMath")
        lift.operation = "MULTIPLY_ADD"
        nt.links.new(mul.outputs[0], lift.inputs[0])
        lift.inputs[1].default_value = 1.0 - base
        lift.inputs[2].default_value = base
        vis = nt.nodes.new("ShaderNodeMath")
        vis.operation = "MULTIPLY"
        vis.name = "vis"
        vis.inputs[1].default_value = 1.0
        nt.links.new(lift.outputs[0], vis.inputs[0])
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs[0].default_value = col
        e.inputs[1].default_value = strength
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(vis.outputs[0], mx.inputs[0])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(e.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])
        m[name] = mm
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


def closed_from_buf(name, buf, mats, smooth=True, parent=None):
    V, F, C = buf.arrays()
    ob = new_obj(name, mats=mats, parent=parent)
    write_mesh(ob.data, V, F, C, smooth=smooth)
    return ob


def merge(ob, dist=1e-6):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bm.to_mesh(ob.data)
    bm.free()


def classify_inner(dev):
    """Material index 1 on device faces that bound the sweat path (coincident with the fluid-domain surface)."""
    from mathutils.bvhtree import BVHTree
    fl = import_stl(os.path.join(STAGE, "MFD_fluid_domain.stl"), "FluidDomain")
    me = fl.data
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    tree = BVHTree.FromPolygons([tuple(v) for v in V.reshape(-1, 3)], [tuple(p.vertices) for p in me.polygons])
    bpy.data.objects.remove(fl, do_unlink=True)
    dm = dev.data
    n = len(dm.polygons)
    C, Nn = np.zeros(n * 3), np.zeros(n * 3)
    dm.polygons.foreach_get("center", C)
    dm.polygons.foreach_get("normal", Nn)
    C, Nn = C.reshape(-1, 3), Nn.reshape(-1, 3)
    idx = np.zeros(n, np.int32)
    for i in range(n):
        loc, nrm, _, _ = tree.find_nearest(Vector(C[i]), 0.003)
        if loc is not None and nrm.dot(Vector(Nn[i])) < -0.5:
            idx[i] = 1
    dm.polygons.foreach_set("material_index", idx)
    print("inner faces", int(idx.sum()), "of", n)


def import_stl(path, name):
    bpy.ops.wm.stl_import(filepath=path)
    ob = bpy.context.selected_objects[0]
    ob.name = name
    merge(ob)
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=math.radians(35))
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
    V2 = V.copy()
    vol = np.einsum("ij,ij->i", V2[F[:, 0]], np.cross(V2[F[:, 1]], V2[F[:, 2]])).sum()
    if vol < 0:
        F = F[:, ::-1]
    return V, F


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


def tube_path(pts, radius, nseg=12):
    T = np.gradient(pts, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0, 1.0, 0])
    N = np.cross(ref, T)
    N /= np.linalg.norm(N, axis=1)[:, None]
    U = np.cross(T, N)
    th = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    prof = np.stack([radius * np.cos(th), radius * np.sin(th)], 1)
    buf = Buf()
    sweep(buf, pts, N, U, np.ones(len(pts)), prof, 0.0, closed=True)
    cap(buf, pts[0], N[0], U[0], T[0], prof, np.zeros(2), 0.0, -1)
    cap(buf, pts[-1], N[-1], U[-1], T[-1], prof, np.zeros(2), 0.0, 1)
    return buf


def duct_paths(z_coil=-1.9, R=0.05, half=0.14, rows=5):
    """Schematic eccrine glands in the section plane: wavy duct from each pore down to a serpentine secretory coil."""
    out = []
    for i, x0 in enumerate((7.8, 9.0, 10.3)):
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
                cx = a1
                pts += [(cx + sgn * R * math.cos(t), 0, zk - R + R * math.sin(t))
                        for t in np.linspace(np.pi / 2, -np.pi / 2, 12)[1:]]
        out.append(np.array(pts, float))
    return out


def build_scene(o):
    sc = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    us = sc.unit_settings
    us.system, us.scale_length, us.length_unit = "METRIC", 0.001, "MILLIMETERS"
    mats = make_materials()
    objs = {}

    dev = import_stl(os.path.join(STAGE, "MFD_device.stl"), "Device")
    dev.data.materials.append(mats["resin"])
    dev.data.materials.append(mats["inner"])
    classify_inner(dev)
    objs["device"] = dev

    Vs, Fs = sector_solid(SLICE["th0"], SLICE["th1"], SLICE["r0"], SLICE["r1"], -3.6, 1.6)
    cutter = new_obj("SliceCutter", mats=[mats["section"]])
    write_mesh(cutter.data, Vs, Fs, smooth=False)
    dev_cut = boolean(dev, cutter, "DIFFERENCE", "DeviceCut")
    dev_sl = boolean(dev, cutter, "INTERSECT", "DeviceSlice")

    import bmesh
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
        V_, F_, _ = tube_path(np.concatenate([pth[:1] + [0, 0, 0.05], pth]), 0.032).arrays()
        carve.add(V_, F_, 0.0)
    carver = closed_from_buf("DuctCarver", carve, [mats["duct"]], smooth=True)
    merge(carver)
    cutter_skin = new_obj("SliceCutterSkin", mats=[mats["skin"]])
    write_mesh(cutter_skin.data, *sector_solid(SLICE["th0"], SLICE["th1"], SLICE["r0"], SLICE["r1"], -2.6, 1.6),
               smooth=False)
    sk_cut0 = boolean(skin, cutter_skin, "DIFFERENCE", "SkinCut0")
    skin_cut = boolean(sk_cut0, carver, "DIFFERENCE", "SkinCut")
    bpy.data.objects.remove(sk_cut0, do_unlink=True)
    skin_sl = boolean(skin, cutter_skin, "INTERSECT", "SkinSlice")
    for ob in (cutter, cutter_skin, carver):
        ob.hide_render = ob.hide_viewport = True

    rig = bpy.data.objects.new("SliceRig", None)
    sc.collection.objects.link(rig)
    for ob in (dev_sl, skin_sl):
        ob.parent = rig
    objs.update(device_cut=dev_cut, device_slice=dev_sl, skin_cut=skin_cut, skin_slice=skin_sl, rig=rig)

    duct_liq = Buf()
    for pth in ducts:
        T = np.gradient(pth, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        Uv = np.tile([0, 1.0, 0], (len(pth), 1))
        Nv = np.cross(Uv, T)
        th = np.linspace(np.pi, 2 * np.pi, 9)
        prof = np.stack([0.026 * np.cos(th), 0.026 * np.sin(th)], 1)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=1))])
        tt = (arc[-1] - arc) / 0.35
        sweep(duct_liq, pth, Nv, Uv, np.ones(len(pth)), prof, tt)
        sweep(duct_liq, pth, Nv, Uv, np.ones(len(pth)), np.array([[0.026, 0.0], [-0.026, 0.0]]), tt)
    duct_ob = closed_from_buf("DuctSweat", duct_liq, [mats["DuctFlow"]])
    duct_ob.data.attributes["na"].name = "tt"
    objs["ducts"] = duct_ob

    pores = Buf()
    pores_sl = Buf()
    ring = np.stack([0.03 * np.cos(np.linspace(0, 2 * np.pi, 9)[:-1]), 0.03 * np.sin(np.linspace(0, 2 * np.pi, 9)[:-1])], 1)
    for x, y in zip(PORE_X, PORE_Y):
        V_ = np.concatenate([[[x, y, SKIN_Z + 0.0004]], np.stack([x + ring[:, 0], y + ring[:, 1], np.full(8, SKIN_Z + 0.0004)], 1)])
        F_ = np.stack([np.zeros(8, int), np.arange(1, 9), np.r_[np.arange(2, 9), 1]], 1)
        r, th = math.hypot(x, y), math.degrees(math.atan2(y, x)) % 360
        in_slice = SLICE["r0"] < r < SLICE["r1"] and SLICE["th0"] < th < SLICE["th1"] and y > 0.04
        (pores_sl if in_slice else pores).add(V_, F_, 0.0)
    objs["pores"] = closed_from_buf("Pores", pores, [mats["pore"]], smooth=False)
    objs["pores_slice"] = closed_from_buf("PoresSlice", pores_sl, [mats["pore"]], smooth=False, parent=rig)

    lid = Buf()
    revolve(lid, np.array([[0.25, 1.004], [4.6, 1.004]]), 0.0)
    revolve(lid, np.array([[4.6, 1.004], [4.6, 1.064]]), 0.0)
    revolve(lid, np.array([[4.6, 1.064], [0.25, 1.064]]), 0.0)
    revolve(lid, np.array([[0.25, 1.064], [0.25, 1.004]]), 0.0)
    objs["lid"] = closed_from_buf("Lid", lid, [mats["lid"]])

    nrm = np.array([math.cos(math.radians(135)), math.sin(math.radians(135))])
    for name, sgn, mname in (("PadISE", 1, "ElectrodeISE"), ("PadRef", -1, "ElectrodeAg")):
        cxy = 0.15 * sgn * nrm
        ang0 = math.atan2(sgn * nrm[1], sgn * nrm[0])
        th = ang0 + np.linspace(-np.pi / 2, np.pi / 2, 64)
        poly = np.stack([cxy[0] + 2.2 * np.cos(th), cxy[1] + 2.2 * np.sin(th)], 1)
        n = len(poly)
        V_ = np.concatenate([np.c_[poly, np.full(n, 0.4252)], np.c_[poly, np.full(n, 0.4268)]])
        c0 = poly.mean(0)
        V_ = np.concatenate([V_, [[c0[0], c0[1], 0.4252], [c0[0], c0[1], 0.4268]]])
        j = np.arange(n)
        j1 = (j + 1) % n
        F_ = np.concatenate([np.stack([np.full(n, 2 * n), j1, j], 1), np.stack([np.full(n, 2 * n + 1), j + n, j1 + n], 1),
                             np.stack([j, j1, j1 + n], 1), np.stack([j, j1 + n, j + n], 1)])
        b = Buf()
        b.add(V_, F_, 0.0)
        objs[name] = closed_from_buf(name, b, [mats[mname]], smooth=False)

    st = Buf()
    for i in range(M["n_stream"]):
        line = D[f"stream{i}"]
        sel = np.linspace(0, len(line) - 1, min(len(line), 90)).astype(int)
        line = line[sel]
        for k in range(40):
            ph = ANG[k]
            pts = np.stack([line[:, 0] * math.cos(ph), line[:, 0] * math.sin(ph), line[:, 1]], 1)
            Tn = np.gradient(pts, axis=0)
            Tn /= np.linalg.norm(Tn, axis=1)[:, None] + 1e-12
            Nn = np.cross([0, 0, 1.0], Tn)
            Nn /= np.linalg.norm(Nn, axis=1)[:, None] + 1e-12
            Un = np.cross(Tn, Nn)
            th = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            prof = np.stack([0.007 * np.cos(th), 0.007 * np.sin(th)], 1)
            sweep(st, pts, Nn, Un, np.ones(len(pts)), prof, line[:, 2], closed=True)
    sto = closed_from_buf("Streamlines", st, [mats["Stream"]])
    sto.data.attributes["na"].name = "tt"
    objs["stream"] = sto

    objs["liquid"] = new_obj("Liquid", mats=[mats["liquid"]])
    objs["liquid_slice"] = new_obj("LiquidSlice", mats=[mats["liquid"]], parent=rig)
    objs["tracers"] = new_obj("Tracers", mats=[mats["tracer"]])
    objs["mats"] = mats
    setup_render(o)
    setup_world()
    setup_lights()
    setup_camera(objs)
    setup_rig(rig)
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
    cy.adaptive_threshold = 0.06
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_use_gpu = gpu
    cy.max_bounces = 10
    cy.transmission_bounces = 10
    cy.transparent_max_bounces = 12
    cy.glossy_bounces = 3
    cy.diffuse_bounces = 2
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    cy.sample_clamp_indirect = 8.0
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = int(round(100 * o["scale"]))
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


CAM_KEYS = [  # (tau s, camera location, target, lens mm)
    (0.0, sph(74, 218, 27), (0, 0, -0.5), 50),
    (4.0, sph(66, 246, 31), (0, 0, -0.5), 50),
    (5.9, (14.6, 8.6, 1.9), (9.0, 0.0, -0.55), 50),
    (9.5, (12.6, 7.0, 1.2), (8.9, 0.0, -0.6), 50),
    (11.8, sph(50, 300, 52), (0.6, 0.4, 0), 50),
    (15.9, sph(47, 326, 58), (0.0, 0.0, 0), 50),
    (17.1, (9.6, 8.9, 4.6), (3.3, 3.3, 0.45), 50),
    (20.0, (7.6, 10.4, 4.1), (3.0, 3.6, 0.5), 50),
    (21.3, (1.6, -11.6, 13.6), (0.0, 0.2, 0.6), 50),
    (26.3, (-4.4, -10.8, 12.9), (0.0, 0.2, 0.6), 50),
    (27.8, sph(44, 280, 47), (0, 0, 0), 50),
    (33.2, sph(44, 318, 52), (0, 0, 0), 50),
    (37.0, sph(47, 330, 55), (0, 0, 0), 50),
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


def rig_amount(tau):
    xs, ys = zip(*RIG_KEYS)
    i = max(0, min(len(xs) - 2, int(np.searchsorted(xs, tau, side="right") - 1)))
    u = min(max((tau - xs[i]) / (xs[i + 1] - xs[i]), 0.0), 1.0)
    return ys[i] + (ys[i + 1] - ys[i]) * u * u * (3 - 2 * u)


def rig_matrix(amount):
    lift = Matrix.Translation((5.5 * amount, 9.0 * amount, 11.0 * amount))
    rot = Matrix.Rotation(math.radians(-25 * amount), 4, Vector((math.cos(math.radians(20)), math.sin(math.radians(20)), 0)))
    return lift @ rot


def setup_rig(rig):
    for f in range(NF):
        amt = rig_amount(TAU[f])
        if f == 0 or abs(amt - rig_amount(TAU[f - 1])) > 1e-9 or f == NF - 1:
            rig.matrix_world = rig_matrix(amt)
            rig.keyframe_insert("location", frame=f)
            rig.keyframe_insert("rotation_euler", frame=f)


# ---------------------------------------------------------------- per-frame update
def update(objs, f):
    tau, t = TAU[f], T_MIN[f]
    late = t > M["t_step"]
    amt = rig_amount(tau)
    cut = amt > 1e-6
    for k, show in (("device", not cut), ("skin", not cut), ("device_cut", cut), ("device_slice", cut),
                    ("skin_cut", cut), ("skin_slice", cut), ("pores_slice", True), ("ducts", cut)):
        objs[k].hide_render = not show
    main, sl = Buf(), Buf()
    for ui in range(NU):
        split = cut and (ui in SLICE_UNITS or ui == SEC_UNIT)
        for a, b in D["slug"][f, ui]:
            if not np.isfinite(a):
                break
            if not split or a >= S_CUT:
                slug_mesh(main, f, ui, a, b, late=late)
                continue
            b0 = min(b, S_CUT)
            if ui == SEC_UNIT:
                slug_mesh(main, f, ui, a, b0, side=+1, late=late, flat=(False, b > S_CUT))
                slug_mesh(sl, f, ui, a, b0, side=-1, late=late, flat=(False, b > S_CUT))
            else:
                slug_mesh(sl, f, ui, a, b0, late=late, flat=(False, b > S_CUT))
            if b > S_CUT:
                slug_mesh(main, f, ui, S_CUT, b, late=late, flat=(True, False))
        icl = float(D["ic_len"][f, ui])
        if icl > 1e-4:
            for k in UNITS[ui]["grooves"]:
                channel_mesh(main, f, k, icl, late=late)
    dr = D["drops"]
    for _, pi, vol in dr[dr[:, 0] == f]:
        pi = int(pi)
        if pi not in PORE_UNIT or vol < 2e-6:
            continue
        ui = PORE_UNIT[pi]
        r = math.hypot(PORE_X[pi], PORE_Y[pi])
        if cut and ui == SEC_UNIT and r > SLICE["r0"]:
            drop_mesh(main, pi, vol, side=+1)
            drop_mesh(sl, pi, vol, side=-1)
        elif cut and ui in SLICE_UNITS and r > SLICE["r0"]:
            drop_mesh(sl, pi, vol)
        else:
            drop_mesh(main, pi, vol)
    reservoir_mesh(main, f, late)
    img = objs["mats"]["wetmap"]
    img.pixels.foreach_set(np.repeat(wet_map(f)[:, :, None], 4, axis=2).ravel())
    img.update()
    V, F, C = main.arrays()
    write_mesh(objs["liquid"].data, V, F, C)
    V, F, C = sl.arrays()
    write_mesh(objs["liquid_slice"].data, V, F, C)

    tr = D["tracers"]
    rows = tr[tr[:, 0] == f]
    tb = Buf()
    if len(rows):
        P = rows[:, 2:5].astype(float)
        v = rows[:, 5:8].astype(float)
        sp = np.linalg.norm(v, axis=1)
        dirn = np.where(sp[:, None] > 1e-9, v / np.maximum(sp, 1e-9)[:, None], [1.0, 0, 0])
        L = np.clip(sp * 1.1, 0.035, 0.22)
        w = 0.011
        side = np.cross(dirn, [0, 0, 1.0])
        bad = np.linalg.norm(side, axis=1) < 1e-6
        side[bad] = [0, 1.0, 0]
        side /= np.linalg.norm(side, axis=1)[:, None]
        upv = np.cross(side, dirn)
        head, tail = P + dirn * L[:, None] * 0.25, P - dirn * L[:, None] * 0.75
        V = np.stack([head, tail, P + side * w, P + upv * w, P - side * w, P - upv * w], 1).reshape(-1, 3)
        base = np.arange(len(P))[:, None] * 6
        Fl = np.array([[0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 2], [1, 3, 2], [1, 4, 3], [1, 5, 4], [1, 2, 5]])
        tb.add(V, (base[:, None, :] + Fl[None]).reshape(-1, 3), 0.0)
    V, F, C = tb.arrays()
    write_mesh(objs["tracers"].data, V, F, C, smooth=False)

    mats = objs["mats"]
    s_vis = float(np.clip((tau - 26.4) / 1.2, 0, 1))
    nt = mats["Stream"].node_tree
    nt.nodes["t_now"].outputs[0].default_value = t
    nt.nodes["vis"].inputs[1].default_value = 0.9 * s_vis
    objs["stream"].hide_render = s_vis <= 0
    nt = mats["DuctFlow"].node_tree
    nt.nodes["t_now"].outputs[0].default_value = t
    nt.nodes["period"].inputs[1].default_value = 1.2
    nt.nodes["vis"].inputs[1].default_value = 1.0
    tc = M["t_contact"]
    glow = 0.0
    if t >= tc:
        tau_c = float(np.interp(tc, T_MIN, TAU))
        x = tau - tau_c
        glow = 1.6 * math.exp(-x / 0.8) * (1 - math.exp(-x / 0.06)) + 0.08
    for name in ("ElectrodeAg", "ElectrodeISE"):
        mats[name].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = glow


def main():
    o = opts()
    objs = build_scene(o)
    os.makedirs(o["out"], exist_ok=True)
    if o.get("save_blend"):
        update(objs, frame_of(30.0))
        bpy.context.scene.frame_set(frame_of(30.0))
        objs["mats"]["wetmap"].pack()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(o["save_blend"]), compress=True)
        print("saved", o["save_blend"])
    if not o["render"]:
        return
    sc = bpy.context.scene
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
