import contextlib
import io
import os
import tempfile

import gmsh
import meshio
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from skfem import (Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, FacetBasis,
                   Functional, LinearForm, MeshTri, condense, solve)
from skfem.helpers import dot
from skfem.io.meshio import from_meshio
from skfem.models.poisson import laplace, unit_load

from config import NL_MIN
from geometry import derived

K_CIRCLE = np.pi / 8
FRE_SEMICIRCLE_LIT = 15.767          # Shah & London (1978), semicircular duct, Fanning f*Re
FRE_CIRCLE = 16.0


def k_half_series(nterms=20000):
    n = np.arange(1, 2 * nterms, 2, dtype=float)
    return -np.pi / 16 + np.sum(-8.0 / (np.pi * n**2 * (n**2 - 4) * (n + 2)))


def _msh_to_skfem(fn, keep=("triangle", "triangle6")):
    with contextlib.redirect_stdout(io.StringIO()):
        m = meshio.read(fn)
    cells = [c for c in m.cells if c.type in keep]
    if cells[0].type == "triangle6":
        return from_meshio(meshio.Mesh(m.points[:, :2], cells))
    tri = np.vstack([c.data for c in cells])
    used, inv = np.unique(tri, return_inverse=True)
    return MeshTri(m.points[used, :2].T.copy(), inv.reshape(tri.shape).T.copy())


def k_rect_series(asp, nterms=2000):
    """Exact Poiseuille K for a rectangle of depth 1 and width asp (Q = K d^4 G / mu)."""
    n = np.arange(1, 2 * nterms, 2, dtype=float)
    return asp / 12.0 * (1 - 192.0 / (np.pi**5 * asp) * np.sum(np.tanh(n * np.pi * asp / 2) / n**5))


def section_mesh(kind, h, delta=0.0, asp=1.0):
    """Duct section scaled by its length l: 'circle' (radius 1), 'half' (half-disc radius 1) or 'rect'
    (depth 1, width asp); skin at y=0 with an optional circular skin bulge of height delta."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("sec")
    occ = gmsh.model.occ
    if kind == "rect":
        dom = [(2, occ.addRectangle(-asp / 2, 0, 0, asp, 1))]
        if delta > 0:
            Rs = ((asp / 2) ** 2 + delta**2) / (2 * delta)
            dom, _ = occ.cut(dom, [(2, occ.addDisk(0, delta - Rs, 0, Rs, Rs))])
    else:
        dom = [(2, occ.addDisk(0, 0, 0, 1, 1))]
    if kind == "half":
        dom, _ = occ.cut(dom, [(2, occ.addRectangle(-2, -2, 0, 4, 2))])
        if delta > 0:
            Rs = (1 + delta**2) / (2 * delta)
            dom, _ = occ.cut(dom, [(2, occ.addDisk(0, delta - Rs, 0, Rs, Rs))])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    fn = os.path.join(tempfile.mkdtemp(), "sec.msh")
    gmsh.write(fn)
    gmsh.finalize()
    return _msh_to_skfem(fn)


def section_flow(kind, h=0.03, delta=0.0, asp=1.0):
    """Poisson -lap(w)=1, w=0 on all walls (no-slip resin and skin). Returns K=int(w), area, Taylor kappa."""
    mesh = section_mesh(kind, h, delta, asp)
    basis = Basis(mesh, ElementTriP2(), intorder=6)
    A = laplace.assemble(basis)
    b = unit_load.assemble(basis)
    w = solve(*condense(A, b, D=basis.get_dofs()))
    K, area = b @ w, b.sum()
    u_hat = w * area / K

    @LinearForm
    def excess(v, wq):
        return (wq["u"] - 1.0) * v

    f = excess.assemble(basis, u=basis.interpolate(u_hat))
    M = sp.bmat([[A, b[:, None]], [b[None, :], None]], format="csc")
    B = spsolve(M, np.concatenate([-f, [0.0]]))[:-1]
    kappa = B @ (A @ B) / area
    if kind == "circle":
        P_resin, P_skin = 2 * np.pi, 0.0
    elif kind == "rect":
        P_resin = asp + 2.0
        Rs = ((asp / 2) ** 2 + delta**2) / (2 * delta) if delta > 0 else 0.0
        P_skin = asp if delta == 0 else 2 * Rs * np.arcsin(asp / 2 / Rs)
    else:
        P_resin = np.pi
        P_skin = 2.0 if delta == 0 else 2 * ((1 + delta**2) / (2 * delta)) * np.arcsin(2 * delta / (1 + delta**2))
    P = P_resin + P_skin
    Dh = 4 * area / P
    return {"kind": kind, "h": h, "delta": delta, "asp": asp, "K": K, "area": area, "P_resin": P_resin, "P_skin": P_skin,
            "Dh": Dh, "fRe": Dh**2 * area / (2 * K), "kappa": kappa, "ndof": basis.N,
            "xy": basis.doflocs, "u": u_hat}


def convergence_study(hs=(0.2, 0.1, 0.05, 0.025)):
    exact = {"circle": K_CIRCLE, "half": k_half_series()}
    rows = []
    for kind in ("circle", "half"):
        for h in hs:
            r = section_flow(kind, h)
            rows.append({"section": kind, "h_over_a": h, "ndof": r["ndof"], "K": r["K"], "K_exact": exact[kind],
                         "rel_err_K": r["K"] / exact[kind] - 1, "fRe": r["fRe"], "kappa": r["kappa"]})
    return rows


def intrusion_sweep(deltas_um, a_mm=0.175, h=0.03, kind="half", asp=1.0):
    """Skin bulge sweep; a_mm is the section length scale (V1 radius, V2 groove depth)."""
    out = []
    for d in deltas_um:
        r = section_flow(kind, h, d * 1e-3 / a_mm, asp)
        out.append({"delta_um": d, "delta_over_a": d * 1e-3 / a_mm, "K": r["K"], "area": r["area"],
                    "P_skin": r["P_skin"], "fRe": r["fRe"], "kappa": r["kappa"]})
    return out


def k_half_of_delta(p, table):
    d = np.array([t["delta_over_a"] for t in table])
    return float(np.interp(p.skin_delta / p.a, d, [t["K"] for t in table]))


def r_per_length(mu, a_m, K):
    return mu / (K * a_m**4)


def resistances(p, K_half=None):
    if p.is_v2:
        return resistances_v2(p, K_half)
    g = derived(p)
    a = p.a * 1e-3
    K_half = K_half if K_half is not None else k_half_series()
    Rp_half = r_per_length(p.mu, a, K_half)
    Rp_circ = r_per_length(p.mu, a, K_CIRCLE)
    R_end = 3.0 * p.mu / a**3
    out = {
        "Rp_half": Rp_half, "Rp_circ": Rp_circ,
        "R_groove": Rp_half * g["L_groove"] * 1e-3,
        "R_inner_HP": Rp_circ * g["L_inner"] * 1e-3,
        "R_end_Dagan": R_end,
        "R_conn": Rp_half * g["L_conn"] * 1e-3,
    }
    out["R_inner"] = out["R_inner_HP"] + R_end
    out["R_unit"] = out["R_groove"] + out["R_inner"]
    out["R_parallel"] = out["R_unit"] / p.n_ch
    return out


def approximation_table(p, K_half):
    """Groove resistance per length by common shortcuts vs exact (FEM) section."""
    if p.is_v2:
        d, w = p.d_g * 1e-3, p.w_g * 1e-3
        A, Dh = w * d, 2 * w * d / (w + d)
        exact = r_per_length(p.mu, d, k_v2(p, K_half)[0])
        cases = [
            (f"FEM rectangle {p.w_g:g} x {p.d_g:g} (exact)", exact),
            ("series solution rectangle", r_per_length(p.mu, d, k_rect_series(p.w_g / p.d_g))),
            ("parallel plates (side walls ignored)", 12 * p.mu / (w * d**3)),
            ("fRe=16 with rectangle A, Dh", 2 * FRE_CIRCLE * p.mu / (A * Dh**2)),
            ("circle of equal area", 8 * p.mu / (np.pi * (A / np.pi) ** 2)),
            ("circle of equal Dh", 8 * p.mu / (np.pi * (Dh / 2) ** 4)),
        ]
        return [{"method": n, "R_per_m_Pa_s_m4": v, "ratio_to_exact": v / exact} for n, v in cases]
    a = p.a * 1e-3
    A = np.pi * a**2 / 2
    Dh = 2 * np.pi * a / (np.pi + 2)
    exact = r_per_length(p.mu, a, K_half)
    cases = [
        ("FEM half-disc (exact)", exact),
        ("series solution half-disc", r_per_length(p.mu, a, k_half_series())),
        ("Shah&London fRe=15.767", 2 * FRE_SEMICIRCLE_LIT * p.mu / (A * Dh**2)),
        ("fRe=16 with half-disc A, Dh", 2 * FRE_CIRCLE * p.mu / (A * Dh**2)),
        ("circle of equal area", 8 * p.mu / (np.pi * (a / np.sqrt(2)) ** 4)),
        ("circle of equal Dh", 8 * p.mu / (np.pi * (Dh / 2) ** 4)),
        ("full circle radius a", r_per_length(p.mu, a, K_CIRCLE)),
    ]
    return [{"method": n, "R_per_m_Pa_s_m4": v, "ratio_to_exact": v / exact} for n, v in cases]


def durst_entrance(Re):
    return (0.619**1.6 + (0.0567 * Re) ** 1.6) ** (1 / 1.6)


def entrance_table(p, Q_unit, K_half):
    """Entrance/exit effects for one groove+inner-channel unit at flow Q_unit [m^3/s]."""
    g = derived(p)
    a = g["r_c"] * 1e-3
    R = resistances(p, K_half)
    rows = []
    if p.is_v2:
        wt, d = p.w_t * 1e-3, p.d_g * 1e-3
        elems = [("trunk at via (whole unit flow)", wt * d, 2 * wt * d / (wt + d), (p.r1 - p.r_v) * 1e-3,
                  R["Rp_trunk"] * (p.r1 - p.r_v) * 1e-3),
                 ("via", g["A_circ"] * 1e-6, 2 * a, g["L_inner"] * 1e-3, R["R_inner_HP"])]
    else:
        elems = [("groove", g["A_half"] * 1e-6, 2 * np.pi * a / (np.pi + 2), g["L_groove"] * 1e-3, R["R_groove"]),
                 ("inner channel", g["A_circ"] * 1e-6, 2 * a, g["L_inner"] * 1e-3, R["R_inner_HP"])]
    for name, A, Dh, L, Rfd in elems:
        U = Q_unit / A
        Re = p.rho * U * Dh / p.mu
        Le = durst_entrance(Re) * Dh
        dP_fd = Rfd * Q_unit
        dP_inertial = 1.25 * 0.5 * p.rho * U**2
        dP_stokes = (3.0 * p.mu / a**3) * Q_unit if name in ("inner channel", "via") else 0.0
        rows.append({"element": name, "U_m_s": U, "Re": Re, "L_entrance_mm": Le * 1e3, "L_mm": L * 1e3,
                     "dP_fully_dev_Pa": dP_fd, "dP_inertial_Hagenbach_Pa": dP_inertial,
                     "dP_Stokes_end_Pa": dP_stokes, "end_over_fd": (dP_inertial + dP_stokes) / dP_fd})
    return rows


def stokes_pore_resistance(L_over_a, Rr=20.0, Hr=20.0, hmin=0.015, hmax=2.0):
    """Axisymmetric Stokes (Taylor-Hood) through a pore joining two reservoirs; returns R*a^3/mu."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pore")
    occ = gmsh.model.occ
    L = L_over_a
    occ.fuse([(2, occ.addRectangle(0, -Hr, 0, Rr, Hr))],
             [(2, occ.addRectangle(0, 0, 0, 1.0, L)), (2, occ.addRectangle(0, L, 0, Rr, Hr))])
    occ.synchronize()
    corners = [t for _, t in gmsh.model.getEntities(0) if abs(gmsh.model.getValue(0, t, [])[0] - 1.0) < 1e-9]
    f = gmsh.model.mesh.field
    f.add("Distance", 1)
    f.setNumbers(1, "PointsList", corners)
    f.add("Threshold", 2)
    for k, v in {"InField": 1, "SizeMin": hmin, "SizeMax": hmax, "DistMin": 0.03, "DistMax": 8.0}.items():
        f.setNumber(2, k, v)
    f.add("Box", 3)
    for k, v in {"VIn": 0.08, "VOut": hmax, "XMin": 0, "XMax": 1.0, "YMin": 0, "YMax": L}.items():
        f.setNumber(3, k, v)
    f.add("Min", 4)
    f.setNumbers(4, "FieldsList", [2, 3])
    f.setAsBackgroundMesh(4)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.model.mesh.generate(2)
    fn = os.path.join(tempfile.mkdtemp(), "pore.msh")
    gmsh.write(fn)
    gmsh.finalize()
    mesh = _msh_to_skfem(fn)

    e = ElementVector(ElementTriP2())
    ub, pb = Basis(mesh, e, intorder=5), Basis(mesh, ElementTriP1(), intorder=5)

    @BilinearForm
    def visc(u, v, w):
        r = w.x[0]
        return (dot(u.grad[0], v.grad[0]) + u.value[0] * v.value[0] / r**2 + dot(u.grad[1], v.grad[1])) * r

    @BilinearForm
    def div(u, q, w):
        r = w.x[0]
        return -(u.grad[0][0] + u.value[0] / r + u.grad[1][1]) * q * r

    @LinearForm
    def traction(v, w):
        return -dot(w.n, v) * w.x[0]

    A, B = visc.assemble(ub), div.assemble(ub, pb)
    tol = 1e-9
    inflow = mesh.facets_satisfying(lambda x: (x[1] < -Hr + tol) | ((x[0] > Rr - tol) & (x[1] < 0)))
    rhs = np.concatenate([traction.assemble(FacetBasis(mesh, e, facets=inflow, intorder=5)), np.zeros(pb.N)])
    walls = mesh.facets_satisfying(lambda x: ((np.abs(x[0] - 1) < tol) & (x[1] > -tol) & (x[1] < L + tol))
                                   | (((np.abs(x[1]) < tol) | (np.abs(x[1] - L) < tol)) & (x[0] > 1 - tol)))
    axis = mesh.facets_satisfying(lambda x: x[0] < tol)
    D = np.concatenate([ub.get_dofs(walls).all(), ub.get_dofs(axis).all("u^1")])
    sol = solve(*condense(sp.bmat([[A, B.T], [B, None]], "csr"), rhs, D=D))
    pipe = mesh.elements_satisfying(lambda x: (x[0] < 1.0) & (x[1] > 0) & (x[1] < L))
    pbas = Basis(mesh, e, elements=pipe, intorder=5)

    @Functional
    def flux(w):
        return w["u"].value[1] * w.x[0] * 2 * np.pi

    Q = flux.assemble(pbas, u=pbas.interpolate(sol[:ub.N])) / L
    return 1.0 / Q


def network(p, K_half=None, n_seg=60, n_conn=120, Q_total=None):
    """Nodal analysis of 40 grooves + inner channels + connector with distributed gland inflow."""
    if p.is_v2:
        return network_v2(p, K_half, Q_total=Q_total)
    g = derived(p)
    a = p.a * 1e-3
    R = resistances(p, K_half)
    if Q_total is None:
        Q_total = p.dens / 100.0 * g["A_open"] * p.q_gland * NL_MIN
    q_area = Q_total / g["A_open"]
    n = p.n_ch
    r_nodes = np.linspace(g["r_out"] - g["L_groove"], g["r_out"], n_seg + 1)
    dx = (r_nodes[1] - r_nodes[0]) * 1e-3
    gseg = 1.0 / (R["Rp_half"] * dx)
    wt = np.full(n_seg + 1, 1.0)
    wt[[0, -1]] = 0.5
    wt *= np.clip((r_nodes - p.R_sup) / (r_nodes[1] - r_nodes[0]) + 0.5, 0.0, 1.0)
    s_groove = q_area * g["A_open_groove"] * wt / wt.sum()
    idx = lambda k, j: k * (n_seg + 1) + j
    n_groove_nodes = n * (n_seg + 1)
    conn_nodes = np.arange(n_groove_nodes, n_groove_nodes + n_conn - 1)
    N = n_groove_nodes + n_conn - 1
    rows, cols, vals = [], [], []

    def link(i, j, c):
        rows.extend([i, j, i, j])
        cols.extend([i, j, j, i])
        vals.extend([c, c, -c, -c])

    def ground(i, c):
        rows.append(i)
        cols.append(i)
        vals.append(c)

    S = np.zeros(N)
    for k in range(n):
        for j in range(n_seg):
            link(idx(k, j), idx(k, j + 1), gseg)
        ground(idx(k, 0), 1.0 / R["R_inner"])
        S[idx(k, 0):idx(k, n_seg) + 1] += s_groove
    ds = g["L_conn"] * 1e-3 / n_conn
    gc = 1.0 / (R["Rp_half"] * ds)
    chain = [idx(0, n_seg)] + list(conn_nodes) + [idx(n - 1, n_seg)]
    for i, j in zip(chain[:-1], chain[1:]):
        link(i, j, gc)
    s_conn_total = q_area * g["A_open_conn"]
    S[conn_nodes] += s_conn_total / n_conn
    S[[chain[0], chain[-1]]] += 0.5 * s_conn_total / n_conn
    G = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    P = spsolve(G.tocsc(), S)
    P_groove = P[:n_groove_nodes].reshape(n, n_seg + 1)
    q_inner = P_groove[:, 0] / R["R_inner"]
    return {"Q_total": Q_total, "S_total": S.sum(), "q_inner": q_inner, "P_groove": P_groove,
            "P_conn": P[conn_nodes], "r_nodes": r_nodes, "P_max": P.max(), "R": R,
            "residual": np.abs(G @ P - S).max(), "mass_balance": q_inner.sum() / S.sum() - 1}


def groove_analytic_pmax(p, Q_unit, K_half=None):
    """Single groove: uniform inflow over the open strip, closed outer end, then inner channel."""
    g = derived(p)
    R = resistances(p, K_half)
    L_open = (g["r_out"] - p.R_sup) * 1e-3
    L_closed = (g["L_groove"] - (g["r_out"] - p.R_sup)) * 1e-3
    return R["Rp_half"] * Q_unit * L_open / 2 + R["Rp_half"] * Q_unit * L_closed + R["R_inner"] * Q_unit


# ------------------------------------------------------------------------------------------------ V2 (branched)
def k_v2(p, K=None):
    """Dimensionless K (length scale = groove depth) of the branch and trunk sections."""
    if isinstance(K, dict):
        return K["b"], K["t"]
    return k_rect_series(p.w_g / p.d_g), k_rect_series(p.w_t / p.d_g)


def v2_segments(p):
    """(name, count, length [mm], width [mm], downstream share) of one unit's centreline network."""
    F = np.radians(360.0 / p.n_ch)
    seg = [("trunk inner stub", 1, p.r_v - p.r0, p.w_t)]
    if p.levels == 0:
        return seg + [("trunk outer", 1, p.r_out - p.r_v, p.w_t)]
    seg.append(("trunk outer", 1, p.r1 - p.r_v, p.w_t))
    seg.append(("arc 1 half", 2, p.r1 * F / 4, p.w_g))
    if p.levels == 1:
        return seg + [("level-1 groove", 2, p.r_out - p.r1, p.w_g)]
    seg.append(("level-1 groove", 2, p.r2 - p.r1, p.w_g))
    seg.append(("arc 2 half", 4, p.r2 * F / 8, p.w_g))
    seg.append(("level-2 groove", 4, p.r_out - p.r2, p.w_g))
    return seg


def resistances_v2(p, K=None):
    Kb, Kt = k_v2(p, K)
    d = p.d_g * 1e-3
    rv = p.via_r * 1e-3
    g = derived(p)
    Rp_b, Rp_t = r_per_length(p.mu, d, Kb), r_per_length(p.mu, d, Kt)
    Rp_c = r_per_length(p.mu, rv, K_CIRCLE)
    share = {"trunk outer": 1.0, "arc 1 half": 0.5, "level-1 groove": 0.5, "arc 2 half": 0.25,
             "level-2 groove": 0.25 if p.levels >= 2 else 0.5}
    if p.levels == 1:
        share["level-1 groove"] = 0.5
    R_tip = 0.0
    for name, _, L, w in v2_segments(p):
        if name == "trunk inner stub":
            continue
        R_tip += (Rp_t if w == p.w_t else Rp_b) * L * 1e-3 * share[name]
    out = {"Rp_half": Rp_b, "Rp_branch": Rp_b, "Rp_trunk": Rp_t, "Rp_circ": Rp_c,
           "R_groove": R_tip, "R_inner_HP": Rp_c * g["L_inner"] * 1e-3, "R_end_Dagan": 3.0 * p.mu / rv**3,
           "R_conn": 0.0}
    out["R_inner"] = out["R_inner_HP"] + out["R_end_Dagan"]
    out["R_unit"] = out["R_groove"] + out["R_inner"]
    out["R_parallel"] = out["R_unit"] / p.n_ch
    return out


def network_v2(p, K=None, ds=0.05, Q_total=None):
    """Nodal analysis of one unit (all units identical, chamber isobaric): distributed skin inflow on every
    groove segment (normalised to the unit's planform area), via to the chamber as the only outlet."""
    g = derived(p)
    R = resistances_v2(p, K)
    if Q_total is None:
        Q_total = p.dens / 100.0 * g["A_open"] * p.q_gland * NL_MIN
    Qu = Q_total / p.n_ch
    segs = v2_segments(p)
    nodes = {"via": 0}
    rows, cols, vals, src = [], [], [], {}
    count = [1]

    def node(key):
        if key not in nodes:
            nodes[key] = count[0]
            count[0] += 1
        return nodes[key]

    def link(i, j, c):
        rows.extend([i, j, i, j])
        cols.extend([i, j, j, i])
        vals.extend([c, c, -c, -c])

    area = sum(c * L * w for _, c, L, w in segs)
    q_area = Qu / area                          # m^3/s per mm^2 of centreline planform
    tips = {}

    def chain(tag, start_key, end_key, L, w, Rp):
        n = max(2, int(np.ceil(L / ds)))
        keys = [start_key] + [f"{tag}:{i}" for i in range(1, n)] + [end_key]
        dx = L / n
        for a, b in zip(keys[:-1], keys[1:]):
            link(node(a), node(b), 1.0 / (Rp * dx * 1e-3))
        for i, k in enumerate(keys):
            wt = 0.5 if i in (0, n) else 1.0
            src[node(k)] = src.get(node(k), 0.0) + q_area * w * dx * wt
        return keys

    Rp_t, Rp_b = R["Rp_trunk"], R["Rp_branch"]
    chain("stub", "stub_tip", "via", p.r_v - p.r0, p.w_t, Rp_t)
    tips["trunk inner stub"] = "stub_tip"
    if p.levels == 0:
        chain("tr", "tip", "via", p.r_out - p.r_v, p.w_t, Rp_t)
        tips["outer tip"] = "tip"
    else:
        chain("tr", "a1c", "via", p.r1 - p.r_v, p.w_t, Rp_t)
        for s1 in (0, 1):
            chain(f"a1{s1}", f"j1{s1}", "a1c", p.r1 * np.radians(360.0 / p.n_ch) / 4, p.w_g, Rp_b)
            if p.levels == 1:
                chain(f"l1{s1}", f"tip{s1}", f"j1{s1}", p.r_out - p.r1, p.w_g, Rp_b)
                tips[f"tip{s1}"] = f"tip{s1}"
                continue
            chain(f"l1{s1}", f"a2c{s1}", f"j1{s1}", p.r2 - p.r1, p.w_g, Rp_b)
            for s2 in (0, 1):
                chain(f"a2{s1}{s2}", f"j2{s1}{s2}", f"a2c{s1}", p.r2 * np.radians(360.0 / p.n_ch) / 8, p.w_g, Rp_b)
                chain(f"l2{s1}{s2}", f"tip{s1}{s2}", f"j2{s1}{s2}", p.r_out - p.r2, p.w_g, Rp_b)
                tips[f"tip{s1}{s2}"] = f"tip{s1}{s2}"
    N = count[0]
    rows.append(0)
    cols.append(0)
    vals.append(1.0 / R["R_inner"])
    S = np.zeros(N)
    for i, v in src.items():
        S[i] += v
    G = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    P = spsolve(G.tocsc(), S)
    q_via = P[0] / R["R_inner"]
    return {"Q_total": Q_total, "Q_unit": Qu, "S_total": S.sum(), "q_inner": np.full(p.n_ch, q_via),
            "P_max": P.max(), "P_via": P[0], "P_tips": {k: P[nodes[v]] for k, v in tips.items()}, "R": R,
            "residual": np.abs(G @ P - S).max(), "mass_balance": q_via / S.sum() - 1, "q_area": q_area,
            "n_nodes": N}


def groove_analytic_pmax_v2(p, net, K=None):
    """Closed form of the level-2 tip pressure for uniform inflow per planform area (same normalisation)."""
    R = resistances_v2(p, K)
    qb, qt = net["q_area"] * p.w_g * 1e3, net["q_area"] * p.w_t * 1e3   # m^3/s per m of groove
    F = np.radians(360.0 / p.n_ch)

    def dp(Rp, Qin, L, q):
        L = L * 1e-3
        return Rp * (Qin * L + q * L**2 / 2), Qin + q * L

    total = 0.0
    Q = 0.0
    if p.levels >= 2:
        d1, Q = dp(R["Rp_branch"], 0.0, p.r_out - p.r2, qb)
        d2, Q = dp(R["Rp_branch"], Q, p.r2 * F / 8, qb)
        total, Q = d1 + d2, 2 * Q
        d3, Q = dp(R["Rp_branch"], Q, p.r2 - p.r1, qb)
        total += d3
    elif p.levels == 1:
        d3, Q = dp(R["Rp_branch"], 0.0, p.r_out - p.r1, qb)
        total += d3
    if p.levels >= 1:
        d4, Q = dp(R["Rp_branch"], Q, p.r1 * F / 4, qb)
        total, Q = total + d4, 2 * Q
        d5, Q = dp(R["Rp_trunk"], Q, p.r1 - p.r_v, qt)
    else:
        d5, Q = dp(R["Rp_trunk"], 0.0, p.r_out - p.r_v, qt)
    total += d5
    Q += qt * (p.r_v - p.r0) * 1e-3
    return total + R["R_inner"] * Q
