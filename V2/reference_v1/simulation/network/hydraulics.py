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


def section_mesh(kind, h, delta=0.0):
    """Unit-radius duct section: 'circle' or 'half' (skin at y=0; optional skin bulge of height delta)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("sec")
    occ = gmsh.model.occ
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


def section_flow(kind, h=0.03, delta=0.0):
    """Poisson -lap(w)=1, w=0 on all walls (no-slip resin and skin). Returns K=int(w), area, Taylor kappa."""
    mesh = section_mesh(kind, h, delta)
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
    else:
        P_resin = np.pi
        P_skin = 2.0 if delta == 0 else 2 * ((1 + delta**2) / (2 * delta)) * np.arcsin(2 * delta / (1 + delta**2))
    P = P_resin + P_skin
    Dh = 4 * area / P
    return {"kind": kind, "h": h, "delta": delta, "K": K, "area": area, "P_resin": P_resin, "P_skin": P_skin,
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


def intrusion_sweep(deltas_um, a_mm=0.175, h=0.03):
    out = []
    for d in deltas_um:
        r = section_flow("half", h, d * 1e-3 / a_mm)
        out.append({"delta_um": d, "delta_over_a": d * 1e-3 / a_mm, "K": r["K"], "area": r["area"],
                    "P_skin": r["P_skin"], "fRe": r["fRe"], "kappa": r["kappa"]})
    return out


def k_half_of_delta(p, table):
    d = np.array([t["delta_over_a"] for t in table])
    return float(np.interp(p.skin_delta / p.a, d, [t["K"] for t in table]))


def r_per_length(mu, a_m, K):
    return mu / (K * a_m**4)


def resistances(p, K_half=None):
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
    """Groove resistance per length by common shortcuts vs exact (FEM) half-disc."""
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
    a = p.a * 1e-3
    R = resistances(p, K_half)
    rows = []
    for name, A, Dh, L, Rfd in [
        ("groove", g["A_half"] * 1e-6, 2 * np.pi * a / (np.pi + 2), g["L_groove"] * 1e-3, R["R_groove"]),
        ("inner channel", g["A_circ"] * 1e-6, 2 * a, g["L_inner"] * 1e-3, R["R_inner_HP"]),
    ]:
        U = Q_unit / A
        Re = p.rho * U * Dh / p.mu
        Le = durst_entrance(Re) * Dh
        dP_fd = Rfd * Q_unit
        dP_inertial = 1.25 * 0.5 * p.rho * U**2
        dP_stokes = (3.0 * p.mu / a**3) * Q_unit if name == "inner channel" else 0.0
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
