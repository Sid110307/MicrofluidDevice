import os, time, numpy as np, scipy.sparse as sp, gmsh, meshio, pypardiso
from scipy.spatial import cKDTree
from skfem import (MeshTet, MeshTet2, MeshTri, Basis, FacetBasis, ElementVector, ElementTetP2, ElementTetP1, ElementTriP2,
                   BilinearForm, LinearForm, Functional, asm, bmat, condense)
from skfem.helpers import ddot, grad, div, dot

from skfem.mapping.mapping_isoparametric import MappingIsoparametric


def _invF(self, x, tind=None, newton_max_iters=60, newton_tol=1e-12):
    """Inverse isoparametric map with an affine initial guess (robust for curved boundary tets)."""
    t = self.mesh.t if tind is None else self.mesh.t[:, tind]
    v = self.mesh.p[:, t]
    Aff = np.transpose(v[:, 1:] - v[:, :1], (2, 0, 1))
    X = np.einsum("eij,je...->ie...", np.linalg.inv(Aff), x - v[:, 0][..., None]) if x.ndim == 3 else None
    if X is None:
        return _orig_invF(self, x, tind, newton_max_iters, newton_tol)
    for _ in range(newton_max_iters):
        dX = np.einsum("ijkl,jkl->ikl", self.invDF(X, tind), x - self.F(X, tind))
        X = X + dX
        if np.abs(dX).max() < newton_tol:
            return X
    raise Exception("Newton iteration didn't converge")


_orig_invF = MappingIsoparametric.invF
MappingIsoparametric.invF = _invF

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {k: os.path.join(HERE, k) for k in ("meshes", "results", "figures")}

MU, RHO, D_NA = 0.75e-3, 994.0, 1.33e-3          # Pa s, kg/m3, mm2/s  (lengths in mm, p in Pa)
ULMIN = 1.0 / 60.0                                # 1 uL/min in mm3/s
A = 0.175                                         # groove / inner-channel radius
R_RES, Z_FLOOR, Z_TOP = 3.75, 0.475, 1.0
R_REC, Z_REC, REC_OFF = 2.25, 0.425, 0.15
R_CAP, R_OUT, R_CONN = 4.675, 12.925, 12.75
R_FILM, Z_FILM = 4.85, 1.0 / 60.0
IC_R0, IC_Z0, IC_ANG, IC_L = 4.601623017249414, 0.14247021571235496, np.radians(35.5), 1.2712451833791758
THETA = np.radians(-90.0 + np.arange(40) * 270.0 / 39.0)
PIPE_A = np.array([-1.37918, -3.00907, 10.56586])
PIPE_U = np.array([0.83147, -0.55557, 0.0]) / np.hypot(0.83147, 0.55557)
PIPE_C = np.array([-2.80761, -6.34315, 1.0])
PIPE_R = 0.525
ROT = np.radians(-45.0)                           # reservoir model frame: device symmetry plane x=y -> y'=0


def ic_axis(phi):
    er = np.array([np.cos(phi), np.sin(phi), 0.0])
    return IC_R0 * er + np.array([0, 0, IC_Z0]), -np.cos(IC_ANG) * er + np.array([0, 0, np.sin(IC_ANG)])


def gm_init():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 8)
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", 8)
    gmsh.model.add("m")
    return gmsh.model.occ


def vol_of(tags):
    return sum(gmsh.model.occ.getMass(3, t) for _, t in tags)


def classify(vol_tags, rules):
    """rules: list of (name, predicate(com, bbox)) evaluated in order; unmatched -> 'wall'."""
    occ = gmsh.model.occ
    surf = gmsh.model.getBoundary(vol_tags, combined=True, oriented=False)
    groups = {}
    for d, s in surf:
        com = np.array(occ.getCenterOfMass(2, s))
        bb = np.array(gmsh.model.getBoundingBox(2, s))
        name = next((n for n, f in rules if f(com, bb)), "wall")
        groups.setdefault(name, []).append(s)
    for i, (n, ss) in enumerate(sorted(groups.items())):
        gmsh.model.addPhysicalGroup(2, ss, i + 1, n)
    gmsh.model.addPhysicalGroup(3, [t for _, t in vol_tags], 1000, "fluid")
    return groups


def size_fields(fields):
    """fields: list of dicts for Threshold fields on distance to surfaces/points, plus constant boxes."""
    ids = []
    for f in fields:
        if f["type"] == "dist":
            d = gmsh.model.mesh.field.add("Distance")
            if "surfaces" in f:
                gmsh.model.mesh.field.setNumbers(d, "SurfacesList", f["surfaces"])
            if "points" in f:
                gmsh.model.mesh.field.setNumbers(d, "PointsList", f["points"])
            gmsh.model.mesh.field.setNumber(d, "Sampling", 40)
            t = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(t, "InField", d)
            for k, v in zip(("SizeMin", "SizeMax", "DistMin", "DistMax"), f["vals"]):
                gmsh.model.mesh.field.setNumber(t, k, v)
            ids.append(t)
        elif f["type"] == "box":
            b = gmsh.model.mesh.field.add("Box")
            for k, v in zip(("VIn", "VOut", "XMin", "XMax", "YMin", "YMax", "ZMin", "ZMax"), f["vals"]):
                gmsh.model.mesh.field.setNumber(b, k, v)
            ids.append(b)
        elif f["type"] == "math":
            b = gmsh.model.mesh.field.add("MathEval")
            gmsh.model.mesh.field.setString(b, "F", f["expr"])
            ids.append(b)
    mn = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(mn, "FieldsList", ids)
    gmsh.model.mesh.field.setAsBackgroundMesh(mn)
    for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(k, 0)


def mesh_and_extract(path=None, opt=True, curved=True):
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    if opt:
        gmsh.model.mesh.optimize("Netgen")
    if path:
        gmsh.write(path)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    pos = np.full(int(tags.max()) + 1, -1, np.int64)
    pos[tags] = np.arange(len(tags))
    _, en = gmsh.model.mesh.getElementsByType(4)
    used, inv = np.unique(en, return_inverse=True)
    newid = np.full(pos.size, -1, np.int64)
    newid[used] = np.arange(used.size)
    m = MeshTet(np.ascontiguousarray(xyz[pos[used]].T), np.ascontiguousarray(inv.reshape(-1, 4).T.astype(np.int64)))
    N = m.nvertices
    fk = np.sort(m.facets, 0).astype(np.int64)
    key = (fk[0] * N + fk[1]) * N + fk[2]
    order = np.argsort(key)
    skey = key[order]
    bnd = {}
    for _, pt in gmsh.model.getPhysicalGroups(2):
        name = gmsh.model.getPhysicalName(2, pt)
        tri = np.concatenate([gmsh.model.mesh.getElementsByType(2, s)[1] for s in gmsh.model.getEntitiesForPhysicalGroup(2, pt)])
        tri = np.sort(newid[tri.reshape(-1, 3)], 1).astype(np.int64)
        k = (tri[:, 0] * N + tri[:, 1]) * N + tri[:, 2]
        i = np.searchsorted(skey, k)
        assert (skey[i] == k).all(), name
        bnd[name] = order[i].astype(np.int64)
    if not curved:
        return m, bnd, m
    gmsh.model.mesh.setOrder(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    pos = np.full(int(tags.max()) + 1, -1, np.int64)
    pos[tags] = np.arange(len(tags))
    _, en = gmsh.model.mesh.getElementsByType(11)
    en = en.reshape(-1, 10)
    d, vid = cKDTree(m.p.T).query(xyz[pos[en[:, :4].ravel()]])
    assert d.max() < 1e-10
    vid = vid.reshape(-1, 4).astype(np.int64)
    ek = np.sort(m.edges, 0).astype(np.int64)
    ekey = ek[0] * N + ek[1]
    eo = np.argsort(ekey)
    sk = ekey[eo]
    mid = 0.5 * (m.p[:, m.edges[0]] + m.p[:, m.edges[1]])
    for j, (a, b) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]):
        k = np.minimum(vid[:, a], vid[:, b]) * N + np.maximum(vid[:, a], vid[:, b])
        mid[:, eo[np.searchsorted(sk, k)]] = xyz[pos[en[:, 4 + j]]].T
    m2 = MeshTet2(np.ascontiguousarray(np.hstack([m.p, mid])), m.t, sort_t=False)
    return m2, bnd, m


def halfspace(p, n, z0=-1.0, z1=2.0, L=40.0):
    """Box occupying {(x-p).n >= 0} for a horizontal normal n (within |tangential| < L/2, z in [z0, z1])."""
    occ = gmsh.model.occ
    b = occ.addBox(0.0, -L / 2, z0, L, L, z1 - z0)
    occ.rotate([(3, b)], 0, 0, 0, 0, 0, 1, np.arctan2(n[1], n[0]))
    occ.translate([(3, b)], p[0], p[1], 0.0)
    return (3, b)


def recess_half(sgn, frame_rot=0.0):
    """D-shaped electrode recess half (sgn=+1: the (+x,-y) half in the device frame), optionally rotated."""
    occ = gmsh.model.occ
    n = sgn * np.array([1.0, -1.0]) / np.sqrt(2)
    c = REC_OFF * n
    d = occ.addCylinder(c[0], c[1], Z_REC, 0, 0, Z_FLOOR - Z_REC, R_REC)
    r, _ = occ.intersect([(3, d)], [halfspace(c, n)])
    if frame_rot:
        occ.rotate(r, 0, 0, 0, 0, 0, 1, frame_rot)
    return r


def build_channel(h, path=None):
    """Half (y>=0) single-channel unit in the channel frame: groove along +x, IC rising towards -x into a
    one-pitch-wide slab of the reservoir.  Symmetry plane y=0."""
    occ = gm_init()
    slab = [(3, occ.addBox(2.0, 0.0, 0.0, 12.0, 1.0, Z_TOP))]
    slab, _ = occ.cut(slab, [(3, occ.addCylinder(0, 0, -0.1, 0, 0, Z_FILM + 0.1, R_FILM))])
    groove = occ.addCylinder(R_CAP, 0, 0, R_OUT - R_CAP, 0, 0, A)
    cap = occ.addSphere(R_CAP, 0, 0, A)
    occ.rotate([(3, cap)], R_CAP, 0, 0, 1, 0, 0, np.radians(37.0))
    c0, ax = ic_axis(0.0)
    ic = occ.addCylinder(*c0, *(IC_L * ax), A)
    pieces = []
    for t in (groove, cap, ic):
        r, _ = occ.intersect([(3, t)], occ.copy(slab))
        pieces += r
    occ.remove(slab, recursive=True)
    ch, _ = occ.fuse(pieces[:1], pieces[1:])
    w = R_RES * np.sin(np.radians(135.0 / 39.0))
    x_in = 2.5
    res, _ = occ.intersect([(3, occ.addCylinder(0, 0, Z_FLOOR, 0, 0, Z_TOP - Z_FLOOR, R_RES))],
                           [(3, occ.addBox(x_in, 0.0, Z_FLOOR, R_RES - x_in + 0.2, w, Z_TOP - Z_FLOOR))])
    fl, _ = occ.fuse(ch, res)
    occ.synchronize()
    fl = gmsh.model.getEntities(3)
    e = 1e-5
    rules = [("outlet", lambda c, b: b[2] > Z_TOP - e),
             ("sym", lambda c, b: b[4] < e),
             ("side_y", lambda c, b: b[1] > w - e),
             ("side_x", lambda c, b: b[0] > x_in - e and b[3] < x_in + e),
             ("groove_end", lambda c, b: b[0] > R_OUT - e),
             ("skin", lambda c, b: b[5] < e),
             ("film", lambda c, b: abs(b[2] - Z_FILM) < e and abs(b[5] - Z_FILM) < e)]
    groups = classify(fl, rules)
    V = vol_of(fl)
    jn = occ.addPoint(4.56, 0, 0.09)
    occ.synchronize()
    size_fields([{"type": "box", "vals": (1.6 * h, h, x_in - 0.1, 3.55, -1, 1, Z_FLOOR - 0.01, Z_TOP + 0.01)},
                 {"type": "dist", "points": [jn], "vals": (0.6 * h, h, 0.2, 0.5)}])
    m, bnd, ml = mesh_and_extract(path)
    gmsh.finalize()
    return m, bnd, ml, V, w


def device_volume_check():
    """Full-device fluid volume from the CAD parameters (40 grooves, ICs, connector, film, reservoir, recess; no electrode pipes)."""
    occ = gm_init()
    parts = [(3, occ.addCylinder(0, 0, Z_FLOOR, 0, 0, Z_TOP - Z_FLOOR, R_RES))]
    for sgn in (1, -1):
        parts += recess_half(sgn)
    for th in THETA:
        er = np.array([np.cos(th), np.sin(th), 0.0])
        g = occ.addCylinder(*(R_CAP * er), *((R_OUT - R_CAP) * er), A)
        s = occ.addSphere(*(R_CAP * er), A)
        c0, ax = ic_axis(th)
        parts += [(3, g), (3, s), (3, occ.addCylinder(*c0, *(IC_L * ax), A))]
    con = occ.addTorus(0, 0, 0, R_CONN, A, angle=np.pi / 2)
    occ.rotate([(3, con)], 0, 0, 0, 0, 0, 1, np.pi)
    parts.append((3, con))
    slab, _ = occ.cut([(3, occ.addCylinder(0, 0, 0, 0, 0, Z_TOP, 14.4))], [(3, occ.addCylinder(0, 0, -0.1, 0, 0, Z_FILM + 0.1, R_FILM))])
    cut = []
    for p in parts:
        r, _ = occ.intersect([p], occ.copy(slab))
        cut += r
    occ.remove(slab, recursive=True)
    fl, _ = occ.fuse(cut[:1], cut[1:])
    occ.synchronize()
    V = vol_of(fl)
    gmsh.finalize()
    return V


@BilinearForm
def _vlap(u, v, w):
    return ddot(grad(u), grad(v))


@BilinearForm
def _divf(u, q, w):
    return div(u) * q


@BilinearForm
def _mass(u, v, w):
    return u * v


@BilinearForm
def _lap(u, v, w):
    return dot(grad(u), grad(v))


@LinearForm
def _one(v, w):
    return v


def sym_solve(K, b, refine=2):
    n = K.shape[0]
    U = sp.triu(K, format="coo")
    U = sp.csr_matrix((np.r_[U.data, np.zeros(n)], (np.r_[U.row, np.arange(n)], np.r_[U.col, np.arange(n)])), shape=K.shape)
    U.sort_indices()
    ps = pypardiso.PyPardisoSolver(mtype=-2)
    ps.factorize(U)
    x = ps.solve(U, b)
    for _ in range(refine):
        x += ps.solve(U, b - K @ x)
    res = np.linalg.norm(b - K @ x) / max(np.linalg.norm(b), 1e-300)
    ps.free_memory(everything=True)
    return x, res


class LU:
    def __init__(self, K):
        self.K = K.tocsr()
        self.K.sort_indices()
        self.ps = pypardiso.PyPardisoSolver(mtype=11)
        self.ps.factorize(self.K)

    def __call__(self, b):
        return self.ps.solve(self.K, b)

    def free(self):
        self.ps.free_memory(everything=True)


def minres_stokes(K, b, nu, Ap, Mp_diag, mu, tol=1e-11, x0=None):
    import pyamg
    from scipy.sparse.linalg import minres, LinearOperator
    ml = pyamg.smoothed_aggregation_solver(Ap.tocsr(), B=np.ones((nu, 1)), max_coarse=2000)
    def prec(r):
        return np.r_[ml.solve(r[:nu], maxiter=1, cycle="V", tol=1e-300), mu * r[nu:] / Mp_diag]
    P = LinearOperator(K.shape, matvec=prec)
    it = [0]
    x, info = minres(K, b, M=P, rtol=tol, maxiter=3000, x0=x0, callback=lambda xk: it.__setitem__(0, it[0] + 1))
    res = np.linalg.norm(b - K @ x) / np.linalg.norm(b)
    return x, res, it[0]


def stokes(m, bcs, mu=MU, pin_p=None, body=None, solver="direct", balance=None):
    """Taylor-Hood P2/P1.  bcs: list of (facets, comps, fun|None); later entries override earlier ones.
    Natural BC (mu du/dn - p n = 0) elsewhere."""
    ub = Basis(m, ElementVector(ElementTetP2()), intorder=2)
    pb = Basis(m, ElementTetP1(), intorder=2)
    Av = asm(_vlap, ub)
    B = asm(_divf, ub, pb)
    K = bmat([[mu * Av, -B.T], [-B, None]], "csr")
    x = np.zeros(K.shape[0])
    D = []
    owner = np.full(K.shape[0], -1)
    for j, (fac, comps, fun) in enumerate(bcs):
        dofs = ub.get_dofs(facets=fac)
        for c in comps:
            ix = dofs.all(f"u^{c + 1}")
            x[ix] = 0.0 if fun is None else fun(ub.doflocs[:, ix])[c]
            owner[ix] = j
            D.append(ix)
    D = np.unique(np.concatenate(D))
    if balance is not None:
        dv = np.asarray(B.sum(0)).ravel()
        g = np.nonzero(owner[:ub.N] == balance)[0]
        rest = np.setdiff1d(D[D < ub.N], g)
        x[g] *= -(dv[rest] @ x[rest]) / (dv[g] @ x[g])
    if pin_p is not None:
        D = np.append(D, ub.N + pin_p)
    f = np.zeros(K.shape[0])
    if body is not None:
        f[:ub.N] = body
    I = np.setdiff1d(np.arange(K.shape[0]), D)
    rhs = f[I] - K[I][:, D] @ x[D]
    its = 0
    if solver == "direct":
        x[I], res = sym_solve(K[I][:, I].tocsr(), rhs)
    else:
        Iu = I[I < ub.N]
        Ip = I[I >= ub.N] - ub.N
        Mp = np.asarray(asm(_mass, pb).sum(1)).ravel()[Ip]
        x[I], res, its = minres_stokes(K[I][:, I].tocsr(), rhs, len(Iu), mu * Av[Iu][:, Iu], Mp, mu)
    return dict(m=m, ub=ub, pb=pb, u=x[:ub.N], p=x[ub.N:], Av=Av, B=B, mu=mu, res=res, ndof=K.shape[0], D=D, x=x, its=its)


def fbasis(m, elem, fac, intorder=4):
    return FacetBasis(m, elem, facets=fac, intorder=intorder)


def facet_flux(S, fac):
    fb = fbasis(S["m"], S["ub"].elem, fac)
    return Functional(lambda w: dot(w["u"], w.n)).assemble(fb, u=fb.interpolate(S["u"]))


def facet_area(m, fac):
    fb = fbasis(m, ElementTetP1(), fac, 2)
    return Functional(lambda w: 1.0 + 0 * w.x[0]).assemble(fb)


def facet_mean(m, elem, vec, fac):
    fb = fbasis(m, elem, fac)
    a = Functional(lambda w: w["f"]).assemble(fb, f=fb.interpolate(vec))
    return a / facet_area(m, fac)


def wss(S, fac):
    """Wall shear stress magnitude per facet (mean over quadrature points) and facet areas."""
    fb = fbasis(S["m"], S["ub"].elem, fac, 3)
    G = fb.interpolate(S["u"]).grad
    n = fb.normals
    Sn = np.einsum("ij...,j...->i...", G + np.transpose(G, (1, 0, 2, 3)), n) * S["mu"]
    tau = Sn - np.einsum("i...,i...->...", Sn, n) * n
    mag = np.linalg.norm(tau, axis=0)
    wq = fb.dx
    return (mag * wq).sum(1) / wq.sum(1), wq.sum(1)


def probe(mlin, elem, vec, pts):
    return Basis(mlin, elem, intorder=1).probes(np.asarray(pts, float)) @ vec


def vol_weights(basis, elements=None):
    if elements is None:
        return asm(_one, basis)
    sub = Basis(basis.mesh, basis.elem, intorder=basis.intorder if hasattr(basis, "intorder") else 4, elements=elements)
    return asm(_one, sub)


def div_norm(S):
    """L2 norm of div u relative to |grad u| (pointwise incompressibility check)."""
    w = S["ub"].interpolate(S["u"])
    dx = S["ub"].dx
    d = np.sqrt((div(w) ** 2 * dx).sum())
    g = np.sqrt((ddot(w.grad, w.grad) * dx).sum())
    return d / g


def p2_vertex_edge(basis, vec, comp=None):
    """Values of a P2 field at refined-mesh vertices (vertices, then edge midpoints)."""
    if comp is None:
        return np.r_[vec[basis.nodal_dofs[0]], vec[basis.edge_dofs[0]]]
    return np.r_[vec[basis.nodal_dofs[comp]], vec[basis.edge_dofs[comp]]]


def write_vtu(path, m, mlin, point_data):
    """P2 fields on the once-refined mesh (P2 nodes become vertices); P1 fields are interpolated to midpoints."""
    cells = mlin.refined().t.T
    pts = m.doflocs.T if isinstance(m, MeshTet2) else np.vstack([m.p.T, 0.5 * (m.p[:, m.edges[0]] + m.p[:, m.edges[1]]).T])
    meshio.write(path, meshio.Mesh(pts, [("tetra", cells)], point_data=point_data), binary=True, compression="zlib")


def p1_to_refined(m, v):
    return np.r_[v, 0.5 * (v[m.edges[0]] + v[m.edges[1]])]


def centroids(mlin):
    return mlin.p[:, mlin.t].mean(1)


def stokes_fields(S):
    ub, m = S["ub"], S["m"]
    U = np.stack([p2_vertex_edge(ub, S["u"], c) for c in range(3)], 1)
    return {"velocity": U, "speed": np.linalg.norm(U, axis=1), "pressure": p1_to_refined(m, S["p"])}


def poisson2d(shape, h, a=1.0):
    """-lap w = 1, w=0 on boundary, P2 on a gmsh mesh of a disc ('circle') or half-disc ('half'); returns Q=int w,
    the mesh/basis/solution, and the Taylor-Aris coefficient kappa (D_eff = D (1 + kappa (U a/D)^2))."""
    occ = gm_init()
    s = occ.addDisk(0, 0, 0, a, a)
    if shape == "half":
        r, _ = occ.intersect([(2, s)], [(2, occ.addRectangle(-2 * a, 0, 0, 4 * a, 2 * a))])
        s = r[0][1]
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    _, en = gmsh.model.mesh.getElementsByType(2)
    used, inv = np.unique(en, return_inverse=True)
    pos = np.full(int(tags.max()) + 1, -1)
    pos[tags] = np.arange(len(tags))
    m = MeshTri(np.ascontiguousarray(xyz[pos[used], :2].T), np.ascontiguousarray(inv.reshape(-1, 3).T))
    gmsh.finalize()
    b = Basis(m, ElementTriP2(), intorder=6)
    K = asm(_lap, b)
    f = asm(_one, b)
    D = b.get_dofs().all()
    w = np.zeros(b.N)
    I = b.complement_dofs(D)
    w[I] = pypardiso.spsolve(K[I][:, I].tocsr(), f[I])
    Q = f @ w
    area = f.sum()
    U = Q / area
    ut = w / U - 1.0
    Mm = asm(_mass, b)
    rhs = -(Mm @ ut)
    Kc = sp.bmat([[K, f[:, None]], [f[None, :], None]], "csr")
    g = pypardiso.spsolve(Kc, np.r_[rhs, 0.0])[:-1]
    kappa = -(ut @ (Mm @ g)) / area / a ** 2
    return dict(Q=Q, area=area, kappa=kappa, m=m, b=b, w=w, ndof=b.N)


def halfdisc_series(y, z, a=1.0, n=401):
    """Exact Poiseuille field for -lap w = 1 on the half-disc {y^2+z^2<a^2, z>0}, w=0 on the boundary."""
    r = np.hypot(y, z) / a
    th = np.arctan2(z, y)
    k = np.arange(1, n, 2)
    b = -4.0 / (np.pi * k * (k ** 2 - 4.0))
    return a ** 2 * (-(r * np.sin(th)) ** 2 / 2 + (b[:, None] * r[None] ** k[:, None] * np.sin(k[:, None] * th[None])).sum(0))


def halfdisc_Q(a=1.0, n=20001):
    k = np.arange(1, n, 2)
    return a ** 4 * (-np.pi / 16 - 8.0 / np.pi * np.sum(1.0 / (k ** 2 * (k ** 2 - 4.0) * (k + 2.0))))


def gci(f, N):
    """Roache GCI from three solutions f=(fine, medium, coarse) on meshes with N=(cells) counts."""
    r21 = (N[0] / N[1]) ** (1 / 3)
    r32 = (N[1] / N[2]) ** (1 / 3)
    e21, e32 = f[1] - f[0], f[2] - f[1]
    s = np.sign(e32 / e21) if e21 != 0 else 1.0
    p = 2.0
    for _ in range(100):
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        p = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
    fext = (r21 ** p * f[0] - f[1]) / (r21 ** p - 1)
    g = 1.25 * abs((f[0] - f[1]) / f[0]) / (r21 ** p - 1)
    return dict(p=p, f_ext=fext, gci_fine=g, r21=r21, r32=r32, monotone=bool(e21 * e32 > 0))


def elem_mean(basis_p, vec, elements):
    sub = Basis(basis_p.mesh, basis_p.elem, intorder=2, elements=elements)
    w = asm(_one, sub)
    return float(w @ vec / w.sum())


def rotz(p, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])


def pipe_exit():
    """Electrode-2 pipe centreline crossing the reservoir floor plane (rising branch), in the reservoir-model frame."""
    v = PIPE_C - PIPE_A
    th = np.linspace(np.radians(20), np.radians(40), 20001)
    pts = PIPE_A[:, None] + np.outer(v, np.cos(th)) + np.outer(np.cross(PIPE_U, v), np.sin(th)) + np.outer(PIPE_U * (PIPE_U @ v), 1 - np.cos(th))
    i = np.argmin(np.abs(pts[2] - Z_FLOOR))
    p = pts[:, i]
    p = np.array([p[1], p[0], p[2]])
    return rotz(p, ROT)


def build_reservoir(hb, hi, hr, s_cut=0.45, path=None):
    """Half reservoir (y'>=0, device mirror plane) + electrode recess half + 20 inner-channel stubs starting at s_cut."""
    occ = gm_init()
    parts = [(3, occ.addCylinder(0, 0, Z_FLOOR, 0, 0, Z_TOP - Z_FLOOR, R_RES))] + recess_half(-1, ROT)
    starts, axes = {}, {}
    for k in range(20, 40):
        c0, ax = ic_axis(THETA[k] + ROT)
        starts[k], axes[k] = c0 + s_cut * ax, ax
        parts.append((3, occ.addCylinder(*starts[k], *((IC_L - s_cut) * ax), A)))
    fl, _ = occ.fuse(parts[:1], parts[1:])
    fl, _ = occ.intersect(fl, [(3, occ.addBox(-5, 0, 0, 10, 5, Z_TOP))])
    occ.synchronize()
    fl = gmsh.model.getEntities(3)
    e = 1e-5
    rules = [("outlet", lambda c, b: b[2] > Z_TOP - e), ("sym", lambda c, b: b[4] < e),
             ("electrode", lambda c, b: b[2] > Z_REC - e and b[5] < Z_REC + e)]
    rules += [(f"in{k}", (lambda st: lambda c, b: np.linalg.norm(c - st) < 1e-3)(starts[k])) for k in starts]
    classify(fl, rules)
    V = vol_of(fl)
    pts = [occ.addPoint(*(starts[k] + s * axes[k])) for k in starts for s in np.linspace(0, IC_L - s_cut, 6)]
    occ.synchronize()
    size_fields([{"type": "math", "expr": f"{hb}"},
                 {"type": "dist", "points": pts, "vals": (hi, hb, 0.12, 0.7)},
                 {"type": "box", "vals": (hr, hb, -2.5, 2.5, -0.1, 2.6, Z_REC - 0.02, Z_FLOOR + 0.04)}])
    m, bnd, ml = mesh_and_extract(path)
    gmsh.finalize()
    return m, bnd, ml, V, starts, axes


@BilinearForm
def _adv_cons(c, v, w):
    return -c * dot(w["uu"], grad(v))


@BilinearForm
def _supg_m(c, v, w):
    return w["tau"] * dot(w["uu"], grad(v)) * c


@BilinearForm
def _supg_a(c, v, w):
    return w["tau"] * dot(w["uu"], grad(v)) * dot(w["uu"], grad(c))


@BilinearForm
def _bmass_un(c, v, w):
    return dot(w["uu"], w.n) * c * v


@LinearForm
def _bflux_in(v, w):
    return -dot(w["uu"], w.n) * v


@LinearForm
def _vol_src(v, w):
    return v


def elem_h(mlin):
    p = mlin.p[:, mlin.t]
    V = np.abs(np.einsum("ij,ij->j", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], axis=0), p[:, 3] - p[:, 0])) / 6
    return (6 * np.sqrt(2) * V) ** (1 / 3)


def ad_operators(m, mlin, u, D, inflow, outflow, supg=True):
    """P2 advection-diffusion operators, conservative form; Danckwerts inflow (rhs f_in * c_in) and free outflow."""
    cb = Basis(m, ElementTetP2(), intorder=4)
    vb = cb.with_element(ElementVector(ElementTetP2()))
    uu = vb.interpolate(u)
    M = asm(_mass, cb)
    K = D * asm(_lap, cb) + asm(_adv_cons, cb, uu=uu)
    if supg:
        sp_ = np.linalg.norm(np.asarray(uu.value), axis=0) + 1e-300
        h = 0.5 * elem_h(mlin)[:, None]
        pe = sp_ * h / (2 * D)
        xi = np.where(pe > 1e-3, 1 / np.tanh(np.minimum(pe, 300)) - 1 / np.maximum(pe, 1e-3), pe / 3)
        tau = h / (2 * sp_) * xi
        M = M + asm(_supg_m, cb, uu=uu, tau=tau)
        K = K + asm(_supg_a, cb, uu=uu, tau=tau)
    fo = FacetBasis(m, ElementTetP2(), facets=outflow, intorder=4)
    K = K + asm(_bmass_un, fo, uu=fo.with_element(ElementVector(ElementTetP2())).interpolate(u))
    fi = FacetBasis(m, ElementTetP2(), facets=inflow, intorder=4)
    f_in = asm(_bflux_in, fi, uu=fi.with_element(ElementVector(ElementTetP2())).interpolate(u))
    wout = asm(_bflux_in, fo, uu=fo.with_element(ElementVector(ElementTetP2())).interpolate(u)) * -1
    M = M.tocsr()
    return dict(cb=cb, M=M, K=K.tocsr(), f_in=f_in, w_out=wout, M0=asm(_mass, cb), one=asm(_vol_src, cb), src=M @ np.ones(M.shape[0]))


def ad_steady_age(op):
    lu = LU(op["K"])
    a = lu(op["src"])
    lu.free()
    return a


def ad_transient(op, t_end, stages, cin, outputs, snaps=()):
    """Variable-step BDF2.  stages: list of (dt, t_until).  cin(t) -> inlet concentration.  outputs: dict name->weights."""
    M, K, f = op["M"], op["K"], op["f_in"]
    n = M.shape[0]
    c_old, c = None, np.zeros(n)
    t, dt_prev = 0.0, None
    cache = {}
    ts, ys = [0.0], {k: [float(w @ c)] for k, w in outputs.items()}
    mass, inflow_int, outflow_int = [float(op["one"] @ c)], [0.0], [0.0]
    snap_out, si = {}, 0
    snaps = sorted(snaps)
    Q_in = f.sum()
    for dt, t_until in stages:
        while t < min(t_until, t_end) - 1e-9 * dt:
            if c_old is None:
                alpha, rhs = 1.0, M @ c
            else:
                w = dt / dt_prev
                alpha = (1 + 2 * w) / (1 + w)
                rhs = M @ ((1 + w) * c - w * w / (1 + w) * c_old)
            key = (round(alpha, 12), dt)
            if key not in cache:
                for v in cache.values():
                    v.free()
                cache = {key: LU(alpha * M + dt * K)}
            tn = t + dt
            cn = cache[key](rhs + dt * cin(tn) * f)
            inflow_int.append(inflow_int[-1] + 0.5 * dt * (cin(tn) + cin(t)) * Q_in)
            outflow_int.append(outflow_int[-1] + 0.5 * dt * (op["w_out"] @ (cn + c)))
            c_old, c, t, dt_prev = c, cn, tn, dt
            ts.append(t)
            for k, w in outputs.items():
                ys[k].append(float(w @ c))
            mass.append(float(op["one"] @ c))
            while si < len(snaps) and t >= snaps[si] - 1e-9:
                snap_out[snaps[si]] = c.copy()
                si += 1
    for v in cache.values():
        v.free()
    bal = np.array(mass) - (np.array(inflow_int) - np.array(outflow_int))
    return np.array(ts), {k: np.array(v) for k, v in ys.items()}, snap_out, dict(balance_err=float(np.abs(bal).max() / max(inflow_int[-1], 1e-300)))
