from functools import lru_cache

import numpy as np

from config import PIXEL

RASTER_H = 0.0025          # planform raster cell [mm]; the design sweep coarsens it


def resolved(p):
    """Fold the MC tolerance offsets into the nominal geometry."""
    if p.dch == 0.0 and p.dres == 0.0:
        return p
    if p.is_v2:
        return p.with_(w_g=p.w_g + 2 * p.dch, w_t=p.w_t + 2 * p.dch, d_g=p.d_g + p.dch, via_r=p.via_r + p.dch,
                       via_exit_r=p.via_exit_r + p.dch if p.via_exit_h > 0 else p.via_exit_r,
                       h_res=p.h_res + p.dres, dch=0.0, dres=0.0)
    return p.with_(a=p.a + p.dch, h_res=p.h_res + p.dres, dch=0.0, dres=0.0)


def groove_angles(p):
    if p.is_v2:
        return np.arange(p.n_ch) * 360.0 / p.n_ch
    return (270.0 + np.arange(p.n_ch) * p.clamp / (p.n_ch - 1)) % 360.0


def skin_segment(a, delta):
    """Area and arc length of a circular skin bulge of height delta spanning the groove chord 2a."""
    if delta <= 0:
        return 0.0, 2 * a
    Rs = (a**2 + delta**2) / (2 * delta)
    area = Rs**2 * np.arccos((Rs - delta) / Rs) - (Rs - delta) * np.sqrt(2 * Rs * delta - delta**2)
    return area, 2 * Rs * np.arcsin(a / Rs)


# ----------------------------------------------------------------------------------------------- V2 planform
def v2_shapes(p, margin=0.0):
    """Shapes of one unit (unit axis on +x): ('rect', axis_deg, s0, s1, half_width),
    ('arc', r_centre, half_band, th0_deg, th1_deg) and the via footprint ('circle', x, y, radius); the first two
    (trunk, via) form the trunk group. margin inflates every shape (gland-pore straddle test)."""
    F = 360.0 / p.n_ch
    w, wt, m = p.w_g, p.w_t, margin
    via = ("circle", p.r_v, 0.0, p.via_r + m)
    if p.levels == 0:
        return [("rect", 0.0, p.r0 - m, p.r_out + m, wt / 2 + m), via]
    sh = [("rect", 0.0, p.r0 - m, p.r1, wt / 2 + m), via]
    ext1 = np.degrees(0.5 * (w / 2) / p.r1)
    sh.append(("arc", p.r1, w / 2 + m, -(F / 4 + ext1), F / 4 + ext1))
    l1 = [-F / 4, F / 4]
    r_end1 = p.r_out if p.levels == 1 else p.r2
    for a in l1:
        sh.append(("rect", a, p.r1, r_end1 + (m if p.levels == 1 else 0.0), w / 2 + m))
    if p.levels >= 2:
        ext2 = np.degrees(0.5 * (w / 2) / p.r2)
        for a in l1:
            sh.append(("arc", p.r2, w / 2 + m, a - (F / 8 + ext2), a + F / 8 + ext2))
            for b in (a - F / 8, a + F / 8):
                sh.append(("rect", b, p.r2, p.r_out + m, w / 2 + m))
    return sh


def _member(shapes, x, y, F):
    """True where (x, y) lies in the union of one unit's shapes, unit sectors repeated every F degrees."""
    r = np.hypot(x, y)
    th = np.degrees(np.arctan2(y, x))
    t0 = th - np.round(th / F) * F
    inside = np.zeros(x.shape, bool)
    for shift in (0.0, F, -F):
        tl = t0 + shift
        xl, yl = r * np.cos(np.radians(tl)), r * np.sin(np.radians(tl))
        for s in shapes:
            if s[0] == "rect":
                _, ang, s0, s1, hw = s
                ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                along = xl * ca + yl * sa
                lat = -xl * sa + yl * ca
                inside |= (along >= s0) & (along <= s1) & (np.abs(lat) <= hw)
            elif s[0] == "circle":
                _, cx, cy, rc = s
                inside |= (xl - cx) ** 2 + (yl - cy) ** 2 <= rc * rc
            else:
                _, rc, hb, a0, a1 = s
                inside |= (np.abs(r - rc) <= hb) & (tl >= a0) & (tl <= a1)
    return inside


def v2_member(p, x, y, margin=0.0):
    return _member(v2_shapes(p, margin), np.asarray(x, float), np.asarray(y, float), 360.0 / p.n_ch)


@lru_cache(maxsize=4096)
def _raster(n_ch, w_g, w_t, via_r, r_v, r0, r1, r2, r_out, levels, h):
    from config import Params
    p = Params(design="v2", n_ch=n_ch, w_g=w_g, w_t=w_t, via_r=via_r, r_v=r_v, r0=r0, r1=r1, r2=r2, r_out=r_out,
               levels=levels)
    F = 360.0 / n_ch
    half = np.radians(F / 2)
    shapes = v2_shapes(p)
    x0 = min(r0, r_v - via_r) * np.cos(half)
    xs = np.arange(x0 - 2 * h, r_out + 2 * h, h) + h / 2
    ymax = r_out * np.sin(half) + 2 * h
    ys = np.arange(-ymax, ymax, h) + h / 2
    area = area_trunk = 0.0
    trunk, rest = shapes[:2], shapes[2:]
    for i in range(0, len(xs), 150):
        X, Y = np.meshgrid(xs[i:i + 150], ys, indexing="ij")
        th = np.degrees(np.arctan2(Y, X))
        sec = (th >= -F / 2) & (th < F / 2)
        mem = _member(shapes, X, Y, F) & sec
        area += mem.sum() * h * h
        tr = _member(trunk, X, Y, F) & sec
        if rest:
            tr &= ~_member(rest, X, Y, F)
        area_trunk += tr.sum() * h * h
    return area, area_trunk


def v2_planform(p, h=None):
    """Union area of one unit's grooves and via footprint (raster, cell centres), split into the trunk group (trunk +
    via) and the branches. The design grid is the SL1 pixel: widths off it (MC wall offsets, sizes not in whole
    pixels) use a quadratic fit through rasters one pixel apart (all widths shifted together)."""
    h = RASTER_H if h is None else h
    wg0 = round(p.w_g / PIXEL) * PIXEL
    dw = p.w_g - wg0
    key = (p.r_v, p.r0, p.r1, p.r2, p.r_out, p.levels)
    if abs(dw) < 1e-9:
        A, At = _raster(p.n_ch, round(p.w_g, 6), round(p.w_t, 6), round(p.via_r, 6), *key, h)
    else:
        pts = [_raster(p.n_ch, round(wg0 + s, 6), round(p.w_t - dw + s, 6), round(p.via_r - (dw - s) / 2, 6), *key, 2 * h)
               for s in (-PIXEL, 0.0, PIXEL)]
        x = dw / PIXEL
        A, At = (y0 * x * (x - 1) / 2 + y1 * (1 - x * x) + y2 * x * (x + 1) / 2 for y0, y1, y2 in zip(*pts))
    return {"A_unit": A, "A_trunk": At, "A_branch": A - At, "L_trunk": At / p.w_t, "L_branch": (A - At) / p.w_g}


def v2_path_length(p):
    F = np.radians(360.0 / p.n_ch)
    if p.levels == 0:
        return p.r_out - p.r_v
    L = (p.r1 - p.r_v) + p.r1 * F / 4
    if p.levels == 1:
        return L + (p.r_out - p.r1)
    return L + (p.r2 - p.r1) + p.r2 * F / 8 + (p.r_out - p.r2)


def v2_walls(p):
    """Narrowest resin wall between neighbouring grooves on the skin face (at the split radii)."""
    F = np.radians(360.0 / p.n_ch)
    out = {"trunks at r0": p.r0 * F - p.w_t}
    if p.levels >= 1:
        out["level-1 grooves at r1"] = p.r1 * F / 2 - p.w_g
    if p.levels >= 2:
        out["level-2 grooves at r2"] = p.r2 * F / 4 - p.w_g
    return out


def derived_v2(p):
    g = {}
    pf = v2_planform(p)
    d, w, wt = p.d_g, p.w_g, p.w_t
    seg_b, Pskin_b = skin_segment(w / 2, p.skin_delta)
    seg_t, _ = skin_segment(wt / 2, p.skin_delta)
    g["P_skin"] = Pskin_b
    g["A_g"] = w * d - seg_b                      # branch section [mm2]
    g["A_g_trunk"] = wt * d - seg_t
    g["ell"] = d
    g["A_circ"] = np.pi * p.via_r**2
    g["r_c"] = p.via_r
    g["z_floor"] = p.t_dev if p.lid_chamber else p.t_dev - p.h_res
    g["L_inner"] = g["z_floor"] - d               # via, groove ceiling -> chamber floor
    g["V_inner"] = g["A_circ"] * g["L_inner"] + np.pi * max(p.via_exit_r**2 - p.via_r**2, 0.0) * p.via_exit_h
    g["A_open_groove"] = pf["A_unit"] * p.open_factor
    g["V_groove"] = pf["A_unit"] * d - seg_b * pf["L_branch"] - seg_t * pf["L_trunk"]
    g["L_groove"] = v2_path_length(p)
    g["L_open"] = g["L_groove"]
    g["A_eq"] = g["V_groove"] / g["L_groove"]
    g["r_out"] = p.r_out
    g["L_conn"], g["V_conn"], g["A_open_conn"] = 0.0, 0.0, 0.0
    g["V_res"] = np.pi * p.R_res**2 * p.h_res
    g["V_el"] = np.pi * p.R_el**2 * p.h_el
    g["V_ring_el"] = np.pi * (p.R_res**2 - p.R_el**2) * p.h_res
    g["V_channels"] = p.n_ch * (g["V_groove"] + g["V_inner"])
    g["V_dead"] = g["V_channels"] + g["V_ring_el"]
    g["V_total"] = g["V_channels"] + g["V_res"] + g["V_el"]
    g["V_vent"] = np.pi * p.vent_r**2 * p.vent_L + np.pi * max(p.vent_exit_r**2 - p.vent_r**2, 0.0) * p.vent_exit_h
    g["A_open"] = p.n_ch * g["A_open_groove"]
    g["A_contact"] = np.pi * (p.R_dev - p.fillet) ** 2
    g["A_resin_groove"] = pf["A_unit"] + 2 * d * (pf["L_branch"] + pf["L_trunk"])
    g["A_resin_inner"] = 2 * np.pi * p.via_r * g["L_inner"]
    g["A_resin_conn"] = 0.0
    g["A_res_floor"] = np.pi * (p.R_res**2 - p.R_el**2) - p.n_ch * g["A_circ"]
    g["A_res_wall"] = 2 * np.pi * p.R_res * p.h_res
    g["A_recess"] = np.pi * p.R_el**2 + 2 * np.pi * p.R_el * p.h_el
    g["A_lid"] = np.pi * p.R_res**2
    g["z_wall"] = g["z_floor"]                    # inlet height above skin (floor inlets)
    g["b_open"] = p.via_r
    g["pitch_tip"] = p.r0 * np.radians(360.0 / p.n_ch)
    g["pitch_out"] = p.r_out * np.radians(360.0 / p.n_ch) / (2 ** p.levels)
    g.update({"unit_" + k: v for k, v in pf.items()})
    return g


# ----------------------------------------------------------------------------------------------- V1 (unchanged)
def derived_v1(p):
    a, phi = p.a, np.radians(p.phi)
    g = {}
    seg, g["P_skin"] = skin_segment(a, p.skin_delta)
    g["A_half"] = np.pi * a**2 / 2 - seg
    g["A_g"] = g["A_half"]
    g["ell"] = a
    g["A_circ"] = np.pi * a**2
    g["r_c"] = a
    g["r_out"] = p.r_tip + a + p.L_str
    g["V_sup_fill"] = (np.pi * a**2 / 2 + 2 * a * (p.R_sup - p.r_tip - a)) * p.t_sup
    g["V_groove"] = g["A_half"] * p.L_str + np.pi * a**3 / 3 - g["V_sup_fill"]
    g["L_groove"] = g["V_groove"] / g["A_half"]
    g["L_open"] = g["r_out"] - p.R_sup
    g["A_eq"] = g["A_half"]
    g["s_wall"] = (p.r_tip + a * np.sin(phi) - p.R_res) / np.cos(phi)
    g["z_wall"] = a * np.cos(phi) + g["s_wall"] * np.sin(phi)
    g["b_open"] = a / np.cos(phi)
    g["L_inner"] = g["s_wall"]
    g["V_inner"] = g["A_circ"] * g["s_wall"]
    g["L_conn"] = p.R_conn * np.radians(p.conn_span)
    g["V_conn"] = g["A_half"] * g["L_conn"] - 2 * (4.0 / 3.0) * a**3
    g["V_res"] = np.pi * p.R_res**2 * p.h_res
    g["V_el"] = np.pi * p.R_el**2 * p.h_el
    g["V_ring_el"] = np.pi * (p.R_res**2 - p.R_el**2) * p.h_res
    g["V_channels"] = p.n_ch * (g["V_groove"] + g["V_inner"]) + g["V_conn"]
    g["V_dead"] = g["V_channels"] + g["V_ring_el"]
    g["V_total"] = g["V_channels"] + g["V_res"] + g["V_el"]
    g["V_vent"] = 0.0
    g["A_open_groove"] = 2 * a * (g["r_out"] - p.R_sup) * p.open_factor
    g["A_open_conn"] = (2 * a * g["L_conn"] - 4 * a**2) * p.open_factor
    g["A_open"] = p.n_ch * g["A_open_groove"] + g["A_open_conn"]
    g["A_contact"] = np.pi * (p.R_dev - p.fillet) ** 2
    g["A_resin_groove"] = np.pi * a * p.L_str + np.pi * a**2
    g["A_resin_inner"] = 2 * np.pi * a * g["s_wall"]
    g["A_resin_conn"] = np.pi * a * g["L_conn"]
    g["A_res_floor"] = np.pi * (p.R_res**2 - p.R_el**2)
    g["A_res_wall"] = 2 * np.pi * p.R_res * p.h_res - p.n_ch * np.pi * a * g["b_open"]
    g["A_recess"] = np.pi * p.R_el**2 + 2 * np.pi * p.R_el * p.h_el
    g["A_lid"] = np.pi * p.R_res**2
    g["pitch_tip"] = p.r_tip * np.radians(p.clamp / (p.n_ch - 1))
    g["pitch_out"] = g["r_out"] * np.radians(p.clamp / (p.n_ch - 1))
    return g


def derived(p):
    return derived_v2(p) if p.is_v2 else derived_v1(p)


def volume_table(p, cad=None):
    g = derived(p)
    cad = cad or {}
    n = p.n_ch
    if p.is_v2:
        rows = [
            ("grooves (rectangular, skin-open), per unit", n, g["V_groove"], cad.get("V_grooves", np.nan) / n,
             g["L_groove"], g["A_resin_groove"], g["A_open_groove"]),
            ("vias (vertical, into chamber floor)", n, g["V_inner"], cad.get("V_vias", np.nan) / n, g["L_inner"],
             g["A_resin_inner"], 0.0),
            (f"chamber (D{2 * p.R_res:g} x {p.h_res:g}{', in the lid' if p.lid_chamber else ''})", 1, g["V_res"],
             cad.get("V_chamber", np.nan), p.h_res, g["A_res_floor"] + g["A_res_wall"], 0.0),
            (f"electrode recess (D{2 * p.R_el:g} x {p.h_el:g}{', lid ceiling' if p.lid_chamber else ''})", 1, g["V_el"],
             cad.get("V_recess", np.nan), p.h_el, g["A_recess"], 0.0),
            (f"lid vent (D{2 * p.vent_r:g} x {p.vent_L:g}; outlet, after electrode)", 1, g["V_vent"],
             cad.get("V_vent", np.nan), p.vent_L, np.nan, 0.0),
        ]
    else:
        rows = [
            ("groove (half-round, skin-sealed)", n, g["V_groove"], cad.get("V_grooves_all", np.nan) / n
             - cad.get("V_support_fill", np.nan) / n, g["L_groove"], g["A_resin_groove"], g["A_open_groove"]),
            ("inner channel (circular, 35.5 deg)", n, g["V_inner"], cad.get("V_inner_all", np.nan) / n,
             g["L_inner"], g["A_resin_inner"], 0.0),
            ("outer connector (half-round arc)", 1, g["V_conn"], cad.get("V_connector", np.nan),
             g["L_conn"], g["A_resin_conn"], g["A_open_conn"]),
            ("reservoir (D7.5 x 0.525)", 1, g["V_res"], cad.get("V_reservoir", np.nan), p.h_res,
             g["A_res_floor"] + g["A_res_wall"], 0.0),
            ("electrode recess (D4.5 x 0.05)", 1, g["V_el"], cad.get("V_recess", np.nan), p.h_el,
             g["A_recess"], 0.0),
            ("electrode pipes (D1.05, x2; not in sweat path)", 2, p.V_pipe, cad.get("V_pipes", np.nan) / 2,
             np.nan, np.nan, 0.0),
        ]
    out = []
    for name, cnt, v, vc, L, A_r, A_s in rows:
        out.append({"element": name, "count": cnt, "V_unit_uL": v, "V_unit_CAD_uL": vc,
                    "V_total_uL": v * cnt, "length_mm": L, "A_resin_unit_mm2": A_r,
                    "A_skin_open_unit_mm2": A_s, "A_skin_open_total_mm2": A_s * cnt})
    return out, g


def strip_membership(p, x, y, margin=0.0):
    """Index of the skin-open strip containing each point (groove/unit k, n_ch = connector, -1 = covered)."""
    if p.is_v2:
        F = 360.0 / p.n_ch
        k = np.round(np.degrees(np.arctan2(y, x)) / F).astype(int) % p.n_ch
        return np.where(v2_member(p, x, y, margin), k, -1)
    g = derived(p)
    r = np.hypot(x, y)
    th = np.degrees(np.arctan2(y, x)) % 360.0
    out = np.full(x.shape, -1, dtype=int)
    half = p.a + margin
    for k, ang in enumerate(groove_angles(p)):
        ux, uy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        along = x * ux + y * uy
        lat = np.abs(-x * uy + y * ux)
        hit = (lat <= half) & (along >= p.R_sup) & (along <= g["r_out"])
        out[hit & (out < 0)] = k
    in_conn = (np.abs(r - p.R_conn) <= half) & (th >= 180.0) & (th <= 270.0)
    out[in_conn & (out < 0)] = p.n_ch
    return out


def region_of(p, x, y):
    """Coarse location label for covered skin: centre / field / gap-sector / rim."""
    g = derived(p)
    r = np.hypot(x, y)
    th = np.degrees(np.arctan2(y, x)) % 360.0
    lab = np.full(x.shape, "field", dtype=object)
    if p.is_v2:
        lab[r < p.r0] = "centre (under reservoir)"
        lab[r > p.r_out] = "rim (outside channel field)"
    else:
        lab[r < p.R_sup] = "centre (under reservoir)"
        lab[(r >= p.R_sup) & (r <= g["r_out"]) & (th > 180.0) & (th < 270.0)] = "gap sector (no grooves)"
        lab[r > g["r_out"]] = "rim (outside channel field)"
    lab[lab == "field"] = "between grooves"
    return lab
