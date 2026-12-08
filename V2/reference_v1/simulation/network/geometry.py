import numpy as np


def groove_angles(p):
    return (270.0 + np.arange(p.n_ch) * p.clamp / (p.n_ch - 1)) % 360.0


def skin_segment(a, delta):
    """Area and arc length of a circular skin bulge of height delta spanning the groove chord 2a."""
    if delta <= 0:
        return 0.0, 2 * a
    Rs = (a**2 + delta**2) / (2 * delta)
    area = Rs**2 * np.arccos((Rs - delta) / Rs) - (Rs - delta) * np.sqrt(2 * Rs * delta - delta**2)
    return area, 2 * Rs * np.arcsin(a / Rs)


def derived(p):
    a, phi = p.a, np.radians(p.phi)
    g = {}
    seg, g["P_skin"] = skin_segment(a, p.skin_delta)
    g["A_half"] = np.pi * a**2 / 2 - seg
    g["A_circ"] = np.pi * a**2
    g["r_out"] = p.r_tip + a + p.L_str
    g["V_sup_fill"] = (np.pi * a**2 / 2 + 2 * a * (p.R_sup - p.r_tip - a)) * p.t_sup
    g["V_groove"] = g["A_half"] * p.L_str + np.pi * a**3 / 3 - g["V_sup_fill"]
    g["L_groove"] = g["V_groove"] / g["A_half"]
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


def volume_table(p, cad=None):
    g = derived(p)
    cad = cad or {}
    n = p.n_ch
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
    """Index of the skin-open strip containing each point (groove k, n_ch = connector, -1 = covered)."""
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
    lab[r < p.R_sup] = "centre (under reservoir)"
    lab[(r >= p.R_sup) & (r <= g["r_out"]) & (th > 180.0) & (th < 270.0)] = "gap sector (no grooves)"
    lab[r > g["r_out"]] = "rim (outside channel field)"
    lab[lab == "field"] = "between grooves"
    return lab
