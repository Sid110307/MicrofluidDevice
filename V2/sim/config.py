from dataclasses import dataclass, fields, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SHEET = REPO / "Misc" / "Files" / "Data.tsv"
FCSTD = REPO / "CAD" / "MFD.FCStd"
V1_ORIG = V2 / "reference_v1" / "simulation" / "network" / "results"
V2_CAD_JSON = V2 / "cad" / "cad_report.json"
V2_FLUID_STEP = V2 / "export" / "MFD_V2_fluid_domain.step"

UL_MIN = 1e-9 / 60.0          # m^3/s per uL/min
NL_MIN = 1e-12 / 60.0         # m^3/s per nL/min

PIXEL = 120.96 / 2560         # mm, Original Prusa SL1 LCD pixel pitch (0.04725, square)
LAYER = 0.025                 # mm, layer height of the user's SL1 prints

DESIGNS = {"v1": "V1 (as built)", "v2_first": "V2, first version", "v2": "V2 for the SL1"}


def read_sheet(path=SHEET):
    vals = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        cols = line.split("\t")
        try:
            vals[cols[0].strip()] = float(cols[1])
        except (IndexError, ValueError):
            pass
    return vals


@dataclass(frozen=True)
class Params:
    design: str = "v1"
    # shared envelope / chamber / electrode [mm]
    R_dev: float = 15.0
    t_dev: float = 1.0
    fillet: float = 0.5
    R_res: float = 3.75           # reservoir (V1) / chamber (V2) radius
    h_res: float = 0.525          # reservoir (V1) / chamber (V2) depth
    R_el: float = 2.25
    h_el: float = 0.05
    # V1 channels
    a: float = 0.175              # groove / inner-channel / connector radius
    r_tip: float = 4.5            # inner tip of groove (hemispherical cap)
    L_str: float = 8.25           # straight half-cylinder length
    n_ch: int = 40                # V1: grooves; V2: units (trunk + via + branches)
    clamp: float = 270.0          # polar-pattern angle [deg]
    phi: float = 35.5             # inner-channel elevation [deg] (180 - 144.5)
    R_conn: float = 12.75         # connector centreline radius
    conn_span: float = 90.0
    R_sup: float = 4.85           # 'ChannelSupport' pad radius (closes groove floor)
    t_sup: float = 0.05 / 3
    r_pipe: float = 0.525
    V_pipe: float = 1.4909        # net CAD volume of one electrode pipe [mm^3]
    # V2 channels: branched rectangular skin-face grooves, vertical vias into the chamber floor (printed sizes)
    w_g: float = 0.35             # branch groove width
    w_t: float = 0.45             # trunk groove width
    d_g: float = 0.10             # groove depth
    r0: float = 2.0               # trunk inner end
    r1: float = 4.0               # first split (arc) radius
    r2: float = 6.5               # second split (arc) radius
    r_out: float = 14.0           # outer groove end
    levels: int = 2               # number of binary splits per unit
    r_v: float = 3.5              # via radius position
    via_r: float = 0.175          # via radius
    via_exit_r: float = 0.0       # widened via end at the chamber floor (radius, height); 0 = none
    via_exit_h: float = 0.0
    lid_chamber: bool = False     # True: chamber recessed in the lid, device top face = chamber floor
    # MC tolerances (offsets on the nominal geometry)
    dch: float = 0.0              # channel wall offset: V1 radius a+dch; V2 width+2dch, depth+dch, via r+dch
    dres: float = 0.0             # reservoir / chamber depth offset
    # lid vent (assumed for V1, in the V2 CAD); optional widened outer end
    vent_r: float = 0.25
    vent_L: float = 0.5
    vent_exit_r: float = 0.0
    vent_exit_h: float = 0.0
    # sweat at skin temperature
    T_C: float = 33.0
    mu: float = 0.75e-3
    gamma: float = 0.070
    rho: float = 994.7
    D: float = 1.33e-9
    theta_r: float = 60.0         # resin
    theta_s: float = 80.0         # skin
    theta_lid: float = 60.0       # sensor lid (unknown, = resin)
    # physiology / environment
    q_gland: float = 1.0          # nL/min per gland
    dens: float = 150.0           # glands per cm^2
    open_factor: float = 1.0      # pore-capture margin on skin-open area
    skin_delta: float = 0.0       # skin intrusion into groove [mm]
    P_s: float = 2.65e3           # gland stall pressure at skin surface [Pa]
    RH: float = 0.5
    E_evap: float = 0.0           # uL/min; None -> lid-vent diffusion estimate
    c_Na: float = 50.0            # mM
    c_K: float = 6.0              # mM
    logK_NaK: float = -2.5
    sigma_E: float = 0.2          # mV short-term potential noise

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def is_v2(self):
        return self.design != "v1"


def from_sheet(path=SHEET):
    s = read_sheet(path)
    return Params(
        design="v1",
        R_dev=s["Device Radius"],
        t_dev=s["Device Thickness"],
        fillet=s["Device Fillet Radius"],
        R_res=s["Fluid Cylinder Radius"],
        h_res=s["Fluid Cylinder Thickness"],
        R_el=s["Electrode Space Radius"],
        h_el=s["Electrode Space Thickness"],
        a=s["Channel Radius"],
        r_tip=s["Channel Offset from Origin"],
        L_str=s["Channel Length"],
        n_ch=int(s["Channel Count"]),
        clamp=s["Channel Polar Clamp"],
        phi=180.0 - s["Inner Channel Angle (X-axis)"],
        R_conn=s["Channel Offset from Origin"] + s["Channel Length"],
        R_sup=s["Channel Offset from Origin"] + s["Channel Diameter"],
        t_sup=s["Electrode Space Thickness"] / s["Scale Factor"],
        r_pipe=s["Electrode Radius"],
    )


def v2_first_params(**kw):
    """First V2 (before the SL1 rework); physics, physiology and environment identical to V1."""
    return from_sheet().with_(design="v2_first", n_ch=20, h_res=0.20, R_res=3.75, R_el=2.25, h_el=0.05).with_(**kw)


# SL1 V2 (cad/MFD_V2.FCStd, printed sizes): chamber in the lid, device printed flat with the skin face toward the vat
SL1_DESIGN = dict(n_ch=16, w_g=12 * PIXEL, w_t=12 * PIXEL, d_g=0.10, r0=2.0, r1=3.95, r2=7.85, r_out=14.0, levels=2,
                  r_v=3.1, via_r=5 * PIXEL, via_exit_r=9 * PIXEL, via_exit_h=6 * LAYER, lid_chamber=True,
                  h_res=0.20, vent_r=6 * PIXEL, vent_L=0.6, vent_exit_r=10 * PIXEL, vent_exit_h=6 * LAYER)


def v2_params(**kw):
    """V2 for the Original Prusa SL1 (printed sizes, i.e. after the CAD over-cure compensation)."""
    return v2_first_params(design="v2", **SL1_DESIGN).with_(**kw)


def preset(design):
    return {"v1": from_sheet, "v2_first": v2_first_params, "v2": v2_params}[design]()


PARAM_NAMES = [f.name for f in fields(Params)]
