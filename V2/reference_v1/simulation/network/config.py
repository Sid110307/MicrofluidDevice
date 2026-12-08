from dataclasses import dataclass, replace, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SHEET = REPO / "Misc" / "Files" / "Data.tsv"
FCSTD = REPO / "CAD" / "MFD.FCStd"

UL_MIN = 1e-9 / 60.0          # m^3/s per uL/min
NL_MIN = 1e-12 / 60.0         # m^3/s per nL/min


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
    # geometry [mm]; defaults = Data.tsv + features read from MFD.FCStd
    R_dev: float = 15.0
    t_dev: float = 1.0
    fillet: float = 0.5
    R_res: float = 3.75
    h_res: float = 0.525
    R_el: float = 2.25
    h_el: float = 0.05
    a: float = 0.175              # groove / inner-channel / connector radius
    r_tip: float = 4.5            # inner tip of groove (hemispherical cap)
    L_str: float = 8.25           # straight half-cylinder length
    n_ch: int = 40
    clamp: float = 270.0          # polar-pattern angle [deg]
    phi: float = 35.5             # inner-channel elevation [deg] (180 - 144.5)
    R_conn: float = 12.75         # connector centreline radius
    conn_span: float = 90.0
    R_sup: float = 4.85           # 'ChannelSupport' pad radius (closes groove floor)
    t_sup: float = 0.05 / 3
    r_pipe: float = 0.525
    V_pipe: float = 1.4909        # net CAD volume of one electrode pipe [mm^3]
    vent_r: float = 0.25          # assumed lid vent radius
    vent_L: float = 0.5           # assumed lid vent length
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


def from_sheet(path=SHEET):
    s = read_sheet(path)
    return Params(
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


PARAM_NAMES = [f.name for f in fields(Params)]
