import numpy as np

R_GAS, FARADAY = 8.314462618, 96485.33212


def slope_mV(T_C):
    return np.log(10) * R_GAS * (T_C + 273.15) / FARADAY * 1e3


def eps_water(T_C):
    return 87.740 - 0.40008 * T_C + 9.398e-4 * T_C**2 - 1.410e-6 * T_C**3       # Malmberg & Maryott (1956)


def rho_water(T_C):
    return 1000 * (1 - (T_C + 288.9414) / (508929.2 * (T_C + 68.12963)) * (T_C - 3.9863) ** 2)


def debye_A(T_C):
    return 1.82483e6 * np.sqrt(rho_water(T_C) / 1000) / (eps_water(T_C) * (T_C + 273.15)) ** 1.5


def log_gamma(I, T_C, model="davies", z=1):
    A, sI = debye_A(T_C), np.sqrt(I)
    if model == "dhll":
        return -A * z**2 * sI
    return -A * z**2 * (sI / (1 + sI) - 0.3 * I)


def ionic_strength(c_Na_mM, c_K_mM, other_mM=0.0):
    return (np.asarray(c_Na_mM) + c_K_mM + other_mM) / 1000.0


def potential(c_Na_mM, c_K_mM, T_C, logK, activity=True, E0=0.0):
    """Generic Na+-ISE (assumed): Nikolsky-Eisenman with Davies single-ion activities."""
    g = 10 ** log_gamma(ionic_strength(c_Na_mM, c_K_mM), T_C) if activity else 1.0
    return E0 + slope_mV(T_C) * np.log10(g * np.asarray(c_Na_mM) / 1000 + 10.0**logK * g * c_K_mM / 1000)


def apparent_slope(c_Na_mM, E):
    return np.polyfit(np.log10(c_Na_mM), E, 1)[0]


def read_back(E, c_K_mM, T_C, E0=0.0):
    """Na+ concentration reported by a Nernstian, activity-calibrated readout that ignores K+."""
    c = np.full(np.shape(E), 50.0)
    for _ in range(50):
        g = 10 ** log_gamma(ionic_strength(c, c_K_mM), T_C)
        c = 1000 * 10 ** ((E - E0) / slope_mV(T_C)) / g
    return c


def interference_error(c_Na_mM, c_K_mM, T_C, logK):
    E = potential(c_Na_mM, c_K_mM, T_C, logK)
    return read_back(E, c_K_mM, T_C) - np.asarray(c_Na_mM)


def resolution(sigma_E_mV, T_C, k=3.0):
    return 10 ** (k * sigma_E_mV / slope_mV(T_C)) - 1


def min_detectable_step(t, s, c0_mM, sigma_E_mV, T_C, k=3.0):
    """Smallest sustained step in gland [Na+] that has moved the reading by k*sigma after time t."""
    dc = c0_mM * resolution(sigma_E_mV, T_C, k)
    with np.errstate(divide="ignore"):
        return np.where(s > 0, dc / s, np.inf)
