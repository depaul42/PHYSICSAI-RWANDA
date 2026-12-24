from dataclasses import dataclass
import math

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZMANN = 1.380649e-23
SIGMA_SB = 5.670374419e-8
WIEN_B = 2.897771955e-3
M_ELECTRON_KG = 9.1093837015e-31
E_CHARGE = 1.602176634e-19
COMPTON_WAVELENGTH = H_PLANCK / (M_ELECTRON_KG * C_LIGHT)


@dataclass(frozen=True)
class PhotoelectricResult:
    photon_energy_ev: float
    threshold_freq_hz: float
    k_max_ev: float
    stopping_potential_v: float
    emission: bool


@dataclass(frozen=True)
class ComptonResult:
    delta_lambda_m: float
    scattered_lambda_m: float
    recoil_energy_ev: float


@dataclass(frozen=True)
class RelativisticResult:
    gamma: float
    time_dilation_factor: float
    length_ratio: float
    velocity_m_s: float


def photoelectric_metrics(freq_hz: float, work_function_ev: float) -> PhotoelectricResult:
    if freq_hz < 0 or work_function_ev < 0:
        raise ValueError("Frequency and work function must be non-negative.")
    photon_energy_ev = (H_PLANCK * freq_hz) / E_CHARGE
    threshold_freq_hz = (work_function_ev * E_CHARGE) / H_PLANCK
    k_max_ev = max(0.0, photon_energy_ev - work_function_ev)
    return PhotoelectricResult(
        photon_energy_ev=photon_energy_ev,
        threshold_freq_hz=threshold_freq_hz,
        k_max_ev=k_max_ev,
        stopping_potential_v=k_max_ev,
        emission=photon_energy_ev > work_function_ev,
    )


def compton_shift(wavelength_m: float, theta_deg: float) -> ComptonResult:
    if wavelength_m <= 0:
        raise ValueError("Incident wavelength must be positive.")
    theta_rad = math.radians(theta_deg)
    delta_lambda = COMPTON_WAVELENGTH * (1.0 - math.cos(theta_rad))
    scattered_lambda = wavelength_m + delta_lambda
    e_in = (H_PLANCK * C_LIGHT) / (wavelength_m * E_CHARGE)
    e_out = (H_PLANCK * C_LIGHT) / (scattered_lambda * E_CHARGE)
    return ComptonResult(
        delta_lambda_m=delta_lambda,
        scattered_lambda_m=scattered_lambda,
        recoil_energy_ev=max(0.0, e_in - e_out),
    )


def relativistic_factors(beta: float) -> RelativisticResult:
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta = v/c must satisfy 0 <= beta < 1.")
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    return RelativisticResult(
        gamma=gamma,
        time_dilation_factor=gamma,
        length_ratio=1.0 / gamma,
        velocity_m_s=beta * C_LIGHT,
    )


def first_law_thermo(heat_j: float, work_j: float) -> float:
    return heat_j - work_j


def wien_peak_wavelength(temp_k: float) -> float:
    if temp_k <= 0:
        raise ValueError("Temperature must be positive (Kelvin).")
    return WIEN_B / temp_k


def stefan_boltzmann_power(temp_k: float, area_m2: float, emissivity: float = 1.0) -> float:
    if temp_k <= 0 or area_m2 < 0 or not (0.0 <= emissivity <= 1.0):
        raise ValueError("Invalid parameters for Stefan-Boltzmann law.")
    return emissivity * SIGMA_SB * area_m2 * (temp_k**4)
