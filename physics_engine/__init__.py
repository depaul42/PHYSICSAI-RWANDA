from .kinematics import ProjectileResult, simulate_ideal_projectile, simulate_drag_projectile
from .waves import WaveResult, simulate_damped_oscillator, simulate_wave_superposition
from .symbolic_solver import derive_projectile_equations, solve_symbolic_derivative
from .modern_thermodynamics import (
    COMPTON_WAVELENGTH,
    C_LIGHT,
    E_CHARGE,
    H_PLANCK,
    K_BOLTZMANN,
    SIGMA_SB,
    WIEN_B,
    ComptonResult,
    PhotoelectricResult,
    RelativisticResult,
    compton_shift,
    first_law_thermo,
    photoelectric_metrics,
    relativistic_factors,
    stefan_boltzmann_power,
    wien_peak_wavelength,
)

__all__ = [
    "ProjectileResult",
    "simulate_ideal_projectile",
    "simulate_drag_projectile",
    "WaveResult",
    "simulate_damped_oscillator",
    "simulate_wave_superposition",
    "derive_projectile_equations",
    "solve_symbolic_derivative",
]
