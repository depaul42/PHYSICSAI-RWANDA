from .kinematics import ProjectileResult, simulate_ideal_projectile, simulate_drag_projectile
from .waves import WaveResult, simulate_damped_oscillator, simulate_wave_superposition
from .symbolic_solver import derive_projectile_equations, solve_symbolic_derivative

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
