import numpy as np
from physics_engine import (
    derive_projectile_equations,
    simulate_damped_oscillator,
    simulate_drag_projectile,
    simulate_ideal_projectile,
    simulate_wave_superposition,
)


def test_ideal_range_at_45_degrees():
    v0 = 25.0
    g = 9.81
    res = simulate_ideal_projectile(v0=v0, angle_deg=45.0, y0=0.0, g=g)
    expected_range = (v0**2) / g
    assert np.isclose(res.range_dist, expected_range, rtol=1e-3)


def test_drag_reduces_range_compared_to_vacuum():
    ideal = simulate_ideal_projectile(v0=40.0, angle_deg=45.0, y0=0.0)
    drag = simulate_drag_projectile(v0=40.0, angle_deg=45.0, y0=0.0)
    assert drag.range_dist < ideal.range_dist
    assert drag.max_height < ideal.max_height


def test_damped_oscillator_decays():
    res = simulate_damped_oscillator(amplitude=2.0, omega0=5.0, damping_ratio=0.2, duration=10.0)
    assert np.max(np.abs(res.y_sum[:50])) > np.max(np.abs(res.y_sum[-50:]))


def test_wave_superposition_length():
    res = simulate_wave_superposition(amp1=1.0, freq1=2.0, amp2=1.0, freq2=2.5, duration=3.0, num_points=300)
    assert len(res.y_sum) == 300


def test_symbolic_derivation_returns_latex():
    eqs = derive_projectile_equations(v0_val=20.0, angle_deg=30.0)
    assert "x_latex" in eqs and len(eqs["x_latex"]) > 0
    assert "vy_latex" in eqs and len(eqs["vy_latex"]) > 0
