from dataclasses import dataclass
import numpy as np


@dataclass
class WaveResult:
    t: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    y_sum: np.ndarray
    envelope_pos: np.ndarray
    envelope_neg: np.ndarray


def simulate_damped_oscillator(
    amplitude: float = 1.0,
    omega0: float = 4.0,
    damping_ratio: float = 0.1,
    phase_deg: float = 0.0,
    duration: float = 10.0,
    num_points: int = 500,
) -> WaveResult:
    """Simulates a damped harmonic oscillator: y'' + 2*zeta*omega0*y' + omega0^2*y = 0."""
    t = np.linspace(0.0, duration, num_points)
    phi = np.radians(phase_deg)
    zeta = max(0.0, damping_ratio)

    if zeta < 1.0:
        omega_d = omega0 * np.sqrt(1.0 - zeta**2)
        env = amplitude * np.exp(-zeta * omega0 * t)
        y = env * np.cos(omega_d * t + phi)
    elif np.isclose(zeta, 1.0):
        env = amplitude * np.exp(-omega0 * t)
        y = env * (1.0 + omega0 * t) * np.cos(phi)
    else:
        s1 = -omega0 * (zeta + np.sqrt(zeta**2 - 1.0))
        s2 = -omega0 * (zeta - np.sqrt(zeta**2 - 1.0))
        c1 = amplitude * 0.5
        c2 = amplitude * 0.5
        y = c1 * np.exp(s1 * t) + c2 * np.exp(s2 * t)
        env = np.maximum(np.abs(c1 * np.exp(s1 * t)), np.abs(c2 * np.exp(s2 * t)))

    zeros = np.zeros_like(t)
    return WaveResult(
        t=t,
        y1=y,
        y2=zeros,
        y_sum=y,
        envelope_pos=env,
        envelope_neg=-env,
    )


def simulate_wave_superposition(
    amp1: float = 1.0,
    freq1: float = 2.0,
    phase1_deg: float = 0.0,
    amp2: float = 1.0,
    freq2: float = 2.2,
    phase2_deg: float = 0.0,
    duration: float = 5.0,
    num_points: int = 1000,
) -> WaveResult:
    """Simulates superposition and beat phenomena of two sinusoidal waves."""
    t = np.linspace(0.0, duration, num_points)
    w1 = 2.0 * np.pi * freq1
    w2 = 2.0 * np.pi * freq2
    p1 = np.radians(phase1_deg)
    p2 = np.radians(phase2_deg)

    y1 = amp1 * np.sin(w1 * t + p1)
    y2 = amp2 * np.sin(w2 * t + p2)
    y_sum = y1 + y2

    if np.isclose(amp1, amp2):
        beat_freq = abs(freq1 - freq2)
        env = np.abs(2.0 * amp1 * np.cos(np.pi * beat_freq * t + 0.5 * (p1 - p2)))
    else:
        env = np.full_like(t, amp1 + amp2)

    return WaveResult(
        t=t,
        y1=y1,
        y2=y2,
        y_sum=y_sum,
        envelope_pos=env,
        envelope_neg=-env,
    )
