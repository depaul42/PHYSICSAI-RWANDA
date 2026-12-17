import numpy as np
import matplotlib.pyplot as plt


def simulate_decay(n0: float, half_life: float, t_max: float, num_points: int = 400):
    """Return time array, remaining nuclei N(t), and activity A(t) = lambda * N(t)."""
    decay_constant = np.log(2.0) / half_life
    t = np.linspace(0.0, t_max, num_points)
    n_t = n0 * np.exp(-decay_constant * t)
    activity_t = decay_constant * n_t
    return t, n_t, activity_t, decay_constant


def plot_decay(t, n_t, activity_t, half_life: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    ax1.plot(t, n_t, label="N(t) = N₀ e^(-λt)")
    ax1.axhline(n_t[0] * 0.5, linestyle="--", alpha=0.6, label="0.5 N₀")
    ax1.axvline(half_life, linestyle=":", alpha=0.7, label=f"T₁/₂ = {half_life:g}")
    ax1.set_title("Remaining Nuclei vs. Time")
    ax1.set_xlabel("Time t")
    ax1.set_ylabel("Nuclei N(t)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, activity_t, label="Activity A(t) = λN(t)")
    ax2.set_title("Activity vs. Time")
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Activity A(t) (decays / unit time)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
