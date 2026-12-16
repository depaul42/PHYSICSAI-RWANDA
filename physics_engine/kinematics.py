from dataclasses import dataclass
import numpy as np


@dataclass
class ProjectileResult:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    max_height: float
    range_dist: float
    flight_time: float


def simulate_ideal_projectile(
    v0: float,
    angle_deg: float,
    y0: float = 0.0,
    g: float = 9.81,
    num_points: int = 300,
) -> ProjectileResult:
    """Analytical solution for projectile motion in a vacuum."""
    theta = np.radians(angle_deg)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)

    discriminant = max(0.0, vy0**2 + 2.0 * g * y0)
    t_flight = (vy0 + np.sqrt(discriminant)) / g
    t_flight = max(t_flight, 1e-4)

    t = np.linspace(0.0, t_flight, num_points)
    x = vx0 * t
    y = np.maximum(0.0, y0 + vy0 * t - 0.5 * g * t**2)
    vx = np.full_like(t, vx0)
    vy = vy0 - g * t

    t_peak = max(0.0, vy0 / g)
    max_height = y0 + vy0 * t_peak - 0.5 * g * t_peak**2 if t_peak <= t_flight else max(y0, float(np.max(y)))
    range_dist = float(x[-1])

    return ProjectileResult(
        t=t,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        max_height=float(max_height),
        range_dist=range_dist,
        flight_time=float(t_flight),
    )


def simulate_drag_projectile(
    v0: float,
    angle_deg: float,
    y0: float = 0.0,
    g: float = 9.81,
    mass: float = 0.145,
    drag_coeff: float = 0.47,
    radius: float = 0.037,
    rho: float = 1.225,
    dt: float = 0.005,
    max_steps: int = 20000,
) -> ProjectileResult:
    """4th-order Runge-Kutta (RK4) solver for quadratic air resistance."""
    theta = np.radians(angle_deg)
    area = np.pi * radius**2
    k = 0.5 * rho * drag_coeff * area / max(mass, 1e-6)

    def derivatives(state: np.ndarray) -> np.ndarray:
        _, _, vx, vy = state
        speed = np.hypot(vx, vy)
        ax = -k * speed * vx
        ay = -g - k * speed * vy
        return np.array([vx, vy, ax, ay], dtype=float)

    state = np.array([0.0, y0, v0 * np.cos(theta), v0 * np.sin(theta)], dtype=float)
    t_list = [0.0]
    x_list = [state[0]]
    y_list = [state[1]]
    vx_list = [state[2]]
    vy_list = [state[3]]
    t = 0.0

    for _ in range(max_steps):
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)
        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt

        if next_state[1] < 0.0 and state[1] >= 0.0:
            denom = state[1] - next_state[1]
            frac = (state[1] / denom) if denom > 0 else 0.0
            state = state + frac * (next_state - state)
            t_impact = t - dt + frac * dt
            t_list.append(t_impact)
            x_list.append(state[0])
            y_list.append(0.0)
            vx_list.append(state[2])
            vy_list.append(state[3])
            break

        state = next_state
        t_list.append(t)
        x_list.append(state[0])
        y_list.append(state[1])
        vx_list.append(state[2])
        vy_list.append(state[3])

    x_arr = np.array(x_list)
    y_arr = np.maximum(0.0, np.array(y_list))
    return ProjectileResult(
        t=np.array(t_list),
        x=x_arr,
        y=y_arr,
        vx=np.array(vx_list),
        vy=np.array(vy_list),
        max_height=float(np.max(y_arr)),
        range_dist=float(x_arr[-1]),
        flight_time=float(t_list[-1]),
    )
