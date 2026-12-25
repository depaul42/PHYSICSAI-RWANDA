import json
import math
from pathlib import Path
import random

from dotenv import load_dotenv
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from ai_tutor import ask_physics_tutor
from physics_engine import (
    derive_projectile_equations,
    simulate_damped_oscillator,
    simulate_drag_projectile,
    simulate_ideal_projectile,
    simulate_wave_superposition,
    solve_symbolic_derivative,
)
from physics_engine.nuclear_decay import plot_decay, simulate_decay

load_dotenv()

# SI constants (single source of truth for fallback/plotting)
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZMANN = 1.380649e-23
SIGMA_SB = 5.670374419e-8
WIEN_B = 2.897771955e-3
M_ELECTRON_KG = 9.1093837015e-31
E_CHARGE = 1.602176634e-19
COMPTON_WAVELENGTH = H_PLANCK / (M_ELECTRON_KG * C_LIGHT)

try:
    from physics_engine.modern_thermodynamics import (
        compton_shift,
        first_law_thermo,
        photoelectric_metrics,
        relativistic_factors,
        stefan_boltzmann_power,
        wien_peak_wavelength,
    )
except ImportError:
    def photoelectric_metrics(freq_hz: float, work_function_ev: float) -> dict:
        photon_energy_ev = (H_PLANCK * freq_hz) / E_CHARGE
        threshold_freq_hz = (work_function_ev * E_CHARGE) / H_PLANCK
        k_max_ev = max(0.0, photon_energy_ev - work_function_ev)
        return {
            "photon_energy_ev": photon_energy_ev,
            "threshold_freq_hz": threshold_freq_hz,
            "k_max_ev": k_max_ev,
            "stopping_potential_v": k_max_ev,
            "emission": photon_energy_ev > work_function_ev,
        }

    def compton_shift(wavelength_m: float, theta_deg: float) -> dict:
        theta_rad = math.radians(theta_deg)
        delta_lambda = COMPTON_WAVELENGTH * (1.0 - math.cos(theta_rad))
        scattered_lambda = wavelength_m + delta_lambda
        e_in = (H_PLANCK * C_LIGHT) / (wavelength_m * E_CHARGE)
        e_out = (H_PLANCK * C_LIGHT) / (scattered_lambda * E_CHARGE)
        return {
            "delta_lambda_m": delta_lambda,
            "scattered_lambda_m": scattered_lambda,
            "recoil_energy_ev": max(0.0, e_in - e_out),
        }

    def relativistic_factors(beta: float) -> dict:
        beta = min(max(beta, 0.0), 0.999)
        gamma = 1.0 / math.sqrt(1.0 - beta**2)
        return {
            "gamma": gamma,
            "time_dilation_factor": gamma,
            "length_ratio": 1.0 / gamma,
            "velocity_m_s": beta * C_LIGHT,
        }

    def first_law_thermo(heat_j: float, work_j: float) -> float:
        return heat_j - work_j

    def wien_peak_wavelength(temp_k: float) -> float:
        return WIEN_B / max(temp_k, 1e-6)

    def stefan_boltzmann_power(temp_k: float, area_m2: float, emissivity: float = 1.0) -> float:
        return emissivity * SIGMA_SB * area_m2 * (temp_k**4)


st.set_page_config(
    page_title="PhysicsAI Rwanda",
    page_icon="⚛️",
    layout="wide",
)

if "score" not in st.session_state:
    st.session_state.score = 0
if "attempted" not in st.session_state:
    st.session_state.attempted = set()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ai_challenge" not in st.session_state:
    st.session_state.ai_challenge = None


@st.cache_data
def load_problems() -> list[dict]:
    problems_path = Path(__file__).parent / "data" / "problems.json"
    with problems_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def show_figure(fig) -> None:
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


st.title("PhysicsAI Rwanda")
st.caption("Interactive Simulations, Symbolic Mathematics & AI-Guided Physics Learning")

mode = st.sidebar.radio(
    "Select Module",
    [
        "Projectile Motion",
        "Waves & Oscillations",
        "Physics Challenges",
        "Radioactive Decay",
        "Photoelectric Effect",
        "Compton Effect",
        "Relativity",
        "Thermodynamics & Blackbody",
        "AI Physics Tutor",
    ],
)
st.sidebar.divider()
st.sidebar.markdown(
    "[Share Feedback or Report a Bug](https://forms.gle/TV3R2sDT1jHREXwG6)"
)

if mode == "Projectile Motion":
    st.subheader("Projectile Motion Simulator & Symbolic Calculus")

    col_ctrl, col_viz = st.columns([1, 2.2])

    with col_ctrl:
        v0 = st.slider("Initial Velocity v₀ (m/s)", 5.0, 100.0, 30.0, 1.0)
        angle = st.slider("Launch Angle θ (degrees)", 5.0, 85.0, 45.0, 1.0)
        y0 = st.slider("Initial Height y₀ (m)", 0.0, 50.0, 0.0, 1.0)
        g = st.number_input(
            "Gravitational Acceleration g (m/s²)",
            min_value=1.0,
            max_value=25.0,
            value=9.81,
            step=0.01,
        )
        include_drag = st.checkbox("Include Air Drag (RK4)", value=True)
        mass = st.slider(
            "Projectile Mass (kg)",
            0.02,
            5.0,
            0.145,
            0.01,
            disabled=not include_drag,
        )

    ideal = simulate_ideal_projectile(v0, angle, y0, g)
    drag = simulate_drag_projectile(v0, angle, y0, g, mass=mass) if include_drag else None

    sim_context = (
        f"Module: Projectile Motion | v0={v0} m/s, angle={angle} deg, y0={y0} m, g={g} m/s^2, "
        f"air_drag={include_drag} (mass={mass} kg) | Ideal Range={ideal.range_dist:.2f} m, "
        f"Ideal Max Height={ideal.max_height:.2f} m, Ideal Flight Time={ideal.flight_time:.2f} s"
    )
    if drag:
        sim_context += f" | Drag Range={drag.range_dist:.2f} m, Drag Max Height={drag.max_height:.2f} m"

    with col_viz:
        m1, m2, m3 = st.columns(3)
        m1.metric("Max Height (Ideal)", f"{ideal.max_height:.2f} m")
        m2.metric("Horizontal Range (Ideal)", f"{ideal.range_dist:.2f} m")
        m3.metric("Flight Time (Ideal)", f"{ideal.flight_time:.2f} s")

        fig, (ax_traj, ax_vel) = plt.subplots(1, 2, figsize=(11, 4.2))

        ax_traj.plot(ideal.x, ideal.y, label="Ideal (Vacuum)", linewidth=2.2)
        if drag:
            ax_traj.plot(drag.x, drag.y, label="With Drag (RK4)", linewidth=2.2, linestyle="--")
        ax_traj.set_title("Trajectory y(x)")
        ax_traj.set_xlabel("Horizontal Distance x (m)")
        ax_traj.set_ylabel("Height y (m)")
        ax_traj.grid(True, alpha=0.3)
        ax_traj.legend()

        speed_ideal = np.hypot(ideal.vx, ideal.vy)
        ax_vel.plot(ideal.t, speed_ideal, label="|v(t)| Ideal", linewidth=2.0)
        if drag:
            speed_drag = np.hypot(drag.vx, drag.vy)
            ax_vel.plot(drag.t, speed_drag, label="|v(t)| With Drag", linewidth=2.0, linestyle="--")
        ax_vel.set_title("Speed vs. Time")
        ax_vel.set_xlabel("Time t (s)")
        ax_vel.set_ylabel("Speed |v| (m/s)")
        ax_vel.grid(True, alpha=0.3)
        ax_vel.legend()

        show_figure(fig)

    st.divider()
    st.markdown("### Symbolic Derivatives & Equations (`SymPy`)")
    eqs = derive_projectile_equations(v0, angle, y0, g)
    c_left, c_right = st.columns(2)
    with c_left:
        st.write("**Position Equations:**")
        st.latex(rf"x(t) = {eqs['x_latex']}")
        st.latex(rf"y(t) = {eqs['y_latex']}")
    with c_right:
        st.write("**Velocity & Acceleration (d/dt):**")
        st.latex(rf"v_x(t) = {eqs['vx_latex']}, \quad v_y(t) = {eqs['vy_latex']}")
        st.latex(rf"a_x(t) = {eqs['ax_latex']}, \quad a_y(t) = {eqs['ay_latex']}")

    with st.expander("Custom Symbolic Differentiator (Test your own function of t)"):
        custom_expr = st.text_input("Enter expression in t", value="5*t**3 - 2*sin(3*t)")
        if custom_expr.strip():
            try:
                derivs = solve_symbolic_derivative(custom_expr, "t")
                st.latex(rf"f(t) = {derivs['original_latex']}")
                st.latex(rf"f'(t) = {derivs['first_latex']}")
                st.latex(rf"f''(t) = {derivs['second_latex']}")
            except Exception as exc:
                st.error(f"Could not parse expression: {exc}")

    with st.expander("Ask AI Tutor About This Simulation"):
        q_sim = st.text_input("Ask why changing an angle or adding air drag behaves this way:")
        if st.button("Ask Tutor", key="btn_proj_tutor") and q_sim.strip():
            with st.spinner("Thinking through the physics..."):
                st.markdown(ask_physics_tutor(q_sim, sim_context))

elif mode == "Waves & Oscillations":
    st.subheader("Waves & Oscillations Simulator")
    wave_mode = st.selectbox(
        "Select Wave Phenomenon",
        ["Damped Harmonic Oscillator", "Wave Superposition & Beats"],
    )

    if wave_mode == "Damped Harmonic Oscillator":
        c1, c2 = st.columns([1, 2.2])
        with c1:
            amp = st.slider("Initial Amplitude A (m)", 0.1, 5.0, 1.5, 0.1)
            omega0 = st.slider("Natural Angular Frequency ω₀ (rad/s)", 0.5, 12.0, 4.0, 0.1)
            zeta = st.slider("Damping Ratio ζ (0 = undamped, 1 = critical)", 0.0, 2.0, 0.12, 0.02)
            phase = st.slider("Phase Shift φ (degrees)", 0.0, 360.0, 0.0, 5.0)

        res = simulate_damped_oscillator(amp, omega0, zeta, phase)
        with c2:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.plot(res.t, res.y_sum, label="Displacement y(t)", linewidth=2.0)
            ax.plot(res.t, res.envelope_pos, linestyle="--", alpha=0.75, label="Envelope")
            ax.plot(res.t, res.envelope_neg, linestyle="--", alpha=0.75)
            ax.set_title("Oscillator Displacement Over Time")
            ax.set_xlabel("Time t (s)")
            ax.set_ylabel("Displacement y (m)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            show_figure(fig)
    else:
        c1, c2 = st.columns([1, 2.2])
        with c1:
            a1 = st.slider("Amplitude A₁", 0.2, 3.0, 1.0, 0.1)
            f1 = st.slider("Frequency f₁ (Hz)", 0.5, 10.0, 3.0, 0.1)
            a2 = st.slider("Amplitude A₂", 0.2, 3.0, 1.0, 0.1)
            f2 = st.slider("Frequency f₂ (Hz)", 0.5, 10.0, 3.4, 0.1)

        res = simulate_wave_superposition(amp1=a1, freq1=f1, amp2=a2, freq2=f2)
        with c2:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.plot(res.t, res.y_sum, label="Superposition y₁ + y₂", linewidth=2.0)
            if np.isclose(a1, a2):
                ax.plot(res.t, res.envelope_pos, linestyle="--", alpha=0.8, label="Beat Envelope")
                ax.plot(res.t, res.envelope_neg, linestyle="--", alpha=0.8)
            ax.set_title("Wave Interference & Beat Pattern")
            ax.set_xlabel("Time t (s)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
            ax.legend()
            show_figure(fig)

elif mode == "Physics Challenges":
    st.subheader("Physics Challenges & Concept Checks")
    problems = load_problems()

    st.metric("Score", f"{st.session_state.score} / {len(problems)}")

    with st.container(border=True):
        st.markdown("### Dynamic AI Concept Challenge")
        st.caption(
            "Generate a fresh conceptual physics question on demand—focused on intuition, "
            "limiting cases, and physical reasoning rather than routine calculations."
        )

        topics = [
            "Projectile Motion with and without air drag",
            "Damped harmonic oscillations and resonance",
            "Wave superposition, interference, and beats",
            "Radioactive decay, half-life, and activity",
            "Photoelectric effect and threshold frequency",
            "Compton scattering and wavelength shift",
            "Special relativity, time dilation, and Lorentz factor",
            "First Law of Thermodynamics, Wien's Law, and Stefan-Boltzmann Law",
            "Symbolic calculus and rates of change in kinematics",
        ]
        angles = [
            "physical intuition and limiting cases (no calculations)",
            "how a graph shifts when a parameter changes",
            "comparing two physical scenarios qualitatively",
            "identifying why a common misconception is wrong",
        ]

        if st.button("Generate New Concept Question", key="btn_gen_concept"):
            chosen_topic = random.choice(topics)
            chosen_angle = random.choice(angles)
            gen_prompt = (
                f"Generate ONE original conceptual multiple-choice physics question on '{chosen_topic}' "
                f"for a Senior 6 MPC / Olympiad student focusing on {chosen_angle}. "
                f"Do NOT rely on numerical plug-and-chug calculations. "
                f"Present the question and options A–D first, and put the answer and concise conceptual "
                f"explanation inside a spoiler or clearly separated below so the student can think first."
            )
            with st.spinner("Generating a new concept question..."):
                st.session_state.ai_challenge = {
                    "topic": chosen_topic,
                    "content": ask_physics_tutor(gen_prompt),
                }

        if st.session_state.ai_challenge:
            st.markdown(f"**Topic:** {st.session_state.ai_challenge['topic']}")
            st.markdown(st.session_state.ai_challenge["content"])

    st.divider()

    for prob in problems:
        with st.container(border=True):
            st.markdown(f"**[{prob['topic']} · {prob['difficulty']}]** {prob['question']}")
            choice = st.radio(
                "Choose an answer:",
                prob["options"],
                key=f"radio_{prob['id']}",
                index=None,
            )
            if st.button("Check Answer", key=f"check_{prob['id']}"):
                if choice is None:
                    st.warning("Select an option first.")
                else:
                    selected_idx = prob["options"].index(choice)
                    is_correct = selected_idx == prob["answer_index"]
                    if prob["id"] not in st.session_state.attempted:
                        st.session_state.attempted.add(prob["id"])
                        if is_correct:
                            st.session_state.score += 1

                    if is_correct:
                        st.success("Correct!")
                    else:
                        correct_text = prob["options"][prob["answer_index"]]
                        st.error(f"Not quite. Correct answer: {correct_text}")
                    st.info(prob["explanation"])

elif mode == "Radioactive Decay":
    st.subheader("Radioactive Decay & Half-Life Simulator")
    st.caption("Explore exponential decay N(t), half-life T₁/₂, and sample activity A(t) = λN(t).")

    col_ctrl, col_viz = st.columns([1, 2.2])

    with col_ctrl:
        initial_nuclei = st.number_input(
            "Initial Nuclei N₀",
            min_value=100.0,
            max_value=1e12,
            value=1e6,
            step=1e5,
            format="%.2e",
        )
        half_life = st.slider(
            "Half-Life T₁/₂ (s)",
            min_value=1.0,
            max_value=120.0,
            value=20.0,
            step=1.0,
        )
        total_time = st.slider(
            "Observation Time t_max (s)",
            min_value=10.0,
            max_value=300.0,
            value=100.0,
            step=5.0,
        )

    time_grid, remaining_nuclei, sample_activity, decay_constant = simulate_decay(
        initial_nuclei,
        half_life,
        total_time,
    )

    with col_viz:
        m1, m2, m3 = st.columns(3)
        m1.metric("Decay Constant λ (s⁻¹)", f"{decay_constant:.4e}")
        m2.metric("Initial Activity A₀", f"{sample_activity[0]:.4e}")
        m3.metric("Final Nuclei N(t_max)", f"{remaining_nuclei[-1]:.4e}")

        fig = plot_decay(time_grid, remaining_nuclei, sample_activity, half_life)
        show_figure(fig)

elif mode == "Photoelectric Effect":
    st.subheader("Photoelectric Effect Simulator")
    st.caption("Explore photon energy E = hf, threshold frequency f₀, stopping potential V_s, and K_max.")

    c1, c2 = st.columns([1, 2.2])
    with c1:
        freq_thz = st.slider("Incident Frequency f (THz)", 100.0, 2000.0, 900.0, 10.0)
        work_fn_ev = st.slider("Work Function φ (eV)", 1.0, 6.0, 2.3, 0.1)

    metrics = photoelectric_metrics(freq_thz * 1e12, work_fn_ev)
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Photon Energy hf", f"{metrics['photon_energy_ev']:.2f} eV")
        m2.metric("Threshold f₀", f"{metrics['threshold_freq_hz'] / 1e12:.1f} THz")
        m3.metric(
            "K_max / Stopping V",
            f"{metrics['k_max_ev']:.2f} eV / {metrics['stopping_potential_v']:.2f} V",
        )

        if metrics["emission"]:
            st.success("Photoelectrons emitted (f > f₀).")
        else:
            st.warning("No emission (f ≤ f₀), regardless of intensity.")

        freqs_thz = np.linspace(100.0, 2000.0, 250)
        k_vals = np.maximum(0.0, (H_PLANCK * freqs_thz * 1e12) / E_CHARGE - work_fn_ev)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(freqs_thz, k_vals, label="K_max (eV)", linewidth=2.0)
        ax.axvline(metrics["threshold_freq_hz"] / 1e12, linestyle="--", color="gray", label="f₀")
        ax.set_xlabel("Frequency (THz)")
        ax.set_ylabel("Max Kinetic Energy (eV)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        show_figure(fig)

elif mode == "Compton Effect":
    st.subheader("Compton Scattering Simulator")
    st.caption("Explore Δλ = (h / m_e c)(1 - cos θ) and photon energy loss to recoil electrons.")

    c1, c2 = st.columns([1, 2.2])
    with c1:
        wl_pm = st.slider("Incident Wavelength λ (pm)", 0.5, 20.0, 2.0, 0.5)
        theta_deg = st.slider("Scattering Angle θ (degrees)", 0.0, 180.0, 90.0, 5.0)

    res = compton_shift(wl_pm * 1e-12, theta_deg)
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Δλ", f"{res['delta_lambda_m'] * 1e12:.3f} pm")
        m2.metric("Scattered λ'", f"{res['scattered_lambda_m'] * 1e12:.3f} pm")
        m3.metric("Electron Recoil", f"{res['recoil_energy_ev'] / 1e3:.2f} keV")

        angles = np.linspace(0.0, 180.0, 181)
        shifts_pm = (COMPTON_WAVELENGTH * (1.0 - np.cos(np.radians(angles)))) * 1e12
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(angles, shifts_pm, linewidth=2.0, label="Δλ(θ)")
        ax.scatter([theta_deg], [res["delta_lambda_m"] * 1e12], zorder=5, label="Selected θ")
        ax.set_xlabel("Scattering Angle θ (deg)")
        ax.set_ylabel("Wavelength Shift Δλ (pm)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        show_figure(fig)

elif mode == "Relativity":
    st.subheader("Special Relativity & Lorentz Factor")
    st.caption("Compare Lorentz factor γ = 1 / √(1 - β²) against the low-speed approximation.")

    c1, c2 = st.columns([1, 2.2])
    with c1:
        beta = st.slider("Speed Ratio β = v/c", 0.0, 0.99, 0.6, 0.01)

    factors = relativistic_factors(beta)
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Lorentz Factor γ", f"{factors['gamma']:.3f}")
        m2.metric("Time Dilation", f"{factors['time_dilation_factor']:.3f}×")
        m3.metric("Length Ratio L/L₀", f"{factors['length_ratio']:.3f}")

        betas = np.linspace(0.0, 0.99, 200)
        gammas = 1.0 / np.sqrt(1.0 - betas**2)
        approx_gammas = 1.0 + 0.5 * betas**2
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(betas, gammas, linewidth=2.0, label="Exact γ")
        ax.plot(betas, approx_gammas, "--", label="1 + 0.5β²")
        ax.set_xlabel("β = v/c")
        ax.set_ylabel("γ")
        ax.set_ylim(0.8, min(12.0, max(gammas) * 1.05))
        ax.grid(True, alpha=0.3)
        ax.legend()
        show_figure(fig)

elif mode == "Thermodynamics & Blackbody":
    st.subheader("Thermodynamics, Wien's Law & Stefan-Boltzmann Law")

    tab_first, tab_wien, tab_sb = st.tabs(
        ["First Law", "Wien's Displacement Law", "Stefan-Boltzmann Law"]
    )

    with tab_first:
        q_j = st.number_input("Heat Added Q (J)", value=500.0, step=50.0)
        w_j = st.number_input("Work Done by System W (J)", value=200.0, step=50.0)
        delta_u = first_law_thermo(q_j, w_j)
        st.metric("Internal Energy Change ΔU = Q - W", f"{delta_u:.2f} J")
        st.caption("Limiting cases: ΔU = 0 (isothermal), Q = 0 (adiabatic), W = 0 (isochoric).")

    with tab_wien:
        c1, c2 = st.columns([1, 2.2])
        with c1:
            temp_k = st.slider("Temperature T (K)", 300.0, 15000.0, 5778.0, 50.0)
            peak_m = wien_peak_wavelength(temp_k)
            st.metric("Peak Wavelength λ_max", f"{peak_m * 1e9:.1f} nm")
            st.caption(
                "Wien's law: λ_max · T = b (~2.898×10⁻³ m·K). "
                "Hotter bodies peak at shorter wavelengths."
            )

        with c2:
            wl_m = np.linspace(1e-7, 3e-6, 400)
            exponent = np.clip(
                (H_PLANCK * C_LIGHT) / (wl_m * K_BOLTZMANN * temp_k),
                0.0,
                700.0,
            )
            denom = np.expm1(exponent)
            radiance = np.where(
                denom > 0,
                (2.0 * H_PLANCK * C_LIGHT**2) / (wl_m**5 * denom),
                0.0,
            )
            max_rad = np.max(radiance)
            radiance_norm = radiance / max_rad if max_rad > 0 else radiance

            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.plot(wl_m * 1e9, radiance_norm, linewidth=2.0, label=f"T = {temp_k:.0f} K")
            ax.axvline(
                peak_m * 1e9,
                linestyle="--",
                color="gray",
                label=f"λ_max = {peak_m * 1e9:.0f} nm",
            )
            ax.set_xlabel("Wavelength λ (nm)")
            ax.set_ylabel("Normalized Spectral Radiance")
            ax.set_xlim(100, 3000)
            ax.grid(True, alpha=0.3)
            ax.legend()
            show_figure(fig)

    with tab_sb:
        c1, c2 = st.columns([1, 2.2])
        with c1:
            t_sb = st.slider("Temperature T (K)", 300.0, 10000.0, 3000.0, 100.0, key="sb_t")
            area = st.slider("Surface Area A (m²)", 0.1, 10.0, 1.0, 0.1)
            eps = st.slider("Emissivity ε", 0.05, 1.0, 1.0, 0.05)

            power_w = stefan_boltzmann_power(t_sb, area, eps)
            power_2t = stefan_boltzmann_power(2.0 * t_sb, area, eps)
            st.metric("Radiated Power P", f"{power_w:.3e} W")
            st.caption(f"Doubling T to {2 * t_sb:.0f} K yields P(2T) = {power_2t:.3e} W (16× increase).")

        with c2:
            t_grid = np.linspace(300.0, 10000.0, 250)
            p_grid = eps * SIGMA_SB * area * (t_grid**4)

            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.plot(t_grid, p_grid, linewidth=2.0, label="P(T) = εσAT⁴")
            ax.scatter([t_sb], [power_w], zorder=5, label="Current T")
            if 2.0 * t_sb <= 10000.0:
                ax.scatter([2.0 * t_sb], [power_2t], zorder=5, label="2T (16× power)")
            ax.set_xlabel("Temperature T (K)")
            ax.set_ylabel("Radiated Power P (W)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            show_figure(fig)

elif mode == "AI Physics Tutor":
    st.subheader("AI Physics Tutor")
    st.write(
        "Ask conceptual questions, request step-by-step problem breakdowns, "
        "or explore Olympiad reasoning."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a physics question...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Generating explanation..."):
                reply = ask_physics_tutor(user_prompt)
                st.markdown(reply)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
