import json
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


st.title("PhysicsAI Rwanda")
st.caption("Interactive Simulations, Symbolic Mathematics & AI-Guided Physics Learning")

mode = st.sidebar.radio(
    "Select Module",
    [
        "Projectile Motion",
        "Waves & Oscillations",
        "Physics Challenges",
        "Radioactive Decay",
        "AI Physics Tutor",
    ],
)
st.sidebar.divider()
st.sidebar.markdown(
    "[Share Feedback or Report a Bug](https://forms.gle/pYuDrvntKx4FWXoV8)"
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

        plt.tight_layout()
        st.pyplot(fig)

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
            st.pyplot(fig)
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
            st.pyplot(fig)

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
        st.pyplot(fig)

elif mode == "AI Physics Tutor":
    st.subheader("AI Physics Tutor")
    st.write("Ask conceptual questions, request step-by-step problem breakdowns, or explore Olympiad reasoning.")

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
