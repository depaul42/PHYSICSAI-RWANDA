# PhysicsAI Rwanda

Interactive physics simulations, symbolic calculus (`SymPy`), and AI-guided conceptual challenges built for students and STEM Olympiad learners.

**Live App:** [Open PhysicsAI Rwanda on Streamlit](https://physicsai-rwanda-lf8s75ykhh2ompxlwmu8yu.streamlit.app)  
**Feedback Form:** [Share Feedback or Report a Bug](https://forms.gle/gSorPAcufUjunbSU6)  
**Pilot Responses:** [View Read-Only Feedback Sheet](https://docs.google.com/spreadsheets/d/1C1ua_V-gQsEC7dkYpk5KyGEzO1_jHdCTFu1ih6UMFyA/edit?usp=sharing)

---

## Why I Built This
Physics courses often emphasize memorizing formulas and plugging in numbers over building physical intuition. **PhysicsAI Rwanda** pairs interactive visualizations with conceptual reasoning checks so students can explore limiting cases, graph behavior, and underlying derivations firsthand.

## Features & Modules
- **Projectile Motion & Symbolic Calculus:** Compares ideal vacuum trajectories with quadratic air drag (`RK4` numerical integration) and computes position, velocity, and acceleration equations symbolically via `SymPy`, including a custom function differentiator.
- **Waves & Oscillations:** Models damped harmonic oscillators and wave superposition/beats with adjustable amplitude, frequency, phase, and damping ratio.
- **Radioactive Decay & Half-Life:** Simulates exponential decay $N(t) = N_0 e^{-\lambda t}$, decay constant $\lambda = \ln(2)/T_{1/2}$, and sample activity $A(t) = \lambda N(t)$.
- **Physics Challenges:** Combines a curated problem bank (`data/problems.json`) with an on-demand **AI Concept Challenge** generator that randomizes topics and reasoning angles (limiting cases, graph shifts, qualitative comparisons, and misconceptions) rather than repeating routine calculations.
- **AI Physics Tutor:** Conversational Q&A interface for step-by-step derivations and conceptual breakdowns.

## Architecture
```text
PHYSICSAI-RWANDA/
├── app.py                 # Streamlit UI and module routing
├── ai_tutor/              # LLM tutor and conceptual question interface
├── physics_engine/        # Modular simulation & SymPy calculation backends
│   └── nuclear_decay.py   # Exponential decay, activity, and plotting logic
├── data/
│   └── problems.json      # Static physics challenge bank
├── tests/                 # Unit tests for physics simulations
├── .env.example           # Required environment variable template
└── requirements.txt       # Python dependencies
