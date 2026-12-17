# PhysicsAI Rwanda

An interactive physics learning, symbolic mathematics, and AI tutoring web platform designed for secondary school students and Physics Olympiad learners.

## Features
1. **Projectile Motion Simulator**: Analytical vacuum trajectories vs. 4th-order Runge-Kutta (RK4) numerical integration with quadratic air resistance.
2. **Waves & Oscillations Simulator**: Damped harmonic motion (underdamped, critically damped, overdamped) and two-wave superposition with beat envelopes.
3. **Radioactive decay**:spontaneous, random transformation of an unstable atomic nucleus into a more stable configuration (often a different nuclide) by emitting radiation—such as alpha ($\alpha$) particles, beta ($\beta^-$ or $\beta^+$) particles, or gamma ($\gamma$) rays.
4. **Symbolic Calculus & Derivations (`SymPy`)**: Automatic symbolic differentiation for position, velocity, and acceleration plus a custom symbolic differentiator.
5. **Physics Challenges**: Curated REB-aligned and Olympiad-style multiple-choice problems with instant conceptual explanations and score tracking.
6. **AI Physics Tutor (`google-genai`)**: Context-aware Socratic physics tutor connected directly to live simulation parameters.

## Quickstart
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env

# Add your GEMINI_API_KEY inside .env

pytest
streamlit run app.py
```
## Live Demo
Launch **PhysicsAI Rwanda** in your browser: https://physicsai-rwanda-lf8s75ykhh2ompxlwmu8yu.streamlit.app
