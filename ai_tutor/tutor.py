import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def _get_api_key() -> str | None:
    """Checks environment/.env first, then Streamlit secrets if available."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key.strip()

    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass

    return None


def ask_physics_tutor(student_question: str, simulation_context: str = "") -> str:
    """Sends a student question to Gemini using the google-genai SDK."""
    api_key = _get_api_key()
    if not api_key:
        return (
            "No `GEMINI_API_KEY` found. Add `GEMINI_API_KEY=your_key` to `.env` "
            "or `.streamlit/secrets.toml` and restart Streamlit."
        )

    client = genai.Client(api_key=api_key)
    model_name = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

    system_instruction = (
        "You are PhysicsAI Rwanda, a clear, encouraging physics tutor for Rwandan secondary "
        "school students and Physics Olympiad learners. Build intuition from first principles, "
        "connect equations to physical behavior, use clean LaTeX math, and ask brief guiding "
        "questions when helpful rather than dumping only a final answer."
    )

    prompt = (
        f"Current Simulation Context:\n{simulation_context}\n\n"
        f"Student Question:\n{student_question}"
        if simulation_context
        else student_question
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.4,
        ),
    )
    return response.text or "No response returned by the model."
