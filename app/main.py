from __future__ import annotations

import os

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MODEL_OPTIONS_FALLBACK = ["rnn", "lstm", "gru"]


def get_health() -> dict:
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return {"status": "offline", "loaded_models": [], "model_count": 0, "device": "unknown"}


def request_prediction(text: str, model: str, max_words: int, temperature: float) -> dict:
    payload = {
        "text": text,
        "model": model,
        "max_words": max_words,
        "temperature": temperature,
    }
    response = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def apply_style() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
            html, body, [class*="css"]  {
                font-family: 'Space Grotesk', sans-serif;
            }
            .stApp {
                background: radial-gradient(circle at top right, #f7dfc8 0%, #f3f6ee 35%, #dbeaf5 100%);
            }
            .result-box {
                border: 1px solid rgba(22, 63, 88, 0.18);
                background: rgba(255, 255, 255, 0.7);
                border-radius: 14px;
                padding: 14px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Next Word Studio", page_icon="NN", layout="wide")
    apply_style()

    health = get_health()
    models = health.get("loaded_models", []) or MODEL_OPTIONS_FALLBACK

    st.title("Next Word Studio")
    st.caption("RNN, LSTM, and GRU generation served by FastAPI")

    col1, col2 = st.columns([2, 1])
    with col1:
        seed_text = st.text_area("Seed text", value="machine learning", height=120)
    with col2:
        model = st.selectbox("Model", models, index=0)
        max_words = st.slider("Max new words", min_value=1, max_value=20, value=5)
        temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=1.0, step=0.1)

    if st.button("Generate"):
        if not seed_text.strip():
            st.error("Please enter seed text.")
        else:
            with st.spinner("Generating text..."):
                try:
                    result = request_prediction(
                        text=seed_text,
                        model=model,
                        max_words=max_words,
                        temperature=temperature,
                    )
                except requests.HTTPError as exc:
                    st.error(f"API error: {exc.response.text}")
                except requests.RequestException as exc:
                    st.error(f"Could not connect to API at {API_BASE_URL}: {exc}")
                else:
                    st.markdown("<div class='result-box'>", unsafe_allow_html=True)
                    st.subheader("Generated Text")
                    st.write(result["generated_text"])
                    st.write("Next words:", result["next_words"])
                    st.caption(f"Inference: {result['inference_ms']} ms")
                    st.markdown("</div>", unsafe_allow_html=True)

    status_col1, status_col2, status_col3 = st.columns(3)
    status_col1.metric("API Status", health.get("status", "offline"))
    status_col2.metric("Loaded Models", str(health.get("model_count", 0)))
    status_col3.metric("Device", health.get("device", "unknown"))


if __name__ == "__main__":
    main()
