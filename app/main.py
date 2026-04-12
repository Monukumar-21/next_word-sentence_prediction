from __future__ import annotations

import html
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
            @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&display=swap');

            :root {
                --ink: #12263a;
                --muted: #4b6478;
                --panel: rgba(255, 255, 255, 0.86);
                --seed: #0b4f6c;
                --new: #9a3412;
                --chip-bg: #f4efe5;
                --chip-border: #d8cdb8;
            }

            html, body, [class*="css"] {
                font-family: 'Sora', sans-serif;
                color: var(--ink);
            }

            .stApp {
                background:
                    radial-gradient(circle at 10% 15%, rgba(245, 207, 161, 0.45), transparent 38%),
                    radial-gradient(circle at 90% 8%, rgba(183, 214, 232, 0.52), transparent 35%),
                    linear-gradient(135deg, #f9f6f1 0%, #ecf3f7 100%);
            }

            .hero-card {
                background: var(--panel);
                border: 1px solid rgba(18, 38, 58, 0.12);
                border-radius: 18px;
                padding: 1rem 1.1rem;
                margin-bottom: 1rem;
                animation: rise-in 380ms ease-out;
            }

            .hero-title {
                margin: 0;
                font-size: 1.05rem;
                font-weight: 700;
                letter-spacing: 0.01em;
            }

            .hero-subtitle {
                margin: 0.45rem 0 0 0;
                color: var(--muted);
                font-size: 0.95rem;
                line-height: 1.4;
            }

            .result-card {
                background: rgba(255, 255, 255, 0.92);
                border: 1px solid rgba(18, 38, 58, 0.16);
                border-radius: 16px;
                padding: 1rem 1.1rem;
                margin-top: 0.6rem;
                animation: rise-in 420ms ease-out;
            }

            .result-title {
                font-size: 0.9rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #35536b;
                margin-bottom: 0.45rem;
                font-weight: 700;
            }

            .result-body {
                margin: 0;
                font-size: 1.1rem;
                line-height: 1.65;
                font-weight: 500;
                word-wrap: break-word;
            }

            .seed-text {
                color: var(--seed);
                font-weight: 700;
            }

            .new-text {
                color: var(--new);
                font-weight: 700;
            }

            .chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.45rem;
                margin-top: 0.9rem;
            }

            .word-chip {
                display: inline-block;
                background: var(--chip-bg);
                border: 1px solid var(--chip-border);
                border-radius: 999px;
                padding: 0.22rem 0.62rem;
                font-size: 0.85rem;
                font-weight: 600;
                color: #4c3d20;
            }

            .word-chip.empty {
                color: #6f7883;
                border-style: dashed;
            }

            @keyframes rise-in {
                from {
                    opacity: 0;
                    transform: translateY(8px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }

            @media (max-width: 900px) {
                .result-body {
                    font-size: 1rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict) -> None:
    seed_text = result.get("seed_text", "")
    generated_text = result.get("generated_text", "")
    next_words = result.get("next_words", [])

    if generated_text.startswith(seed_text):
        continuation = generated_text[len(seed_text) :].strip()
    else:
        continuation = generated_text

    chip_html = "".join(
        f"<span class='word-chip'>{html.escape(word)}</span>" for word in next_words
    )
    if not chip_html:
        chip_html = "<span class='word-chip empty'>No continuation generated</span>"

    continuation_text = html.escape(continuation) if continuation else "(No continuation generated)"
    seed_text_html = html.escape(seed_text)

    st.markdown(
        f"""
        <section class="result-card">
            <div class="result-title">Generated Output</div>
            <p class="result-body">
                <span class="seed-text">{seed_text_html}</span>
                <span class="new-text"> {continuation_text}</span>
            </p>
            <div class="chip-row">{chip_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    info_col1, info_col2, info_col3 = st.columns(3)
    info_col1.metric("Model", result.get("model", "unknown").upper())
    info_col2.metric("New Words", str(len(next_words)))
    info_col3.metric("Inference (ms)", f"{result.get('inference_ms', 0):.2f}")


def main() -> None:
    st.set_page_config(page_title="Next Word Studio", page_icon="NN", layout="wide")
    apply_style()

    health = get_health()
    models = health.get("loaded_models", []) or MODEL_OPTIONS_FALLBACK

    st.markdown(
        """
        <section class="hero-card">
            <p class="hero-title">Next Word Studio</p>
            <p class="hero-subtitle">
                Enter seed text, choose a model, and generate a continuation.
                Seed text and generated words are visually separated for easier reading.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    status_col1, status_col2, status_col3 = st.columns(3)
    status_col1.metric("API Status", str(health.get("status", "offline")).title())
    status_col2.metric("Loaded Models", str(health.get("model_count", 0)))
    status_col3.metric("Device", str(health.get("device", "unknown")).upper())
    st.caption(f"Backend: {API_BASE_URL}")

    if "result" not in st.session_state:
        st.session_state["result"] = None
    if "error" not in st.session_state:
        st.session_state["error"] = ""

    with st.form("generation_form"):
        seed_text = st.text_area(
            "Seed Text",
            value="machine learning",
            height=170,
            help="This is the starting context used to predict the next words.",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            model = st.selectbox("Model", models, index=0)
        with col2:
            max_words = st.slider("Max New Words", min_value=1, max_value=20, value=6)
        with col3:
            temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.9, step=0.1)

        submitted = st.form_submit_button("Generate Text")

    if submitted:
        if not seed_text.strip():
            st.session_state["error"] = "Please enter seed text before generating output."
            st.session_state["result"] = None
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
                    st.session_state["error"] = f"API error: {exc.response.text}"
                    st.session_state["result"] = None
                except requests.RequestException as exc:
                    st.session_state["error"] = f"Could not connect to API at {API_BASE_URL}: {exc}"
                    st.session_state["result"] = None
                else:
                    st.session_state["error"] = ""
                    st.session_state["result"] = result

    if st.session_state["error"]:
        st.error(st.session_state["error"])

    if st.session_state["result"]:
        render_result(st.session_state["result"])
    else:
        st.info("Generate text to see a readable output panel here.")


if __name__ == "__main__":
    main()
