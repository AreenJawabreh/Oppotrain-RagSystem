import streamlit as st
import requests

st.title("🧠 CV RAG Chat App")

API_URL = "http://localhost:8000/ask"

# ── Input ─────────────────────────────
question = st.text_input("Ask a question about CVs:")

show_context = st.checkbox("Show retrieved context")

# ── Button ────────────────────────────
if st.button("Ask"):
    if not question:
        st.warning("Please enter a question")
    else:
        with st.spinner("Thinking..."):
            response = requests.post(
                API_URL,
                json={
                    "question": question,
                    "show_context": show_context
                }
            )

        if response.status_code == 200:
            data = response.json()

            st.subheader("Answer")
            st.write(data["answer"])

            if show_context and data.get("context"):
                st.subheader("Context used")
                st.text(data["context"])
        else:
            st.error(response.text)