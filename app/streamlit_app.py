"""Home page of the Data Job Market Analyzer app.

Run locally with: uv run streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Data Job Market Analyzer", layout="wide")

st.title("Data Job Market Analyzer")
st.write(
    "What does the job market ask from data scientists in 2026, "
    "and what has changed since ChatGPT?"
)
st.info("Work in progress: pages will be added in the next phases.")
