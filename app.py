# ===== MUST BE FIRST (before anything else) =====
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)
# ===============================================

# Now all other imports
import streamlit as st

from ml_pipeline import evaluate_resume
from llm_pipeline import generate_llm_feedback
from utils.pdf_utils import extract_pdf_text

# ==============================
# PAGE CONFIG (MUST BE FIRST)
# ==============================
st.set_page_config(
    page_title="HR AI Resume Feedback",
    page_icon="📄",
    layout="centered"
)

# ==============================
# UI HEADER
# ==============================
st.title("🚀 HR AI Resume Feedback System")
st.write(
    "Upload your resume or paste text, add the job description, "
    "and receive AI-powered resume feedback."
)

# ==============================
# INPUTS
# ==============================
resume_text = st.text_area(
    "📄 Paste Resume Text",
    height=200
)

jd_text = st.text_area(
    "📌 Paste Job Description",
    height=200
)

# ==============================
# ACTION
# ==============================
if st.button("Analyze Resume"):
    if not resume_text or not jd_text:
        st.warning("Please provide both Resume and Job Description.")
    else:
        with st.spinner("Analyzing resume..."):
            ml_result = evaluate_resume(resume_text, jd_text)
            llm_feedback = generate_llm_feedback(
                resume_text,
                jd_text,
                ml_result
            )

        # ==============================
        # RESULTS
        # ==============================
        st.subheader("📊 Match Score")
        st.progress(int(ml_result["match_score"]))
        st.write(f"**Score:** {ml_result['match_score']}%")

        st.subheader("🧠 ML Decision")
        st.write(f"**Decision:** {ml_result['decision']}")
        st.write(f"**Reason:** {ml_result['reason']}")

        st.subheader("🤖 AI Feedback")
        st.write(llm_feedback)
