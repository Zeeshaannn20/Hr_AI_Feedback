import time
import os
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

# =========================
# GEMINI CONFIG
# =========================
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


gemini_model = genai.GenerativeModel("models/gemini-2.0-flash")

# =========================
# LLM FEEDBACK FUNCTION
# =========================
def generate_llm_feedback(resume_text, jd_text, evaluation):
    prompt = f"""
You are a senior HR recruiter.

Job Description:
{jd_text[:500]}

Candidate Resume:
{resume_text[:500]}

ML Evaluation:
Match Score: {evaluation['match_score']}%
Decision: {evaluation['decision']}
Reason: {evaluation['reason']}

Give concise, actionable resume improvement feedback.
"""

    try:
        time.sleep(2)
        response = gemini_model.generate_content(prompt)
        return response.text

    except ResourceExhausted:
        return (
            "⚠️ AI feedback temporarily unavailable due to API quota limits.\n\n"
            "✅ ML-based resume score and decision are shown above.\n"
            "Please try again later."
        )
