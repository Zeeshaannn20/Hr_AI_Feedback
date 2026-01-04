from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model once (important for Streamlit performance)
model = SentenceTransformer("all-MiniLM-L6-v2")


def compute_match_score(resume_text, jd_text):
    embeddings = model.encode([resume_text, jd_text])
    score = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return round(score * 100, 2)


def classify_candidate(match_score):
    if match_score >= 75:
        return "Strong Fit", "Highly suitable for the role"
    elif match_score >= 50:
        return "Partial Fit", "Needs improvement in key skill areas"
    else:
        return "Weak Fit", "Significant skill or experience gaps"


def evaluate_resume(resume_text, jd_text):
    score = compute_match_score(resume_text, jd_text)
    decision, reason = classify_candidate(score)

    return {
        "match_score": score,
        "decision": decision,
        "reason": reason
    }
