import io
import re
import PyPDF2
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_text_from_pdf(pdf_file):
    """Extract raw text from a PDF file."""
    text = ""

    reader = PyPDF2.PdfReader(io.BytesIO(pdf_file))

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def clean_text(text):
    """Lowercase, remove special characters and extra whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_match_score(resume_text, jd_text):
    """Compute cosine similarity between resume and job description."""
    documents = [resume_text, jd_text]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return round(similarity[0][0] * 100, 2)


def get_missing_keywords(resume_text, jd_text, top_n=15):
    """Find important JD keywords missing from the resume."""
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([jd_text])
    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.toarray()[0]

    keyword_scores = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
    top_keywords = [word for word, score in keyword_scores[:top_n]]

    resume_words = set(resume_text.split())
    missing = [word for word in top_keywords if word not in resume_words]
    return missing


def analyze(resume_pdf, jd_text):
    if resume_pdf is None or not jd_text.strip():
        return "Please upload a resume and paste a job description.", ""

    resume_text_raw = extract_text_from_pdf(resume_pdf)

    resume_clean = clean_text(resume_text_raw)
    jd_clean = clean_text(jd_text)

    score = get_match_score(resume_clean, jd_clean)
    missing_keywords = get_missing_keywords(resume_clean, jd_clean)

    score_text = f"Match Score: {score}%"
    keywords_text = (
        "Suggested keywords to add: " + ", ".join(missing_keywords)
        if missing_keywords
        else "Great! No major keywords missing."
    )

    return score_text, keywords_text


# === Gradio Interface ===
with gr.Blocks(title="Resume-JD Matcher") as demo:
    gr.Markdown("# 📄 Resume - Job Description Matcher")
    gr.Markdown(
        "Upload your resume (PDF) and paste a job description to see how well they match, "
        "plus get suggestions for keywords to add."
    )

    with gr.Row():
        resume_input = gr.File(label="Upload Resume (PDF)", file_types=[".pdf"], type="binary")
        jd_input = gr.Textbox(label="Job Description", lines=10, placeholder="Paste job description here...")

    analyze_btn = gr.Button("Analyze Match", variant="primary")

    score_output = gr.Textbox(label="Match Score")
    keywords_output = gr.Textbox(label="Missing Keywords")

    analyze_btn.click(
        fn=analyze,
        inputs=[resume_input, jd_input],
        outputs=[score_output, keywords_output]
    )

if __name__ == "__main__":
    demo.launch()