# Resume-JD Matcher

An NLP-based application that compares a resume against a job description using TF-IDF vectorization and cosine similarity.

## Features

* Upload PDF resumes
* Paste job descriptions
* Calculate resume-job match score
* Suggest missing keywords for ATS optimization
* Interactive Gradio web interface

## Tech Stack

* Python
* PyPDF2
* Scikit-learn
* Gradio

## Installation

```bash
pip install -r requirements.txt
python app.py
```

## How It Works

1. Extracts text from a PDF resume.
2. Cleans and preprocesses text.
3. Uses TF-IDF vectorization.
4. Calculates cosine similarity between resume and job description.
5. Identifies important keywords missing from the resume.

## Future Improvements

* Better ATS scoring
* Named Entity Recognition (NER)
* Skills extraction
* Semantic similarity using embeddings
* Resume recommendations

```
```
