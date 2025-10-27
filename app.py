# app.py
import os
import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from resume_parser import extract_text_from_pdf, preprocess_text
import tempfile

app = Flask(__name__)

# === Load and preprocess job data ===
JOBS_FILE = "data/jobs.csv"
df_jobs = pd.read_csv(JOBS_FILE)
df_jobs['combined'] = df_jobs['title'] + " " + df_jobs['description']
df_jobs['processed'] = df_jobs['combined'].apply(preprocess_text)

# Fit TF-IDF on job descriptions
vectorizer = TfidfVectorizer()
job_vectors = vectorizer.fit_transform(df_jobs['processed'])

@app.route('/')
def home():
    return '''
    <h2>Upload Your Resume (PDF or Text)</h2>
    <form action="/recommend" method="post" enctype="multipart/form-data">
        <input type="file" name="resume" accept=".pdf,.txt" required>
        <button type="submit">Get Job Recommendations</button>
    </form>
    '''

@app.route('/recommend', methods=['POST'])
def recommend():
    file = request.files['resume']
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Extract text
        if file.filename.endswith('.pdf'):
            resume_text = extract_text_from_pdf(tmp_path)
        else:
            resume_text = file.read().decode('utf-8')
        
        # Preprocess
        processed_resume = preprocess_text(resume_text)
        
        # Vectorize resume
        resume_vector = vectorizer.transform([processed_resume])
        
        # Compute similarity
        similarities = cosine_similarity(resume_vector, job_vectors).flatten()
        
        # Get top 5 job indices
        top_indices = similarities.argsort()[-5:][::-1]
        
        # Prepare results
        results = []
        for idx in top_indices:
            results.append({
                "title": df_jobs.iloc[idx]['title'],
                "company": df_jobs.iloc[idx]['company'],
                "similarity": float(similarities[idx])
            })
        
        return jsonify(results)
    
    finally:
        os.unlink(tmp_path)  # Clean up temp file

if __name__ == '__main__':
    app.run(debug=True)