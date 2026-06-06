from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)

def summarize_text(text, num_sentences=3):
    sentences = text.split(".")
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]

    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)

    scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
    ranked_indices = np.argsort(scores)[::-1]
    selected = sorted(ranked_indices[:num_sentences])

    summary = ". ".join([sentences[i] for i in selected])
    return summary


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"summary": "Please enter text to summarize."})

    summary = summarize_text(text)
    return jsonify({"summary": summary})


if __name__ == "__main__":
    app.run(debug=True)
