"""
TruthLens — Flask Backend
Upload a PDF, ask questions, every claim gets verified against the source.
"""

from dotenv import load_dotenv
load_dotenv()

import os
import tempfile
from flask import Flask, render_template, request, jsonify
from pipeline import (
    extract_text,
    chunk_text,
    VectorStore,
    generate_answer,
    fact_check,
    compute_trust_score,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max

# In-memory state
state = {
    "vector_store": None,
    "chunks": [],
    "pages": [],
    "filename": None,
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        pages = extract_text(tmp_path)
        os.unlink(tmp_path)

        chunks = chunk_text(pages, chunk_size=500, overlap=50)

        vs = VectorStore()
        vs.add_chunks(chunks)

        state["vector_store"] = vs
        state["chunks"] = chunks
        state["pages"] = pages
        state["filename"] = file.filename

        return jsonify({
            "success": True,
            "filename": file.filename,
            "pages": len(pages),
            "chunks": len(chunks),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask_question():
    if not state["vector_store"]:
        return jsonify({"error": "No document uploaded yet"}), 400

    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    try:
        retrieved = state["vector_store"].query(question, top_k=5)
        answer = generate_answer(question, retrieved)
        claims = fact_check(answer, retrieved)
        trust = compute_trust_score(claims)

        return jsonify({
            "answer": answer,
            "claims": claims,
            "trust_score": trust,
            "retrieved": [
                {"text": c["text"][:300], "page": c["page"], "score": round(c["score"], 3)}
                for c in retrieved
            ],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
