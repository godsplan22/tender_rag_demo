import os
from flask import Flask, render_template, request
from ingest import ingest_pdfs_from_folder
from analysis import analyze_tender

UPLOAD_FOLDER = "uploads"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    for file in files:
        if file.filename.lower().endswith(".pdf"):
            file.save(os.path.join(UPLOAD_FOLDER, file.filename))

    ingest_pdfs_from_folder(UPLOAD_FOLDER)
    result = analyze_tender()

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
