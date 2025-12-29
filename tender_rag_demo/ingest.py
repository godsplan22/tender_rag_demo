import os
import pickle
import numpy as np
from pypdf import PdfReader
import faiss
import google.generativeai as genai

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

EMBED_MODEL = "models/text-embedding-004"
VECTOR_STORE_PATH = "vector_store/index.faiss"
META_PATH = "vector_store/meta.pkl"


def get_embedding(text: str):
    response = genai.embed_content(
        model=EMBED_MODEL,
        content=text
    )
    return np.array(response["embedding"], dtype="float32")


def ingest_pdfs_from_folder(folder_path):
    texts = []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder_path, file))
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    texts.append(text)

    embeddings = [get_embedding(t) for t in texts]

    if not embeddings:
        return

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    os.makedirs("vector_store", exist_ok=True)
    faiss.write_index(index, VECTOR_STORE_PATH)

    with open(META_PATH, "wb") as f:
        pickle.dump(texts, f)
