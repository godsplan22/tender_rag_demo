import os
import pickle
import faiss
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

VECTOR_STORE_PATH = "vector_store/index.faiss"
META_STORE_PATH = "vector_store/meta.pkl"

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

EMBED_MODEL = "models/text-embedding-004"
LLM_MODEL = "models/gemini-flash-latest"

llm = genai.GenerativeModel(LLM_MODEL)


def get_embedding(text: str):
    response = genai.embed_content(
        model=EMBED_MODEL,
        content=text
    )
    return np.array(response["embedding"], dtype="float32")


def load_vector_store():
    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(META_STORE_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve_context(query, top_k=5):
    index, chunks = load_vector_store()
    query_embedding = get_embedding(query).reshape(1, -1)
    _, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]


def ask_gemini(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are analyzing a government tender document.

Answer ONLY from the context below.
If information is not present, say "Not mentioned in the document".

Context:
{context}

Question:
{question}
"""

    response = llm.generate_content(prompt)
    return response.text.strip()
