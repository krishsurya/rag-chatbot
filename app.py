import os

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()
client = genai.Client()  # reads GEMINI_API_KEY
MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")


def embed(text):
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    v = np.array(result.embeddings[0].values)
    return v / np.linalg.norm(v)


@st.cache_data(show_spinner="Reading and indexing the PDF...")
def index_pdf(file):
    chunks = []
    for page_no, page in enumerate(PdfReader(file).pages, 1):
        text = page.extract_text() or ""
        for start in range(0, len(text), 800):  # 1000 characters, 200 overlap
            chunks.append((page_no, text[start:start + 1000]))
    return chunks, np.array([embed(t) for _, t in chunks])


st.title("Chat with your PDF")
file = st.file_uploader("Upload a short PDF", type="pdf")

if file:
    try:
        chunks, vectors = index_pdf(file)
        if not chunks:
            st.error("No text found. Scanned PDFs are not supported.")
            st.stop()
        question = st.text_input("Ask a question about it")
        if question:
            top = np.argsort(vectors @ embed(question))[::-1][:4]
            context = "\n\n".join(f"[Page {chunks[i][0]}] {chunks[i][1]}" for i in top)
            answer = client.models.generate_content(
                model=MODEL,
                contents="Answer only from the context and cite page numbers. "
                "If the answer is not there, say you don't know.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}",
            )
            st.write(answer.text)
            with st.expander("Text used for this answer"):
                st.text(context)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
