
import os
import requests
import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

st.title("📚 PDF RAG Chatbot")
st.caption("Ask questions based on your uploaded PDF knowledge.")

@st.cache_resource
def load_rag():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    return retriever

if not os.path.exists(DB_PATH):
    st.error("ChromaDB not found. Run ingest.py first.")
    st.stop()

with st.spinner("Loading PDF knowledge..."):
    retriever = load_rag()

st.success("PDF knowledge loaded successfully!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your PDF...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDF..."):
            try:
                docs = retriever.invoke(question)

                context = "\n\n".join(
                    doc.page_content for doc in docs
                )

                # Display retrieved PDF content for debugging
                with st.expander("View retrieved PDF context"):
                    for i, doc in enumerate(docs, start=1):
                        st.write(f"Chunk {i}")
                        st.write(doc.page_content)
                        st.write(doc.metadata)

                if not context.strip():
                    answer = "No relevant content was retrieved from the PDF."
                else:
                    prompt = f"""
You are a PDF question-answering assistant.
Answer using only the context provided below.
Give a clear and direct answer.
If the answer is not present in the context, say:
I don't know based on the document.

Context:
{context}

Question:
{question}

Answer:
"""

                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": "llama3.2:1b",
                            "prompt": prompt,
                            "stream": False
                        },
                        timeout=180
                    )

                    response.raise_for_status()
                    answer = response.json()["response"]

                st.markdown(answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except requests.exceptions.RequestException as error:
                st.error(f"Ollama connection error: {error}")

            except Exception as error:
                st.error(f"Error: {error}")

if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()
