
import os
import requests

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

# 2. Load embedding model
print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Load ChromaDB
vectorstore = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

# 4. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 5. Chatbot
print("\n===== PDF RAG CHATBOT =====")
print("Ask questions from your PDF.")
print("Type exit to stop.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Chatbot closed.")
        break

    if not question:
        continue

    # Retrieve relevant PDF chunks
    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Create prompt
    prompt = f"""
Answer using only the following PDF context.
If the answer is not available, say:
I don't know based on the document.

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer using local Ollama
    try:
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

        print("\nBot:", answer)
        print("-" * 50)

    except requests.exceptions.RequestException as error:
        print("Ollama connection error:", error)
