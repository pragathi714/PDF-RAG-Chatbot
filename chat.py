
import os

from dotenv import load_dotenv
from google import genai

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
# 1. Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")
# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"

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
        break
    print("Searching PDF...")
    print(f"DEBUG QUESTION: {repr(question)}")
    if not question:
        continue

    # Retrieve relevant PDF chunks
    docs = retriever.invoke(question)
    print("DEBUG: Retrieved chunks:",len(docs))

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

    # Generate answer using Gemini API
    print("Sending prompt to Gemini...")

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        answer = response.text

        print("\nBot:", answer)
        print("-" * 50)

    except Exception as error:
        print("Gemini API Error:", error)
