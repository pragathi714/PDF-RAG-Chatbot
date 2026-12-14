# 📚 PDF RAG Chatbot

## Project Overview
PDF RAG Chatbot is an AI-powered application that answers user questions based on the content of an uploaded PDF document.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from PDF documents and generate accurate answers using a local Large Language Model.

## Technologies Used
- Python
- LangChain
- Streamlit
- Hugging Face Embeddings
- Sentence Transformers (all-MiniLM-L6-v2)
- ChromaDB
- Ollama
- Llama 3.2 (1B)
- PyPDF

## Architecture

1. PDF document loading
2. Text extraction
3. Text splitting into chunks
4. Embedding generation
5. Vector storage in ChromaDB
6. Relevant document retrieval
7. Answer generation using Ollama LLM
8. Display answers through Streamlit UI

## Project Structure

```text
RAG_Chatbot/
├── documents/
├── chroma_db/
├── app.py
├── chat.py
├── ingest.py
├── requirements.txt
└── .gitignore
```

## How to Run

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Ollama model
```bash
ollama pull llama3.2:1b
```

### 4. Run document ingestion
```bash
python ingest.py
```

### 5. Start the Streamlit application
```bash
streamlit run app.py
```

## Features
- PDF-based question answering
- Semantic search using embeddings
- Vector storage with ChromaDB
- Local LLM integration using Ollama
- Interactive Streamlit chat interface
- Chat history and clear chat option

## Author

**Pragathi Allam**
## Author

Pragathi Allam

B.Tech Graduate | Python Developer | Generative AI & Agentic AI Enthusiast