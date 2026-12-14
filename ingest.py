
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# STEP 1: PDF file path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    BASE_DIR,
    "documents",
    "Python_interview_questions_freshers.pdf"
)

print("File exists:", os.path.exists(file_path))


# STEP 2: Load PDF
loader = PyPDFLoader(file_path)
documents = loader.load()

print("Total pages:", len(documents))


# STEP 3: Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))


# STEP 4: Create Hugging Face embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# STEP 5: Generate a test vector
vector = embeddings.embed_query(
    chunks[0].page_content
)

print("Embedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])


# STEP 6: Store chunks in ChromaDB
db_path = os.path.join(BASE_DIR, "chroma_db")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_path
)

print("Documents stored in ChromaDB successfully!")


# STEP 7: Test retrieval
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

query = "What is Python?"

results = retriever.invoke(query)

print("\nRetrieved Results:")

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(result.page_content)


print("\nRAG ingestion completed successfully!")
