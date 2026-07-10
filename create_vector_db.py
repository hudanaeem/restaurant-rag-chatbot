from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

documents = []

# Load all text files
for file in Path("data").glob("*.txt"):

    loader = TextLoader(str(file))

    docs = loader.load()

    documents.extend(docs)

print(f"Loaded {len(documents)} documents")

# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS
vector_db = FAISS.from_documents(
    chunks,
    embeddings
)

# Save
vector_db.save_local("vector_db")

print("✅ Vector Database Created Successfully!")