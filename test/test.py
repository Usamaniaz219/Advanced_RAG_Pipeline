import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the embedding model
embeddings_model = GoogleGenerativeAIEmbeddings(
    api_key=api_key,
    model="models/gemini-embedding-001"
)

# Texts to embed
texts = [
    "Why is the sky blue?",
    "Machine learning is fun",
    "RAG pipelines are useful for AI applications"
]

# Generate embeddings
embeddings_list = embeddings_model.embed_documents(texts)

# Example: print the first embedding
print("Length of first embedding vector:", len(embeddings_list[0]))
print("First 10 dimensions:", embeddings_list[0][:10])