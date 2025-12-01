import os
import time
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

# 1. Load Environment Variables
load_dotenv(find_dotenv(), override=True)

# We only need the Pinecone key now!
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "rag-gemini-index" 

def batch_upsert(chunks, embeddings, index_name, batch_size=50):
    """
    Upserts documents to Pinecone. 
    Since we are using local embeddings, we can go FAST! (Batch size 50, No Sleep)
    """
    print(f"--- Starting Batch Upsert (Batch Size: {batch_size}) ---")
    
    vector_store = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings
    )
    
    total_chunks = len(chunks)
    
    for i in range(0, total_chunks, batch_size):
        batch = chunks[i : i + batch_size]
        print(f"Processing Batch {i//batch_size + 1} ({len(batch)} chunks)...")
        
        try:
            vector_store.add_documents(batch)
            print(" > Success.")
        except Exception as e:
            print(f" > Error on batch: {e}")
            
    print("--- Ingestion Complete ---")

def process_and_index():
    
    # 2. Check for Data
    if not os.path.exists("summary.txt"):
        print("ERROR: summary.txt not found. Run summarize.py first.")
        return

    # 3. Load & Chunk Data
    print("Loading summary.txt...")
    loader = TextLoader("summary.txt", encoding='utf-8')
    documents = loader.load()

    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200 
    )
    chunks = text_splitter.split_documents(documents)
    print(f" > Created {len(chunks)} chunks.")

    # 4. Initialize Local Embeddings
    print("Downloading/Loading Local Model (all-mpnet-base-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    # 5. Upsert
    print(f"\n\nUpserting to Pinecone Index: {PINECONE_INDEX_NAME}...")
    # Note: We increased batch_size to 50 because local models don't have rate limits!
    batch_upsert(chunks, embeddings, PINECONE_INDEX_NAME, batch_size=50)

if __name__ == "__main__":
    process_and_index()