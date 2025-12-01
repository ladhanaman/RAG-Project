import os
from dotenv import load_dotenv, find_dotenv
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Load Environment
load_dotenv(find_dotenv())

# Constants
PINECONE_INDEX_NAME = "rag-gemini-index"

def query_rag_system(user_query: str):
    """
    Retrieves context from Pinecone and answers via Gemini.
    """
    print(f"\n--- Processing Query: {user_query} ---")
    
    # --- STEP 1: Re-initialize the Embedding Model ---

    print("1. Loading Embedding Model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    # --- STEP 2: Connect to the Vector Database ---
    # We don't ingest data here; we just look at the existing index.
    print("2. Connecting to Pinecone...")
    vector_store = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings
    )
    
    # Create the Retriever interface
    # k=3 means "Bring me the top 3 most relevant chunks"
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # --- STEP 3: Initialize the LLM (The Chef) ---
    print("3. Initializing Gemini...")


    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
    )

    # --- STEP 4: Define the Prompt Template ---
    # We tell Gemini: "Don't hallucinate. Use ONLY the provided context."
    template = """
    You are an intelligent AI Assistant. Answer the question strictly based on the provided context below. Minimum you have to write 200 words
    If the answer is not in the context, say "I don't know based on the available information."
    
    Context:
    {context}
    
    Question:
    {question}
    
    Answer:
    """
    
    prompt = PromptTemplate.from_template(template)

    # --- STEP 5: Build the Chain (LCEL) ---
    # "context": retriever  -> Pass the question to retriever, get docs, put them in 'context' variable
    # "question": RunnablePassthrough() -> Pass the question directly to 'question' variable
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # --- STEP 6: Execute ---
    print("4. Invoking Chain (Retrieving + Generating)...")
    response = chain.invoke(user_query)
    
    return response

if __name__ == "__main__":

    q = "Tell me about how emily deals wiht her solitude and what's her way to see aloneness?"
    answer = query_rag_system(q)
    
    print("\n=== FINAL ANSWER ===")
    print(answer)