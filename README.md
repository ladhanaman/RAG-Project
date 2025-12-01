Project Overview

This project implements a complete Retrieval-Augmented Generation (RAG) pipeline designed to ingest unstructured web data, optimize it for token efficiency, and serve accurate, context-aware answers. It features a hybrid inference architecture, utilizing local models for data preprocessing and cloud-based LLMs for high-quality generation.

Key Features & Engineering Decisions

1. Automated Data Ingestion: Implemented a custom web scraper using BeautifulSoup and DuckDuckGo, integrated with Google Gemini to synthetically generate diverse metadata (titles) for better retrieval granularity.
2. Token Optimization (Cost Reduction): Deployed a local BART (Facebook/BART) model to summarize raw scraped data. This acts as a compression layer, reducing context window usage and API costs by retaining only high-value information.
3. Vector Search Infrastructure: Utilized all-mpnet-base-v2 (Sentence Transformers) to convert summaries into high-dimensional dense vectors, stored in Pinecone for low-latency semantic search.
4. Generative Synthesis: Built a query engine that retrieves the top-k most relevant vectors, constructs an augmented prompt, and feeds it to Gemini 2.5 for grounded, hallucination-free responses.

Tech Stack

1. Language: Python 3.12+
2. ETL & Scraping: BeautifulSoup4, DuckDuckGo Search
3. ML & NLP: PyTorch, Hugging Face Transformers (BART), Sentence-Transformers
4. Database: Pinecone (Vector DB)
5. LLM: Google Gemini 2.5 Flash
