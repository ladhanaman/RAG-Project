import os
from dotenv import load_dotenv, find_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
# find_dotenv() will explicitly search for the .env file in the current 
# directory and then search up the directory tree until it finds it.
load_dotenv(find_dotenv())

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def generate_queries(base_query):
    """
    Generates 5 diverse search queries using the LangChain stack.
    """
    print(f"--- Generating diverse queries for: '{base_query}' ---")
    
    try:
        # 1. Initialize the Chat Model (The LangChain way)
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.4,
            google_api_key=GOOGLE_API_KEY
        )

        # 2. Define the Prompt
        template = """
        You are an expert research assistant. 
        Generate 6 distinct, high-quality search queries to gather comprehensive information on the topic: "{topic}".
        
        Return ONLY the queries, one per line. Do not number them or add symbols like '-'.
        """
        
        prompt = PromptTemplate(template=template, input_variables=["topic"])

        # 3. Create and Invoke Chain
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"topic": base_query})
        
        # 4. Process into a clean list
        queries = [q.strip() for q in response.split('\n') if q.strip()]
        
        # Add the original query to ensure we cover the base topic
        if base_query not in queries:
            queries.insert(0, base_query)
            
        print("Queries Generated:")
        for q in queries:
            print(f" > {q}")
            
        return queries

    except Exception as e:
        print(f"ERROR in Query Generation: {e}")
        return [base_query] # Fallback to original query if API fails

if __name__ == "__main__":
    # Test Block
    test_topic = "The Environmental Impact of Fast Fashion"
    generate_queries(test_topic)