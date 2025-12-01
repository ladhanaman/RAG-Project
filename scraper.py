import time
import random
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from query_generator import generate_queries # Now this import will work!

def get_search_results(query, max_results=3):
    """
    Searches DuckDuckGo for a query and returns a list of URLs.
    """
    print(f"\n\nProcessing: '{query}'...")
    results = []
    
    try:
        with DDGS() as ddgs:
            # The new DDGS library returns a generator, convert to list safely
            ddg_results = list(ddgs.text(query, max_results=max_results))
            
            for r in ddg_results:
                link = r.get('href')
                if link:
                    results.append(link)
    except Exception as e:
        print(f"Search failed for '{query}': {e}")
            
    print(f"Found {len(results)} URLs.")
    return results

def get_random_header():
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:89.0) Gecko/20100101 Firefox/89.0",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36 Edg/91.0.864.59"
    ]
    return {"User-Agent": random.choice(user_agents)}

def scrape_text_from_url(url):
    """
    Visits a URL using a random disguise and cleans the data.
    """
    try:
        headers = get_random_header()
        
        time.sleep(random.uniform(1, 2)) # Polite delay
        
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code != 200:
            print(f"Failed to retrieve {url} (Status: {response.status_code})")
            return ""
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove junk
        for element in soup(["script", "style", "nav", "footer", "header", "form"]):
            element.decompose()

        paragraphs = soup.find_all('p')
        cleaned_data = []
        
        for p in paragraphs:
            text = p.get_text().strip()
            if len(text) > 50: # Only keep substantial paragraphs
                cleaned_data.append(text)

        
        final_content = "\n".join(cleaned_data)
        print(f"gathered {len(final_content)} charcters...")
        return final_content

    except Exception as e:
        print(f"Error scraping {url}")
        return ""

if __name__ == "__main__":
    base_title = "Life and phases of emily dickson"
    
    # 1. Generate the LIST of diverse queries
    topic_list = generate_queries(base_title) 
    
    combined_content = ""
    
    print(f"\n Starting scrape for {len(topic_list)} diverse queries...\n")
    
    for query in topic_list:
        
        urls = get_search_results(query, max_results=3)
        
        for url in urls:
            
            text = scrape_text_from_url(url)
            
            if text:
                combined_content += f"\n\n--- SOURCE: {query} ---\n"
                combined_content += text
            else:
                print(" Skipping empty source.")

    # 4. Save
    if combined_content:
        with open("scraped_data.txt", "w", encoding="utf-8") as f:
            f.write(combined_content)
            print(f"\nTotal characters saved: {len(combined_content)}")
        print(f"\nSUCCESS! Saved to 'scraped_data.txt'.")
    else:
        print("\nFailed to gather data.")