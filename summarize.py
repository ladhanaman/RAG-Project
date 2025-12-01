import os
import time
from transformers import pipeline

# --- CONFIGURATION ---
# We use the same BART model, but now we download it to your machine!
MODEL_NAME = "facebook/bart-large-cnn"

def summarize_locally():
    try:
        # 1. Load the Model (The "First Run" Download)
        print(f" Loading {MODEL_NAME} locally...")
        
        # We create a 'pipeline'. This is the tool that handles the complex math.
        # device=-1 means "Use CPU"
        summarizer = pipeline("summarization", model=MODEL_NAME, device=-1)
        
        print("Model loaded! Ready to crunch data.\n")

        # 2. Read Data
        with open("scraped_data.txt", "r", encoding="utf-8") as f:
            data = f.read()
            
        if not data:
            print("Error: scraped_data.txt is empty.")
            return
        
        chunk_size = 3500
        chunks = [data[i:i+chunk_size] for i in range(0, len(data), chunk_size)]
        
        print(f"Processing {len(chunks)} chunks locally...")
        
        full_summary = []
        start_time = time.time()

        # 4. The Local Loop
        for index, chunk in enumerate(chunks):
            # Calculate estimated time remaining
            elapsed = time.time() - start_time
            avg_time_per_chunk = elapsed / (index + 1) if index > 0 else 0
            remaining_chunks = len(chunks) - (index + 1)
            eta_seconds = avg_time_per_chunk * remaining_chunks
            
            print(f"   ⏳ Chunk {index + 1}/{len(chunks)} | ETA: {int(eta_seconds)}s remaining...")

            # --- THE LOCAL INFERENCE ---
            try:
                output = summarizer(
                    chunk, 
                    max_length=200, 
                    min_length=50, 
                    do_sample=False
                )
                
                mini_summary = output[0]['summary_text']
                full_summary.append(mini_summary)
                
            except Exception as e:
                print(f"Error on this chunk")

        # 5. Reduce & Save
        final_text = "\n\n".join(full_summary)
        
        print(f"\nDONE! Processed {len(chunks)} chunks in {int(time.time() - start_time)} seconds.")
        
        with open("summary.txt", "w", encoding="utf-8") as f:
            f.write(final_text)
            
        print("Saved to 'summary.txt'")

    except FileNotFoundError:
        print("Error: Could not find 'scraped_data.txt'.")

if __name__ == "__main__":
    summarize_locally()