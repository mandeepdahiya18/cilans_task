import os
import io
import time
import re
import argparse
from typing import List
from PIL import Image
import fitz  # PyMuPDF
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from chromadb.utils import embedding_functions

# ─── 1. PDF Processing ───
def pdf_to_images(pdf_path: str, dpi: int = 250) -> List[Image.Image]:
    """Convert PDF pages to high-resolution PIL images."""
    print(f"Loading PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72))
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        images.append(img)
    print(f"Extracted {len(images)} pages.")
    return images

# ─── 2. OCR Engine ───
OCR_SYSTEM_PROMPT = """You are an expert OCR system specializing in Indian scripts, particularly Sanskrit (Devanagari) and Gujarati. 
Extract ALL text from the given page image exactly as written. 
Rules:
1. Preserve the original script (Devanagari for Sanskrit, Gujarati for Gujarati).
2. Use Markdown formatting to preserve document hierarchy:
   - Use # for main titles
   - Use ## for sub-headings or shloka numbers
   - Use > blockquote for Sanskrit shlokas/verses
   - Use regular paragraphs for Gujarati explanations
3. Preserve shloka numbering (e.g., ||1||).
4. Do NOT translate - keep text in original language.
Output clean Markdown format only."""

def _pil_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

def get_available_model():
    """Dynamically find an available model for the user's API key."""
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            if 'flash' in m.name.lower() and 'vision' not in m.name.lower():
                return m.name
    return "models/gemini-1.5-flash" # fallback

def extract_text_from_image(image: Image.Image, api_key: str, model_name: str, max_retries: int = 5) -> str:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                [image, OCR_SYSTEM_PROMPT],
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=4096,
                )
            )
            text = response.text if response.text else "[ERROR: No text extracted]"
            text = re.sub(r'^```(?:markdown)?\s*\n', '', text)
            text = re.sub(r'\n```\s*$', '', text)
            return text.strip()
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "RESOURCE_EXHAUSTED" in error_str
            if attempt < max_retries - 1:
                wait_time = (30 + attempt * 15) if is_rate_limit else (2 ** attempt)
                print(f"  [Attempt {attempt+1}/{max_retries}] Error: {error_str}\n  Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"  [Failed] {error_str}")
                return f"[ERROR: Failed after {max_retries} attempts: {error_str}]"
    return "[ERROR: Unknown extraction failure]"

# ─── 3. Chunker ───
def smart_chunk(pages: List[dict]) -> List[dict]:
    """Structure-aware chunking preserving Shlokas and Gujarati commentary."""
    chunks = []
    shloka_pattern = re.compile(r'(?:^|\n)>.*?(?:\n|$)', re.MULTILINE)
    
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "।", "॥", ".", " "]
    )

    for page in pages:
        text = page["extracted_text"]
        page_num = page["page_number"]
        if text.startswith("[ERROR"):
            continue

        parts = shloka_pattern.split(text)
        shlokas = shloka_pattern.findall(text)

        # Process preceding text
        if parts[0].strip():
            for c in fallback_splitter.split_text(parts[0].strip()):
                chunks.append({"text": c, "metadata": {"page_number": page_num, "chunk_type": "gujarati_commentary"}})

        # Process shlokas and following text
        for i, shloka in enumerate(shlokas):
            clean_shloka = shloka.replace(">", "").strip()
            chunks.append({"text": clean_shloka, "metadata": {"page_number": page_num, "chunk_type": "shloka"}})
            
            if i + 1 < len(parts) and parts[i + 1].strip():
                for c in fallback_splitter.split_text(parts[i + 1].strip()):
                    chunks.append({"text": c, "metadata": {"page_number": page_num, "chunk_type": "gujarati_commentary"}})
    return chunks

# ─── Main Pipeline ───
def build_database(pdf_path: str, api_key: str, db_dir: str = "chromadb_store", mock: bool = False):
    print("\n=== Phase 1: OCR Extraction ===")
    images = pdf_to_images(pdf_path)
    page_results = []
    
    if mock:
        print("🧪 MOCK MODE ENABLED: Bypassing Gemini API and using sample data...")
    else:
        genai.configure(api_key=api_key)
        active_model = get_available_model()
        print(f"🤖 Connected to Google API. Using model: {active_model}")
        
    for i, img in enumerate(images):
        print(f"Extracting Page {i+1}/{len(images)}...")
        if mock:
            text = "> धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n> मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥१॥\n\nઆ શ્લોકમાં ધૃતરાષ્ટ્ર સંજયને પૂછે છે કે કુરુક્ષેત્રના યુદ્ધના મેદાનમાં મારા અને પાંડુના પુત્રોએ શું કર્યું."
            time.sleep(0.5) # simulate fast processing
        else:
            text = extract_text_from_image(img, api_key, model_name=active_model)
            # Rate limit protection for free-tier
            if i < len(images) - 1:
                time.sleep(5)
                
        page_results.append({"page_number": i+1, "extracted_text": text})

    print("\n=== Phase 2: Semantic Chunking ===")
    chunks = smart_chunk(page_results)
    print(f"Created {len(chunks)} chunks from {len(images)} pages.")

    print("\n=== Phase 3: Building Vector Database ===")
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    client = chromadb.PersistentClient(path=db_dir)
    collection_name = "multilingual_knowledge"
    
    # Reset collection if exists
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
        
    collection = client.create_collection(
        name=collection_name, 
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"}
    )

    # Batch add to avoid max batch size limits
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        collection.add(
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            ids=[f"chunk_{i+j}" for j in range(len(batch))]
        )
    
    print(f"\n✅ Success! Database built successfully at '{db_dir}'.")
    print("You can now run the Q&A App: `python -m streamlit run app.py`")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a PDF and build the ChromaDB knowledge base.")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file (e.g., Geeta-demo-1-10.pdf)")
    parser.add_argument("--api-key", type=str, help="Your Gemini API Key (Optional, will use .env if not provided)")
    parser.add_argument("--mock", action="store_true", help="Bypass the Gemini API and use sample data (for testing when API key fails)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf):
        print(f"Error: Could not find PDF file at {args.pdf}")
        exit(1)
        
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    # Determine API key
    final_api_key = args.api_key or os.getenv("GEMINI_API_KEY")
    if not final_api_key and not args.mock:
        print("Error: GEMINI_API_KEY not found. Please provide it via --api-key or add it to the .env file.")
        exit(1)

    build_database(args.pdf, final_api_key, mock=args.mock)
