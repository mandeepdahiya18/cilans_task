# Multilingual Q&A Assistant (Pre-built OCR)

This project has been restructured to separate the heavy OCR extraction process from the lightweight Question & Answering UI.

## Architecture

1. **`build_db.py` (Backend Script)**: Runs offline to process the PDF. It extracts the Gujarati/Sanskrit text using Gemini Vision, chunks it structurally (preserving Shlokas and commentary boundaries), and embeds it into a local ChromaDB vector database using `sentence-transformers`.
2. **`app.py` (Frontend UI)**: A clean Streamlit application that connects to the local ChromaDB database. It allows users to ask questions and retrieves relevant context to answer them using Gemini.

## How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure your API Key
Create a file named `.env` in the project root directory and add your Gemini API Key:
```env
GEMINI_API_KEY=AIzaSyYourApiKeyHere
```

### Step 3: Build the Database (Run Once)
You must run this script in your terminal to process your PDF and build the knowledge base.
*Replace `<your_pdf_file>` with the path to your PDF.*
```bash
python build_db.py --pdf Geeta-demo-1-10.pdf
```
This process will take a minute or two depending on the length of the PDF. Once finished, you will see a `chromadb_store` folder created.

### Step 4: Start the Q&A Web App
Once the database is built, launch the chat interface:
```bash
python -m streamlit run app.py
```
1. Open the URL provided (usually `http://localhost:8501`).
2. Paste your Gemini API key in the sidebar.
3. Start asking questions!

## Design Decisions
- **Offline OCR**: Moved OCR to an offline script to prevent Streamlit UI timeouts and provide a cleaner user experience for the end-user.
- **Vector Store**: Used local ChromaDB for persistent, free storage of embeddings without requiring cloud vector databases.
- **Hybrid Chunking**: Custom regex splitters preserve the integrity of Sanskrit Shlokas while breaking down long Gujarati commentary blocks recursively.
