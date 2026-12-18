# College Information Chatbot (RAG)

A beginner-friendly Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Streamlit**, **PyPDF**, **Sentence Transformers**, **ChromaDB**, and **Ollama (`gemma3:1b`)**.

Users can upload college PDFs (prospectus, handbook, syllabus, admission guide, fee schedule) and ask questions. The chatbot answers **only** using the uploaded PDFs and shows the exact **PDF filename** and **page number** for every answer.

## Project Files

- `app.py` — Streamlit web interface (PDF upload, processing status, and chat section).
- `rag_utils.py` — Core RAG pipeline (PDF extraction, text chunking, embeddings, ChromaDB storage/search, and Ollama response generation).
- `requirements.txt` — Python dependencies.

## How to Run (Step-by-Step)

### 1. Install Ollama and pull Gemma 3 1B
1. Download and install Ollama from [https://ollama.com/download](https://ollama.com/download) (or on Windows: `winget install Ollama.Ollama`).
2. Pull the `gemma3:1b` model in your terminal:
   ```powershell
   ollama pull gemma3:1b
   ```
3. Make sure Ollama is running (opening the Ollama app or running `ollama serve` starts it in the background on port `11434`).

### 2. Install Python dependencies
From inside the project folder:
```powershell
python -m pip install -r requirements.txt
```
*(Optional: create and activate a virtual environment first with `python -m venv venv` and `venv\Scripts\activate`.)*

### 3. Start the Streamlit app
```powershell
python -m streamlit run app.py
```
Your browser will open at `http://localhost:8501`.

### 4. Use the Chatbot
1. Use the **sidebar** to upload one or more college PDF files.
2. Click **Process & Index PDFs** to extract text, split it into chunks, generate embeddings, and store them in ChromaDB (`./chroma_db`).
3. Type your question in the chat box at the bottom and view the answer along with the **source PDF filename** and **page number**.
