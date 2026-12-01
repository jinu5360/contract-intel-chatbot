# 📄 Contract Intel Chatbot

An AI-powered chatbot that reads and answers questions about any PDF document using RAG (Retrieval Augmented Generation).

## 🚀 What it does
- Upload any PDF (contracts, agreements, transcripts, reports)
- Ask questions in natural language
- Get accurate answers with source references
- Remembers conversation context

## 🛠️ Tech Stack
- **LangChain** — AI framework
- **Groq (LLaMA)** — Free LLM for answers
- **HuggingFace Embeddings** — Local document embeddings
- **FAISS** — Vector database for semantic search
- **Streamlit** — Web UI
- **PyPDF** — PDF processing

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/jinu5360/contract-intel-chatbot.git
cd contract-intel-chatbot

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Add your Groq API key
# Create .env file and add:
# GROQ_API_KEY=your_key_here

# Run the app
streamlit run app.py
```

## 📁 Project Structure
contract-intel-chatbot/
├── app.py # Streamlit UI
├── chatbot.py # RAG logic
├── ingest.py # Document processor
├── requirements.txt # Dependencies
├── .env # API keys (not in GitHub)
└── documents/ # Your PDF files

## 🏗️ Architecture

```
User uploads PDF
      ↓
PyPDF Loader — reads all pages from PDF
      ↓
RecursiveCharacterTextSplitter — splits into 400 char chunks (50 char overlap)
      ↓
Tokenization — text converted to tokens
      ↓
HuggingFace Embeddings (all-MiniLM-L6-v2) — tokens → vectors [0.23, -0.87, ...]
      ↓
FAISS Vector Store — all vectors saved locally (semantic database)
      ↓
User asks question
      ↓
Question tokenized → embedded (same model) → similarity search in FAISS
      ↓
Top 3 most relevant chunks retrieved (cosine similarity)
      ↓
Groq LLM (GPT-OSS-20B) — chunks + question + chat history → generates answer
      ↓
Answer + Source page references displayed in Streamlit UI
```

**Ctrl+S** save karo!

## 👤 Author
Jinesh Kumar Jain — MSc Data Analytics | Berlin, Germany