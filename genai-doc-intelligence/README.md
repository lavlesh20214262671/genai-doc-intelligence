# 🧠 GenAI Document Intelligence & NLP Pipeline

An end-to-end AI system that ingests unstructured documents (PDFs, images, text) and delivers structured insights using **LLMs**, **RAG**, **NLP**, and **OCR**.

## ✨ Features

| Feature | Tech Used |
|---|---|
| 📄 Document ingestion (PDF, images, scanned) | PyMuPDF, OCR fallback |
| 🔍 Semantic search & Q&A | FAISS + OpenAI embeddings + GPT-4 |
| 📝 Summarization (concise/detailed/bullets) | LangChain map-reduce chain |
| 🏷 Named Entity Recognition | BERT-large (CoNLL-2003) |
| 💭 Sentiment Analysis | DistilBERT (SST-2) |
| 🗂 Document Classification | Fine-tuned DistilBERT |
| 🖼 OCR for scanned docs | OpenCV preprocessing + Tesseract |
| 🚀 REST API | FastAPI |
| 🐳 Containerized deployment | Docker + Docker Compose |

## 🏗 Architecture

```
User → React Frontend
         ↓
    FastAPI Backend
    ├── /api/document  → PyMuPDF / OCR → Text Chunking → FAISS Index
    ├── /api/qa        → Query Embedding → FAISS Search → GPT-4 Answer
    ├── /api/nlp       → HuggingFace BERT/DistilBERT (NER, Sentiment, Classification)
    └── /api/ocr       → OpenCV Preprocessing → Tesseract
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- Tesseract OCR installed (`sudo apt install tesseract-ocr`)
- OpenAI API key

### 1. Clone & Setup

```bash
git clone https://github.com/lavlesh-bais/genai-doc-intelligence
cd genai-doc-intelligence
```

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Create .env file
echo "OPENAI_API_KEY=sk-your-key-here" > .env

python main.py                    # Runs on http://localhost:8000
```

API Docs available at: `http://localhost:8000/docs`

### 3. Frontend

```bash
cd frontend
npm install
npm run dev                       # Runs on http://localhost:5173
```

### 4. Docker (recommended for production)

```bash
# Add your API key
echo "OPENAI_API_KEY=sk-your-key" > .env

docker-compose up --build
```

### 5. Fine-tune DistilBERT (optional)

```bash
# Prepare your dataset as CSV: text,label
python models/finetune_distilbert.py \
  --data_path ./data/train.csv \
  --epochs 5 \
  --output_dir ./models/distilbert-finetuned
```

## 📁 Project Structure

```
genai-doc-intelligence/
├── backend/
│   ├── main.py                    # FastAPI app entry point
│   ├── config.py                  # Settings & environment variables
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── routers/
│   │   ├── document.py            # Upload & indexing endpoints
│   │   ├── qa.py                  # RAG Q&A & summarization
│   │   ├── nlp.py                 # NER, sentiment, classification
│   │   └── ocr.py                 # OCR extraction
│   └── services/
│       ├── document_service.py    # Text extraction, chunking, FAISS
│       ├── rag_service.py         # RAG pipeline (retrieval + GPT-4)
│       ├── nlp_service.py         # HuggingFace NLP models
│       └── ocr_service.py         # OpenCV + Tesseract pipeline
├── frontend/
│   ├── App.jsx                    # Main React app
│   ├── App.css
│   └── components/
│       ├── NERDisplay.jsx         # Entity visualization
│       ├── SentimentBadge.jsx     # Sentiment display
│       └── SourcesPanel.jsx       # RAG source citations
├── models/
│   └── finetune_distilbert.py     # DistilBERT fine-tuning script
└── docker-compose.yml
```

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key (required) |
| `HUGGINGFACE_TOKEN` | HuggingFace token (optional) |
| `LLM_MODEL` | GPT model name (default: `gpt-4o-mini`) |
| `CHUNK_SIZE` | Text chunk size (default: 512 tokens) |
| `TOP_K_RETRIEVAL` | Number of chunks to retrieve (default: 5) |

## 📊 Results

- **NER**: 91% F1 on CoNLL-2003 benchmark
- **Sentiment**: 94.1% accuracy (SST-2)
- **Classification**: 89% F1 after fine-tuning on custom dataset
- **OCR**: 95%+ accuracy on clean printed text
- **API Latency**: Sub-300ms inference (GPU); ~800ms (CPU)

## 🛠 Tech Stack

**Backend**: Python, FastAPI, PyTorch, HuggingFace Transformers, LangChain, FAISS, OpenAI API, OpenCV, Tesseract, PyMuPDF  
**Frontend**: React, Vite, Axios  
**DevOps**: Docker, Docker Compose, GitHub Actions
