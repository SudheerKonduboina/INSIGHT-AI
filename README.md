<h1 align="center">🧠 INSIGHT AI</h1>

<p align="center">
  <strong>AI-Powered Medical Symptom Assistant with Vector Embedding RAG Pipeline</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/SentenceTransformers-🤗-FFAE1A?style=for-the-badge" />
  <img src="https://img.shields.io/badge/TailwindCSS-CDN-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-Cosine_Sim-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/PyMuPDF-PDF_Parser-CC0000?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RAG-Extractive_Semantic_Search-0EA5E9?style=flat-square" />
  <img src="https://img.shields.io/badge/Embedding-all--MiniLM--L6--v2-8B5CF6?style=flat-square" />
  <img src="https://img.shields.io/badge/Database-In--Memory_(No_DB)-F59E0B?style=flat-square" />
  <img src="https://img.shields.io/badge/Chunking-Sliding_Window_(5_sent,_2_overlap)-10B981?style=flat-square" />
  <img src="https://img.shields.io/badge/status-working_prototype-brightgreen?style=flat-square" />
</p>

---

## 🎯 Project Overview

**INSIGHT AI** is a health-focused chatbot that uses a custom **Retrieval-Augmented Generation (RAG)** pipeline to answer medical symptom queries. It ingests medical PDF/TXT documents, chunks them, creates vector embeddings, and performs real-time semantic search to return the most relevant medical information to the user.

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🔍 Semantic Symptom Search (RAG)
- **Vector Embedding Pipeline**: Documents are chunked and encoded into dense vectors using `all-MiniLM-L6-v2`.
- **Cosine Similarity Retrieval**: User queries are embedded in real-time and matched against the knowledge base.
- **Relevance Threshold**: Only chunks scoring above `0.4` cosine similarity are returned, filtering out noise.

</td>
<td width="50%">

### 📄 Multi-Format Document Ingestion
- **PDF Support**: Medical textbooks and WHO guidelines parsed via `PyMuPDF (fitz)`.
- **TXT Support**: Plain text medical references ingested seamlessly.
- **11 Medical PDFs**: Pre-loaded knowledge base including pharmacology, general medicine, disease references, and WHO publications.

</td>
</tr>
<tr>
<td width="50%">

### 🚨 Urgent Symptom Detection & Appointment Booking
- **Keyword-Based Triage**: Detects serious symptoms like `chest pain`, `shortness of breath`, `severe headache`, `fainting`, and `bleeding`.
- **Appointment Modal**: Automatically triggers an urgent booking form with patient details, date, and symptom summary.
- **Unique Booking ID**: Each appointment generates a UUID-based booking reference.

</td>
<td width="50%">

### 💬 Dual Chat Interface with Theme Support
- **Primary UI (`index.html`)**: Full-featured chat with sidebar, resizable panel, chat history (localStorage), and delete confirmation modal.
- **Alternate UI (`health_chatbot.html`)**: Modern dark/light theme toggle with collapsible sidebar and responsive mobile layout.
- **Persistent History**: Chat sessions stored in `localStorage` with timestamps and recall.

</td>
</tr>
</table>

---

## 🏛️ System Architecture — Mind Map

```mermaid
mindmap
  root((🧠 INSIGHT AI))

    🖥️ Frontend Layer
      index.html — Primary Chat UI
        TailwindCSS CDN Styling
        Resizable Sidebar Panel
        Chat History via localStorage
        Urgent Appointment Modal
        Delete History Confirmation
      health_chatbot.html — Alternate UI
        Dark / Light Theme Toggle
        Collapsible Responsive Sidebar
        Thinking Indicator Animation
      Inter Google Font Typography

    ⚙️ Backend Layer — Flask
      app.py — Main Server on Port 5000
        Flask + Flask-CORS
        python-dotenv for Env Vars
      API Endpoints
        POST /api/get_response
          Accepts symptoms JSON
          Calls RAG retrieval pipeline
          Returns AI response + appointment flag
        POST /api/book_appointment
          Accepts patient details
          Returns UUID booking ID
        GET / — Serves index.html

    🔗 RAG Pipeline
      📥 Data Ingestion — On Startup
        Scan knowledge_base_pdfs directory
        Extract text from PDFs via PyMuPDF
        Read .txt files with UTF-8 encoding
      ✂️ Chunking Strategy
        Clean whitespace with regex
        Split text into sentences
        Sliding window: 5 sentences, 2 overlap
      🧬 Embedding
        Model: all-MiniLM-L6-v2
        Loaded via sentence-transformers
        Encodes all chunks into dense vectors
      🔎 Retrieval
        Encode user query into vector
        Compute cosine similarity via NumPy
        Filter results with threshold > 0.4
        Return top-3 matching chunks

    💾 Data Storage — In-Memory
      KNOWLEDGE_BASE_CHUNKS — Python List
      KNOWLEDGE_BASE_EMBEDDINGS — NumPy Array
      No External Vector Database Used
      Chat History — Browser localStorage

    📚 Knowledge Base — 11 Medical PDFs
      40mbs_medicalbooksstore_2017_essentials.pdf
      KD-Tripathi-Pharmacology-Book.pdf
      General-Medicine-and-Surgery_SC.pdf
      WHO Guidelines — 4 Publications
      Disease.pdf + symptoms.pdf
      serious_conditions.pdf
```

---

## 🔧 Tech Stack Breakdown

| Layer | Technology | Purpose |
|:---:|:---|:---|
| 🖥️ **Frontend** | HTML + JavaScript + TailwindCSS (CDN) | Chat UI, sidebar, modals, theme toggle |
| 🎨 **Typography** | Google Fonts — Inter | Modern, clean font rendering |
| ⚙️ **Backend** | Flask + Flask-CORS | REST API server with CORS support |
| 🔐 **Config** | python-dotenv | Environment variable management |
| 📄 **PDF Parsing** | PyMuPDF (fitz) | Extract text from medical PDF documents |
| 🧬 **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) | Generate 384-dim dense vector embeddings |
| 📐 **Similarity** | NumPy | Cosine similarity computation |
| 💾 **Storage** | In-Memory (Python List + NumPy Array) | Zero-dependency vector store |
| 📦 **Chat Persistence** | Browser localStorage | Client-side chat history |

---

## 📊 RAG Pipeline — Detailed Flow

```mermaid
graph LR
    subgraph "📥 Startup - Data Ingestion"
        A["📁 knowledge_base_pdfs/"] --> B["📄 PyMuPDF: Extract Text"]
        B --> C["🧹 Regex: Clean Whitespace"]
        C --> D["✂️ Split into Sentences"]
        D --> E["📦 Sliding Window Chunking<br/>size=5, overlap=2"]
        E --> F["🧬 SentenceTransformer Encode"]
        F --> G["💾 Store in Memory<br/>CHUNKS[] + EMBEDDINGS[]"]
    end

    subgraph "🔎 Runtime - Query Flow"
        H["👤 User Enters Symptoms"] --> I["🧬 Encode Query Vector"]
        I --> J["📐 Cosine Similarity<br/>vs All Chunk Vectors"]
        J --> K{"Score > 0.4?"}
        K -- Yes --> L["📋 Return Top-3 Chunks"]
        K -- No --> M["💬 Generic Fallback Response"]
        L --> N["🖥️ Display in Chat UI"]
        M --> N
    end
```

---

## 📂 Project Structure

```text
INSIGHT-AI/
├── 📄 app.py                    # Flask backend — RAG pipeline + API endpoints
├── 🖥️ index.html                # Primary chat UI with sidebar & history
├── 🖥️ health_chatbot.html       # Alternate chat UI with dark/light theme
├── 📋 requirements.txt          # Python dependencies
├── 📖 README.md                 # This file
└── 📚 knowledge_base_pdfs/      # Medical document knowledge base
    ├── 40mbs_medicalbooksstore_2017_essentials.pdf
    ├── 9789240112476-eng.pdf     # WHO Publication
    ├── 9789240115750-eng.pdf     # WHO Publication
    ├── 9789240115835-eng.pdf     # WHO Publication
    ├── B09177-eng.pdf            # WHO Publication
    ├── B09557-eng.pdf            # WHO Publication
    ├── Disease.pdf
    ├── General-Medicine-and-Surgery_SC.pdf
    ├── KD-Tripathi-Pharmacology-Book.pdf
    ├── serious_conditions.pdf
    └── symptoms.pdf
```

---

## 🔑 API Reference

| Endpoint | Method | Payload | Response |
|:---|:---:|:---|:---|
| `/` | `GET` | — | Serves `index.html` |
| `/api/get_response` | `POST` | `{ "symptoms": "chest pain" }` | `{ "response": "...", "needs_appointment": true }` |
| `/api/book_appointment` | `POST` | `{ "name": "...", "date": "..." }` | `{ "success": true, "booking_id": "a1b2c3d4" }` |

### 🚨 Serious Symptom Keywords (Trigger Appointment Flag)

| Keyword | Triggers `needs_appointment: true` |
|:---|:---:|
| `chest pain` | ✅ |
| `severe headache` | ✅ |
| `shortness of breath` | ✅ |
| `fainting` | ✅ |
| `bleeding` | ✅ |

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/SudheerKonduboina/INSIGHT-AI.git
cd INSIGHT-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Server

```bash
python app.py
```

> The server starts on `http://127.0.0.1:5000`. On first launch, the embedding model (`all-MiniLM-L6-v2`) will be downloaded automatically (~80MB) and all PDFs in `knowledge_base_pdfs/` will be chunked and embedded.

### 4. Open the Chat UI

Navigate to `http://127.0.0.1:5000` in your browser.

---

## 📋 Requirements

```text
Flask
python-dotenv
requests
Flask-Cors
PyMuPDF
numpy
sentence-transformers
```

---

## 👨‍💻 Developed by

<div align="center">
  <h3>Sudheer Konduboina</h3>
  <p>Software Engineer & AI/ML Engineer</p>
  <a href="https://github.com/SudheerKonduboina">
    <img src="https://img.shields.io/badge/GitHub-SudheerKonduboina-181717?style=flat-square&logo=github" alt="GitHub" />
  </a>
  <a href="https://www.linkedin.com/in/sudheerkonduboina/">
    <img src="https://img.shields.io/badge/LinkedIn-Sudheer_Konduboina-0A66C2?style=flat-square&logo=linkedin" alt="LinkedIn" />
  </a>
</div>

---

<p align="center">
  <strong>© INSIGHT AI. All Rights Reserved.</strong>
</p>
