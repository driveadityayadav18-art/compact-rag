# Compact-RAG 🥗

> **Dynamic Post-Retrieval Context Compression for Leaner, Faster, and Cheaper RAG Applications.**

Compact-RAG (formerly *Token-Diet*) is an intelligent context compression layer for Retrieval-Augmented Generation (RAG). By applying a two-stage hybrid post-retrieval pipeline—combining **BM25 lexical pre-filtering** with **Cross-Encoder semantic scoring**—Compact-RAG strips out irrelevant sentence filler from retrieved documents before sending the prompt to the LLM. 

The result? **Up to 70-90% token reduction**, dramatically lower LLM API costs, faster response times, and higher answer precision with zero hallucination.

---

## 🌟 Key Features

* **⚡ Hybrid 2-Stage Compression Pipeline**: 
  1. **Fast BM25 Filtering**: Swiftly screens candidate sentences across retrieved document chunks.
  2. **Cross-Encoder Precision Re-scoring**: Evaluates fine-grained semantic relevance using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
* **🏁 Naive RAG vs. Compressed RAG Race**: Side-by-side execution engine comparing context length, token count, response latency, and generation quality in real-time.
* **📥 Multi-Source Document Ingestion**: 
  * Bundled sample documents (Product Specs, HR Policies, Research Papers).
  * Direct custom text file (`.txt`) upload.
  * Web scraper mode for URL content extraction.
* **📊 Live Metrics & Cost Calculator**: Integrated dashboard projecting token savings across popular LLMs (*Llama-3, GPT-4o, Claude 3.5 Sonnet*) and running batch benchmark suites.

---

## 🏗️ Architecture & Workflow

```mermaid
flowchart LR
    A[User Query] --> B[ChromaDB Vector Store]
    B -->|Top-K Chunks| C[Sentence Tokenizer]
    C --> D[BM25 Lexical Pre-filter]
    D -->|Top Candidates| E[Cross-Encoder Semantic Rescorer]
    E -->|Filtered Sentences| F[Lean Context Prompt]
    F --> G[LLM - Groq / Llama 3]
```

1. **Retrieval**: ChromaDB retrieves dense top-$k$ text chunks using `all-MiniLM-L6-v2` embeddings.
2. **Sentence Tokenization**: Retrieved chunks are broken into discrete sentences via `nltk`.
3. **Hybrid Filtering**: BM25 selects the top $N$ relevant sentences, and the Cross-Encoder scores candidates against the query intent.
4. **Context Assembly**: Only sentences exceeding the configurable relevance threshold are retained and sent to the LLM.

---

## 🚀 Quickstart: Running Locally

Follow these steps to set up and run Compact-RAG on your local machine.

### 1. Prerequisites

* Python 3.9+ installed.
* A free [Groq API Key](https://console.groq.com/) (used for fast LLM inference with Llama 3).

### 2. Clone the Repository

```bash
git clone https://github.com/driveadityayadav18-art/compact-rag.git
cd compact-rag
```

### 3. Create & Activate a Virtual Environment

* **On macOS/Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **On Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

> *Note: First-time setup downloads lightweight model weights for `sentence-transformers` and `cross-encoder` (~200 MB).*

### 5. Environment Configuration

Copy the example environment file and add your Groq API key:

```bash
cp .env.example .env
```

Open `.env` in any text editor and paste your API key:
```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

### 6. Launch the App

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📖 How to Use the Application

### Step 1: Ingest Documents 📥
* Go to the **Ingest** tab.
* Click **"Load sample documents"** to load the included test files, or upload your own `.txt` files / scrape a website URL.

### Step 2: Run the Query + Race ⚡
* Switch to the **Query + Race** tab.
* Select a sample question or type a custom query.
* Adjust the **Compression Threshold** slider (default: `0.10`).
* Click **Run Race** to view the **Naive RAG** (full context) vs **Compressed RAG** (lean context) performance side-by-side.

### Step 3: Analyze Metrics & Savings 📊
* Open the **Metrics Dashboard** tab to view token reduction percentages, side-by-side latency comparisons, and projected monthly API cost savings.
* Run the **Benchmark Suite** to evaluate average compression metrics across multiple queries.

---

## 📂 Project Structure

```
compact-rag/
├── app.py                 # Streamlit web application interface
├── compress.py            # Core 2-stage BM25 + Cross-Encoder compression engine
├── ingest.py              # ChromaDB vector store ingestion & embeddings
├── retrieve.py            # Vector similarity search retriever
├── generate.py            # Groq API client for LLM response generation
├── fetch_url.py           # Web scraping & HTML-to-text extractor
├── metrics.py             # Token counter, timer & benchmark logger
├── pricing.py             # Model pricing & cost projection calculations
├── data/                  # Sample text documents for quick testing
├── requirements.txt       # Python dependency list
├── .env.example           # Template for environment variables
└── README.md              # Project documentation
```

---

## ⚙️ Customization & Advanced Settings

* **Changing the Cross-Encoder Model**: You can swap `cross-encoder/ms-marco-MiniLM-L-6-v2` in `compress.py` for any HuggingFace CrossEncoder model.
* **Adjusting Candidate Pool Size**: Modify `bm25_top_n` in `compress_chunks()` within `compress.py` to balance compression speed vs sentence recall.
* **Switching LLMs**: Update the model parameter in `generate.py` (e.g., `llama-3.3-70b-versatile` or `llama3-8b-8192`).

---

## 🤝 Contributing & Feedback

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request to help improve Compact-RAG.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

