# Call Intelligence — Call Sentiment Analysis

A local system that ingests call transcripts, understands their meaning using embeddings, extracts sentiment tags, and lets you ask natural language questions across all your calls.

Built with Ollama (local LLMs), ChromaDB (vector database), and Gradio (UI). No OpenAI API key needed — runs entirely on your machine.

---

## What it does

- Chunks call transcripts into overlapping windows and embeds them using `nomic-embed-text`
- Extracts structured sentiment tags per call (score, emotion, topics, escalation) using `llama3.2`
- Stores everything in a local vector database so you can search by meaning, not keywords
- Answers natural language questions grounded in real call data via RAG

**Example questions you can ask:**
- "What are the top issues customers are calling about?"
- "Why are customers frustrated this month?"
- "Are customers escalating calls about billing?"

---

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) installed and running

---

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/yourusername/call-intelligence.git
cd call-intelligence
```

**2. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**3. Start Ollama and pull the required models**

```bash
ollama serve

# in a new terminal
ollama pull nomic-embed-text
ollama pull llama3.2
```

**4. Populate the database**

This downloads the dataset and ingests 300 calls into ChromaDB. Run once — takes 10-15 minutes depending on your machine.

```bash
python ingest_all.py
```

**5. Launch the app**

```bash
python app.py
```

Open the URL shown in your terminal (usually `http://127.0.0.1:7860`) and start asking questions.

---

## Dataset

Uses [CallCenterEN](https://huggingface.co/datasets/AIxBlock/92k-real-world-call-center-scripts-english) — 92k real-world call transcripts with PII redacted. Licensed under CC BY-NC 4.0.