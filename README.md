# RAG Pipeline with Hallucination Detection
### SEC 10-K Financial Document Intelligence System

> Query real SEC filings in natural language. Get grounded answers. Catch hallucinations sentence-by-sentence.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=flat-square&logo=openai&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-00C3A0?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## What This Is

Most RAG tutorials show you how to retrieve documents and generate an answer. Almost none show you what happens when the answer is **wrong**.

This system detects when it is.

A production RAG pipeline built over **15 real SEC 10-K filings** (AAPL, MSFT, GOOGL, AMZN, NVDA — 2023 to 2025) with a sentence-level hallucination detection layer that verifies every generated claim against retrieved source context using **DeBERTa NLI**.

If the model makes a claim the source documents contradict — it refuses to answer.

---

## Architecture

```mermaid
flowchart TB
    subgraph offline["Offline: runs once"]
        edgar["SEC EDGAR<br/>15 10-K filings"] --> loader["Loader<br/>strips HTML and XBRL"]
        loader --> chunker["Semantic chunker"]
        chunker --> embedder["OpenAI embeddings<br/>3072 dimensions"]
    end
    embedder --> pinecone[("Pinecone<br/>4,975 vectors")]
    ui["React UI"] --> api["FastAPI<br/>POST /query"]
    api --> retrieve
    subgraph online["Online: every question"]
        retrieve["Retrieve 20 chunks"] --> mmr["MMR rerank<br/>keep a varied 8"]
        mmr --> llm["GPT-4o-mini<br/>answers with sources"]
        llm --> nli["DeBERTa NLI<br/>checks every sentence"]
    end
    pinecone --> retrieve
    nli -->|"verdict"| ui

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef other fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class loader,chunker,retrieve,mmr,nli own
    class edgar,embedder,pinecone,ui,api,llm other
    style offline fill:transparent,stroke:#2563eb
    style online fill:transparent,stroke:#2563eb
```

### How an answer is judged

```mermaid
flowchart TB
    answer["Generated answer"] --> split["Split into sentences"]
    split --> score["Compare each with the<br/>retrieved filing text"]
    score --> bad{"Any sentence<br/>contradicted?"}
    bad -->|"yes"| fail["FAIL<br/>refuse to answer"]
    bad -->|"no"| good{"Any sentence<br/>supported?"}
    good -->|"yes"| pass["PASS<br/>show the answer"]
    good -->|"no"| warn["WARN<br/>show with a warning"]

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef other fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class split,score,bad,good own
    class answer,fail,pass,warn other
```

---

## Demo

```
Query: "What was NVIDIA's data center revenue growth in 2025?"

Answer: NVIDIA's Data Center revenue for fiscal year 2025 was up 142%
        from a year ago [Source 1].

Verdict: ⚠ WARN — Claims unverifiable from context
Claim:   "...was up 142% from a year ago"  →  UNVERIFIABLE (0.999)

---

Query: "NVIDIA's data center revenue was $500 billion in 2025"  ← fake

Verdict: ✗ FAIL — Found 1 contradicted claim(s)
Claim:   "$500 billion..."  →  CONTRADICTED (0.996)
```

---

## Key Engineering Decisions

### 1. iXBRL Extraction
SEC filings use Inline XBRL — financial machine-readable data embedded inside human-readable HTML. Naive parsing extracts thousands of XML namespace declarations instead of financial narrative.

**Solution:** Locate `TYPE>10-K` in SGML headers → cut before `TYPE>EX-` exhibits → decompose `ix:header`, `ix:hidden`, `xbrli:*` tags → unwrap inline `ix:nonFraction` tags to preserve text → filter lines containing XBRL namespace prefixes.

### 2. MMR Reranking
Naive top-k retrieval returns nearly identical chunks from adjacent filing sections, wasting context window tokens.

**Solution:** Maximal Marginal Relevance iteratively selects chunks maximizing `Relevance(chunk, query) − λ × Similarity(chunk, already_selected)` where `λ = 0.3`.

### 3. Numeric Table False Contradictions
Percentage tables surviving HTML cleaning (`Revenue 100.0% 100.0% Cost 28.9%`) produced false CONTRADICTION signals — DeBERTa interpreted percentages as dollar amounts conflicting with generated claims.

**Solution:** Asymmetric filter: chunks where >40% of tokens are numeric are excluded from contradiction scoring only. Entailment scoring still uses them (a chunk showing "142%" supports a claim about "142% growth").

### 4. Hallucination Thresholds
```
PASS  →  ≥1 claim SUPPORTED, 0 contradictions  →  show answer
WARN  →  0 supported, 0 contradicted           →  show with warning
FAIL  →  ≥1 claim CONTRADICTED                 →  refuse answer
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Embeddings | OpenAI `text-embedding-3-large` (3072 dims) |
| Vector DB | Pinecone (Dense index, Cosine similarity) |
| LLM | GPT-4o-mini (temperature 0.1) |
| NLI Model | `cross-encoder/nli-deberta-v3-base` |
| Retrieval | LangChain + custom MMR |
| Backend | FastAPI + uvicorn |
| Frontend | React 19 + TypeScript |
| Data | SEC EDGAR (`sec-edgar-downloader`) |

---

## Project Structure

```
rag-sec-filings/
├── src/
│   ├── ingestion/
│   │   ├── loader.py          # SEC filing loader + iXBRL cleaner
│   │   ├── chunker.py         # Fixed + semantic chunking strategies
│   │   └── embedder.py        # Embedding pipeline + Pinecone upsert
│   ├── retrieval/
│   │   └── query_engine.py    # Pinecone ANN search + MMR reranking
│   ├── generation/
│   │   └── generator.py       # Prompt builder + GPT-4o-mini
│   ├── hallucination/
│   │   └── nli_scorer.py      # DeBERTa NLI claim verification
│   └── api/
│       └── main.py            # FastAPI endpoints
├── frontend/
│   └── src/App.tsx            # React UI (dark/light theme)
├── notebooks/
│   ├── download_filings.py    # SEC EDGAR downloader
│   ├── test_loader.py
│   ├── test_chunker.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── run_ingestion.py       # Full ingestion pipeline
├── data/raw/                  # SEC filings (gitignored)
└── requirements.txt
```

---

## Setup

### Prerequisites
- Python 3.11+
- Node.js 18+
- OpenAI API key
- Pinecone account (free tier — 100K vectors)

### 1. Clone and install

```bash
git clone https://github.com/GaganShivanna/rag-sec-filings.git
cd rag-sec-filings
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk-...
PINECONE_INDEX_NAME=sec-filings-rag
NLI_API_URL=          # optional — leave blank to run NLI locally
```

### 3. Create Pinecone index

Go to [pinecone.io](https://pinecone.io) → Create Index:
- Name: `sec-filings-rag`
- Dimensions: `3072`
- Metric: `Cosine`
- Cloud: AWS us-east-1

### 4. Download SEC filings

```bash
PYTHONPATH=. python notebooks/download_filings.py
```

Downloads 15 10-K filings for AAPL, MSFT, GOOGL, AMZN, NVDA (last 3 years each).

### 5. Run ingestion pipeline

```bash
PYTHONPATH=. python notebooks/run_ingestion.py
```

Chunks, embeds, and indexes all filings into Pinecone. Takes ~5-8 minutes. Cost: ~$0.06.

### 6. Start the API

```bash
PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --reload --port 8000
```

### 7. Start the frontend

```bash
cd frontend
npm install
npm start
```

Open [http://localhost:3000](http://localhost:3000)

---

## API Reference

### `POST /query`

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What were Apple biggest risk factors in 2025?",
    "ticker_filter": "AAPL",
    "top_k": 8
  }'
```

**Response:**
```json
{
  "question": "...",
  "answer": "Apple's biggest risk factors...",
  "sources": ["AAPL 10-K"],
  "hallucination_verdict": "PASS",
  "support_rate": 0.5,
  "should_refuse": false,
  "reason": "4/8 claims supported",
  "claim_results": [
    {
      "claim": "Apple must successfully manage...",
      "verdict": "SUPPORTED",
      "confidence": 0.847
    }
  ],
  "model": "gpt-4o-mini",
  "usage": { "prompt_tokens": 1861, "completion_tokens": 298 }
}
```

### `GET /health`
```json
{ "status": "ok", "nli_mode": "local" }
```

### `GET /tickers`
```json
{
  "tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
  "filing_type": "10-K",
  "years": "2023-2025"
}
```

---

## Example Queries

| Query | Ticker Filter | Expected Verdict |
|-------|--------------|-----------------|
| What were Apple's biggest risk factors in fiscal year 2025? | AAPL | PASS/WARN |
| What was NVIDIA's data center revenue growth in 2025? | NVDA | WARN |
| How did Microsoft describe its AI strategy? | MSFT | PASS |
| What supply chain risks did Amazon highlight? | AMZN | PASS |
| Did Apple acquire Tesla in 2024? | AAPL | FAIL (hallucination caught) |
| NVIDIA revenue was $500 billion in 2025 | NVDA | FAIL (contradiction 0.99) |

---

## Running NLI on Colab (Recommended for GPU)

The DeBERTa NLI model is slow on CPU (~3-5s per claim). For faster scoring, run it on Colab and expose via ngrok:

```python
# In Google Colab
!pip install transformers torch fastapi uvicorn pyngrok -q

from transformers import pipeline
from fastapi import FastAPI
from pyngrok import ngrok
import uvicorn, threading

nli = pipeline("text-classification",
               model="cross-encoder/nli-deberta-v3-base",
               device=0)

app = FastAPI()

@app.post("/nli")
def score(payload: dict):
    return nli({"text": payload["context"], "text_pair": payload["claim"]},
               truncation=True, max_length=512)

public_url = ngrok.connect(8000)
print("NLI API URL:", public_url)

threading.Thread(
    target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000)
).start()
```

Then set `NLI_API_URL=<ngrok_url>` in your `.env`.

---

## Dataset

| Company | Ticker | Filings |
|---------|--------|---------|
| Apple Inc. | AAPL | 10-K 2023, 2024, 2025 |
| Microsoft Corp. | MSFT | 10-K 2023, 2024, 2025 |
| Alphabet Inc. | GOOGL | 10-K 2023, 2024, 2025 |
| Amazon.com Inc. | AMZN | 10-K 2023, 2024, 2025 |
| NVIDIA Corp. | NVDA | 10-K 2023, 2024, 2025 |

All filings sourced from [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar) via `sec-edgar-downloader`.

---

## Limitations

- **NLI arithmetic blindness** — DeBERTa cannot verify claims requiring mathematical inference (e.g. computed revenue figures). It only checks textual entailment.
- **MMR similarity approximation** — Current implementation uses Jaccard word overlap as a proxy for chunk similarity. Ideal: cosine similarity of embedding vectors stored locally.
- **Chunk coverage** — 4,975 chunks from 15 filings is a proof of concept. Production would require 50K+ filings.
- **Local NLI latency** — 3-5 seconds per claim on CPU. Use Colab GPU endpoint for production.

---

## Roadmap

- [ ] Hybrid retrieval (BM25 + dense vectors) for improved recall on exact figures
- [ ] Cross-encoder reranking replacing MMR
- [ ] Redis caching for frequent queries
- [ ] Prometheus + Grafana monitoring dashboard
- [ ] Confidence calibration on held-out evaluation set
- [ ] Expand to 10-Q quarterly filings and earnings call transcripts

---

## Author

**Gagan Shivanna**
MS Computer Science · University of Southern California

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/gagshiv)
[![GitHub](https://img.shields.io/badge/GitHub-GaganShivanna-181717?style=flat-square&logo=github)](https://github.com/GaganShivanna)

---

*© 2026 Gagan Shivanna. All rights reserved.*
