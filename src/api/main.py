import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Request / Response Models ─────────────────────────────

class QueryRequest(BaseModel):
    question: str
    ticker_filter: str = None   # optional — restrict to one company
    top_k: int = 8


class ClaimResult(BaseModel):
    claim: str
    verdict: str        # SUPPORTED / CONTRADICTED / UNVERIFIABLE
    confidence: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    hallucination_verdict: str      # PASS / WARN / FAIL
    support_rate: float
    should_refuse: bool
    reason: str
    claim_results: list[ClaimResult]
    model: str
    usage: dict


# ── App Setup ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load heavy resources once at startup.
    NLI model takes 30-60 seconds to load —
    we don't want this happening per request.
    """
    logger.info("Starting up — loading NLI model...")
    
    nli_api_url = os.getenv("NLI_API_URL")
    
    if nli_api_url:
        # Production: use Colab ngrok endpoint
        logger.info(f"Using remote NLI API: {nli_api_url}")
        app.state.nli_pipeline = None
        app.state.nli_api_url = nli_api_url
    else:
        # Local: load model directly
        try:
            from transformers import pipeline
            app.state.nli_pipeline = pipeline(
                "text-classification",
                model="cross-encoder/nli-deberta-v3-base",
                device=-1
            )
            app.state.nli_api_url = None
            logger.info("NLI model loaded locally")
        except Exception as e:
            logger.warning(f"Could not load NLI model: {e}. Hallucination scoring disabled.")
            app.state.nli_pipeline = None
            app.state.nli_api_url = None

    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="SEC RAG API with Hallucination Detection",
    description="Query SEC 10-K filings with grounded answers and hallucination scoring",
    version="1.0.0",
    lifespan=lifespan
)

# Allow React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check — used by monitoring."""
    return {
        "status": "ok",
        "nli_mode": "remote" if app.state.nli_api_url else
                    "local" if app.state.nli_pipeline else "disabled"
    }


@app.get("/tickers")
def get_tickers():
    """Return list of available company tickers."""
    return {
        "tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
        "filing_type": "10-K",
        "years": "2023-2025"
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Main endpoint — query SEC filings and get a grounded answer.

    Flow:
    1. Retrieve relevant chunks from Pinecone
    2. Generate answer with GPT-4
    3. Score answer for hallucination with DeBERTa NLI
    4. Return answer with verdict and per-claim scores
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if len(request.question) > 500:
        raise HTTPException(status_code=400, detail="Question too long (max 500 chars)")

    logger.info(f"Query received: '{request.question[:80]}'")

    # Step 1 + 2 — retrieve and generate
    from src.generation.generator import query_pipeline
    result = query_pipeline(
        query=request.question,
        top_k=request.top_k,
        ticker_filter=request.ticker_filter
    )

    answer = result["answer"]
    chunks = result["chunks_used"]

    # Step 3 — hallucination scoring
    hallucination_result = {
        "verdict": "DISABLED",
        "support_rate": 0.0,
        "should_refuse": False,
        "reason": "NLI scoring not available",
        "claim_results": []
    }

    if app.state.nli_pipeline:
        from src.hallucination.nli_scorer import score_answer
        hallucination_result = score_answer(answer, chunks, app.state.nli_pipeline)
    elif app.state.nli_api_url:
        hallucination_result = score_via_api(answer, chunks, app.state.nli_api_url)

    # If hallucination detected — override answer
    if hallucination_result["should_refuse"]:
        answer = (
            "I cannot verify this answer against the provided SEC filings. "
            "Please rephrase your question or consult the original documents."
        )

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=result.get("sources", []),
        hallucination_verdict=hallucination_result["verdict"],
        support_rate=hallucination_result["support_rate"],
        should_refuse=hallucination_result["should_refuse"],
        reason=hallucination_result["reason"],
        claim_results=[
            ClaimResult(
                claim=r["claim"],
                verdict=r["verdict"],
                confidence=r["confidence"]
            )
            for r in hallucination_result.get("claim_results", [])
        ],
        model=result.get("model", "gpt-4o-mini"),
        usage=result.get("usage", {})
    )


def score_via_api(answer: str, chunks: list[dict], api_url: str) -> dict:
    """
    Call remote Colab NLI API for hallucination scoring.
    Used when NLI model isn't loaded locally.
    """
    import requests
    from src.hallucination.nli_scorer import split_into_claims

    claims = split_into_claims(answer)
    claim_results = []

    for claim in claims:
        best_result = None
        for chunk in chunks[:5]:  # limit API calls
            try:
                resp = requests.post(
                    f"{api_url}/nli",
                    json={"claim": claim, "context": chunk["content"][:500]},
                    timeout=10
                )
                result = resp.json()
                if best_result is None or result.get("score", 0) > best_result.get("confidence", 0):
                    label = result[0]["label"].lower() if isinstance(result, list) else result["label"].lower()
                    score = result[0]["score"] if isinstance(result, list) else result["score"]
                    verdict = "SUPPORTED" if label == "entailment" else \
                              "CONTRADICTED" if label == "contradiction" else "UNVERIFIABLE"
                    best_result = {"claim": claim, "verdict": verdict, "confidence": score}
            except Exception as e:
                logger.error(f"Remote NLI call failed: {e}")

        if best_result:
            claim_results.append(best_result)

    total = len(claim_results)
    supported = sum(1 for r in claim_results if r["verdict"] == "SUPPORTED")
    contradicted = sum(1 for r in claim_results if r["verdict"] == "CONTRADICTED")
    support_rate = supported / total if total > 0 else 0

    if contradicted > 0:
        verdict, should_refuse, reason = "FAIL", True, f"Found {contradicted} contradicted claim(s)"
    elif supported > 0:
        verdict, should_refuse, reason = "PASS", False, f"{supported}/{total} claims supported"
    else:
        verdict, should_refuse, reason = "WARN", False, "Claims unverifiable from context"

    return {
        "verdict": verdict, "support_rate": support_rate,
        "should_refuse": should_refuse, "reason": reason,
        "claim_results": claim_results,
        "stats": {"total_claims": total, "supported": supported,
                  "contradicted": contradicted}
    }