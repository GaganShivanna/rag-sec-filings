import re
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.65


def is_numeric_table(content: str) -> bool:
    words = content.split()
    if not words:
        return True
    numeric_count = sum(
        1 for w in words
        if any(c.isdigit() for c in w) or w in ['%', '$', '—', '-']
    )
    return (numeric_count / len(words)) >= 0.4


def score_claim_against_context(claim, context, nli_pipeline):
    try:
        result = nli_pipeline(
            {"text": context, "text_pair": claim},
            truncation=True, max_length=512
        )
        if isinstance(result, list):
            result = result[0]
        label = result["label"].lower()
        score = result["score"]
        verdict = "SUPPORTED" if label == "entailment" else \
                  "CONTRADICTED" if label == "contradiction" else "UNVERIFIABLE"
        return {"claim": claim, "verdict": verdict, "confidence": score}
    except Exception as e:
        logger.error(f"NLI error: {e}")
        return {"claim": claim, "verdict": "UNVERIFIABLE", "confidence": 0.0}


def score_claim_against_all_chunks(claim, chunks, nli_pipeline):
    best_supported = best_contradiction = best_neutral = None
    for chunk in chunks:
        result = score_claim_against_context(
            claim, chunk["content"][:500], nli_pipeline
        )
        if result["verdict"] == "SUPPORTED":
            if not best_supported or result["confidence"] > best_supported["confidence"]:
                best_supported = result
        elif result["verdict"] == "CONTRADICTED":
            if not is_numeric_table(chunk["content"]):
                if not best_contradiction or result["confidence"] > best_contradiction["confidence"]:
                    best_contradiction = result
        else:
            if not best_neutral or result["confidence"] > best_neutral["confidence"]:
                best_neutral = result
    return best_supported or best_contradiction or best_neutral or \
           {"claim": claim, "verdict": "UNVERIFIABLE", "confidence": 0.0}


def split_into_claims(answer: str) -> list[str]:
    answer = re.sub(r'\[Source \d+\]', '', answer).strip()
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    return [s.strip() for s in sentences
            if len(s.strip()) >= 30
            and not s.strip().startswith("Sources:")
            and not s.strip().startswith("[Source")]


def score_answer(answer: str, chunks: list[dict], nli_pipeline) -> dict:
    claims = split_into_claims(answer)
    if not claims:
        return {"verdict": "PASS", "confidence": 1.0, "claim_results": [],
                "should_refuse": False, "reason": "No verifiable claims found",
                "support_rate": 1.0, "stats": {}}

    logger.info(f"Scoring {len(claims)} claims against {len(chunks)} chunks...")
    claim_results = []
    for claim in claims:
        result = score_claim_against_all_chunks(claim, chunks, nli_pipeline)
        claim_results.append(result)
        logger.info(f"  [{result['verdict']}] ({result['confidence']:.2f}) {claim[:80]}...")

    total = len(claim_results)
    supported = sum(1 for r in claim_results if r["verdict"] == "SUPPORTED")
    contradicted = sum(1 for r in claim_results if r["verdict"] == "CONTRADICTED")
    unverifiable = sum(1 for r in claim_results if r["verdict"] == "UNVERIFIABLE")
    support_rate = supported / total if total > 0 else 0
    avg_confidence = sum(r["confidence"] for r in claim_results) / total

    if contradicted > 0:
        verdict, should_refuse, reason = "FAIL", True, f"Found {contradicted} contradicted claim(s)"
    elif supported > 0:
        verdict, should_refuse, reason = "PASS", False, f"{supported}/{total} claims supported"
    elif unverifiable == total:
        verdict, should_refuse, reason = "WARN", False, "Claims unverifiable from context"
    else:
        verdict, should_refuse, reason = "FAIL", True, f"Insufficient support: {supported}/{total} claims verified"

    return {
        "verdict": verdict, "confidence": avg_confidence,
        "support_rate": support_rate, "claim_results": claim_results,
        "should_refuse": should_refuse, "reason": reason,
        "stats": {"total_claims": total, "supported": supported,
                  "contradicted": contradicted, "unverifiable": unverifiable}
    }