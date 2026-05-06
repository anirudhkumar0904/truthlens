"""
Fact-Checking Module (LLM #2)
Breaks an answer into individual claims and verifies each against source chunks.
Returns verdicts: SUPPORTED / PARTIAL / HALLUCINATED.
"""

import json
from typing import List, Dict
from pipeline.generator import call_llm


FACTCHECK_PROMPT = """You are a rigorous fact-checker. You will receive:
1. An AI-generated answer
2. The source document chunks the answer was based on

Your job:
- Break the answer into individual factual claims (each claim = one distinct assertion)
- Check each claim against the source chunks
- Classify each as:
  * SUPPORTED — directly stated or clearly implied in the source
  * PARTIAL — partially supported, or the answer slightly distorts what the source says
  * HALLUCINATED — not found anywhere in the source chunks

Respond ONLY with valid JSON, no markdown, no backticks, no preamble:
[
  {
    "claim": "the specific claim text",
    "verdict": "SUPPORTED",
    "explanation": "brief reason for this verdict",
    "source_page": 3
  }
]

If source_page cannot be determined, use null."""


def fact_check(answer: str, retrieved_chunks: List[Dict]) -> List[Dict]:
    """
    Fact-check an answer against source chunks.
    
    Args:
        answer: Generated answer from LLM #1
        retrieved_chunks: The chunks used to generate the answer
    
    Returns:
        List of claim verdicts:
        [{"claim": "...", "verdict": "SUPPORTED|PARTIAL|HALLUCINATED",
          "explanation": "...", "source_page": int|None}]
    """
    context = "\n\n".join(
        f"[Chunk from Page {c['page']}]:\n{c['text']}"
        for c in retrieved_chunks
    )

    user_message = f"""Answer to fact-check:
{answer}

Source document chunks:
{context}"""

    raw = call_llm(FACTCHECK_PROMPT, user_message)

    # Parse JSON — handle common LLM formatting quirks
    try:
        cleaned = raw.strip()
        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        claims = json.loads(cleaned)
    except (json.JSONDecodeError, IndexError):
        # Fallback: treat entire answer as one unverifiable claim
        claims = [{
            "claim": answer,
            "verdict": "PARTIAL",
            "explanation": "Could not decompose into individual claims for verification.",
            "source_page": None,
        }]

    return claims


def compute_trust_score(claims: List[Dict]) -> float:
    """
    Compute overall trust score.
    SUPPORTED = 1.0, PARTIAL = 0.5, HALLUCINATED = 0.0
    """
    if not claims:
        return 0.0

    score_map = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "HALLUCINATED": 0.0}
    total = sum(score_map.get(c.get("verdict", ""), 0.0) for c in claims)
    return round(total / len(claims), 2)
