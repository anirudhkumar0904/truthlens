"""
Answer Generation Module (LLM #1)
Takes retrieved chunks + user question, generates a grounded answer.
Supports Groq (default), Ollama (local), and OpenAI.
"""

import os
import json
import requests
from typing import List, Dict

# ─── Provider config ─────────────────────────────────────────────────────────
# Set TRUTHLENS_PROVIDER to "groq", "ollama", or "openai"
# For Groq: set GROQ_API_KEY, optionally GROQ_MODEL (default: llama-3.3-70b-versatile)
# For Ollama: set OLLAMA_MODEL (default: llama3.1)
# For OpenAI: set OPENAI_API_KEY and optionally OPENAI_MODEL (default: gpt-4o-mini)

PROVIDER = os.getenv("TRUTHLENS_PROVIDER", "groq")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE = "https://api.groq.com/openai/v1"


SYSTEM_PROMPT = """You are a precise research assistant. Answer the user's question using ONLY the provided document context.

Rules:
- Be specific and cite details from the text
- If the context doesn't contain enough information, say so explicitly
- Do NOT make up information or draw from outside knowledge
- Keep your answer concise: 3-6 sentences
- Reference specific details (numbers, names, dates) from the source"""


def _call_groq(system: str, user: str) -> str:
    """Call Groq API (OpenAI-compatible endpoint)."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=GROQ_BASE,
    )
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        max_tokens=800,
    )
    return response.choices[0].message.content


def _call_ollama(system: str, user: str) -> str:
    """Call local Ollama instance."""
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _call_openai(system: str, user: str) -> str:
    """Call OpenAI API."""
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        max_tokens=800,
    )
    return response.choices[0].message.content


def call_llm(system: str, user: str) -> str:
    """Route to the configured LLM provider."""
    if PROVIDER == "groq":
        return _call_groq(system, user)
    elif PROVIDER == "openai":
        return _call_openai(system, user)
    else:
        return _call_ollama(system, user)


def generate_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Generate an answer grounded in retrieved document chunks.
    
    Args:
        question: User's question
        retrieved_chunks: Output from vectorstore.query()
    
    Returns:
        Generated answer string
    """
    context = "\n\n".join(
        f"[Chunk {i+1}, Page {c['page']}]:\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )

    user_message = f"""Document context:
{context}

Question: {question}"""

    return call_llm(SYSTEM_PROMPT, user_message)
