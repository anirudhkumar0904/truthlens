"""
Text Chunking Module
Splits extracted text into overlapping chunks for embedding and retrieval.
"""

from typing import List, Dict


def chunk_text(
    pages: List[Dict],
    chunk_size: int = 500,
    overlap: int = 50
) -> List[Dict]:
    """
    Split page text into word-level chunks with overlap.
    
    Args:
        pages: Output from extractor.extract_text()
        chunk_size: Number of words per chunk
        overlap: Number of overlapping words between consecutive chunks
    
    Returns:
        List of dicts: [{"text": "...", "page": 1, "chunk_id": 0}, ...]
    """
    chunks = []
    chunk_id = 0

    for page_data in pages:
        page_num = page_data["page"]
        words = page_data["text"].split()

        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            if len(chunk_text.strip()) > 30:  # skip tiny fragments
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_id": chunk_id,
                })
                chunk_id += 1

            start += chunk_size - overlap

    return chunks
