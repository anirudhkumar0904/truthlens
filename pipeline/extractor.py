"""
PDF Text Extraction Module
Extracts text from uploaded PDFs page-by-page using PyPDF2.
"""

from PyPDF2 import PdfReader
from typing import List, Dict


def extract_text(pdf_path: str) -> List[Dict]:
    """
    Extract text from each page of a PDF.
    
    Returns:
        List of dicts: [{"page": 1, "text": "..."}, ...]
    """
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({
                "page": i + 1,
                "text": text.strip()
            })

    if not pages:
        raise ValueError("No text could be extracted from this PDF. It may be scanned/image-based.")

    return pages


def get_full_text(pages: List[Dict]) -> str:
    """Combine all pages into a single string."""
    return "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)
