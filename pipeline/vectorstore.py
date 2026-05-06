"""
Vector Store Module
Embeds chunks using sentence-transformers and stores them in ChromaDB.
Handles retrieval of top-k relevant chunks for a given query.
"""

import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict


# Use a lightweight but effective model — runs on CPU, no GPU needed
MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, collection_name: str = "truthlens_docs"):
        self.client = chromadb.Client()  # in-memory, no persistence needed
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=MODEL_NAME
        )
        # Reset collection if it exists (fresh per upload)
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
        )

    def add_chunks(self, chunks: List[Dict]):
        """
        Embed and store chunks in ChromaDB.
        
        Args:
            chunks: Output from chunker.chunk_text()
        """
        self.collection.add(
            documents=[c["text"] for c in chunks],
            metadatas=[{"page": c["page"], "chunk_id": c["chunk_id"]} for c in chunks],
            ids=[f"chunk_{c['chunk_id']}" for c in chunks],
        )

    def query(self, question: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve the top-k most relevant chunks for a question.
        
        Returns:
            List of dicts: [{"text": "...", "page": 1, "score": 0.85}, ...]
        """
        results = self.collection.query(
            query_texts=[question],
            n_results=min(top_k, self.collection.count()),
        )

        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "text": results["documents"][0][i],
                "page": results["metadatas"][0][i]["page"],
                "score": 1 - results["distances"][0][i],  # convert distance to similarity
            })

        return retrieved
