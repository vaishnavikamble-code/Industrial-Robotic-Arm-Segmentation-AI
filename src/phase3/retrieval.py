"""Retrieval utilities."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DIR = PROJECT_ROOT / "models" / "rag_database"

COLLECTION_NAME = "robotic_arm_audit"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 5


# ==========================================
# 2. INITIALIZE RETRIEVER
# ==========================================

class RoboticArmRetriever:

    def __init__(self):

        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                "Vector database not found. "
                "Run ingestion.py first."
            )

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        print("Retriever initialized successfully!")

    # ======================================
    # 3. SEARCH RELEVANT DOCUMENTS
    # ======================================

    def retrieve(self, question, top_k=TOP_K):

        if not question.strip():
            return []

        query_embedding = self.embedding_model.encode(
            question,
            convert_to_numpy=True
        )

        results = self.collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=min(
                top_k,
                self.collection.count()
            )
        )

        documents = results.get("documents", [[]])[0]

        distances = results.get("distances", [[]])[0]

        retrieved_context = []

        for document, distance in zip(documents, distances):

            retrieved_context.append({
                "content": document,
                "distance": float(distance)
            })

        return retrieved_context


# ==========================================
# 4. TEST RETRIEVER
# ==========================================

def main():

    retriever = RoboticArmRetriever()

    print("\nRobotic Arm RAG Retrieval Test")

    question = input(
        "\nAsk a question about your dataset or model: "
    )

    results = retriever.retrieve(question)

    print("\nRetrieved Information")
    print("=" * 50)

    if not results:
        print("No relevant information found.")

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("Distance:", round(result["distance"], 4))

        print("Content:", result["content"])


if __name__ == "__main__":
    main()
