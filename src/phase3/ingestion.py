
"""Document and data ingestion for the Robotic Arm AI Auditor."""

from pathlib import Path
import json

import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_FILE = (
    PROJECT_ROOT / "data" / "annotations" / "coco_annotations.json"
)

TRAINING_HISTORY = (
    PROJECT_ROOT / "models" / "checkpoints" / "training_history.json"
)

CHROMA_DIR = PROJECT_ROOT / "models" / "rag_database"

COLLECTION_NAME = "robotic_arm_audit"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ==========================================
# 2. LOAD JSON
# ==========================================

def load_json_file(file_path):

    if not file_path.exists():
        print(f"File not found: {file_path}")
        return None

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 3. CREATE SEARCHABLE DOCUMENTS
# ==========================================

def create_documents():

    documents = []

    coco_data = load_json_file(ANNOTATION_FILE)

    if coco_data is None:
        return documents

    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])
    categories = coco_data.get("categories", [])

    # Dataset summary
    documents.append(
        f"Dataset summary. "
        f"Total images: {len(images)}. "
        f"Total annotations: {len(annotations)}. "
        f"Total categories: {len(categories)}."
    )

    # One dedicated document for every image
    for image in images:

        image_annotations = [
            ann for ann in annotations
            if ann.get("image_id") == image.get("id")
        ]

        filename = Path(image["file_name"]).name

        image_text = (
            f"Image filename: {filename}. "
            f"Image ID: {image['id']}. "
            f"Width: {image['width']}. "
            f"Height: {image['height']}. "
            f"Number of annotations: {len(image_annotations)}."
        )

        documents.append(image_text)

        # One dedicated document for every annotation
        for index, annotation in enumerate(
            image_annotations, start=1
        ):

            bbox = annotation.get("bbox", [])
            area = annotation.get("area", 0)
            category_id = annotation.get("category_id", 0)

            annotation_text = (
                f"Annotation details for image {filename}. "
                f"Image ID: {image['id']}. "
                f"Annotation number: {index}. "
                f"Bounding box coordinates: {bbox}. "
                f"Bounding box x: {bbox[0] if len(bbox) > 0 else 'unknown'}. "
                f"Bounding box y: {bbox[1] if len(bbox) > 1 else 'unknown'}. "
                f"Bounding box width: {bbox[2] if len(bbox) > 2 else 'unknown'}. "
                f"Bounding box height: {bbox[3] if len(bbox) > 3 else 'unknown'}. "
                f"Area: {area}. "
                f"Category ID: {category_id}."
            )

            documents.append(annotation_text)

    # Training history
    history = load_json_file(TRAINING_HISTORY)

    if history is not None:

        documents.append(
            "CNN training history and model performance metrics: "
            + json.dumps(history, ensure_ascii=False)
        )

    return documents


# ==========================================
# 4. CREATE VECTOR DATABASE
# ==========================================

def create_vector_database(documents):

    if not documents:
        print("No documents available for indexing.")
        return

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("\nGenerating embeddings...")

    embeddings = embedding_model.encode(
        documents,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Remove old records before rebuilding
    existing = collection.get()

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    ids = [
        f"robotic_arm_document_{i}"
        for i in range(len(documents))
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist()
    )

    print("\nVector database created successfully!")
    print("Total records stored:", len(documents))
    print("Database location:", CHROMA_DIR)


# ==========================================
# 5. MAIN
# ==========================================

def main():

    print("=" * 45)
    print("ROBOTIC ARM RAG DATA INGESTION")
    print("=" * 45)

    documents = create_documents()

    print("\nDocuments created:", len(documents))

    create_vector_database(documents)


if __name__ == "__main__":
    main()
