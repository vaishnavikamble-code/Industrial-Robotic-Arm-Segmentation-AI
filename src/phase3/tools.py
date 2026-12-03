
from pathlib import Path
import json

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

COCO_FILE = PROJECT_ROOT / "data" / "annotations" / "coco_annotations.json"

HISTORY_FILE = (
    PROJECT_ROOT / "models" / "checkpoints" / "training_history.json"
)


def load_json(file_path):
    """Load JSON data from a file."""
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return None

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_dataset_summary():
    """Return dataset statistics."""
    data = load_json(COCO_FILE)

    if data is None:
        return

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    total_images = len(images)
    total_annotations = len(annotations)

    print("\n========== DATASET SUMMARY ==========")
    print("Total images:", total_images)
    print("Total annotations:", total_annotations)
    print("Total categories:", len(categories))

    if total_images:
        print(
            "Average annotations per image:",
            round(total_annotations / total_images, 2)
        )


def get_image_details(image_name):
    """Display annotations for a particular image."""
    data = load_json(COCO_FILE)

    if data is None:
        return

    image = next(
        (img for img in data.get("images", [])
         if img.get("file_name") == image_name),
        None
    )

    if image is None:
        print(f"\nImage not found: {image_name}")
        return

    image_annotations = [
        ann for ann in data.get("annotations", [])
        if ann.get("image_id") == image.get("id")
    ]

    print(f"\n========== DETAILS: {image_name} ==========")
    print("Width:", image.get("width"))
    print("Height:", image.get("height"))
    print("Annotation count:", len(image_annotations))

    for index, annotation in enumerate(image_annotations, start=1):
        print(f"\nAnnotation {index}")
        print("Bounding box:", annotation.get("bbox"))
        print("Area:", annotation.get("area"))
        print("Category ID:", annotation.get("category_id"))


def get_training_summary():
    """Display CNN training history."""
    history = load_json(HISTORY_FILE)

    if history is None:
        return

    print("\n========== TRAINING SUMMARY ==========")

    if isinstance(history, list):
        epochs = history
    elif isinstance(history, dict):
        epochs = history.get("history", history.get("epochs", []))
    else:
        epochs = []

    if not epochs:
        print("Training history format needs inspection.")
        print("Available data:", history)
        return

    print("Total recorded epochs:", len(epochs))

    if isinstance(epochs[0], dict):
        print("First epoch:", epochs[0])
        print("Last epoch:", epochs[-1])



def main():
    print("\nINDUSTRIAL ROBOTIC ARM AUDIT TOOLS")

    get_dataset_summary()

    # Automatically use the first image filename in COCO JSON
    data = load_json(COCO_FILE)

    if data and data.get("images"):
        first_image = data["images"][0]["file_name"]
        print("\nUsing image:", first_image)
        get_image_details(first_image)

    get_training_summary()


if __name__ == "__main__":
    main()
