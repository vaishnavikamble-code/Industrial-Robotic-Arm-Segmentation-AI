"""Image preprocessing pipeline."""

from pathlib import Path
import json

from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_FILE = PROCESSED_DIR / "preprocessing_report.json"

TARGET_SIZE = (1024, 1024)

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==========================================
# PREPROCESS ONE IMAGE
# ==========================================

def preprocess_image(image_path, output_path):

    try:
        with Image.open(image_path) as image:

            # Correct image orientation
            image = ImageOps.exif_transpose(image)

            # Convert image to RGB
            image = image.convert("RGB")

            original_width, original_height = image.size

            # Resize while preserving aspect ratio
            image.thumbnail(
                TARGET_SIZE,
                Image.Resampling.LANCZOS
            )

            # Save processed image
            image.save(
                output_path,
                format="JPEG",
                quality=95,
                optimize=True
            )

            return {
                "filename": output_path.name,
                "original_filename": image_path.name,
                "original_width": original_width,
                "original_height": original_height,
                "processed_width": image.width,
                "processed_height": image.height,
                "status": "success"
            }

    except (UnidentifiedImageError, OSError, ValueError) as error:

        print(f"\nCould not process {image_path.name}: {error}")

        return {
            "original_filename": image_path.name,
            "status": "failed",
            "error": str(error)
        }


# ==========================================
# PROCESS DATASET
# ==========================================

def main():

    print("=" * 50)
    print("INDUSTRIAL ROBOTIC ARM IMAGE PREPROCESSING")
    print("=" * 50)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not RAW_DIR.exists():
        print("Raw image folder does not exist!")
        return

    image_files = [
        path for path in RAW_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    ]

    if not image_files:
        print("No images found in data/raw!")
        return

    print(f"Images found: {len(image_files)}")
    print(f"Output folder: {PROCESSED_DIR}")

    results = []

    for image_path in tqdm(
        image_files,
        desc="Preprocessing images"
    ):

        output_path = PROCESSED_DIR / (
            image_path.stem + ".jpg"
        )

        result = preprocess_image(
            image_path,
            output_path
        )

        results.append(result)

    successful = [
        item for item in results
        if item["status"] == "success"
    ]

    failed = [
        item for item in results
        if item["status"] == "failed"
    ]

    report = {
        "total_images": len(image_files),
        "successfully_processed": len(successful),
        "failed_images": len(failed),
        "target_size": TARGET_SIZE,
        "results": results
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED")
    print("=" * 50)

    print(f"Total images: {len(image_files)}")
    print(f"Successfully processed: {len(successful)}")
    print(f"Failed images: {len(failed)}")

    print(f"\nProcessed images: {PROCESSED_DIR}")
    print(f"Report saved: {REPORT_FILE}")

    print("=" * 50)


if __name__ == "__main__":
    main()
