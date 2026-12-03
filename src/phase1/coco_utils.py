
from pathlib import Path
import json
import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotations"
OUTPUT_FILE = ANNOTATION_DIR / "coco_annotations.json"


def mask_to_polygon(mask_path):

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print("Warning: Could not read mask:", mask_path)
        return [], 0, None

    binary_mask = (mask > 127).astype(np.uint8)

    area = int(np.count_nonzero(binary_mask))

    if area == 0:
        return [], 0, None

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    segmentation = []
    valid_points = []

    for contour in contours:

        if cv2.contourArea(contour) < 3:
            continue

        polygon = contour.flatten().astype(float).tolist()

        if len(polygon) >= 6:
            segmentation.append(polygon)
            valid_points.append(contour)

    if not valid_points:
        return [], 0, None

    all_points = np.concatenate(valid_points, axis=0)

    x, y, width, height = cv2.boundingRect(all_points)

    bbox = [
        int(x),
        int(y),
        int(width),
        int(height)
    ]

    return segmentation, area, bbox


def generate_coco():

    coco_data = {
        "info": {
            "description": "Industrial Robotic Arm Dataset",
            "version": "1.0"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "industrial robotic arm",
                "supercategory": "robot"
            }
        ]
    }

    image_id = 1
    annotation_id = 1

    folders = sorted([
        folder for folder in ANNOTATION_DIR.iterdir()
        if folder.is_dir()
    ])

    print("Annotation folders found:", len(folders))

    for folder in folders:

        json_path = folder / "annotations.json"

        if not json_path.exists():
            continue

        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        image_name = data["image"]

        image_path = PROJECT_ROOT / "data" / "processed" / image_name

        if not image_path.exists():
            print("Missing image:", image_name)
            continue

        current_image_id = image_id

        coco_data["images"].append({
            "id": current_image_id,
            "file_name": f"data/processed/{image_name}",
            "width": data["image_width"],
            "height": data["image_height"]
        })

        for item in data.get("annotations", []):

            mask_relative_path = item.get("segmentation_mask")

            if not mask_relative_path:
                continue

            mask_path = PROJECT_ROOT / mask_relative_path

            segmentation, area, bbox = mask_to_polygon(mask_path)

            if not segmentation or bbox is None:
                print("Skipping invalid mask:", mask_path)
                continue

            coco_data["annotations"].append({

                "id": annotation_id,

                "image_id": current_image_id,

                "category_id": 1,

                "segmentation": segmentation,

                "area": area,

                "bbox": bbox,

                "iscrowd": 0
            })

            annotation_id += 1

        image_id += 1

        print("Converted:", image_name)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            coco_data,
            file,
            indent=4
        )

    print("\n" + "=" * 45)
    print("COCO CONVERSION COMPLETED")
    print("=" * 45)

    print("Total images:", len(coco_data["images"]))
    print("Total annotations:", len(coco_data["annotations"]))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    generate_coco()
