
from pathlib import Path
import json
import traceback

import torch
import numpy as np
from PIL import Image, ImageDraw

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    SamModel,
    SamProcessor,
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data" / "processed"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotations"

GROUNDING_DINO_PATH = PROJECT_ROOT / "models" / "grounding_dino"
SAM_PATH = PROJECT_ROOT / "models" / "sam"

DEVICE = "cpu"

TEXT_PROMPT = "industrial robotic arm."

BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==================================================
# 2. LOAD MODELS
# ==================================================

def load_models():

    print("\nLoading Grounding DINO...")

    dino_processor = AutoProcessor.from_pretrained(
        str(GROUNDING_DINO_PATH),
        local_files_only=True
    )

    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(GROUNDING_DINO_PATH),
        local_files_only=True
    ).to(DEVICE)

    dino_model.eval()

    print("Grounding DINO loaded successfully!")

    print("\nLoading SAM...")

    sam_processor = SamProcessor.from_pretrained(
        str(SAM_PATH),
        local_files_only=True
    )

    sam_model = SamModel.from_pretrained(
        str(SAM_PATH),
        local_files_only=True
    ).to(DEVICE)

    sam_model.eval()

    print("SAM loaded successfully!")

    return (
        dino_processor,
        dino_model,
        sam_processor,
        sam_model
    )


# ==================================================
# 3. FIND ALL IMAGES
# ==================================================

def get_images():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image folder not found: {IMAGE_DIR}"
        )

    images = sorted([
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])

    return images


# ==================================================
# 4. GROUNDING DINO DETECTION
# ==================================================

def detect_objects(image, processor, model):

    inputs = processor(
        images=image,
        text=TEXT_PROMPT,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[(image.height, image.width)]
    )

    result = results[0]

    boxes = result["boxes"].cpu().tolist()
    scores = result["scores"].cpu().tolist()

    labels = result.get("text_labels")

    if labels is None:
        labels = result.get("labels")

    detections = []

    for index, (box, score) in enumerate(zip(boxes, scores)):

        if labels is not None:
            label = labels[index]
        else:
            label = "industrial robotic arm"

        detections.append({
            "box": [float(value) for value in box],
            "score": float(score),
            "label": str(label)
        })

    return detections


# ==================================================
# 5. SAM SEGMENTATION
# ==================================================

def generate_masks(image, detections, processor, model):

    if not detections:
        return []

    boxes = [
        detection["box"]
        for detection in detections
    ]

    inputs = processor(
        image,
        input_boxes=[boxes],
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(
            **inputs,
            multimask_output=False
        )

    masks = processor.post_process_masks(
        outputs.pred_masks.detach().cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu()
    )[0]

    mask_results = []

    for mask in masks:

        binary_mask = (
            mask[0].detach().cpu().numpy() > 0
        )

        mask_results.append(binary_mask)

    return mask_results


# ==================================================
# 6. SAVE ANNOTATIONS
# ==================================================

def save_results(image, detections, masks, image_path):

    output_folder = ANNOTATION_DIR / image_path.stem

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    annotation_data = {
        "image": image_path.name,
        "image_width": image.width,
        "image_height": image.height,
        "annotations": []
    }

    visualization = image.convert("RGBA")

    overlay = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(visualization)

    for index, detection in enumerate(detections):

        # Do not save a detection without its mask.
        if index >= len(masks):
            print(f"Warning: Missing mask for detection {index + 1}")
            continue

        x1, y1, x2, y2 = detection["box"]

        mask = masks[index]

        mask_image = Image.fromarray(
            (mask * 255).astype(np.uint8)
        )

        mask_path = output_folder / f"mask_{index + 1}.png"

        mask_image.save(mask_path)

        mask_overlay = Image.new(
            "RGBA",
            image.size,
            (0, 255, 0, 0)
        )

        mask_overlay.paste(
            (0, 255, 0, 100),
            mask=mask_image
        )

        overlay = Image.alpha_composite(
            overlay,
            mask_overlay
        )

        annotation_data["annotations"].append({

            "id": index + 1,

            "category": detection["label"],

            "bbox_xyxy": [
                round(float(x1), 2),
                round(float(y1), 2),
                round(float(x2), 2),
                round(float(y2), 2)
            ],

            "confidence": round(
                detection["score"], 4
            ),

            "segmentation_mask": str(
                mask_path.relative_to(PROJECT_ROOT)
            )
        })

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 18)),
            f"{detection['label']} {detection['score']:.2f}",
            fill="red"
        )

    visualization = Image.alpha_composite(
        visualization,
        overlay
    )

    visualization.convert("RGB").save(
        output_folder / "annotated_image.jpg"
    )

    json_path = output_folder / "annotations.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            annotation_data,
            file,
            indent=4
        )

    return len(annotation_data["annotations"])


# ==================================================
# 7. PROCESS ONE IMAGE
# ==================================================

def process_image(
    image_path,
    dino_processor,
    dino_model,
    sam_processor,
    sam_model
):

    print(f"\nProcessing: {image_path.name}")

    image = Image.open(image_path).convert("RGB")

    detections = detect_objects(
        image,
        dino_processor,
        dino_model
    )

    print("Detected objects:", len(detections))

    if detections:

        masks = generate_masks(
            image,
            detections,
            sam_processor,
            sam_model
        )

        print("Generated masks:", len(masks))

    else:

        masks = []

        print("No robotic arm detected.")

    saved_count = save_results(
        image,
        detections,
        masks,
        image_path
    )

    print("Saved annotations:", saved_count)

    return saved_count


# ==================================================
# 8. BATCH PROCESSING
# ==================================================

def main():

    ANNOTATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    images = get_images()

    if not images:
        print("No images found in:", IMAGE_DIR)
        return

    print("\n" + "=" * 55)
    print("GROUNDING DINO + SAM BATCH ANNOTATION")
    print("=" * 55)

    print("Total images found:", len(images))
    print("Execution device:", DEVICE)

    (
        dino_processor,
        dino_model,
        sam_processor,
        sam_model
    ) = load_models()

    successful = 0
    failed = 0
    total_annotations = 0

    for index, image_path in enumerate(images, start=1):

        print("\n" + "-" * 55)
        print(f"IMAGE {index}/{len(images)}")
        print("-" * 55)

        try:

            count = process_image(
                image_path,
                dino_processor,
                dino_model,
                sam_processor,
                sam_model
            )

            successful += 1
            total_annotations += count

        except Exception as error:

            failed += 1

            print("ERROR processing:", image_path.name)
            print("Reason:", error)

            traceback.print_exc()

    print("\n" + "=" * 55)
    print("BATCH ANNOTATION SUMMARY")
    print("=" * 55)

    print("Total images:", len(images))
    print("Successfully processed:", successful)
    print("Failed images:", failed)
    print("Total saved annotations:", total_annotations)

    print("\nOutput directory:")
    print(ANNOTATION_DIR)

    print("\nBATCH PROCESSING COMPLETED")


if __name__ == "__main__":
    main()
