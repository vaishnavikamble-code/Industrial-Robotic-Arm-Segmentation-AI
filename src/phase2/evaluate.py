
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from dataset import RoboticArmDataset
from model import CustomCNN
from metrics import calculate_all_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "checkpoints" / "best_model.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

IMAGE_SIZE = 256
THRESHOLD = 0.5


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}. "
            "Run train.py first."
        )

    model = CustomCNN(
        in_channels=3,
        out_channels=1
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Trained model loaded successfully!")

    return model


# ==========================================
# 3. SAVE PREDICTION VISUALIZATION
# ==========================================

def save_visualization(
    image_tensor,
    actual_mask,
    predicted_mask,
    index
):

    image = image_tensor.numpy().transpose(1, 2, 0)

    image = np.clip(
        image * 255,
        0,
        255
    ).astype(np.uint8)

    actual = (
        actual_mask.squeeze().numpy() * 255
    ).astype(np.uint8)

    predicted = (
        predicted_mask.squeeze().numpy() * 255
    ).astype(np.uint8)

    original_image = Image.fromarray(image)
    actual_image = Image.fromarray(actual)
    predicted_image = Image.fromarray(predicted)

    comparison = Image.new(
        "RGB",
        (IMAGE_SIZE * 3, IMAGE_SIZE)
    )

    comparison.paste(
        original_image,
        (0, 0)
    )

    comparison.paste(
        actual_image.convert("RGB"),
        (IMAGE_SIZE, 0)
    )

    comparison.paste(
        predicted_image.convert("RGB"),
        (IMAGE_SIZE * 2, 0)
    )

    output_path = (
        OUTPUT_DIR / f"prediction_{index:03d}.jpg"
    )

    comparison.save(output_path)

    return output_path


# ==========================================
# 4. EVALUATE DATASET
# ==========================================

def evaluate():

    print("\nLoading dataset...")

    dataset = RoboticArmDataset(
        image_size=IMAGE_SIZE
    )

    model = load_model()

    metric_totals = {
        "IoU": 0.0,
        "Dice": 0.0,
        "Precision": 0.0,
        "Recall": 0.0
    }

    print("\nStarting evaluation...")

    with torch.inference_mode():

        for index in range(len(dataset)):

            image, actual_mask = dataset[index]

            image = image.unsqueeze(0).to(DEVICE)

            actual_mask = actual_mask.unsqueeze(0).to(DEVICE)

            logits = model(image)

            probabilities = torch.sigmoid(logits)

            predicted_mask = (
                probabilities >= THRESHOLD
            ).float()

            metrics = calculate_all_metrics(
                logits,
                actual_mask
            )

            for name, value in metrics.items():
                metric_totals[name] += value

            output_path = save_visualization(
                image.squeeze(0).cpu(),
                actual_mask.squeeze(0).cpu(),
                predicted_mask.squeeze(0).cpu(),
                index + 1
            )

            print(
                f"Image {index + 1}/{len(dataset)} "
                f"| IoU: {metrics['IoU']:.4f} "
                f"| Dice: {metrics['Dice']:.4f}"
            )

    total_images = len(dataset)

    print("\n" + "=" * 45)
    print("FINAL EVALUATION RESULTS")
    print("=" * 45)

    for name, value in metric_totals.items():

        average = value / total_images

        print(f"{name}: {average:.4f}")

    print("\nPrediction images saved in:")
    print(OUTPUT_DIR)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate()
