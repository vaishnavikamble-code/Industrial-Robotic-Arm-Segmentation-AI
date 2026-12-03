"""Model training entry point."""

from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import RoboticArmDataset
from model import CustomCNN
from losses import BCEDiceLoss
from metrics import calculate_all_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

IMAGE_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.001

TRAIN_SPLIT = 0.8
RANDOM_SEED = 42


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    print("\nLoading robotic arm dataset...")

    dataset = RoboticArmDataset(
        image_size=IMAGE_SIZE
    )

    if len(dataset) < 2:
        raise ValueError(
            "At least 2 images are required for training and validation."
        )

    train_size = int(len(dataset) * TRAIN_SPLIT)
    validation_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(
        RANDOM_SEED
    )

    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total images:", len(dataset))
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))

    return train_loader, validation_loader


# ==========================================
# 3. TRAIN ONE EPOCH
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(images)

        loss = criterion(
            predictions,
            masks
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ==========================================
# 4. VALIDATE MODEL
# ==========================================

def validate_model(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    metric_totals = {
        "IoU": 0.0,
        "Dice": 0.0,
        "Precision": 0.0,
        "Recall": 0.0
    }

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            predictions = model(images)

            loss = criterion(
                predictions,
                masks
            )

            total_loss += loss.item()

            batch_metrics = calculate_all_metrics(
                predictions,
                masks
            )

            for name, value in batch_metrics.items():
                metric_totals[name] += value

    number_of_batches = len(loader)

    average_loss = total_loss / number_of_batches

    average_metrics = {
        name: value / number_of_batches
        for name, value in metric_totals.items()
    }

    return average_loss, average_metrics


# ==========================================
# 5. MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 50)
    print("CUSTOM CNN - ROBOTIC ARM SEGMENTATION")
    print("=" * 50)

    print("Device:", DEVICE)

    # Load dataset
    train_loader, validation_loader = load_dataset()

    # Initialize model
    model = CustomCNN(
        in_channels=3,
        out_channels=1
    ).to(DEVICE)

    # Loss function
    criterion = BCEDiceLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    history = []

    # ======================================
    # TRAINING LOOP
    # ======================================

    for epoch in range(EPOCHS):

        print("\n" + "-" * 50)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}]"
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_loss, metrics = validate_model(
            model,
            validation_loader,
            criterion
        )

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        print("\nValidation Metrics:")

        for name, value in metrics.items():

            print(f"{name}: {value:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "metrics": metrics
        })

        # Save best model
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            checkpoint_path = (
                CHECKPOINT_DIR / "best_model.pth"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss
                },
                checkpoint_path
            )

            print("\nBest model checkpoint saved!")

        # Save latest model
        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "latest_model.pth"
        )

    # ======================================
    # SAVE TRAINING HISTORY
    # ======================================

    history_path = (
        CHECKPOINT_DIR / "training_history.json"
    )

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)

    print("Best validation loss:", best_validation_loss)

    print("Saved checkpoints:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
