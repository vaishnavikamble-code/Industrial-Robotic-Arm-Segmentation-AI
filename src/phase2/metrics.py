"""Evaluation metrics."""

import torch


# ==========================================
# 1. CONVERT LOGITS INTO BINARY MASKS
# ==========================================

def get_binary_predictions(predictions, threshold=0.5):

    probabilities = torch.sigmoid(predictions)

    return (
        probabilities >= threshold
    ).float()


# ==========================================
# 2. INTERSECTION OVER UNION (IoU)
# ==========================================

def calculate_iou(
    predictions,
    targets,
    smooth=1e-7
):

    predictions = get_binary_predictions(predictions)

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    intersection = (
        predictions * targets
    ).sum()

    union = (
        predictions.sum()
        + targets.sum()
        - intersection
    )

    iou = (
        intersection + smooth
    ) / (
        union + smooth
    )

    return iou.item()


# ==========================================
# 3. DICE SCORE
# ==========================================

def calculate_dice(
    predictions,
    targets,
    smooth=1e-7
):

    predictions = get_binary_predictions(predictions)

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    intersection = (
        predictions * targets
    ).sum()

    dice = (
        2 * intersection + smooth
    ) / (
        predictions.sum()
        + targets.sum()
        + smooth
    )

    return dice.item()


# ==========================================
# 4. PRECISION
# ==========================================

def calculate_precision(
    predictions,
    targets,
    smooth=1e-7
):

    predictions = get_binary_predictions(predictions)

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    true_positive = (
        predictions * targets
    ).sum()

    false_positive = (
        predictions * (1 - targets)
    ).sum()

    precision = (
        true_positive + smooth
    ) / (
        true_positive
        + false_positive
        + smooth
    )

    return precision.item()


# ==========================================
# 5. RECALL
# ==========================================

def calculate_recall(
    predictions,
    targets,
    smooth=1e-7
):

    predictions = get_binary_predictions(predictions)

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    true_positive = (
        predictions * targets
    ).sum()

    false_negative = (
        (1 - predictions) * targets
    ).sum()

    recall = (
        true_positive + smooth
    ) / (
        true_positive
        + false_negative
        + smooth
    )

    return recall.item()


# ==========================================
# 6. ALL METRICS
# ==========================================

def calculate_all_metrics(predictions, targets):

    return {
        "IoU": calculate_iou(predictions, targets),
        "Dice": calculate_dice(predictions, targets),
        "Precision": calculate_precision(predictions, targets),
        "Recall": calculate_recall(predictions, targets)
    }


# ==========================================
# 7. METRICS TEST
# ==========================================

if __name__ == "__main__":

    predictions = torch.randn(
        2, 1, 256, 256
    )

    targets = torch.randint(
        0,
        2,
        (2, 1, 256, 256)
    ).float()

    results = calculate_all_metrics(
        predictions,
        targets
    )

    print("\nSegmentation Evaluation Metrics")
    print("-" * 35)

    for metric, value in results.items():

        print(f"{metric}: {value:.4f}")

    print("\nMetrics calculation completed!")
