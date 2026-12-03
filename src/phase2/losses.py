
import torch
import torch.nn as nn


# ==========================================
# 1. DICE LOSS
# ==========================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):

        super().__init__()

        self.smooth = smooth

    def forward(self, predictions, targets):

        # Convert logits into probabilities
        predictions = torch.sigmoid(predictions)

        # Flatten tensors
        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        # Calculate intersection
        intersection = (predictions * targets).sum()

        # Calculate Dice coefficient
        dice_score = (
            (2.0 * intersection + self.smooth)
            /
            (
                predictions.sum()
                + targets.sum()
                + self.smooth
            )
        )

        return 1.0 - dice_score


# ==========================================
# 2. BINARY CROSS ENTROPY LOSS
# ==========================================

class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5
    ):

        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):

        bce_loss = self.bce(
            predictions,
            targets
        )

        dice_loss = self.dice(
            predictions,
            targets
        )

        total_loss = (
            self.bce_weight * bce_loss
            +
            self.dice_weight * dice_loss
        )

        return total_loss


# ==========================================
# 3. LOSS FUNCTION TEST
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

    criterion = BCEDiceLoss()

    loss = criterion(
        predictions,
        targets
    )

    print("Loss functions initialized successfully!")

    print("BCE + Dice Loss:", loss.item())

    print("Loss calculation completed!")
