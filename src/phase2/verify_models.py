
from pathlib import Path
import torch

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    SamModel,
    SamProcessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GROUNDING_DINO_PATH = PROJECT_ROOT / "models" / "grounding_dino"
SAM_PATH = PROJECT_ROOT / "models" / "sam"

device = "cpu"

print("Loading Grounding DINO...")

dino_processor = AutoProcessor.from_pretrained(
    str(GROUNDING_DINO_PATH),
    local_files_only=True
)

dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    str(GROUNDING_DINO_PATH),
    local_files_only=True
).to(device)

print("Grounding DINO loaded successfully!")

print("\nLoading SAM...")

sam_processor = SamProcessor.from_pretrained(
    str(SAM_PATH),
    local_files_only=True
)

sam_model = SamModel.from_pretrained(
    str(SAM_PATH),
    local_files_only=True
).to(device)

print("SAM loaded successfully!")

print("\nBoth models loaded successfully!")
print("Execution device:", device)
