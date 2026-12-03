
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

models = {
    "grounding_dino": "IDEA-Research/grounding-dino-tiny",
    "sam": "facebook/sam-vit-base",
}

for folder_name, model_id in models.items():
    destination = MODEL_DIR / folder_name

    print(f"\nDownloading {model_id}...")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(destination),
    )

    print(f"{folder_name} downloaded successfully!")

print("\nBoth models downloaded successfully!")
