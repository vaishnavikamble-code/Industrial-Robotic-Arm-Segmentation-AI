
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

COCO_JSON_PATH = (
    PROJECT_ROOT / "data" / "annotations" / "coco_annotations.json"
)

IMAGE_DIR = PROJECT_ROOT / "data" / "processed"


class RoboticArmDataset(Dataset):

    def __init__(
        self,
        coco_json_path=COCO_JSON_PATH,
        image_dir=IMAGE_DIR,
        image_size=256
    ):

        self.coco_json_path = Path(coco_json_path)
        self.image_dir = Path(image_dir)
        self.image_size = image_size

        if not self.coco_json_path.exists():
            raise FileNotFoundError(
                f"COCO JSON not found: {self.coco_json_path}"
            )

        with open(
            self.coco_json_path,
            "r",
            encoding="utf-8"
        ) as file:
            self.coco_data = json.load(file)

        self.images = self.coco_data["images"]
        self.annotations = self.coco_data["annotations"]

        # Group annotations by image ID
        self.annotations_by_image = {}

        for annotation in self.annotations:

            image_id = annotation["image_id"]

            self.annotations_by_image.setdefault(
                image_id, []
            ).append(annotation)

        print("Robotic Arm Dataset Loaded")
        print("Total images:", len(self.images))
        print("Total annotations:", len(self.annotations))

    def __len__(self):

        return len(self.images)

    def create_mask(self, image_info):

        height = image_info["height"]
        width = image_info["width"]

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        image_id = image_info["id"]

        annotations = self.annotations_by_image.get(
            image_id, []
        )

        for annotation in annotations:

            segmentation = annotation.get(
                "segmentation", []
            )

            for polygon in segmentation:

                points = np.array(
                    polygon,
                    dtype=np.float32
                ).reshape(-1, 2)

                points = np.round(points).astype(
                    np.int32
                )

                if len(points) >= 3:

                    cv2.fillPoly(
                        mask,
                        [points],
                        color=1
                    )

        return mask

    def __getitem__(self, index):

        image_info = self.images[index]

        image_path = (
            PROJECT_ROOT / image_info["file_name"]
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Generate segmentation mask
        mask = self.create_mask(image_info)

        # Resize image and mask
        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST
        )

        # Normalize image between 0 and 1
        image = image.astype(
            np.float32
        ) / 255.0

        # Convert image to C x H x W
        image = np.transpose(
            image,
            (2, 0, 1)
        )

        # Convert to PyTorch tensors
        image_tensor = torch.tensor(
            image,
            dtype=torch.float32
        )

        mask_tensor = torch.tensor(
            mask,
            dtype=torch.float32
        ).unsqueeze(0)

        return image_tensor, mask_tensor
