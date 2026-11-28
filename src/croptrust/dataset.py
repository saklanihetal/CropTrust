from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size=224, train=True):
    import torchvision.transforms as T

    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    return T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PlantVillageIndist(Dataset):
    def __init__(self, split_csv, plantvillage_root, split,
                 variant="color", transform=None, class_to_idx=None):

        self.df = pd.read_csv(split_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        if self.df.empty:
            raise ValueError(f"No images found for split: {split}")

        root = Path(plantvillage_root)
        self.roots = [root / "train", root / "val"]
        self.transform = transform

        all_labels = sorted(pd.read_csv(split_csv)["label"].unique())
        self.class_to_idx = class_to_idx or {
            name: i for i, name in enumerate(all_labels)
        }

        self.paths = []
        missing = []

        for image_id in self.df["image_id"]:
            matches = [
                folder / str(image_id)
                for folder in self.roots
                if (folder / str(image_id)).is_file()
            ]

            if len(matches) == 1:
                self.paths.append(matches[0])
            else:
                missing.append(str(image_id))
                self.paths.append(None)

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} unresolved images in {split}. "
                f"Examples: {missing[:5]}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        from PIL import Image

        row = self.df.iloc[idx]
        image = Image.open(self.paths[idx]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, self.class_to_idx[row["label"]]
