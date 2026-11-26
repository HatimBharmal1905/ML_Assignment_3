
"""Q2(c): CNN vs MLP under fixed central occlusion."""

import torch
from torch.utils.data import Dataset, DataLoader

from src.data_loader import get_dataloaders
from src.models.mlp import MLP
from src.models.cnn import SmallCNN
from src.train_utils import (
    seed_everything,
    train_classifier,
    plot_curves,
    get_device,
)


class OccludedDataset(Dataset):
    """Apply the same 12x12 central black square to every image."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        image = image.clone()

        # CIFAR-10 images are 3 x 32 x 32.
        image[:, 10:22, 10:22] = 0.0

        return image, label


def main():
    seed_everything(26013)

    train_base, val_base, _ = get_dataloaders(
        batch_size=64,
        num_workers=0
    )

    # Apply exactly the same occlusion to train and validation images.
    train_dataset = OccludedDataset(train_base.dataset)
    val_dataset = OccludedDataset(val_base.dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    experiments = [
        ("q2_mlp_occluded", lambda: MLP((512,))),
        ("q2_cnn_occluded", lambda: SmallCNN()),
    ]

    for name, model_fn in experiments:
        seed_everything(26013)
        model = model_fn()

        print(f"\nStarting {name}", flush=True)

        model, rows = train_classifier(
            model,
            train_loader,
            val_loader,
            epochs=30,
            run_name=name,
            device=get_device()
        )

        plot_curves(
            rows,
            f"results/figures/{name}.png",
            name
        )

    print("\nAll Q2(c) experiments completed.", flush=True)


if __name__ == "__main__":
    main()
