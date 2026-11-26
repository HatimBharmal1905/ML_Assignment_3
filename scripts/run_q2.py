
"""CNN vs MLP on clean and fixed pixel-permuted CIFAR-10."""

import torch
from torch.utils.data import Dataset, DataLoader

from src.data_loader import get_dataloaders
from src.models.mlp import MLP
from src.models.cnn import SmallCNN
from src.train_utils import (
    seed_everything,
    train_classifier,
    plot_curves,
    get_device
)


class Permuted(Dataset):
    def __init__(self, base, permutation):
        self.base = base
        self.permutation = permutation

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        x = x.view(3, -1)[:, self.permutation].view(3, 32, 32)
        return x, y


def main():
    seed_everything(26013)

    tr, va, _ = get_dataloaders(
        batch_size=64,
        num_workers=0
    )

    # Clean image experiments
    clean_experiments = [
        ("q2_mlp_clean", lambda: MLP((512,))),
        ("q2_cnn_clean", lambda: SmallCNN())
    ]

    for name, model_fn in clean_experiments:
        seed_everything(26013)
        model = model_fn()

        print(f"\nStarting {name}", flush=True)

        model, rows = train_classifier(
            model,
            tr,
            va,
            epochs=30,
            run_name=name,
            device=get_device()
        )

        plot_curves(
            rows,
            f"results/figures/{name}.png",
            name
        )

    # Fixed pixel permutation
    generator = torch.Generator().manual_seed(26013)
    permutation = torch.randperm(1024, generator=generator)

    p_tr = DataLoader(
        Permuted(tr.dataset, permutation),
        batch_size=64,
        shuffle=True,
        num_workers=0
    )

    p_va = DataLoader(
        Permuted(va.dataset, permutation),
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    # Permuted image experiments
    permuted_experiments = [
        ("q2_mlp_permuted", lambda: MLP((512,))),
        ("q2_cnn_permuted", lambda: SmallCNN())
    ]

    for name, model_fn in permuted_experiments:
        seed_everything(26013)
        model = model_fn()

        print(f"\nStarting {name}", flush=True)

        model, rows = train_classifier(
            model,
            p_tr,
            p_va,
            epochs=30,
            run_name=name,
            device=get_device()
        )

        plot_curves(
            rows,
            f"results/figures/{name}.png",
            name
        )

    print("\nAll Q2 experiments completed.", flush=True)


if __name__ == "__main__":
    main()
