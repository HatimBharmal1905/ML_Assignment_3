
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

from src.models.mlp import MLP
from src.train_utils import seed_everything, get_device


class RandomLabelDataset(Dataset):
    def __init__(self, dataset, indices, seed=26013):
        self.dataset = dataset
        self.indices = indices

        rng = np.random.default_rng(seed)
        self.labels = torch.tensor(
            rng.integers(0, 10, len(indices)),
            dtype=torch.long
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, _ = self.dataset[int(self.indices[index])]
        return image, self.labels[index]


def main():
    seed_everything(26013)

    device = get_device()
    print("Device:", device, flush=True)

    ds = datasets.CIFAR10(
        root="data/cifar10",
        train=True,
        download=False,
        transform=transforms.ToTensor()
    )

    split = np.load("data/cifar10_split_seed_26013.npz")

    train_ds = RandomLabelDataset(
        ds,
        split["train_indices"][:4096]
    )

    loader = DataLoader(
        train_ds,
        batch_size=256,
        shuffle=True,
        num_workers=0
    )

    model = MLP((2048, 2048, 1024)).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    epochs = 300

    for epoch in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss: {total_loss / total:.4f} | "
                f"Accuracy: {correct / total:.4f}",
                flush=True
            )


if __name__ == "__main__":
    main()
