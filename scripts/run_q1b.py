
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms

from src.models.mlp import MLP, count_parameters
from src.train_utils import seed_everything, get_device, evaluate


class RandomLabelDataset(Dataset):
    """Keep each image paired with one fixed, randomly assigned label."""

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

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load CIFAR-10
    transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root="data/cifar10",
        train=True,
        download=False,
        transform=transform
    )

    # Load the fixed assignment split
    split = np.load("data/cifar10_split_seed_26013.npz")
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]

    # Use 4096 training images with fixed random labels
    memorisation_dataset = RandomLabelDataset(
        train_dataset,
        train_indices[:4096],
        seed=26013
    )

    train_loader = DataLoader(
        memorisation_dataset,
        batch_size=256,
        shuffle=True,
        num_workers=0
    )

    # Validation always uses the original CIFAR-10 labels
    validation_dataset = Subset(
        train_dataset,
        val_indices.tolist()
    )

    val_loader = DataLoader(
        validation_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    # Model and optimizer
    model = MLP((2048, 2048, 1024)).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    epochs = 300
    rows = []

    print("Model parameters:", count_parameters(model), flush=True)
    print("Training samples:", len(memorisation_dataset), flush=True)
    print("Validation samples:", len(validation_dataset), flush=True)

    start_time = time.time()

    # Training
    for epoch in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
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

        train_loss = total_loss / total
        train_accuracy = correct / total

        # Evaluate against original validation labels
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            device,
            criterion
        )

        rows.append({
            "epoch": epoch,
            "random_label_train_loss": train_loss,
            "random_label_train_accuracy": train_accuracy,
            "true_label_validation_loss": val_loss,
            "true_label_validation_accuracy": val_accuracy
        })

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train random-label accuracy: {train_accuracy:.4f} | "
                f"Validation loss: {val_loss:.4f} | "
                f"Validation true-label accuracy: {val_accuracy:.4f}",
                flush=True
            )

    training_seconds = time.time() - start_time

    # Save CSV
    csv_path = output_dir / "q1b_memorisation.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Save final model
    model_path = output_dir / "q1b_memorisation_final.pt"
    torch.save(model.state_dict(), model_path)

    # Save experiment summary
    best_train_accuracy = max(
        row["random_label_train_accuracy"] for row in rows
    )

    final_row = rows[-1]

    summary = {
        "experiment": "Q1b random-label memorisation",
        "seed": 26013,
        "training_samples": len(memorisation_dataset),
        "validation_samples": len(validation_dataset),
        "architecture": [2048, 2048, 1024],
        "parameters": count_parameters(model),
        "batch_size": 256,
        "learning_rate": 0.001,
        "epochs": epochs,
        "best_random_label_training_accuracy": best_train_accuracy,
        "final_random_label_training_accuracy":
            final_row["random_label_train_accuracy"],
        "final_true_label_validation_accuracy":
            final_row["true_label_validation_accuracy"],
        "final_random_label_training_loss":
            final_row["random_label_train_loss"],
        "training_seconds": training_seconds
    }

    with open(output_dir / "q1b_memorisation_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Plot training and validation accuracy
    epoch_values = [row["epoch"] for row in rows]
    train_acc = [
        row["random_label_train_accuracy"] * 100 for row in rows
    ]
    val_acc = [
        row["true_label_validation_accuracy"] * 100 for row in rows
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(epoch_values, train_acc, label="Random-label training accuracy")
    plt.plot(epoch_values, val_acc, label="True-label validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Q1(b): Random-label Memorisation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "q1b_accuracy.png", dpi=300)
    plt.close()

    # Plot losses
    train_loss_values = [
        row["random_label_train_loss"] for row in rows
    ]
    val_loss_values = [
        row["true_label_validation_loss"] for row in rows
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(epoch_values, train_loss_values, label="Random-label training loss")
    plt.plot(epoch_values, val_loss_values, label="True-label validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Q1(b): Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "q1b_loss.png", dpi=300)
    plt.close()

    print("\nQ1(b) experiment completed.", flush=True)
    print("CSV:", csv_path)
    print("Model:", model_path)
    print("Summary:", output_dir / "q1b_memorisation_summary.json")
    print("Plots: q1b_accuracy.png, q1b_loss.png")
    print("Training time:", round(training_seconds, 2), "seconds")


if __name__ == "__main__":
    main()
