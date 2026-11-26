
"""Final Q2 evaluation on the official CIFAR-10 test set."""

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.data_loader import get_dataloaders
from src.models.mlp import MLP
from src.models.cnn import SmallCNN
from src.train_utils import get_device


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


class PermutedDataset(Dataset):
    def __init__(self, base, permutation):
        self.base = base
        self.permutation = permutation

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        x = x.view(3, -1)[:, self.permutation].view(3, 32, 32)
        return x, y


class OccludedDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        x = x.clone()
        x[:, 10:22, 10:22] = 0.0
        return x, y


def load_checkpoint(model, path, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    return model


def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    confidence_sum = 0.0
    correct_confidence_sum = 0.0
    incorrect_confidence_sum = 0.0

    correct_count = 0
    incorrect_count = 0

    class_correct = [0] * 10
    class_total = [0] * 10

    errors = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            loss = F.cross_entropy(
                logits, labels, reduction="sum"
            )

            probabilities = torch.softmax(logits, dim=1)
            confidence, predictions = probabilities.max(dim=1)

            matches = predictions.eq(labels)

            total_loss += loss.item()
            total_correct += matches.sum().item()
            total_samples += labels.size(0)

            confidence_sum += confidence.sum().item()

            correct_confidence_sum += confidence[matches].sum().item()
            incorrect_confidence_sum += confidence[~matches].sum().item()

            correct_count += matches.sum().item()
            incorrect_count += (~matches).sum().item()

            for i in range(labels.size(0)):
                true_label = labels[i].item()
                predicted_label = predictions[i].item()

                class_total[true_label] += 1

                if true_label == predicted_label:
                    class_correct[true_label] += 1
                else:
                    errors.append({
                        "true_label": CLASS_NAMES[true_label],
                        "predicted_label": CLASS_NAMES[predicted_label],
                        "confidence": round(
                            confidence[i].item(), 6
                        )
                    })

    return {
        "test_accuracy": total_correct / total_samples,
        "test_loss": total_loss / total_samples,
        "mean_confidence": confidence_sum / total_samples,
        "mean_correct_confidence": (
            correct_confidence_sum / correct_count
            if correct_count else 0.0
        ),
        "mean_incorrect_confidence": (
            incorrect_confidence_sum / incorrect_count
            if incorrect_count else 0.0
        ),
        "class_accuracy": {
            CLASS_NAMES[i]: (
                class_correct[i] / class_total[i]
                if class_total[i] else 0.0
            )
            for i in range(10)
        },
        "errors": errors
    }


def main():
    device = get_device()
    print("Evaluation device:", device, flush=True)

    # Load the official CIFAR-10 test set.
    _, _, test_base = get_dataloaders(
        batch_size=128,
        num_workers=0
    )

    # Recreate exactly the same fixed permutation used in Q2(b).
    generator = torch.Generator().manual_seed(26013)
    permutation = torch.randperm(1024, generator=generator)

    conditions = {
        "clean": test_base.dataset,
        "permuted": PermutedDataset(
            test_base.dataset, permutation
        ),
        "occluded": OccludedDataset(test_base.dataset)
    }

    experiments = [
        ("q2_mlp_clean", MLP((512,)), "clean"),
        ("q2_cnn_clean", SmallCNN(), "clean"),

        ("q2_mlp_permuted", MLP((512,)), "permuted"),
        ("q2_cnn_permuted", SmallCNN(), "permuted"),

        ("q2_mlp_occluded", MLP((512,)), "occluded"),
        ("q2_cnn_occluded", SmallCNN(), "occluded"),
    ]

    Path("results").mkdir(exist_ok=True)

    summary = []
    all_errors = {}
    all_class_accuracy = {}

    for name, model, condition in experiments:
        checkpoint_path = Path(
            f"results/{name}_best.pt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        print(f"\nEvaluating {name}", flush=True)

        model = load_checkpoint(
            model, checkpoint_path, device
        )
        model = model.to(device)

        loader = DataLoader(
            conditions[condition],
            batch_size=128,
            shuffle=False,
            num_workers=0
        )

        result = evaluate(model, loader, device)

        row = {
            "model": name,
            "condition": condition,
            "test_accuracy": result["test_accuracy"],
            "test_loss": result["test_loss"],
            "mean_confidence": result["mean_confidence"],
            "mean_correct_confidence": (
                result["mean_correct_confidence"]
            ),
            "mean_incorrect_confidence": (
                result["mean_incorrect_confidence"]
            )
        }

        summary.append(row)
        all_errors[name] = result["errors"]
        all_class_accuracy[name] = result["class_accuracy"]

        print(
            f"{name}: "
            f"test_acc={result['test_accuracy']:.4f} "
            f"test_loss={result['test_loss']:.4f} "
            f"mean_confidence={result['mean_confidence']:.4f} "
            f"correct_conf={result['mean_correct_confidence']:.4f} "
            f"incorrect_conf={result['mean_incorrect_confidence']:.4f}",
            flush=True
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save final summary CSV.
    with open(
        "results/q2_test_summary.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)

    # Save complete JSON results.
    with open(
        "results/q2_test_summary.json", "w"
    ) as f:
        json.dump(summary, f, indent=2)

    # Save incorrect predictions.
    with open(
        "results/q2_test_errors.json", "w"
    ) as f:
        json.dump(all_errors, f, indent=2)

    # Save per-class accuracy.
    with open(
        "results/q2_test_class_accuracy.json", "w"
    ) as f:
        json.dump(all_class_accuracy, f, indent=2)

    print("\n========== FINAL Q2 TEST RESULTS ==========")

    for row in summary:
        print(
            f"{row['model']:22s} "
            f"accuracy={row['test_accuracy']:.4f} "
            f"confidence={row['mean_confidence']:.4f}"
        )

    print("\nSaved evaluation files:")
    print("results/q2_test_summary.csv")
    print("results/q2_test_summary.json")
    print("results/q2_test_errors.json")
    print("results/q2_test_class_accuracy.json")


if __name__ == "__main__":
    main()
