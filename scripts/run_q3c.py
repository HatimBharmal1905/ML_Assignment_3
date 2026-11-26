import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.data_loader import get_dataloaders
from src.models.autoencoder import ConvAutoencoder
from src.train_utils import seed_everything, get_device


SEED = 26013
EPOCHS = 30
BATCH_SIZE = 256
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


def load_encoder(bottleneck, denoising, device):
    name = (
        "q3_denoising_ae"
        if denoising
        else f"q3_ae_bottleneck_{bottleneck}"
    )

    path = RESULTS / f"{name}_best.pt"
    if not path.exists():
        raise FileNotFoundError(path)

    model = ConvAutoencoder(bottleneck).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)

    model.eval()
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    return model, name


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    features = []
    labels = []

    for x, y in loader:
        x = x.to(device)
        encoded = model.encode(x)

        # Flatten the complete spatial representation.
        encoded = encoded.flatten(start_dim=1)

        features.append(encoded.cpu())
        labels.append(y.cpu())

    return torch.cat(features), torch.cat(labels)


def train_linear_probe(train_x, train_y, val_x, val_y, device, name):
    train_ds = TensorDataset(train_x, train_y)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    model = nn.Linear(train_x.shape[1], 10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val = -1
    best_state = None
    rows = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        correct = total = 0
        loss_sum = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        train_acc = correct / total
        train_loss = loss_sum / total

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x.to(device))
            val_acc = (
                val_logits.argmax(1) == val_y.to(device)
            ).float().mean().item()

            val_loss = criterion(
                val_logits, val_y.to(device)
            ).item()

        rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
        })

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(
                f"{name} | Epoch {epoch:03d}/{EPOCHS} "
                f"| Train acc {train_acc:.4f} "
                f"| Val acc {val_acc:.4f}"
            )

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), RESULTS / f"{name}_best.pt")

    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "name": name,
        "feature_dimensions": train_x.shape[1],
        "epochs": EPOCHS,
        "best_validation_accuracy": best_val,
        "training_seconds": time.time() - start,
        "encoder_frozen": True,
    }

    with open(RESULTS / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return model, summary


@torch.no_grad()
def evaluate_probe(model, test_x, test_y, device):
    model.eval()
    logits = model(test_x.to(device))
    predictions = logits.argmax(1)
    accuracy = (
        predictions == test_y.to(device)
    ).float().mean().item()

    return {
        "test_accuracy": accuracy,
        "test_correct": int(
            (predictions == test_y.to(device)).sum().item()
        ),
        "test_total": len(test_y),
    }


@torch.no_grad()
def reconstruction_test_mse(model, loader, device):
    model.eval()
    squared_error = 0.0
    pixels = 0

    for x, _ in loader:
        x = x.to(device)
        output = model(x)
        squared_error += ((output - x) ** 2).sum().item()
        pixels += x.numel()

    return squared_error / pixels


def main():
    seed_everything(SEED)
    device = get_device()
    print("Device:", device)

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=128,
        num_workers=0
    )

    probe_results = []
    reconstruction_results = []

    configurations = [
        (4, False),
        (16, False),
        (64, False),
        (16, True),
    ]

    for bottleneck, denoising in configurations:
        encoder_model, encoder_name = load_encoder(
            bottleneck, denoising, device
        )

        print("\n" + "=" * 65)
        print("Extracting frozen features:", encoder_name)
        print("=" * 65)

        train_x, train_y = extract_features(
            encoder_model, train_loader, device
        )
        val_x, val_y = extract_features(
            encoder_model, val_loader, device
        )
        test_x, test_y = extract_features(
            encoder_model, test_loader, device
        )

        probe_name = encoder_name.replace("q3_", "q3_linear_probe_")

        print("Feature dimensions:", train_x.shape[1])

        probe, summary = train_linear_probe(
            train_x, train_y,
            val_x, val_y,
            device, probe_name
        )

        test_result = evaluate_probe(
            probe, test_x, test_y, device
        )

        result = {
            **summary,
            **test_result,
            "encoder": encoder_name,
            "bottleneck_channels": bottleneck,
            "denoising_encoder": denoising,
        }

        probe_results.append(result)

        print(
            f"{probe_name} | "
            f"Best val acc={summary['best_validation_accuracy']:.4f} "
            f"| Test acc={test_result['test_accuracy']:.4f}"
        )

        if not denoising:
            mse = reconstruction_test_mse(
                encoder_model, test_loader, device
            )

            reconstruction_results.append({
                "bottleneck_channels": bottleneck,
                "test_reconstruction_mse": mse,
            })

            print(f"Test reconstruction MSE: {mse:.6f}")

        del encoder_model, probe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(RESULTS / "q3_linear_probe_test.json", "w") as f:
        json.dump(probe_results, f, indent=2)

    with open(RESULTS / "q3_all_bottleneck_test_mse.json", "w") as f:
        json.dump(reconstruction_results, f, indent=2)

    with open(RESULTS / "q3_linear_probe_test.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=probe_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(probe_results)

    print("\n" + "=" * 65)
    print("Q3(c) COMPLETE")
    print("=" * 65)

    print("\nFrozen linear probe test accuracies:")
    for result in probe_results:
        print(
            f"{result['encoder']}: "
            f"{result['test_accuracy']:.4%}"
        )

    print("\nClean autoencoder test reconstruction MSE:")
    for result in reconstruction_results:
        print(
            f"Bottleneck {result['bottleneck_channels']}: "
            f"{result['test_reconstruction_mse']:.6f}"
        )

    print("\nAll Q3(c) results saved in results/")


if __name__ == "__main__":
    main()
