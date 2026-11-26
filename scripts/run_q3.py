import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torchvision.utils import make_grid, save_image

from src.data_loader import get_dataloaders
from src.models.autoencoder import ConvAutoencoder, count_parameters
from src.models.cnn import SmallCNN
from src.train_utils import seed_everything, get_device


SEED = 26013
EPOCHS = 20
BATCH_SIZE = 64
NOISE_STD = 0.25

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def add_noise(x, generator=None):
    noise = torch.randn(
        x.shape,
        generator=generator,
        dtype=x.dtype,
        device="cpu"
    ).to(x.device)

    return (x + NOISE_STD * noise).clamp(0.0, 1.0)


def save_rows(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate_reconstruction(model, loader, device, denoise=False):
    model.eval()
    criterion = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    total_pixels = 0

    generator = torch.Generator().manual_seed(SEED + 500)

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)

            inp = add_noise(x, generator) if denoise else x
            output = model(inp)

            total_loss += criterion(output, x).item()
            total_pixels += x.numel()

    return total_loss / total_pixels


def train_autoencoder(bottleneck, train_loader, val_loader, device,
                      denoise=False, epochs=EPOCHS):

    name = (
        "q3_denoising_ae"
        if denoise
        else f"q3_ae_bottleneck_{bottleneck}"
    )

    model = ConvAutoencoder(bottleneck).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    rows = []
    start = time.time()

    print(f"\n{'=' * 65}")
    print(f"Training {name}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"{'=' * 65}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0

        for x, _ in train_loader:
            x = x.to(device)

            inputs = add_noise(x) if denoise else x

            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(inputs)
            loss = criterion(reconstruction, x)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_count += x.size(0)

        train_mse = train_loss / train_count

        # Reset the generator each epoch so validation corruption
        # is identical across epochs.
        val_generator = torch.Generator().manual_seed(SEED + 500)
        model.eval()
        val_loss = 0.0
        val_count = 0

        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(device)

                inputs = (
                    add_noise(x, val_generator)
                    if denoise else x
                )

                reconstruction = model(inputs)
                loss = criterion(reconstruction, x)

                val_loss += loss.item() * x.size(0)
                val_count += x.size(0)

        val_mse = val_loss / val_count

        rows.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": val_mse,
        })

        if val_mse < best_val:
            best_val = val_mse
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"{name} | Epoch {epoch:03d}/{epochs} "
            f"| Train MSE {train_mse:.6f} "
            f"| Val MSE {val_mse:.6f}"
        )

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), RESULTS / f"{name}_best.pt")
    save_rows(rows, RESULTS / f"{name}.csv")

    summary = {
        "name": name,
        "bottleneck_channels": bottleneck,
        "parameters": count_parameters(model),
        "epochs": epochs,
        "best_validation_mse": best_val,
        "training_seconds": time.time() - start,
        "denoising": denoise,
        "noise_std": NOISE_STD if denoise else None,
    }

    with open(RESULTS / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_path = FIGURES / f"{name}_curves.png"
    plt.figure(figsize=(8, 5))
    plt.plot(
        [r["epoch"] for r in rows],
        [r["train_mse"] for r in rows],
        label="Training MSE"
    )
    plt.plot(
        [r["epoch"] for r in rows],
        [r["validation_mse"] for r in rows],
        label="Validation MSE"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title(name)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()

    return model, summary


def load_fixed_classifier(device):
    checkpoint = RESULTS / "q2_cnn_clean_best.pt"

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing {checkpoint}. Q2 clean CNN checkpoint is required."
        )

    model = SmallCNN().to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def classifier_accuracy(classifier, loader, device, mode,
                        clean_autoencoder=None,
                        denoise_autoencoder=None):

    classifier.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    generator = torch.Generator().manual_seed(SEED + 900)

    if clean_autoencoder is not None:
        clean_autoencoder.eval()

    if denoise_autoencoder is not None:
        denoise_autoencoder.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            corrupted = add_noise(x, generator)

            if mode == "corrupted":
                inputs = corrupted
            elif mode == "clean_ae_reconstruction":
                inputs = clean_autoencoder(corrupted)
            elif mode == "denoising_ae_reconstruction":
                inputs = denoise_autoencoder(corrupted)
            else:
                raise ValueError(mode)

            logits = classifier(inputs)
            loss_sum += criterion(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

    return {
        "condition": mode,
        "test_accuracy": correct / total,
        "test_loss": loss_sum / total,
        "correct": correct,
        "total": total,
    }


def save_reconstruction_grid(model, loader, device, filename,
                             denoise=False):
    model.eval()
    generator = torch.Generator().manual_seed(SEED + 1200)

    x, _ = next(iter(loader))
    x = x[:8].to(device)

    with torch.no_grad():
        corrupted = add_noise(x, generator)
        reconstructed = model(corrupted if denoise else x)

    # Rows: original, input, reconstruction.
    grid = make_grid(
        torch.cat([x, corrupted, reconstructed], dim=0),
        nrow=8,
        padding=2
    )
    save_image(grid, FIGURES / filename)


def main():
    seed_everything(SEED)
    device = get_device()

    print("Device:", device)
    print("Noise: Gaussian, standard deviation =", NOISE_STD)

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    # Q3(a): three clean autoencoders.
    clean_models = {}
    summaries = []

    for bottleneck in (4, 16, 64):
        model, summary = train_autoencoder(
            bottleneck,
            train_loader,
            val_loader,
            device,
            denoise=False
        )
        clean_models[bottleneck] = model
        summaries.append(summary)

    # Select using validation reconstruction MSE only.
    selected_summary = min(
        summaries,
        key=lambda item: item["best_validation_mse"]
    )
    selected_bottleneck = selected_summary["bottleneck_channels"]
    selected_model = clean_models[selected_bottleneck]

    print("\nSelected clean autoencoder bottleneck:",
          selected_bottleneck)

    # Test reconstruction error only after model selection.
    clean_test_mse = evaluate_reconstruction(
        selected_model, test_loader, device, denoise=False
    )

    with open(RESULTS / "q3_clean_ae_test.json", "w") as f:
        json.dump({
            "selected_bottleneck": selected_bottleneck,
            "test_reconstruction_mse": clean_test_mse,
        }, f, indent=2)

    save_reconstruction_grid(
        selected_model,
        test_loader,
        device,
        "q3_clean_ae_reconstructions.png"
    )

    # Q3(b): denoising autoencoder.
    denoise_model, denoise_summary = train_autoencoder(
        16,
        train_loader,
        val_loader,
        device,
        denoise=True
    )

    denoise_test_mse = evaluate_reconstruction(
        denoise_model, test_loader, device, denoise=True
    )

    with open(RESULTS / "q3_denoising_test.json", "w") as f:
        json.dump({
            "noise": "Gaussian",
            "noise_std": NOISE_STD,
            "test_reconstruction_mse": denoise_test_mse,
        }, f, indent=2)

    save_reconstruction_grid(
        denoise_model,
        test_loader,
        device,
        "q3_denoising_reconstructions.png",
        denoise=True
    )

    # Q3(b): fixed classifier comparison.
    classifier = load_fixed_classifier(device)

    classification_results = []

    for mode in (
        "corrupted",
        "clean_ae_reconstruction",
        "denoising_ae_reconstruction",
    ):
        result = classifier_accuracy(
            classifier,
            test_loader,
            device,
            mode,
            clean_autoencoder=selected_model,
            denoise_autoencoder=denoise_model,
        )
        classification_results.append(result)

        print(
            f"{mode}: test accuracy="
            f"{result['test_accuracy']:.4f}, "
            f"test loss={result['test_loss']:.4f}"
        )

    with open(RESULTS / "q3_fixed_classifier_test.json", "w") as f:
        json.dump({
            "classifier": "Q2 clean CNN, frozen",
            "results": classification_results,
        }, f, indent=2)

    print("\nQ3(a) and Q3(b) experiments completed.")
    print("Selected bottleneck:", selected_bottleneck)
    print("Clean AE test MSE:", clean_test_mse)
    print("Denoising AE test MSE:", denoise_test_mse)
    print("Results saved in:", RESULTS.resolve())


if __name__ == "__main__":
    main()
