import csv, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

def seed_everything(seed=26013):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(model, loader, device, criterion=None):
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    total_loss = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total

def train_classifier(model, train_loader, val_loader, epochs=30, lr=1e-3,
                     device=None, out_dir="results", run_name="model",
                     train_labels_override=None):
    device = device or get_device()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    rows, best_val, best_state = [], -1, None
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = correct = total = 0
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            if train_labels_override is not None:
                # Override is indexed by sequential batch order only; used by memorisation script.
                offset = batch_idx * train_loader.batch_size
                y = train_labels_override[offset:offset + len(y)].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        tr_loss, tr_acc = running_loss / total, correct / total
        va_loss, va_acc = evaluate(model, val_loader, device, criterion)
        rows.append({"epoch": epoch, "train_loss": tr_loss, "train_accuracy": tr_acc,
                     "validation_loss": va_loss, "validation_accuracy": va_acc})
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{run_name} | {epoch:03d}/{epochs} train_acc={tr_acc:.4f} val_acc={va_acc:.4f}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{run_name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    if best_state: model.load_state_dict(best_state)
    torch.save(model.state_dict(), out / f"{run_name}_best.pt")
    with open(out / f"{run_name}_summary.json", "w") as f:
        json.dump({"best_validation_accuracy": best_val, "epochs": epochs,
                   "training_seconds": time.time()-start}, f, indent=2)
    return model, rows

def plot_curves(rows, out_path, title):
    import matplotlib.pyplot as plt
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["train_loss"] for r in rows], label="Train")
    ax[0].plot(ep, [r["validation_loss"] for r in rows], label="Validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(ep, [r["train_accuracy"] for r in rows], label="Train")
    ax[1].plot(ep, [r["validation_accuracy"] for r in rows], label="Validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(p, dpi=180); plt.close(fig)
