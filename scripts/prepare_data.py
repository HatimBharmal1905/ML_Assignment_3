from pathlib import Path
import json, numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10

SEED = 26013
def main():
    root = Path("data/cifar10"); root.mkdir(parents=True, exist_ok=True)
    ds = CIFAR10(root=str(root), train=True, download=True)
    y = np.asarray(ds.targets); idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=5000, random_state=SEED, stratify=y)
    np.savez_compressed(f"data/cifar10_split_seed_{SEED}.npz", train_indices=tr, val_indices=va, seed=SEED)
    info = {"seed": SEED, "train": len(tr), "validation": len(va),
            "class_names": ds.classes}
    Path("data/split_info_seed_26013.json").write_text(json.dumps(info, indent=2))
    print("Saved stratified split:", len(tr), "train,", len(va), "validation")
if __name__ == "__main__": main()
