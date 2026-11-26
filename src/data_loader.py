from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 26013
DATA_DIR = Path("data/cifar10")
SPLIT_FILE = Path(f"data/cifar10_split_seed_{SEED}.npz")

def get_dataloaders(batch_size=64, num_workers=0, train_transform=None, test_transform=None):
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing {SPLIT_FILE}. Run: python -m scripts.prepare_data")
    base_transform = train_transform or transforms.ToTensor()
    eval_transform = test_transform or transforms.ToTensor()
    full = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=base_transform)
    split = np.load(SPLIT_FILE)
    train_ds = Subset(full, split["train_indices"].tolist())
    # Validation uses clean deterministic transforms, not stochastic training augmentation.
    val_base = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=eval_transform)
    val_ds = Subset(val_base, split["val_indices"].tolist())
    test_ds = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=eval_transform)
    gen = torch.Generator().manual_seed(SEED)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_ds, shuffle=True, generator=gen, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )
