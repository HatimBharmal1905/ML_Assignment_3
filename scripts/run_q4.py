"""Q4: SVM kernel/C sweep, support-vector analysis, and unsupervised clustering."""

import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix

from src.data_loader import get_dataloaders
from src.models.cnn import SmallCNN
from src.train_utils import get_device, seed_everything


SEED = 26013
SVM_SUBSET_SIZE = 5000
BATCH_SIZE = 256
C_VALUES = [0.01, 0.1, 1, 10, 100]
KERNELS = ["linear", "rbf", "poly"]
CLUSTER_COUNTS = [8, 10, 12]

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def extract_features(model, dataset, device, name):
    """Extract the 128-dimensional representation before the CNN classifier."""
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    all_features = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device)
            features = model.features(images).flatten(1)
            all_features.append(features.cpu().numpy().astype(np.float32))
            all_labels.append(labels.numpy())

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"{name}: {batch_idx + 1}/{len(loader)} batches",
                    flush=True
                )

    X = np.concatenate(all_features)
    y = np.concatenate(all_labels)
    print(f"{name}: features={X.shape}, labels={y.shape}", flush=True)
    return X, y


def save_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_svm_sweep(rows):
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for kernel in KERNELS:
        part = df[df["kernel"] == kernel].sort_values("C")
        axes[0].plot(
            part["C"],
            part["validation_accuracy"],
            marker="o",
            label=kernel
        )
        axes[1].plot(
            part["C"],
            part["support_vector_fraction"],
            marker="o",
            label=kernel
        )

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("C")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("SVM validation accuracy")
    axes[1].set_ylabel("Fraction of training points that are support vectors")
    axes[1].set_title("Support-vector fraction")

    fig.tight_layout()
    fig.savefig(FIGURES / "q4_svm_sweep.png", dpi=180)
    plt.close(fig)


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
        title="Q4 selected SVM test confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIGURES / "q4_svm_confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_pair_image_grid(
    pair_name,
    train_images,
    train_scores,
    test_images,
    test_scores,
    train_labels,
    test_labels,
    output_path,
):
    """Show five training support vectors and five near-boundary test images."""
    fig, axes = plt.subplots(2, 5, figsize=(13, 5))

    for i in range(5):
        ax = axes[0, i]
        img = train_images[i].permute(1, 2, 0).numpy()
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(
            f"Train SV\n{CLASS_NAMES[int(train_labels[i])]}\n"
            f"score={train_scores[i]:.3f}",
            fontsize=8
        )
        ax.axis("off")

        ax = axes[1, i]
        img = test_images[i].permute(1, 2, 0).numpy()
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(
            f"Test near boundary\n{CLASS_NAMES[int(test_labels[i])]}\n"
            f"score={test_scores[i]:.3f}",
            fontsize=8
        )
        ax.axis("off")

    fig.suptitle(
        f"Pair {pair_name}: training support vectors and test examples near boundary"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    seed_everything(SEED)
    device = get_device()
    print("Device:", device, flush=True)

    # ---------------------------------------------------------
    # 1. Load the frozen clean CNN
    # ---------------------------------------------------------
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0
    )

    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    test_dataset = test_loader.dataset

    cnn = SmallCNN().to(device)
    state = torch.load(
        "results/q2_cnn_clean_best.pt",
        map_location=device,
        weights_only=True
    )
    cnn.load_state_dict(state)
    cnn.eval()

    # ---------------------------------------------------------
    # 2. Extract fixed representations
    # ---------------------------------------------------------
    feature_file = RESULTS / "q4_fixed_features.npz"

    if feature_file.exists():
        print("Loading previously extracted Q4 features.", flush=True)
        saved = np.load(feature_file)
        X_train = saved["X_train"]
        y_train = saved["y_train"]
        X_val = saved["X_val"]
        y_val = saved["y_val"]
        X_test = saved["X_test"]
        y_test = saved["y_test"]
    else:
        print("Extracting training representations.", flush=True)
        X_train, y_train = extract_features(
            cnn, train_dataset, device, "Train"
        )
        print("Extracting validation representations.", flush=True)
        X_val, y_val = extract_features(
            cnn, val_dataset, device, "Validation"
        )
        print("Extracting test representations.", flush=True)
        X_test, y_test = extract_features(
            cnn, test_dataset, device, "Test"
        )

        np.savez_compressed(
            feature_file,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
        )

    print("Feature extraction complete.", flush=True)

    # ---------------------------------------------------------
    # 3. Select one fixed stratified subset for every SVM
    # ---------------------------------------------------------
    subset_file = RESULTS / "q4_svm_subset_indices.npy"

    if subset_file.exists():
        subset_indices = np.load(subset_file)
    else:
        subset_indices, _ = train_test_split(
            np.arange(len(y_train)),
            train_size=SVM_SUBSET_SIZE,
            stratify=y_train,
            random_state=SEED,
        )
        np.save(subset_file, subset_indices)

    X_svm_raw = X_train[subset_indices]
    y_svm = y_train[subset_indices]

    print(
        f"Fixed SVM subset: {len(subset_indices)} samples",
        flush=True
    )

    # Fit scaling only on the fixed SVM training subset.
    svm_scaler = StandardScaler()
    X_svm = svm_scaler.fit_transform(X_svm_raw)
    X_val_svm = svm_scaler.transform(X_val)
    X_test_svm = svm_scaler.transform(X_test)

    joblib.dump(svm_scaler, RESULTS / "q4_svm_scaler.joblib")

    # ---------------------------------------------------------
    # 4. SVM kernel and C sweep
    # ---------------------------------------------------------
    sweep_rows = []
    best_model = None
    best_config = None
    best_validation_accuracy = -1

    total_runs = len(KERNELS) * len(C_VALUES)
    run_number = 0

    for kernel in KERNELS:
        for C in C_VALUES:
            run_number += 1
            print(
                f"\nSVM {run_number}/{total_runs}: "
                f"kernel={kernel}, C={C}",
                flush=True
            )

            model = SVC(
                C=C,
                kernel=kernel,
                degree=3,
                gamma="scale",
                coef0=1.0,
                cache_size=1000,
                decision_function_shape="ovo",
            )

            model.fit(X_svm, y_svm)

            train_accuracy = accuracy_score(
                y_svm, model.predict(X_svm)
            )
            validation_accuracy = accuracy_score(
                y_val, model.predict(X_val_svm)
            )
            support_fraction = len(model.support_) / len(y_svm)

            row = {
                "kernel": kernel,
                "C": C,
                "train_accuracy": train_accuracy,
                "validation_accuracy": validation_accuracy,
                "support_vectors": len(model.support_),
                "support_vector_fraction": support_fraction,
            }
            sweep_rows.append(row)

            print(
                f"train={train_accuracy:.4f}, "
                f"val={validation_accuracy:.4f}, "
                f"SV fraction={support_fraction:.4f}",
                flush=True
            )

            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                best_model = model
                best_config = {
                    "kernel": kernel,
                    "C": C,
                    "degree": 3,
                    "gamma": "scale",
                    "coef0": 1.0,
                }

    save_csv(sweep_rows, RESULTS / "q4_svm_sweep.csv")
    plot_svm_sweep(sweep_rows)

    joblib.dump(best_model, RESULTS / "q4_selected_svm.joblib")

    # ---------------------------------------------------------
    # 5. Evaluate selected SVM once on official test set
    # ---------------------------------------------------------
    print("\nSelected SVM configuration:", best_config, flush=True)

    test_predictions = best_model.predict(X_test_svm)
    test_accuracy = accuracy_score(y_test, test_predictions)
    cm = confusion_matrix(y_test, test_predictions, labels=np.arange(10))

    plot_confusion(cm)

    print(f"Selected SVM test accuracy: {test_accuracy:.4%}", flush=True)

    svm_test_summary = {
        "selected_configuration": best_config,
        "best_validation_accuracy": float(best_validation_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_confusion_matrix": cm.tolist(),
        "svm_subset_size": int(len(subset_indices)),
    }

    with open(RESULTS / "q4_svm_test_summary.json", "w") as f:
        json.dump(svm_test_summary, f, indent=2)

    # ---------------------------------------------------------
    # 6. Q4(b): identify three difficult test class pairs
    # ---------------------------------------------------------
    pair_errors = []

    for a in range(10):
        for b in range(a + 1, 10):
            errors_ab = int(cm[a, b])
            errors_ba = int(cm[b, a])
            pair_errors.append({
                "class_a": a,
                "class_b": b,
                "errors_a_to_b": errors_ab,
                "errors_b_to_a": errors_ba,
                "total_pair_errors": errors_ab + errors_ba,
            })

    pair_errors.sort(
        key=lambda row: row["total_pair_errors"],
        reverse=True
    )

    save_csv(pair_errors, RESULTS / "q4_class_pair_errors.csv")

    selected_pairs = [
        p for p in pair_errors if p["total_pair_errors"] > 0
    ][:3]

    pairwise_summaries = []

    for pair in selected_pairs:
        a = pair["class_a"]
        b = pair["class_b"]
        pair_name = f"{CLASS_NAMES[a]}_vs_{CLASS_NAMES[b]}"

        print(f"\nBoundary analysis: {pair_name}", flush=True)

        train_mask = np.isin(y_svm, [a, b])
        pair_X = X_svm[train_mask]
        pair_y_original = y_svm[train_mask]
        pair_y = (pair_y_original == b).astype(int)

        pair_model = SVC(
            C=best_config["C"],
            kernel=best_config["kernel"],
            degree=3,
            gamma="scale",
            coef0=1.0,
            cache_size=1000,
        )
        pair_model.fit(pair_X, pair_y)

        pair_positions = np.where(train_mask)[0]
        support_positions = pair_positions[pair_model.support_]

        # Retrieve the actual training images corresponding to support vectors.
        train_sv_images = []
        train_sv_labels = []
        train_sv_scores = []

        for pos in support_positions[:5]:
            local_train_index = int(subset_indices[pos])
            image, label = train_dataset[local_train_index]
            train_sv_images.append(image)
            train_sv_labels.append(label)

            score = pair_model.decision_function(
                X_svm[pos:pos + 1]
            )[0]
            train_sv_scores.append(float(score))

        # Find test examples of this pair closest to the binary boundary.
        test_pair_indices = np.where(np.isin(y_test, [a, b]))[0]
        test_pair_scores = pair_model.decision_function(
            X_test_svm[test_pair_indices]
        )

        near_order = np.argsort(np.abs(test_pair_scores))[:5]
        near_test_indices = test_pair_indices[near_order]

        test_near_images = []
        test_near_labels = []
        test_near_scores = []

        for index in near_test_indices:
            image, label = test_dataset[int(index)]
            test_near_images.append(image)
            test_near_labels.append(label)
            test_near_scores.append(
                float(pair_model.decision_function(
                    X_test_svm[index:index + 1]
                )[0])
            )

        # Fill any short lists if a pair has fewer than five examples.
        while len(train_sv_images) < 5:
            train_sv_images.append(train_sv_images[-1])
            train_sv_labels.append(train_sv_labels[-1])
            train_sv_scores.append(train_sv_scores[-1])

        while len(test_near_images) < 5:
            test_near_images.append(test_near_images[-1])
            test_near_labels.append(test_near_labels[-1])
            test_near_scores.append(test_near_scores[-1])

        save_pair_image_grid(
            pair_name,
            train_sv_images,
            train_sv_scores,
            test_near_images,
            test_near_scores,
            train_sv_labels,
            test_near_labels,
            FIGURES / f"q4_boundary_{pair_name}.png",
        )

        summary = {
            **pair,
            "pairwise_support_vector_count": int(
                len(pair_model.support_)
            ),
            "pairwise_training_count": int(len(pair_y)),
            "near_boundary_test_indices": near_test_indices.tolist(),
            "near_boundary_test_scores": test_near_scores,
        }
        pairwise_summaries.append(summary)

        joblib.dump(
            pair_model,
            RESULTS / f"q4_pair_model_{pair_name}.joblib"
        )

    with open(RESULTS / "q4_boundary_analysis.json", "w") as f:
        json.dump(pairwise_summaries, f, indent=2)

    # ---------------------------------------------------------
    # 7. Q4(c): unsupervised clustering on the same representation
    # ---------------------------------------------------------
    print("\nStarting Q4(c) clustering.", flush=True)

    cluster_scaler = StandardScaler()
    X_train_cluster = cluster_scaler.fit_transform(X_train)
    X_val_cluster = cluster_scaler.transform(X_val)
    X_test_cluster = cluster_scaler.transform(X_test)

    joblib.dump(
        cluster_scaler,
        RESULTS / "q4_cluster_scaler.joblib"
    )

    cluster_selection_rows = []
    best_kmeans = None
    best_k = None
    best_silhouette = -1

    for k in CLUSTER_COUNTS:
        print(f"Validation clustering with k={k}", flush=True)

        candidate = KMeans(
            n_clusters=k,
            random_state=SEED,
            n_init=10,
            max_iter=300,
        )
        candidate.fit(X_train_cluster)

        val_cluster_labels = candidate.predict(X_val_cluster)

        silhouette = silhouette_score(
            X_val_cluster,
            val_cluster_labels,
            sample_size=min(3000, len(X_val_cluster)),
            random_state=SEED,
        )

        cluster_selection_rows.append({
            "k": k,
            "validation_silhouette": float(silhouette),
        })

        print(
            f"k={k}, validation silhouette={silhouette:.5f}",
            flush=True
        )

        if silhouette > best_silhouette:
            best_silhouette = silhouette
            best_k = k
            best_kmeans = candidate

    save_csv(
        cluster_selection_rows,
        RESULTS / "q4_cluster_selection.csv"
    )

    # Refit the selected clustering model on all training representations.
    final_kmeans = KMeans(
        n_clusters=best_k,
        random_state=SEED,
        n_init=10,
        max_iter=300,
    )
    final_kmeans.fit(X_train_cluster)

    train_clusters = final_kmeans.predict(X_train_cluster)
    test_clusters = final_kmeans.predict(X_test_cluster)

    joblib.dump(final_kmeans, RESULTS / "q4_selected_kmeans.joblib")

    # Test labels are used only now for final evaluation.
    test_ari = adjusted_rand_score(y_test, test_clusters)
    test_nmi = normalized_mutual_info_score(y_test, test_clusters)

    contingency = contingency_matrix(y_test, test_clusters)
    contingency_df = pd.DataFrame(
        contingency,
        index=CLASS_NAMES,
        columns=[f"cluster_{i}" for i in range(best_k)],
    )
    contingency_df.to_csv(
        RESULTS / "q4_test_cluster_contingency.csv"
    )

    # Map each training cluster to its majority training class.
    # This mapping is for evaluation only, not for fitting KMeans.
    cluster_to_class = {}

    for cluster_id in range(best_k):
        members = y_train[train_clusters == cluster_id]

        if len(members) == 0:
            cluster_to_class[cluster_id] = 0
        else:
            cluster_to_class[cluster_id] = int(
                np.bincount(members, minlength=10).argmax()
            )

    mapped_cluster_predictions = np.array([
        cluster_to_class[int(c)] for c in test_clusters
    ])

    disagreement = (
        mapped_cluster_predictions != test_predictions
    )
    disagreement_rate = float(disagreement.mean())

    disagreement_by_class = {}

    for class_id in range(10):
        mask = y_test == class_id
        disagreement_by_class[CLASS_NAMES[class_id]] = float(
            disagreement[mask].mean()
        )

    clustering_summary = {
        "selected_k": int(best_k),
        "validation_silhouette": float(best_silhouette),
        "test_ari": float(test_ari),
        "test_nmi": float(test_nmi),
        "cluster_to_class_mapping_from_training": cluster_to_class,
        "classification_clustering_disagreement_rate": disagreement_rate,
        "disagreement_rate_by_true_class": disagreement_by_class,
    }

    with open(RESULTS / "q4_clustering_test_summary.json", "w") as f:
        json.dump(clustering_summary, f, indent=2)

    # Plot validation silhouette scores.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        [r["k"] for r in cluster_selection_rows],
        [r["validation_silhouette"] for r in cluster_selection_rows],
        marker="o"
    )
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Validation silhouette score")
    ax.set_title("Q4 clustering model selection")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_cluster_selection.png", dpi=180)
    plt.close(fig)

    print("\n========== Q4 COMPLETE ==========", flush=True)
    print("Selected SVM:", best_config, flush=True)
    print(f"SVM validation accuracy: {best_validation_accuracy:.4%}", flush=True)
    print(f"SVM test accuracy: {test_accuracy:.4%}", flush=True)
    print("Selected number of clusters:", best_k, flush=True)
    print(f"Clustering test ARI: {test_ari:.5f}", flush=True)
    print(f"Clustering test NMI: {test_nmi:.5f}", flush=True)
    print(
        f"Classification-clustering disagreement: "
        f"{disagreement_rate:.4%}",
        flush=True
    )
    print("Results saved in results/ and results/figures/.", flush=True)


if __name__ == "__main__":
    main()