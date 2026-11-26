cd ~/ML_Assignment_3

cat > README.md <<'EOF'
# Machine Learning Assignment 3

Implementation and experimental analysis for Machine Learning Assignment 3 using the CIFAR-10 dataset.

## 1. Project Overview

This repository contains implementations, experiments, trained models, evaluation results, and visualizations for Questions 1 to 4.

### Q1: MLP Experiments
- Comparison of shallow-wide and deep-narrow MLP architectures.
- Random-label memorization experiment.

### Q2: Classification Under Input Transformations
- MLP and CNN classification experiments.
- Clean, permuted, and centrally occluded CIFAR-10 images.
- Test-set evaluation and class-wise analysis.

### Q3: Convolutional Autoencoders
- Autoencoder bottleneck sizes of 4, 16, and 64.
- Denoising autoencoder experiment.
- Reconstruction evaluation and linear-probe experiments.

### Q4: Feature-Based Classification and Clustering
- CNN feature extraction.
- SVM model selection and evaluation.
- K-means clustering analysis.
- Decision-boundary and class-pair error analysis.

## 2. Repository Structure

```text
ML_Assignment_3/
├── configs/
│   └── config.yaml
├── data/
│   ├── cifar10_split_seed_26013.npz
│   └── split_info_seed_26013.json
├── results/
│   ├── figures/
│   ├── model checkpoints
│   ├── CSV experiment logs
│   ├── JSON summaries
│   └── evaluation artifacts
├── scripts/
│   ├── prepare_data.py
│   ├── run_q1a.py
│   ├── run_q1b.py
│   ├── run_q2.py
│   ├── run_q2c.py
│   ├── run_q3.py
│   ├── run_q3c.py
│   └── run_q4.py
├── src/
│   ├── models/
│   ├── experiments/
│   ├── data_loader.py
│   └── train_utils.py
├── evaluate_q2.py
├── main.tex
├── Assignment_3.pdf
├── requirements.txt
└── README.md