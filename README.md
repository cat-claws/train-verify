# A Unified Training-Verification Framework for Scalable Probabilistic Robustness Guarantees

This repository contains the official implementation of our paper:

**_A Unified Training-Verification Framework for Scalable Probabilistic Robustness Guarantees_**

Our framework provides **statistically rigorous probabilistic robustness guarantees** for neural networks. It integrates:

- **Sequential Probability Ratio Testing (SPRT)** for efficient robustness assessment  
- **Hoeffding-based concentration bounds** to generalize robustness guarantees to unseen data  
- A **variance-reduction training objective** encouraging locally consistent predictions  

Together, these components enable models that are both **accurate** and **certifiably robust**, supporting reliable deployment in safety-critical applications.

---

## Features

- **Probabilistic robustness certification** beyond individual samples  
- **Efficient SPRT-based verification** requiring minimal samples  
- **Hoeffding-based generalization bounds** for distribution-level guarantees  
- **Variance-reduction objective** designed to improve certifiable robustness  
- **Reproducible experiments** on MNIST, SVHN, CIFAR-10, and CIFAR-100  
- **Demo scripts** for quick end-to-end training and verification  

---

## Repository Structure

```
.
├── requirements.txt        # Python dependencies
├── sampling.py             # Vicinity sampling and perturbation generation
├── steps.py                # Training loop, verification logic, and loss definitions
│
├── utils/                  # Helper modules (logging, datasets, metrics, etc.)
│
├── experiments/            # Scripts for reproducing all experimental results
├── checkpoints/            # Saved model checkpoints
│
├── progress-trend/         # Training curves (accuracy, mean/std, etc.)
├── progress-trend2/        # Additional analysis plots
│
└── demo/                   # Minimal example for training + verification
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run a Quick Demo

```bash
python demo/run_demo.py
```

This demo:

1. Trains a CNN using the *mean + std* objective  
2. Applies SPRT-based robustness testing  
3. Computes certified probabilistic robustness via Hoeffding bounds  

---

## Training

Train a model with the variance-reduction objective:

```bash
python experiments/train_model.py --dataset cifar10 --epochs 100
```

Common arguments:

- `--dataset {mnist, svhn, cifar10, cifar100}`
- `--lambda` — weight on variance term  
- `--samples-per-vicinity` — number of perturbation samples  
- `--epsilon` — perturbation radius  

Checkpoints are saved automatically to `checkpoints/`.

---

## Verification

Run full probabilistic robustness verification:

```bash
python experiments/verify_model.py --checkpoint checkpoints/model.pt
```

This script performs:

1. **SPRT** on each test sample  
2. Aggregation of acceptance rates  
3. Application of **Hoeffding bounds** to obtain certified robustness guarantees  

Outputs include:

- Effective sample mean  
- Certified confidence bounds  
- Plots saved under `progress-trend/`

---

## Reproducing Paper Results

Each dataset has a corresponding experiment script. For example:

```bash
python experiments/run_cifar10.py
```

This reproduces:

- Table 1 accuracy results  
- Figure 4 robustness comparisons  

---

