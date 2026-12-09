# Bidirectional Predictive Coding for Hierarchical Reasoning

**BPC — A Human Cognition-Inspired Framework for Hierarchical Inference**

**Hojin Jang Research Team · Department of Brain and Cognitive Engineering, Korea University**

[![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Implementation-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Status](https://img.shields.io/badge/Status-Research%20in%20Progress-lightgrey)

Research implementation of **Bidirectional Predictive Coding (BPC)**, developed as part of the *Human Cognition-Inspired Reasoning* project (Hierarchical Understanding and Semantic-Unit Reasoning, Year 1, 2026).

## Abstract

Hierarchical reasoning requires more than the sequential transformation of input information: high-level contextual representations must interact with lower-level observations to form coherent internal representations. Inspired by reciprocal information processing in the brain, we develop **Bidirectional Predictive Coding (BPC)**, an energy-based framework that integrates bottom-up and top-down prediction across neural hierarchies. Unlike unidirectional predictive coding, BPC introduces two complementary prediction pathways between adjacent layers and iteratively updates latent states by minimizing their joint prediction energy. We further investigate alignment between the two pathways and conflicts between their state-update gradients to characterize learning stability in deep networks. This framework serves as a computational foundation for context-preserving semantic representations and human cognition-inspired hierarchical reasoning. The current implementation focuses on controlled image classification experiments and the analysis of hierarchical inference dynamics.

## Method

### Bidirectional predictive coding

BPC associates each adjacent pair of layers with a bottom-up prediction function and a top-down prediction function. Latent states are refined through local prediction discrepancies in both directions.

```mermaid
flowchart BT
    X0["Input · x₀"] -->|Bottom-up| X1["Latent state · x₁"]
    X1 -->|Bottom-up| X2["Latent state · x₂"]
    X2 -->|Bottom-up| XL["High-level state · xL"]
    XL -->|Top-down| X2
    X2 -->|Top-down| X1
    X1 -->|Top-down| X0
    classDef latent fill:#e8eef8,stroke:#5577a6,color:#172b4d;
    classDef boundary fill:#f3f4f6,stroke:#8a929e,color:#24292f;
    class X1,X2 latent;
    class X0,XL boundary;
    linkStyle 0,1,2 stroke:#3976bb,stroke-width:2px;
    linkStyle 3,4,5 stroke:#c17b36,stroke-width:2px;
```

*Conceptual overview of BPC. Bottom-up predictions convey observation-driven information, while top-down predictions provide higher-level constraints on lower-level representations.*

Let $x_l$ denote the state at layer $l$, and let $f_l$ and $g_l$ be the bottom-up and top-down prediction functions, respectively. The corresponding prediction errors are

$$
\varepsilon_l^{\uparrow}=x_l-f_l(x_{l-1};W_l^{\uparrow}),
\qquad
\varepsilon_l^{\downarrow}=x_{l-1}-g_l(x_l;W_l^{\downarrow}).
$$

For the squared-error formulation, the joint prediction energy is

$$
E_{\mathrm{BPC}}=\frac{\alpha_{\uparrow}}{2}\sum_{l=1}^{L}\|\varepsilon_l^{\uparrow}\|_2^2
+\frac{\alpha_{\downarrow}}{2}\sum_{l=1}^{L}\|\varepsilon_l^{\downarrow}\|_2^2.
$$

Here, $\alpha_{\uparrow}$ and $\alpha_{\downarrow}$ control the relative contributions of the two pathways. The upward output term may instead use the configured classification loss.

### Iterative inference and learning

During supervised training, the input and target define the boundary states. With the network parameters fixed, the hidden states are initialized and iteratively refined:

$$
x_l^{(t+1)}=x_l^{(t)}-\eta_x\nabla_{x_l}E_{\mathrm{BPC}}.
$$

The inferred states are then detached and used to update the bottom-up and top-down parameters. The base implementation uses SGD for state inference and Adam for parameter optimization.

### Experimental variants

| Method | Description |
| :--- | :--- |
| **BPC** | Independent learnable bottom-up and top-down pathways. |
| **BPC + Alignment** | Cosine-based alignment between the two prediction pathways. |
| **BPC + Gradient Projection** | PCGrad-style projection to investigate conflicting directional state gradients. |
| **BPC (Shared Weights)** | Shared-weight variant for comparison with independent prediction pathways. |

Unidirectional predictive coding (PC) and conventional backpropagation (BP) are included as comparison methods.

## Repository Structure

```text
ABPC/
├── BPC/                  # BPC and alignment variants
│   ├── architecture_bpc.py
│   ├── bpc.py
│   ├── bpc_train.py
│   ├── bpc_align.py
│   ├── bpc_align_v1.py
│   └── bpc_align_train.py
├── BPC_gradient/         # Directional state-gradient projection
├── BPC_same/             # Shared-weight BPC
├── PC_LR/                # Predictive coding experiments
├── sPC/                  # Unidirectional PC baseline
├── bp_train.py           # Backpropagation baseline
└── README.md
```

## Installation

Clone the repository and install the core dependencies:

```bash
git clone https://github.com/Human-cognition-inspired-reasoning/Hierarchical-understanding-Semantic-unit-reasoning.git
cd Hierarchical-understanding-Semantic-unit-reasoning/ABPC

python -m pip install torch torchvision tqdm wandb
```

A CUDA-enabled GPU is recommended. Install a PyTorch build compatible with your CUDA environment; exact package versions are not currently pinned in the repository.

**Before running:** replace the hard-coded dataset `root` paths in the training scripts with a writable local directory, such as `./data`. The scripts use torchvision to download the datasets. For online experiment logging, run `wandb login`; alternatively, use `WANDB_MODE=offline`.

## Experiments

### Training BPC

Example configuration on CIFAR-10 with an MLP4 backbone:

```bash
python BPC/bpc_train.py \
    --model MLP4 \
    --dataset CIFAR10 \
    --activation relu \
    --iters 5 \
    --alpha_down 1.0 \
    --weight_init kaiming \
    --seed 100
```

### Alignment and baselines

```bash
# BPC + Alignment
python BPC/bpc_align_train.py --model MLP4 --dataset CIFAR10 \
    --activation relu --iters 5 --seed 100

# Unidirectional predictive coding
python sPC/pc_train.py --model MLP4 --dataset CIFAR10 \
    --activation relu --iters 5 --seed 100

# Backpropagation
python bp_train.py --model MLP4 --dataset CIFAR10 \
    --activation relu --seed 100
```

### Configuration

| Argument | Description |
| :--- | :--- |
| `--dataset` | `MNIST`, `CIFAR10`, or `CIFAR100` |
| `--model` | Backbone, e.g., `MLP4`, `MLP8`, `MLP16` (dataset-dependent) |
| `--activation` | Activation function, e.g., `relu` or `tanh` |
| `--iters` | Number of state inference iterations (PC/BPC) |
| `--alpha_down` | Weight of the top-down prediction energy (BPC) |
| `--weight_init` | Weight initialization method |
| `--seed` | Random seed |

Use `--help` on the corresponding script for available arguments. Learning rates and weight decay are currently configured within the training scripts. Commands above are examples based on the existing interfaces, not independently reproduced paper configurations.

## Evaluation and Analysis

The experiments are designed to characterize BPC along three axes:

| Evaluation | Measurements |
| :--- | :--- |
| **Predictive performance** | Classification accuracy across network depths and activation functions. |
| **Inference dynamics** | Layer-wise directional prediction errors, energy trajectories, and state-update magnitudes. |
| **Learning stability** | Gradient conflict, weight alignment, and the effects of alignment and gradient projection. |

The base training script logs experiments through Weights & Biases and saves diagnostic tensors (prediction errors, states, weights, gradients, and alignment angles) under `result/BPC/`.

The present image classification experiments assess the underlying hierarchical prediction mechanism. Direct evaluation of semantic context preservation and complex reasoning remains an objective of ongoing research.

## Project and Acknowledgments

This work is conducted by the **Hojin Jang Research Team at Korea University** as part of the hierarchical understanding research track of the Human Cognition-Inspired Reasoning project. The first-year research (2026) focuses on designing brain-inspired mechanisms for preserving implicit context. BPC is developed as a foundation for subsequent work on local context control and hierarchical inference.

