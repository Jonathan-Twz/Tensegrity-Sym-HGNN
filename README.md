# Tensegrity-HGNN: Heterogeneous Graph Neural Networks for Tensegrity Robot Control

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.0+-green.svg)](https://pytorch-geometric.readthedocs.io/)

## 📖 Project Overview

Tensegrity-HGNN is a Heterogeneous Graph Neural Network (HGNN) based control system for tensegrity robots. This project leverages graph neural networks to process robot sensor data and achieve intelligent control and state prediction.

### 🎯 Key Features

- **Heterogeneous Graph Neural Network Architecture**: Supports complex graph structures with multiple node types (rods, tendons, endcaps)
- **Symmetry Awareness**: Built-in symmetry layers that leverage geometric symmetries to improve model performance
- **Multi-modal Data Fusion**: Integrates IMU data, tendon length, and contact state information
- **Real-time Prediction**: Supports real-time state prediction and control decisions
- **Extensible Architecture**: Modular design for easy extension and customization
- **CNN Baseline**: Includes Convolutional Neural Network (CNN) models for performance comparison

## 🏗️ System Architecture

### Core Components

```
Tensegrity-Sym-HGNN/
├── CNN/                       # Convolutional Neural Network baselines
│   ├── contact_cnn.py         # CNN model definition
│   ├── train_cnn.py           # CNN training script
│   ├── test_cnn.py            # CNN testing script
│   └── *.txt                  # CNN results
├── models/                    # Neural network model definitions
│   ├── hgnn_symmetry.py       # Symmetry-aware HGNN model
│   ├── hgnn_symmetry_v2.py    # Improved symmetry HGNN
│   ├── mihgnn.py              # Morphological-Informed HGNN model
│   ├── tensegrity-symmetry-config.yaml # D3 Symmetry group configuration
│   └── *.yaml                 # Other model configuration files
├── data/                      # Datasets and data processing
│   ├── *.txt                  # Sensor data files
│   └── all_unique_labels.txt  # Label definitions
├── utils/                     # Utility functions
│   ├── dataProcessor.py       # Data processing utilities
│   ├── graphParser.py         # Graph structure parser
│   ├── metrics.py             # Evaluation metrics
│   └── trainHelper.py         # Training helper functions
├── hgnn_dataset.py            # Basic dataset class
├── hgnn_dataset_aug.py        # Augmented dataset class
├── hgnn_dataset_with_labels.py # Enhanced dataset with label validation
├── hgnn_symmetry_train_classification.py # Main training script for Symmetry-HGNN
├── hgnn_symmetry_helper.py    # Helper functions for Symmetry-HGNN training
├── mihgnn_train_classification.py # Training script for MI-HGNN
├── mihgnn_aug_train_classification.py # Training script for MI-HGNN with augmentation
├── mihgnn_helper.py           # Helper functions for MI-HGNN
└── README.md
```

### Graph Structure Design

The system uses heterogeneous graphs to represent tensegrity robots:

- **Node Types**:
  - **Endcaps**: 6 endcap nodes (s0-s5)
  - **Tendons**: 9 tendon nodes (t02, t03, t04, t13, t14, t15, t24, t25, t35)
  - **Rods**: 6 rod nodes

- **Edge Types**:
  - Rod-endcap connections
  - Tendon-endcap connections
  - Endcap-rod connections
  - Endcap-tendon connections

## 🚀 Quick Start

### Requirements

```bash
Python >= 3.8
PyTorch >= 1.9
PyTorch Geometric >= 2.0
numpy
torch_geometric
wandb (optional, for experiment tracking)
```

### Installation

```bash
pip install torch torch-geometric numpy wandb
```

### Basic Usage

#### 1. Train Symmetry-aware HGNN Model

```bash
python hgnn_symmetry_train_classification.py
```

#### 2. Train Morphological-Informed HGNN Model

```bash
python mihgnn_train_classification.py
```

#### 3. Train with Data Augmentation

```bash
python mihgnn_aug_train_classification.py
```

#### 4. Train CNN Baseline

To train the CNN model for comparison:

```bash
cd CNN
python train_cnn.py
```

## 📊 Dataset

### Data Format

The dataset contains the following sensor information:
- **IMU Data**: 18-dimensional linear acceleration and angular velocity data
- **Tendon Length**: 9-dimensional tendon length data
- **Labels**: Contact state labels (6-dimensional)

### Available Datasets

The `data/` directory contains various datasets for different motion scenarios:
- `imu-tendon-contact-100hz-mix-clean-*.txt`: Mixed clean data useful for general training
- Directional movement data: `*-forward.txt`, `*-backward.txt`, `*-FL.txt` (Front-Left), `*-FR.txt` (Front-Right), `*-BL.txt` (Back-Left), `*-BR.txt` (Back-Right)
- Large turn variations: `*-largeturn.txt`
- Other variations: `*-sinsoid.txt`, `*-various-radius.txt`

### Dataset Variants

The project provides multiple dataset classes:

- **Standard Dataset (`hgnn_dataset.py`)**: Basic data loading for graph networks.
- **Augmented Dataset (`hgnn_dataset_aug.py`)**: Includes data augmentation techniques.
- **Labeled Dataset (`hgnn_dataset_with_labels.py`)**: Enhanced dataset handling with label validation.

## 🧠 Model Architecture

### Symmetry-aware HGNN

`hgnn_symmetry.py` implements a heterogeneous graph neural network with geometric symmetry awareness. It explicitly models the physical symmetries of the tensegrity robot (e.g., D3 dihedral group) to improve data efficiency and generalization.

- **Symmetry Layers**: Automatically identify and apply geometric transformations defined in `models/tensegrity-symmetry-config.yaml`.
- **Inverse Symmetry Layers**: Restore original coordinate systems after processing.
- **Group Theory Integration**: Supports rotational and reflection symmetries (r, r2, f, fr, fr2) for rods and tendons.

### Morphological-Informed HGNN

`mihgnn.py` implements a morphological-informed heterogeneous graph neural network:

- Incorporates morphological knowledge of the tensegrity structure
- Leverages geometric relationships between components
- Enhanced performance through structural awareness

### CNN Baseline

The `CNN/` directory contains a Convolutional Neural Network implementation serving as a baseline for performance comparison against the graph-based approaches.

## 📉 Loss Functions

The system employs a sophisticated `CombinedLoss` (in `utils/metrics.py`) designed to handle class imbalance and structural constraints:

1.  **Weighted BCE**: Binary Cross Entropy with specific positive/negative weights.
2.  **Asymmetric Focal Loss**: Suppresses easy negatives and focuses on hard examples, reducing false positives.
3.  **Tversky Loss**: Optimizes for precision/recall balance, controlled by alpha/beta parameters.
4.  **Structural Priors ($L_{struct}$)**: Enforces physical constraints:
    *   **Mutual Exclusion**: Certain states cannot co-occur.
    *   **Cardinality**: Expects a certain number of active contacts.
    *   **At-least-one**: Penalizes predictions with zero active contacts.
5.  **L1 Regularization**: Element-wise penalty on logits.

## ⚙️ Configuration Parameters

Each model script contains configuration sections at the beginning of the `main` function or uses YAML configuration files in `models/`.

Key parameters include:
- `history_length`: Number of time steps to look back (default: 100 or 50)
- `batch_size`: Training batch size
- `hidden_size`: Hidden layer dimension
- `normalize`: Whether to normalize input features

## 📈 Performance Metrics

The system tracks classification performance including accuracy and F1 score. Results are often saved to `*.txt` files or logged via Weights & Biases if configured.

## 🔧 Customization and Extension

### Modifying Graph Structure

The graph structure is defined in `utils/graphParser.py`. You can modify `HeteroRobotGraph` class to change how nodes and edges are constructed.

### Adding New Models

New models can be added to the `models/` directory. Ensure they inherit from appropriate PyTorch Geometric base classes and handle heterogeneous data structures correctly.
