# TAL-Net: Temporal Action Localization in Untrimmed Videos

**An ongoing deep learning research project focused on detecting and localizing action segments in untrimmed videos using temporal boundary prediction and fractional boundary refinement.**

## Overview

Temporal Action Localization (TAL) aims to identify *when* an action occurs in an untrimmed video by predicting its start and end timestamps.

Unlike action recognition, which classifies an entire video or clip, TAL must identify multiple action instances and their temporal boundaries.

This project explores a custom deep learning framework built with **PyTorch**, using pre-extracted **Temporal Segment Network (TSN) features** and a hybrid architecture combining recurrent networks, local attention, and temporal convolution.

The project is currently under active development. Different architectures, model configurations, and training strategies are being investigated to improve generalization and boundary localization accuracy.

## Key Features

- Temporal action localization using pre-extracted TSN features.
- Parallel BiLSTM and Local Transformer feature-learning branches.
- Separate start and end boundary prediction.
- Fractional temporal boundary refinement using a local BiLSTM.
- Custom training, inference, and temporal proposal generation pipeline.
- Evaluation using temporal AP, Recall@K, and boundary-level metrics.

## Dataset and Input Features

The experiments use the **ActivityNet 1.3** dataset.

Instead of processing raw video frames during training, the framework uses pre-extracted TSN features.

| Property | Value |
|---|---|
| Dataset | ActivityNet 1.3 |
| Feature extractor | TSN |
| Temporal positions | 100 |
| Feature dimensions | 400 |
| Input shape | `(100, 400)` |
| Feature representation | RGB + Optical Flow |

Each video is represented by a feature tensor:

```python
(B, 100, 400)
```

Where:
- `B` represents the batch size.
- `100` represents temporal positions.
- `400` represents the feature dimension at each position.

## Model Architecture

### Architecture 
![Architecture](files/architecture.png)

The current architecture uses three parallel feature-learning branches followed by temporal feature fusion.

### 1. BiLSTM Branch

A Bidirectional LSTM processes the temporal feature sequence to capture dependencies between past and future temporal positions.

### 2. Local Transformer Branch

A Transformer encoder with local multi-head self-attention learns contextual relationships between neighbouring temporal positions.

The local attention mechanism restricts attention to a configurable temporal window.

### 3. Feature Projection Branch

A feed-forward network independently transforms each temporal feature vector to provide an additional learned representation.

### 4. Temporal Feature Fusion

The outputs of the three branches are concatenated and passed through temporal convolution layers to generate fused temporal representations.

### 5. Boundary Prediction

Two separate prediction channels estimate:

- Start boundary confidence.
- End boundary confidence.

The model generates 100 predictions for each boundary type.

### 6. Fractional Boundary Refinement

A local BiLSTM processes neighbouring temporal features around each candidate boundary.

It predicts fractional offsets for start and end positions, allowing the model to refine boundaries beyond integer temporal positions.

## Temporal Coordinate Representation

The framework uses 100 temporal positions indexed from `0` to `99`.

Ground-truth timestamps in seconds are converted into continuous feature coordinates:

\[
x = \frac{t}{D}\times 99
\]

Where:

- \(t\) is the timestamp in seconds.
- \(D\) is the video duration.
- \(x\) is the continuous temporal coordinate.

The nearest integer position is used for boundary classification, while the fractional difference is used as the offset regression target.

This allows the model to predict temporal boundaries between neighbouring feature positions.

## Training

The model is trained using separate supervision for start and end boundary confidence and fractional offset regression.

The training pipeline includes:

- Boundary classification loss.
- Masked offset regression loss.
- Gradient clipping.
- Validation-based checkpoint selection.
- Training and validation loss monitoring.

The implementation is configurable to experiment with different model dimensions, dropout rates, and architectural components.

## Evaluation

The inference pipeline generates temporal action proposals by combining predicted start and end boundaries, refining their coordinates, and applying proposal filtering and Non-Maximum Suppression (NMS).

The framework evaluates localization using:

- Average Precision (AP) at different temporal IoU thresholds.
- Recall@K.
- Boundary-level precision, recall, and F1-score.
- Training and validation loss analysis.

### Latest Validation Results

The following are the latest reported results from the current experimental model:

| Metric | Result |
|---|---:|
| AP@tIoU 0.50 | **41.95%** |
| AP@tIoU 0.75 | **21.62%** |
| AP@tIoU 0.95 | **4.22%** |
| Recall@50, tIoU 0.50 | **85.60%** |
| Recall@50, tIoU 0.75 | **53.00%** |
| Recall@50, tIoU 0.95 | **16.02%** |

**Evaluation details:**
- Validation videos: 4,728
- Ground-truth action segments: 7,293
- Generated proposals: 111,141

These are custom **class-agnostic temporal localization metrics**, not official ActivityNet class-wise mAP results.

The results are experimental and are being used to identify architectural and generalization limitations.

## Project Structure

The main implementation files are:

```text
TAL-Net/
│
├── src/
│      └── dataset.py       # Dataset loading and target generation
│      └──── model.py         # Temporal localization model
│      └──── train.py         # Training and validation pipeline
│      └──── predict.py       # Inference and evaluation
│
├── files/
│   └── results/     # Checkpoints, predictions and evaluation outputs
│   └───data/activitynet_1.3_annotations.json     #annotation file
│   └───data/fix_feat_100/        #folder inside it you need to download and move the .npy files tsn features files for every videos .   
│
│
├── requirements.txt
└── README.md
```

*The structure above describes the main project components; adjust it to match the final repository layout.*

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd TAL-Net
```

Create a virtual environment and  Activate it.

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the tsn feature files with link:  https://drive.google.com/drive/folders/17oA4y5xHrCHlHhbXFkpgYYx4HWt-KhCc?usp=sharing  
Move the files inside the project feature path : TAL-Net / files / data / fix_feat_100 

## Running the Project

### Training

Configure the dataset paths and training settings in the project configuration, then run:

```bash
python train.py
```

The training pipeline saves model checkpoints and validation results.

### Inference and Evaluation

Run inference using the selected checkpoint:

```bash
python predict.py
```

The inference pipeline generates predictions and evaluation reports.

**Note:** Dataset paths, checkpoint locations, and other configuration values must be set according to your local environment.

## Current Research and Future Work

This project is an ongoing research effort. Current investigations focus on understanding the limitations of temporal boundary prediction and improving model generalization.

Planned areas of investigation include:

- Exploring alternative recurrent, attention-based, and convolutional architectures.
- Studying the effect of model capacity and regularization on generalization.
- Improving start and end boundary detection.
- Investigating more effective fractional boundary refinement strategies.
- Studying the impact of temporal feature resolution and representation quality.
- Reducing false-positive boundary predictions.
- Improving localization performance at stricter temporal IoU thresholds.

Different architectural configurations and training strategies are being evaluated through controlled experiments.

## Technologies Used

- Python
- PyTorch
- NumPy
- Bidirectional LSTM
- Transformer Encoder
- Multi-Head Self-Attention
- Temporal Convolution
- Temporal Segment Network (TSN)
- ActivityNet 1.3

## Project Status

**Ongoing Research and Development**

The current implementation demonstrates promising proposal-level localization performance. However, precise boundary detection and generalization remain areas of active investigation.

The architecture is not considered final, and further experiments are being conducted to improve localization accuracy and model performance.

---

**TAL-Net — Exploring deep learning architectures for temporal action localization in untrimmed videos.**