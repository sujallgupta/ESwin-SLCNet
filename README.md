# ESwin-SLCNet: Hybrid CNN–Transformer for Skin Lesion Classification

## Overview

ESwin-SLCNet is a hybrid deep learning model designed for **skin lesion classification** using dermoscopic images.

The architecture combines:

- CNN feature extraction
- Swin Transformer global feature learning
- Feature fusion for final classification

This hybrid design enables the model to capture both **local texture features** and **global contextual information**, which are important for accurate medical image analysis.

The model is trained and evaluated on the **HAM10000 Skin Lesion Dataset**.

---

## Dataset

This project uses the **HAM10000 (Human Against Machine with 10000 training images)** dataset for multi-class skin lesion classification.

Classes included:

- AKIEC – Actinic keratoses
- BCC – Basal cell carcinoma
- BKL – Benign keratosis-like lesions
- DF – Dermatofibroma
- MEL – Melanoma
- NV – Melanocytic nevi
- VASC – Vascular lesions

---

## Model Performance

### Cross Validation Results

| Metric | Score |
|------|------|
| Accuracy | **0.9117** |
| Precision | **0.8809** |
| Recall | **0.8692** |
| F1 Score | **0.8746** |
| ROC-AUC | **0.9875** |
| AUPR | **0.9277** |

---

### Fold Accuracy

```
[0.9121, 0.9251, 0.8937, 0.9131, 0.9146]
```

Mean Accuracy:

```
0.9117
```

---

## Class-Wise Accuracy

| Class | Accuracy |
|------|------|
| AKIEC | 0.7615 |
| BCC | 0.9047 |
| BKL | 0.8426 |
| DF | 0.9217 |
| MEL | 0.7871 |
| NV | 0.9514 |
| VASC | 0.9155 |

---

## Detailed Class Metrics

| Class | Accuracy | Precision | Recall | F1 Score | ROC-AUC | AUPR |
|------|------|------|------|------|------|------|
| AKIEC | 0.9876 | 0.8441 | 0.7615 | 0.8006 | 0.9899 | 0.8669 |
| BCC | 0.9900 | 0.9012 | 0.9047 | 0.9029 | 0.9956 | 0.9553 |
| BKL | 0.9636 | 0.8283 | 0.8426 | 0.8354 | 0.9833 | 0.9156 |
| DF | 0.9983 | 0.9298 | 0.9217 | 0.9258 | 0.9971 | 0.9601 |
| MEL | 0.9486 | 0.7591 | 0.7871 | 0.7728 | 0.9713 | 0.8529 |
| NV | 0.9373 | 0.9548 | 0.9514 | 0.9531 | 0.9832 | 0.9912 |
| VASC | 0.9981 | 0.9489 | 0.9155 | 0.9319 | 0.9922 | 0.9520 |

---

## Visualization Outputs

The project generates several evaluation visualizations:

- Grad-CAM heatmaps
- Precision-Recall curves
- F1-score plots
- Confusion matrix

All generated outputs are stored in the **results/** directory.

---

## Repository Structure

```
ESwin-SLCNet/
│
├── ESwin-SLCNet.ipynb
├── ESwin-SLCNet.py
│
├── dataset/
│
├── results/
│   ├── gradcam/
│   ├── recall_curve.png
│   ├── f1_score.png
│   └── confusion_matrix.png
│
├── models/
└── README.md
```
