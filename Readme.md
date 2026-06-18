# Diabetic Retinopathy Detection: Production-Grade Diabetic Retinopathy Detection

## Overview

RetinaGuard is a deep learning-based medical imaging project designed to detect and classify Diabetic Retinopathy (DR) from retinal fundus photographs. The system uses EfficientNet-B6, advanced retinal image preprocessing, and ordinal regression to predict DR severity on the APTOS 2019 Blindness Detection dataset.

The project replicates a high-performing Kaggle training pipeline and includes image preprocessing, model training, evaluation using Quadratic Weighted Kappa, and an inference pipeline for single-image and batch predictions.

---

## Features

* EfficientNet-B6 backbone using PyTorch and timm
* BatchNorm replaced with GroupNorm for improved training stability
* Ben Graham retinal image preprocessing
* Circular retina cropping and enhancement
* Ordinal regression-based DR severity prediction
* Optimized thresholding using OptimizedRounder
* Quadratic Weighted Cohen's Kappa evaluation
* Single image inference
* Batch inference from CSV files
* Reproducible preprocessing pipeline matching training

---

## Dataset

This project uses the [APTOS 2019 Blindness Detection dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)


## 
[best_model_kappa_512.pth](https://drive.google.com/file/d/1Uhz4FVWeO7JAWhWdrHCG1P4zVUjeBlQo/view?usp=sharing)

## 
[pytorch_model_effb6.bin](https://drive.google.com/file/d/1-VpGiN1ipd_TCUhD94PzW-2uj0upYMk-/view?usp=sharing)



### DR Severity Classes

| Class | Diagnosis        |
| ----- | ---------------- |
| 0     | No DR            |
| 1     | Mild             |
| 2     | Moderate         |
| 3     | Severe           |
| 4     | Proliferative DR |

---

## Model Architecture

### Backbone

EfficientNet-B6

```python
timm.create_model("efficientnet_b6", pretrained=False)
```

### Modifications

* BatchNorm2d replaced with GroupNorm (32 groups)
* Custom regression head:

```python
nn.Linear(in_features, 1)
```

### Loss Function

```python
nn.MSELoss()
```

The model predicts a continuous DR severity score which is later converted into one of five classes using optimized thresholds.

---

## Image Preprocessing

### Stage 1: Offline Processing

1. Load image using OpenCV
2. Circular retina crop
3. Largest contour extraction
4. Resize to 512×512
5. Ben Graham preprocessing

```python
cv2.addWeighted(img, 4, blur, -4, 128)
```

### Stage 2: Model Input Processing

```python
Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225)
)
```

---

## Training Augmentations

* Rotate(40°)
* ColorJitter
* HorizontalFlip

These augmentations are applied only during training.

---

## Evaluation Metric

The primary evaluation metric is:

### Quadratic Weighted Cohen's Kappa

```python
cohen_kappa_score(
    y_true,
    y_pred,
    weights="quadratic"
)
```

### Results

| Metric                     | Score  |
| -------------------------- | ------ |
| Best Validation Kappa      | 0.9102 |
| Optimized Validation Kappa | 0.9174 |

---

## Optimized Thresholds

Predicted regression outputs are converted to DR classes using the following thresholds:

| Score Range     | Class |
| --------------- | ----- |
| < 0.5589        | 0     |
| 0.5589 – 1.3878 | 1     |
| 1.3878 – 2.4003 | 2     |
| 2.4003 – 3.3840 | 3     |
| ≥ 3.3840        | 4     |

---

## Project Structure

```text
MLT/
│
├── DATASET/
│   └── aptos2019-blindness-detection/
│
├── efficient-net-b6.ipynb
├── inference_pipeline.py
├── rounding_coefficients.json
├── pytorch_model_effb6.bin
├── best_model_kappa_512.pth
│
└── README.md
```

---

## Model Files

### Pretrained Backbone

```text
pytorch_model_effb6.bin
```

ImageNet-pretrained EfficientNet-B6 weights.

### Trained DR Model

```text
best_model_kappa_512.pth
```

Fine-tuned Diabetic Retinopathy model used for inference.

---

## Inference

### Single Image

```bash
python inference_pipeline.py path/to/image.png
```

### Batch Prediction

```bash
python inference_pipeline.py \
  --csv test.csv \
  --image-dir train_images \
  --output predictions.csv
```

### Preprocessing Only

```bash
python inference_pipeline.py \
  --preprocess-only train_images
```

---

## Technology Stack

* Python
* PyTorch
* timm
* Albumentations
* OpenCV
* NumPy
* Pandas
* Scikit-Learn
* Matplotlib

---

## Future Improvements

* Grad-CAM explainability
* FastAPI deployment
* Docker containerization
* MLflow experiment tracking
* Model monitoring and drift detection
* Clinical validation pipeline

---

## Disclaimer

This project is intended for research and educational purposes only and should not be used as a standalone clinical diagnostic tool. Medical decisions must always be made by qualified healthcare professionals.
