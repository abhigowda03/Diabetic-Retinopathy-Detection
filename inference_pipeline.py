"""
EfficientNet-B6 Diabetic Retinopathy Inference Pipeline
Matches training in efficient-net-b6.ipynb exactly.

IMPORTANT — two weight files:
  - pytorch_model_effb6.bin  : ImageNet pretrained backbone (initialization only)
  - best_model_kappa_512.pth : Fine-tuned APTOS model (use this for inference)

The .bin file alone cannot produce trained DR predictions.
Download best_model_kappa_512.pth from your Kaggle notebook output.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Sequence, Union

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from albumentations import Compose, Normalize
from albumentations.pytorch import ToTensorV2
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

# ==============================================================================
# Constants — must match efficient-net-b6.ipynb
# ==============================================================================
MODEL_NAME = "efficientnet_b6"
IMAGE_SIZE = 512
BATCH_SIZE = 4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Optimized rounding thresholds from notebook validation run
DEFAULT_ROUNDING_COEFFICIENTS = [
    0.55885086,
    1.38781586,
    2.40031052,
    3.38400803,
]

DIAGNOSIS_LABELS = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "DATASET" / "aptos2019-blindness-detection"
DEFAULT_PRETRAINED_BIN = PROJECT_ROOT / "pytorch_model_effb6.bin"
DEFAULT_FINETUNED_PTH = PROJECT_ROOT / "best_model_kappa_512.pth"
DEFAULT_PREPROCESSED_DIR = PROJECT_ROOT / "preprocessed_512"
DEFAULT_COEFFICIENTS_JSON = PROJECT_ROOT / "rounding_coefficients.json"


# ==============================================================================
# Preprocessing (identical to notebook)
# ==============================================================================
def circle_crop(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    return image[y : y + h, x : x + w]


def apply_ben_graham_preprocessing(image: np.ndarray, sigma_x: float = 30) -> np.ndarray:
    blurred_image = cv2.GaussianBlur(image, (0, 0), sigma_x)
    return cv2.addWeighted(image, 4, blurred_image, -4, 128)


def preprocess_fundus_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    Stage-1 preprocessing: circle crop → resize 512 → Ben Graham.
    Returns BGR uint8 image (same as preprocess_directory output).
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    processed = circle_crop(image)
    processed = cv2.resize(processed, (IMAGE_SIZE, IMAGE_SIZE))
    processed = apply_ben_graham_preprocessing(processed)
    return processed


def preprocess_directory(input_dir: Union[str, Path], output_dir: Union[str, Path]) -> Path:
    """Batch offline preprocessing — mirrors notebook preprocess_directory()."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = [
        f
        for f in os.listdir(input_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    for filename in tqdm(image_files, desc=f"Preprocessing {input_dir.name}"):
        input_path = input_dir / filename
        output_path = output_dir / filename

        image = cv2.imread(str(input_path))
        if image is None:
            continue

        processed = circle_crop(image)
        processed = cv2.resize(processed, (IMAGE_SIZE, IMAGE_SIZE))
        processed = apply_ben_graham_preprocessing(processed)
        cv2.imwrite(str(output_path), processed)

    return output_dir


def get_inference_transform() -> Compose:
    """Stage-2 transforms for validation/test/inference (no augmentation)."""
    return Compose(
        [
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def image_to_tensor(bgr_image: np.ndarray, transform: Compose | None = None) -> torch.Tensor:
    """Convert preprocessed BGR image to model input tensor."""
    transform = transform or get_inference_transform()
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    tensor = transform(image=rgb)["image"]
    return tensor.unsqueeze(0)


# ==============================================================================
# Model (identical to notebook)
# ==============================================================================
def replace_batchnorm_with_groupnorm(module: nn.Module, num_groups: int = 32) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            if num_channels % num_groups == 0:
                setattr(module, name, nn.GroupNorm(num_groups=num_groups, num_channels=num_channels))
        else:
            replace_batchnorm_with_groupnorm(child, num_groups)


class EfficientNetModel(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, pretrained_model_path: Path | None = None):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=False)
        replace_batchnorm_with_groupnorm(self.model)

        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(nn.Linear(in_features, 1))

        if pretrained_model_path and pretrained_model_path.exists():
            state = torch.load(pretrained_model_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_inference_model(
    weights_path: Path,
    device: torch.device,
    from_pretrained_bin: bool = False,
) -> EfficientNetModel:
    """
    Load model for inference.

    from_pretrained_bin=False → load fine-tuned state_dict (.pth) with strict=True
    from_pretrained_bin=True  → load .bin backbone only (not recommended for DR inference)
    """
    model = EfficientNetModel(MODEL_NAME, pretrained_model_path=None).to(device)

    if from_pretrained_bin:
        state = torch.load(weights_path, map_location=device, weights_only=False)
        model.model.load_state_dict(state, strict=False)
    else:
        state = torch.load(weights_path, map_location=device, weights_only=False)
        model.load_state_dict(state, strict=True)

    model.eval()
    return model


# ==============================================================================
# Post-processing (identical to notebook OptimizedRounder)
# ==============================================================================
class OptimizedRounder:
    def __init__(self, coefficients: Sequence[float] | None = None):
        self.coef_ = np.array(coefficients if coefficients is not None else DEFAULT_ROUNDING_COEFFICIENTS)

    def _kappa_loss(self, coef: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        x_p = self.predict(x, coef)
        return -cohen_kappa_score(y, x_p, weights="quadratic")

    def fit(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        loss_partial = lambda coef: self._kappa_loss(coef, x, y)
        initial_coef = [0.5, 1.5, 2.5, 3.5]
        self.coef_ = minimize(loss_partial, initial_coef, method="nelder-mead")["x"]
        return self.coef_

    def predict(self, x: np.ndarray, coef: Sequence[float] | None = None) -> np.ndarray:
        coef = np.array(coef if coef is not None else self.coef_)
        x_p = np.copy(x)
        for i, pred in enumerate(x_p):
            if pred < coef[0]:
                x_p[i] = 0
            elif pred < coef[1]:
                x_p[i] = 1
            elif pred < coef[2]:
                x_p[i] = 2
            elif pred < coef[3]:
                x_p[i] = 3
            else:
                x_p[i] = 4
        return x_p.astype(int)


def load_coefficients(path: Path | None = None) -> np.ndarray:
    path = path or DEFAULT_COEFFICIENTS_JSON
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return np.array(data["coefficients"])
    return np.array(DEFAULT_ROUNDING_COEFFICIENTS)


def save_coefficients(coefficients: Sequence[float], path: Path | None = None) -> None:
    path = path or DEFAULT_COEFFICIENTS_JSON
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"coefficients": [float(c) for c in coefficients]}, f, indent=2)


# ==============================================================================
# Inference API
# ==============================================================================
@torch.no_grad()
def predict_raw(model: nn.Module, image_tensor: torch.Tensor, device: torch.device) -> float:
    output = model(image_tensor.to(device)).squeeze().cpu().numpy()
    return float(np.atleast_1d(output)[0])


def predict_image(
    model: nn.Module,
    image_path: Union[str, Path],
    device: torch.device,
    rounder: OptimizedRounder | None = None,
    use_cached_preprocessed: Path | None = None,
) -> dict:
    """
    Full inference on one fundus image.

    Pipeline:
      1. circle crop + resize 512 + Ben Graham  (or load cached preprocessed image)
      2. RGB + ImageNet normalize + ToTensorV2
      3. EfficientNet-B6 regression forward pass
      4. OptimizedRounder threshold mapping → class 0–4
    """
    rounder = rounder or OptimizedRounder()

    if use_cached_preprocessed and use_cached_preprocessed.exists():
        bgr = cv2.imread(str(use_cached_preprocessed))
    else:
        bgr = preprocess_fundus_image(image_path)

    tensor = image_to_tensor(bgr)
    raw_pred = predict_raw(model, tensor, device)
    diagnosis = int(OptimizedRounder().predict(np.array([raw_pred]), rounder.coef_)[0])

    return {
        "image_path": str(image_path),
        "raw_prediction": raw_pred,
        "diagnosis": diagnosis,
        "diagnosis_label": DIAGNOSIS_LABELS[diagnosis],
    }


def predict_batch(
    model: nn.Module,
    image_paths: Sequence[Union[str, Path]],
    device: torch.device,
    rounder: OptimizedRounder | None = None,
    preprocessed_dir: Path | None = None,
) -> list[dict]:
    rounder = rounder or OptimizedRounder()
    results = []

    for path in tqdm(image_paths, desc="Predicting"):
        path = Path(path)
        cached = preprocessed_dir / f"{path.stem}.png" if preprocessed_dir else None
        try:
            results.append(
                predict_image(
                    model,
                    path,
                    device,
                    rounder=rounder,
                    use_cached_preprocessed=cached,
                )
            )
        except FileNotFoundError:
            results.append(
                {
                    "image_path": str(path),
                    "raw_prediction": None,
                    "diagnosis": -1,
                    "diagnosis_label": "ERROR: file not found",
                }
            )

    return results


def predict_from_csv(
    model: nn.Module,
    csv_path: Path,
    image_dir: Path,
    device: torch.device,
    rounder: OptimizedRounder | None = None,
    preprocessed_dir: Path | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Mirror notebook load_and_predict_test_data() for local paths."""
    df = pd.read_csv(csv_path)
    rounder = rounder or OptimizedRounder()
    raw_preds = []

    for img_id in tqdm(df["id_code"], desc="Predicting from CSV"):
        raw_path = image_dir / f"{img_id}.png"
        cached = preprocessed_dir / f"{img_id}.png" if preprocessed_dir else None

        if not raw_path.exists() and (cached is None or not cached.exists()):
            raw_preds.append(-1.0)
            continue

        bgr = cv2.imread(str(cached if cached and cached.exists() else preprocess_fundus_image(raw_path)))
        tensor = image_to_tensor(bgr)
        raw_preds.append(predict_raw(model, tensor, device))

    raw_preds = np.array(raw_preds)
    if -1.0 in raw_preds:
        valid = raw_preds[raw_preds != -1.0]
        mode_val = int(pd.Series(OptimizedRounder().predict(valid, rounder.coef_)).mode()[0]) if len(valid) else 0
        diagnoses = [
            mode_val if p == -1.0 else int(OptimizedRounder().predict(np.array([p]), rounder.coef_)[0])
            for p in raw_preds
        ]
    else:
        diagnoses = OptimizedRounder().predict(raw_preds, rounder.coef_).tolist()

    df["diagnosis"] = diagnoses
    df["raw_prediction"] = raw_preds

    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"Saved predictions to {output_csv}")

    return df


# ==============================================================================
# CLI
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientNet-B6 DR inference (APTOS 2019)")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_FINETUNED_PTH,
        help="Fine-tuned .pth weights (default: best_model_kappa_512.pth)",
    )
    parser.add_argument(
        "--pretrained-bin",
        action="store_true",
        help="Use pytorch_model_effb6.bin instead (pretrained only — not fine-tuned)",
    )
    parser.add_argument(
        "--coefficients",
        type=Path,
        default=DEFAULT_COEFFICIENTS_JSON,
        help="JSON file with OptimizedRounder thresholds",
    )
    parser.add_argument(
        "--preprocess-only",
        type=Path,
        metavar="INPUT_DIR",
        help="Run offline preprocessing on a directory and exit",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=DEFAULT_PREPROCESSED_DIR,
        help="Directory for cached preprocessed images",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="CSV with id_code column (e.g. test.csv)",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR / "train_images",
        help="Directory containing {id_code}.png images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "predictions.csv",
        help="Output CSV path",
    )
    parser.add_argument("images", nargs="*", type=Path, help="Individual image paths")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.preprocess_only:
        out = args.preprocessed_dir / args.preprocess_only.name
        preprocess_directory(args.preprocess_only, out)
        print(f"Preprocessed images saved to {out}")
        return

    weights_path = DEFAULT_PRETRAINED_BIN if args.pretrained_bin else args.weights
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "For DR inference, download best_model_kappa_512.pth from Kaggle.\n"
            "pytorch_model_effb6.bin is only the ImageNet pretrained backbone."
        )

    if args.pretrained_bin:
        print("WARNING: Using pretrained .bin — predictions are NOT from the fine-tuned DR model.")

    model = load_inference_model(weights_path, device, from_pretrained_bin=args.pretrained_bin)
    coefficients = load_coefficients(args.coefficients)
    rounder = OptimizedRounder(coefficients)
    print(f"Rounding thresholds: {rounder.coef_}")

    preprocessed_dir = args.preprocessed_dir if args.preprocessed_dir.exists() else None

    if args.csv:
        predict_from_csv(
            model,
            args.csv,
            args.image_dir,
            device,
            rounder=rounder,
            preprocessed_dir=preprocessed_dir,
            output_csv=args.output,
        )
        return

    if not args.images:
        parser.error("Provide --csv or one/more image paths.")

    results = predict_batch(model, args.images, device, rounder=rounder, preprocessed_dir=preprocessed_dir)

    print("=" * 60)
    for r in results:
        print(f"\nImage:      {r['image_path']}")
        print(f"Raw score:  {r['raw_prediction']:.4f}" if r['raw_prediction'] is not None else "Raw score:  N/A")
        print(f"Diagnosis:  {r['diagnosis']} — {r['diagnosis_label']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
