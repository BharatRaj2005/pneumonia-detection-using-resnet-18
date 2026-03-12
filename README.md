# 🫁 Enhancing Pneumonia Detection from Chest X-rays

A deep learning-based web application that detects pneumonia from chest X-ray images using a fine-tuned **ResNet-18** model, with **Grad-CAM** visualization to highlight the infected lung regions when pneumonia is detected.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Preprocessing Techniques](#preprocessing-techniques)
- [Grad-CAM Visualization](#grad-cam-visualization)
- [Installation](#installation)
- [Usage](#usage)
  - [Running the Web App](#running-the-web-app)
  - [Training the Model](#training-the-model)
  - [Evaluating the Model](#evaluating-the-model)
  - [Running Single Predictions](#running-single-predictions)
- [Docker Deployment](#docker-deployment)
- [Dependencies](#dependencies)

---

## Overview

Pneumonia is a life-threatening lung infection that requires timely diagnosis. This project enhances the detection pipeline by:

1. Classifying chest X-rays as **Normal** or **Pneumonia** using a fine-tuned ResNet-18 CNN.
2. Applying optional image **preprocessing** (CLAHE, histogram equalization, denoising) to improve image quality before inference.
3. Generating **Grad-CAM** heatmaps that highlight the specific lung areas the model focused on — only shown when pneumonia is detected.

---

## Features

- **Binary classification** — Normal vs. Pneumonia
- **Streamlit web app** with file upload and built-in sample images
- **Preprocessing options** selectable via the sidebar:
  - CLAHE (Contrast Limited Adaptive Histogram Equalization)
  - Histogram Equalization
  - Denoising (Non-local Means)
- **Grad-CAM overlay** — color-coded heatmap over the X-ray (Pneumonia only)
- **Highlighted high-risk regions** — contour-marked infected areas constrained to the chest ROI (Pneumonia only)
- **Evaluation scripts** with confusion matrix and ROC curve generation
- **Docker & Procfile** support for deployment

---

## Project Structure

```
├── app.py                          # Streamlit web application
├── train_pneumonia.py              # Model training script
├── evaluate_pneumonia.py           # Model evaluation (confusion matrix, ROC)
├── predict_pneumonia.py            # Single-image prediction script
├── simple_train.py                 # Simplified training script
├── pneumonia_resnet18.pt           # Trained model weights
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker image definition
├── Procfile                        # Deployment process config
├── run.bat                         # Windows quick-run script
│
├── pneumonia_detection_app/        # Core inference package
│   ├── inference.py                # GradCAM, predict_image, overlay, highlight
│   ├── model/
│   │   └── load_model.py           # ResNet-18 loader
│   └── preprocessing/
│       └── utils.py                # CLAHE, histogram eq, denoising
│
├── dataset/
│   └── chest_xray/
│       ├── train/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       ├── val/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       └── test/
│           ├── NORMAL/
│           └── PNEUMONIA/
│
└── assets/
    └── sample_images/              # Pre-loaded sample X-rays
```

---

## Dataset

The project uses the **Kaggle Chest X-Ray Images (Pneumonia)** dataset.

- **Source:** [https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Classes:** Normal, Pneumonia (bacterial + viral)
- **Split:** Train / Validation / Test
- Place the extracted dataset at `dataset/chest_xray/` following the structure shown above.

---

## Model Architecture

| Component        | Detail                                      |
|------------------|---------------------------------------------|
| Base model       | ResNet-18 (pretrained on ImageNet)          |
| Output layer     | Linear(512 → 2) — binary classification     |
| Input size       | 224 × 224 RGB                               |
| Normalization    | Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]` |
| Loss function    | CrossEntropyLoss                            |
| Optimizer        | Adam (lr = 0.001)                           |
| Saved weights    | `pneumonia_resnet18.pt`                     |

---

## Preprocessing Techniques

These can be toggled individually in the app sidebar before running detection:

| Technique               | Description                                                   |
|-------------------------|---------------------------------------------------------------|
| **CLAHE**               | Enhances local contrast in the LAB color space               |
| **Histogram Equalization** | Equalizes the Y channel (YUV) for global contrast boost  |
| **Denoising**           | Non-local Means denoising to reduce X-ray noise               |

---

## Grad-CAM Visualization

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the lung regions that most influenced a **Pneumonia** prediction.

- **Target layer:** Last convolutional block of ResNet-18 (`layer4[-1].conv2`)
- **ROI masking:** Activations outside the chest region (body boundary + elliptical lung field) are suppressed to avoid false highlights on borders
- **Adaptive thresholding:** The top 15% of activations within the ROI are marked as high-risk regions
- **Output:**
  - *Grad-CAM Overlay* — JET colormap heatmap blended onto the original X-ray
  - *Highlighted High-Risk Regions* — red-tinted contoured areas on the original image

> Grad-CAM is **not shown** for Normal predictions.

---

## Installation

### Prerequisites

- Python 3.9 – 3.11
- Git

### Steps

```bash
# Clone the repository
git clone https://github.com/your-username/Enhancing-Pneumonia-Detection-from-Chest-X-ray.git
cd Enhancing-Pneumonia-Detection-from-Chest-X-ray

# Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Running the Web App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

**App workflow:**
1. Upload a chest X-ray (JPG / JPEG / PNG) **or** click a sample button in the sidebar.
2. Optionally enable preprocessing options (CLAHE, Histogram Equalization, Denoising).
3. Click **Detect Pneumonia**.
4. View the prediction with confidence score.
5. If pneumonia is detected, the **Grad-CAM Overlay** and **Highlighted High-Risk Regions** are shown below.

---

### Training the Model

```bash
python train_pneumonia.py
```

- Loads images from `pneumonia_project/data/kaggle/train/`
- Fine-tunes ResNet-18 for 50 epochs
- Saves weights to `pneumonia_resnet18.pt`

---

### Evaluating the Model

```bash
python evaluate_pneumonia.py
```

- Loads the test set from `dataset/chest_xray/test/`
- Prints a full classification report (precision, recall, F1)
- Saves `confusion_matrix.png` and `roc_curve.png`

---

### Running Single Predictions

```bash
python predict_pneumonia.py
```

Loads the model and runs inference on a specified image path, printing the predicted class and confidence.

---

## Docker Deployment

```bash
# Build the image
docker build -t pneumonia-detection .

# Run the container
docker run -p 8501:8501 pneumonia-detection
```

Access at [http://localhost:8501](http://localhost:8501).

---

## Dependencies

| Package          | Version     |
|------------------|-------------|
| streamlit        | 1.30.0      |
| torch            | 2.1.0+cpu   |
| torchvision      | 0.16.0+cpu  |
| numpy            | ≥ 1.19.3    |
| opencv-python    | ≥ 4.5.0     |
| Pillow           | ≥ 8.0.0     |
| matplotlib       | ≥ 3.3.0     |
| scikit-image     | ≥ 0.17.0    |
| scikit-learn     | (for eval)  |
| seaborn          | (for eval)  |

Install all with:

```bash
pip install -r requirements.txt
```

---

> **Disclaimer:** This tool is intended for educational and research purposes only. It is not a certified medical diagnostic device.
