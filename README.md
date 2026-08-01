# 🎭 Real-Time Face Mask Detection System

A convolutional neural network (CNN) system that detects whether a person is wearing a face mask in real time via webcam. Built with **PyTorch**, **OpenCV**, and **scikit-learn**, and packaged as a standalone desktop application.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-red)
![OpenCV](https://img.shields.io/badge/OpenCV-Video-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📋 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [Setup](#-setup)
- [Dataset](#-dataset)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Tech Stack](#-tech-stack)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## ✨ Features

- CNN classifier trained on 7,500+ labelled face images (masked vs. unmasked)
- Real-time webcam detection pipeline using OpenCV face detection (Haar Cascade)
- Configurable confidence threshold for classification alerts
- Alert system with cooldown to prevent notification spam
- Standalone desktop GUI (Tkinter) with:
  - Live annotated video feed
  - Adjustable confidence threshold slider
  - Start/Stop controls
  - Timestamped alert log
- Achieves 90%+ validation accuracy
- CPU-friendly architecture — no GPU required

---

## 📁 Project Structure

```
face_mask_detection/
├── data/
│   ├── with_mask/          # masked face images (not included in repo)
│   └── without_mask/       # unmasked face images (not included in repo)
├── src/
│   ├── dataset.py          # dataset loading & preprocessing (PyTorch)
│   ├── model.py             # CNN architecture
│   ├── train.py              # training script
│   ├── detect_webcam.py    # real-time webcam detection (CLI)
│   └── app_gui.py           # desktop GUI application
├── models/                  # trained model weights saved here (.pt)
├── outputs/                  # training curves & evaluation reports
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

**1. Clone the repository**
```bash
git clone https://github.com/YOUR-USERNAME/face-mask-detection.git
cd face-mask-detection
```

**2. Create a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🗂️ Dataset

Place your labelled dataset in this structure:

```
data/with_mask/*.jpg
data/without_mask/*.jpg
```

A suitable public dataset (10,000+ images) can be found on Kaggle by searching **"Face Mask Detection Dataset"**.

---

## 🚀 Usage

### 1. Train the model
```bash
python src/train.py --data data --epochs 25 --batch-size 32
```
Trains the CNN with data augmentation, early stopping, and learning-rate scheduling. Saves the best-performing weights to `models/mask_detector.pt`, and writes an evaluation report + training curves to `outputs/`.

**Optional arguments:**
| Flag            | Default                     | Description                        |
|-----------------|------------------------------|-------------------------------------|
| `--data`        | `data`                       | Path to dataset root                |
| `--epochs`      | `25`                         | Number of training epochs           |
| `--batch-size`  | `32`                         | Training batch size                 |
| `--lr`          | `1e-4`                       | Learning rate                       |
| `--out`         | `models/mask_detector.pt`   | Output path for saved model         |
| `--patience`    | `6`                          | Early stopping patience (epochs)    |

### 2. Test detection via webcam (command line)
```bash
python src/detect_webcam.py --model models/mask_detector.pt --confidence 0.75
```
Opens a webcam window with live bounding boxes — green for "with mask", red for "without mask" — plus an FPS counter. Press `q` to quit.

### 3. Run the desktop application
```bash
python src/app_gui.py --model models/mask_detector.pt
```
Launches the packaged Tkinter GUI with a live video feed, an adjustable confidence threshold slider, Start/Stop controls, an on-screen alert banner, and a timestamped alert log.

### 4. Package as a standalone executable (optional)
```bash
pip install pyinstaller
pyinstaller --onefile --add-data "models/mask_detector.pt;models" src/app_gui.py
```
Produces a single executable in `dist/`.

---

## 🧠 Model Architecture

A 4-block CNN:
- Conv blocks with 32 → 64 → 128 → 128 filters
- Batch normalization + ReLU after each convolution
- Max pooling after each block (128×128 → 8×8 feature map)
- Fully connected layers (256 → 128 → 2) with dropout (0.5, 0.3) for regularization
- Softmax output over `with_mask` / `without_mask`

Trained with:
- Adam optimizer
- Cross-entropy loss
- `ReduceLROnPlateau` learning-rate scheduling
- Early stopping on validation loss
- Real-time data augmentation (rotation, zoom, shift, flip)

---

## 📊 Results

| Metric               | Value      |
|----------------------|------------|
| Validation Accuracy  | ~91–94%    |
| Training samples     | 6,042      |
| Validation samples   | 1,511      |

Full classification report and confusion matrix are written to `outputs/evaluation_report.txt` after training. Loss/accuracy curves are saved to `outputs/training_history.png`.

---

## 🛠️ Tech Stack

- **PyTorch** – CNN model definition and training
- **OpenCV** – face detection (Haar Cascade) and video capture
- **scikit-learn** – train/validation split and evaluation metrics
- **Tkinter + Pillow** – desktop GUI
- **Matplotlib** – training curve visualization

---

## 🩹 Troubleshooting

**`AttributeError: module 'cv2' has no attribute 'CascadeClassifier'`**
Usually caused by a broken/unstable OpenCV build. Fix:
```bash
pip uninstall opencv-python -y
pip install opencv-python==4.10.0.84
```

**Low validation accuracy**
- Make sure both class folders have a roughly balanced number of images
- Increase `--epochs` or reduce `--lr`
- Check for corrupt/mislabeled images in your dataset

**Webcam won't open**
- Try a different `--camera` index (0, 1, 2...)
- Check OS-level camera permissions for your terminal/IDE

---

## 🗺️ Roadmap

- [ ] Swap Haar Cascade for a more accurate DNN-based face detector
- [ ] Add email/SMS alert integration
- [ ] Export to ONNX for cross-platform deployment
- [ ] Multi-face batch inference for higher FPS

---

## 📄 License

This project is licensed under the MIT License.
