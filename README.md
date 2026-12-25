# Power Quality Disturbance Detection and Classification Using Deep Learning

**Author:** Arsheen Khadeeja  
**Affiliation:** GITAM University, Hyderabad

---

## Overview

An end-to-end deep learning pipeline for automated detection and classification of **Power Quality Disturbances (PQDs)** using **Short-Time Fourier Transform (STFT)** time-frequency spectrograms and a lightweight **2D Convolutional Neural Network (CNN)**.

By transforming noisy 1D waveforms directly into 2D STFT magnitude spectrograms, the CNN learns hierarchical spectral-temporal patterns automatically—eliminating manual feature engineering and achieving **95.33% test accuracy** with **20.29 ms** single-sample CPU inference latency.

---

## Disturbance Classes (5 Classes)

1. **Normal** — Pure sinusoidal waveform (`f0 ~ U(40 Hz, 300 Hz)`, `fs = 1000 Hz`, `T = 1.0 s`)
2. **Voltage Sag** — Short-term voltage amplitude drop (`samples 200–500`)
3. **Voltage Swell** — Short-term voltage amplitude rise (`samples 500–1000`)
4. **Harmonics** — Fundamental waveform superimposed with 3rd and 5th harmonic components
5. **Transient** — Momentary high-frequency damped impulse/oscillation

![PQD Waveforms](results/pqd_waveforms.png)

---

## Methodology & CNN Architecture

1. **Synthetic Signal Generation:** `1,500` balanced 1D waveforms (`300` per class, `1,000` sample points each).
2. **Noise Augmentation:** Additive Gaussian white noise `x_n(t) = x(t) + 0.3 * ε(t)` (`~10 dB SNR`).
3. **STFT Spectrogram Transformation:** `nperseg = 128` yielding `65 × 17` magnitude spectrograms, globally normalized to `[0, 1]`.
4. **Dataset Split:** `80:20` stratified split (`1,200` training / `300` test samples, `random_state = 42`).
5. **CNN Architecture (`models/pqd_cnn.keras`):**
   - `Conv2D(16, 3×3, ReLU, same)` → `MaxPooling2D(2×1)`
   - `Conv2D(32, 3×3, ReLU, same)` → `MaxPooling2D(2×1)`
   - `Flatten()` → `Dense(64, ReLU)` → `Dense(5, Softmax)`
6. **Training:** `10` epochs (`batch_size = 16`) with `Adam` optimizer and categorical cross-entropy loss.
7. **Real-Time Inference:** Live 1-second microphone capture at `1,000 Hz` via `sounddevice`, peak normalization, STFT computation, and instantaneous CNN classification.

![STFT Magnitude Spectrograms](results/stft_spectrograms.png)

---

## Results & Benchmark Comparison

| Metric / Method | Result |
| :--- | :--- |
| **Classification Accuracy (Proposed STFT + CNN)** | **95.33%** (`300`-sample held-out test set; `95%–98%` paper range) |
| **Real-Time Inference Latency (CPU-only)** | **20.29 ms** mean single-sample CPU latency (`< 50 ms` target) |
| Decision Tree (Wavelet + S-Transform) | ~90.0% |
| Improved SVM (VMD) | ~88.0% |
| ELM (S-Transform + GWO) | ~93.0% |

| Training & Validation Curves | Test Confusion Matrix | Literature Comparison |
| :---: | :---: | :---: |
| ![Training Curves](results/training_curves.png) | ![Confusion Matrix](results/confusion_matrix.png) | ![Accuracy Comparison](results/accuracy_comparison.png) |

---

## Repository Structure

```text
PQD-Detection-DeepLearning/
├── dataset/
│   ├── pqd_dataset.npz               # 1,500-sample balanced STFT dataset (1,200 train / 300 test)
│   ├── dataset_info.json             # Generation & split metadata
│   └── README.md
├── models/
│   ├── pqd_cnn.keras                 # Trained 2D CNN model
│   ├── metadata.json                 # Label mapping, global_max, accuracy & latency
│   └── README.md
├── notebooks/
│   ├── PQD_Classification_Pipeline.ipynb
│   └── README.md
├── results/
│   ├── pqd_waveforms.png
│   ├── stft_spectrograms.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── accuracy_comparison.png
│   ├── metrics.json
│   └── README.md
├── src/
│   ├── pqd_dataset.py                # Synthetic 5-class signal generator, 10 dB noise & STFT pipeline
│   ├── train_cnn.py                  # CNN training, evaluation, model export & plot generation
│   ├── realtime_inference.py         # Live microphone acquisition & < 50 ms CNN inference
│   └── README.md
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Regenerate dataset, train CNN, save model & produce all plots in results/
python src/train_cnn.py

# Run live microphone inference
python src/realtime_inference.py
```
