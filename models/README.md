# Trained PQD CNN Models

This directory stores the trained 2D Convolutional Neural Network (CNN) model and preprocessing metadata produced by `src/train_cnn.py`.

## Files
- `pqd_cnn.keras` — Trained Keras 2-block CNN (`Conv2D(16)` → `MaxPool(2,1)` → `Conv2D(32)` → `MaxPool(2,1)` → `Flatten` → `Dense(64)` → `Dense(5, softmax)`).
- `metadata.json` — Class label mapping, training normalization `global_max`, input tensor shape, test accuracy, and measured CPU latency.
