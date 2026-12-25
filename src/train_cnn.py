"""Train and evaluate the 2D CNN classifier on STFT spectrograms of PQD waveforms."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy.signal import stft
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

from pqd_dataset import CLASSES, build_dataset


def build_cnn(input_shape, num_classes: int = 5) -> tf.keras.Model:
    """Two-block Conv2D + MaxPooling2D((2, 1)) CNN followed by Dense(64) + Softmax."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 1)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 1)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_waveform_plot(clean_waves, labels, out_path: Path):
    t = np.linspace(0.0, 1.0, clean_waves.shape[1], endpoint=False)
    colors = ["#1f77b4", "#ff6347", "#2ca02c", "#9467bd", "#ff7f0e"]
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(10, 8), sharex=True)
    for idx, (cls, ax, color) in enumerate(zip(CLASSES, axes, colors)):
        sample_idx = int(np.where(labels == cls)[0][0])
        ax.plot(t, clean_waves[sample_idx], color=color, linewidth=1.1)
        ax.set_title(cls, fontsize=10, fontweight="bold")
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Types of Power Quality Disturbance Signals", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_spectrogram_plot(noisy_waves, labels, out_path: Path):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(14, 3.6), sharey=True)
    for cls, ax in zip(CLASSES, axes):
        sample_idx = int(np.where(labels == cls)[0][0])
        f, t, zxx = stft(noisy_waves[sample_idx], fs=1000, nperseg=128)
        im = ax.pcolormesh(t, f, np.abs(zxx), shading="gouraud", cmap="inferno")
        ax.set_title(cls, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Frequency (Hz)")
    fig.suptitle("STFT Magnitude Spectrograms of PQD Classes", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_curves(history, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history.history["accuracy"]) + 1)

    ax1.plot(epochs, history.history["accuracy"], "bo-", label="Training Accuracy")
    ax1.plot(epochs, history.history["val_accuracy"], "rs--", label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, history.history["loss"], "bo-", label="Training Loss")
    ax2.plot(epochs, history.history["val_loss"], "rs--", label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.suptitle("CNN Training Performance Over 10 Epochs", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm, class_names, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Confusion Matrix of Proposed CNN Classifier (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_chart(cnn_acc_pct: float, out_path: Path):
    methods = [
        "Decision Tree\n(Wavelet+S-Trans)",
        "SVM\n(VMD)",
        "ELM\n(S-Trans)",
        "CNN\n(Proposed)",
    ]
    scores = [90.0, 88.0, 93.0, round(cnn_acc_pct, 2)]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(methods, scores, color=colors, edgecolor="black", width=0.52)
    ax.set_ylim(80, 102)
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("Accuracy Comparison — Proposed CNN vs. Literature Methods", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent.parent
    dataset_dir = root / "dataset"
    models_dir = root / "models"
    results_dir = root / "results"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train_int, y_test_int, encoder, global_max, clean_waves, noisy_waves, labels = build_dataset(
        samples_per_class=300, seed=42, return_waveforms=True
    )
    np.savez_compressed(
        dataset_dir / "pqd_dataset.npz",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_int,
        y_test=y_test_int,
        classes=encoder.classes_,
        sample_clean_waveforms=clean_waves[::300],
        sample_noisy_waveforms=noisy_waves[::300],
        sample_labels=labels[::300],
    )
    with open(dataset_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_samples": int(len(labels)),
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "samples_per_class": 300,
                "sampling_rate_hz": 1000,
                "duration_s": 1.0,
                "noise_std": 0.3,
                "stft_nperseg": 128,
                "spectrogram_shape": list(X_train.shape[1:]),
                "global_max": global_max,
                "classes": encoder.classes_.tolist(),
            },
            f,
            indent=2,
        )

    y_train = to_categorical(y_train_int, num_classes=len(CLASSES))
    y_test = to_categorical(y_test_int, num_classes=len(CLASSES))

    model = build_cnn(input_shape=X_train.shape[1:], num_classes=len(CLASSES))
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=10,
        batch_size=16,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test_int, y_pred)
    report = classification_report(y_test_int, y_pred, target_names=encoder.classes_, output_dict=True)

    # Measure single-sample CPU inference latency (after warm-up)
    sample = X_test[0:1]
    for _ in range(10):
        model(sample, training=False)
    latencies = []
    for i in range(50):
        idx = i % len(X_test)
        x_in = X_test[idx : idx + 1]
        t0 = time.perf_counter()
        _ = model(x_in, training=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    mean_latency_ms = float(np.mean(latencies))

    print(f"\nTest Accuracy: {acc * 100:.2f}% | Test Loss: {loss:.4f} | Mean CPU Latency: {mean_latency_ms:.2f} ms")
    print("\nClassification Report:")
    print(classification_report(y_test_int, y_pred, target_names=encoder.classes_))
    print("Confusion Matrix:")
    print(cm)

    model.save(models_dir / "pqd_cnn.keras")
    with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": encoder.classes_.tolist(),
                "global_max": global_max,
                "input_shape": list(X_train.shape[1:]),
                "test_accuracy_pct": round(float(acc * 100.0), 4),
                "mean_cpu_latency_ms": round(mean_latency_ms, 4),
            },
            f,
            indent=2,
        )

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_samples": int(len(X_test)),
                "test_accuracy_pct": round(float(acc * 100.0), 4),
                "test_loss": round(float(loss), 6),
                "mean_cpu_latency_ms": round(mean_latency_ms, 4),
                "classes": encoder.classes_.tolist(),
                "confusion_matrix": cm.tolist(),
                "classification_report": report,
            },
            f,
            indent=2,
        )

    save_waveform_plot(clean_waves, labels, results_dir / "pqd_waveforms.png")
    save_spectrogram_plot(noisy_waves, labels, results_dir / "stft_spectrograms.png")
    save_training_curves(history, results_dir / "training_curves.png")
    save_confusion_matrix(cm, encoder.classes_.tolist(), results_dir / "confusion_matrix.png")
    save_comparison_chart(acc * 100.0, results_dir / "accuracy_comparison.png")


if __name__ == "__main__":
    main()
