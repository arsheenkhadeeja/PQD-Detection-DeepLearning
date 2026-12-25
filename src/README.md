# Source Code (`src/`)

- `pqd_dataset.py` — Synthetic 5-class PQD waveform generator (`fs = 1000 Hz`, `f0 ~ U(40, 300) Hz`), Gaussian noise augmentation (`std = 0.3`, `~10 dB SNR`), STFT spectrogram extraction, and stratified 80:20 dataset builder.
- `train_cnn.py` — Builds, trains (10 epochs, Adam), evaluates, and saves the 2D CNN model (`models/pqd_cnn.keras`), dataset (`dataset/pqd_dataset.npz`), metrics, and plots (`results/`).
- `realtime_inference.py` — Captures 1-second live microphone audio via `sounddevice`, computes normalized STFT spectrograms, and runs real-time PQD classification.
