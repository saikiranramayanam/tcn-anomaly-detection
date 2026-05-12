# TCN vs LSTM for Time-Series Anomaly Detection

## 1. Parallelization

TCNs use convolutional operations which process the
entire sequence simultaneously.

LSTMs process sequentially timestep-by-timestep,
making training slower.

Result:
TCNs trained significantly faster in this project.

---

## 2. Gradient Stability

LSTMs often suffer from:
- vanishing gradients
- exploding gradients

TCNs use:
- residual connections
- convolutional pathways

which improved stability during training.

---

## 3. Receptive Field

TCNs use dilated convolutions.

Dilation pattern:
1 → 2 → 4

This allowed the network to capture long-range
temporal dependencies efficiently.

LSTMs rely on hidden-state memory which becomes
less effective for very long sequences.

---

## 4. Training Speed

Training Metrics from this Project:

- Epoch Time: ~14 seconds
- Total Epochs: 20
- Final Loss: ~2e-06

The TCN architecture achieved extremely low
reconstruction error while maintaining stable
training.

---

## 5. Why TCN Was Chosen

TCNs were selected because they provide:

- faster training
- stable gradients
- parallel computation
- efficient long-range dependency learning

These properties make TCNs highly suitable
for anomaly detection in telemetry systems.