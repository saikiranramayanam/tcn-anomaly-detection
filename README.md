# TCN Autoencoder for Time-Series Anomaly Detection

## Overview

This project implements an unsupervised anomaly
detection system using a Temporal Convolutional
Network (TCN) Autoencoder.

The system detects anomalies using reconstruction
error and provides an interactive Streamlit dashboard
for visualization.

---

## Features

- TCN Autoencoder
- Causal Convolutions
- Dilated Convolutions
- EMA Smoothing
- Percentile Thresholding
- POT Thresholding
- Streamlit Dashboard
- Docker Support

---

## Project Structure

```bash
app/
scripts/
src/
models/
results/
docs/
## Dashboard Preview

### Signal Reconstruction Overlay

![Reconstruction Overlay](assets/reconstruction_overlay.png)

---

### Anomaly Score Timeline

![Anomaly Timeline](assets/anomaly_timeline.png)

---

### Training Loss Curve

![Training Loss](assets/training_loss.png)

