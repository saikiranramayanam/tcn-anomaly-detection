import os
import sys
import json

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import torch

from src.dataset import TimeSeriesDataset
from src.model import TCNAutoencoder

# ==========================================
# CONFIG
# ==========================================

TEST_PATH = "data/processed/test.npy"

MODEL_PATH = "models/tcn_autoencoder.pth"

RESULTS_DIR = "results"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="TCN Anomaly Dashboard",
    layout="wide"
)

st.title(
    "Temporal CNN Anomaly Detection Dashboard"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_results():

    scores_df = pd.read_csv(
        os.path.join(
            RESULTS_DIR,
            "anomaly_scores.csv"
        )
    )

    percentile_df = pd.read_csv(
        os.path.join(
            RESULTS_DIR,
            "anomalies_percentile.csv"
        )
    )

    pot_df = pd.read_csv(
        os.path.join(
            RESULTS_DIR,
            "anomalies_pot.csv"
        )
    )

    return (
        scores_df,
        percentile_df,
        pot_df
    )

scores_df, percentile_df, pot_df = load_results()
loss_df = pd.read_csv(
    os.path.join(
        RESULTS_DIR,
        "training_loss.csv"
    )
)

# ==========================================
# LOAD MODEL + DATA
# ==========================================

dataset = TimeSeriesDataset(TEST_PATH)

sample = dataset[0]

input_channels = sample.shape[0]

model = TCNAutoencoder(
    input_channels=input_channels
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

# ==========================================
# GET SAMPLE WINDOW
# ==========================================

window_index = st.slider(
    "Select Window",
    0,
    len(dataset) - 1,
    0
)

sample = dataset[window_index]

input_tensor = sample.unsqueeze(0).to(DEVICE)

with torch.no_grad():

    reconstruction = model(
        input_tensor
    )

original = (
    sample.cpu()
    .numpy()[0]
)

reconstructed = (
    reconstruction
    .cpu()
    .numpy()[0][0]
)

# ==========================================
# RECONSTRUCTION OVERLAY
# ==========================================

st.subheader(
    "Signal Reconstruction Overlay"
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        y=original,
        mode="lines",
        name="Original Signal"
    )
)

fig.add_trace(
    go.Scatter(
        y=reconstructed,
        mode="lines",
        name="Reconstructed Signal"
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# ANOMALY SCORE TIMELINE
# ==========================================

st.subheader(
    "Anomaly Score Timeline"
)

threshold = st.slider(
    "Threshold",
    float(scores_df["smoothed_error"].min()),
    float(scores_df["smoothed_error"].max()),
    float(
        scores_df["smoothed_error"]
        .quantile(0.99)
    )
)

timeline_fig = go.Figure()

timeline_fig.add_trace(
    go.Scatter(
        x=scores_df["timestamp"],
        y=scores_df["smoothed_error"],
        mode="lines",
        name="Smoothed Error"
    )
)

timeline_fig.add_hline(
    y=threshold,
    line_dash="dash"
)

anomalies = scores_df[
    scores_df["smoothed_error"] > threshold
]

timeline_fig.add_trace(
    go.Scatter(
        x=anomalies["timestamp"],
        y=anomalies["smoothed_error"],
        mode="markers",
        name="Anomalies"
    )
)

st.plotly_chart(
    timeline_fig,
    use_container_width=True
)

# ==========================================
# CHANNEL CONTRIBUTION
# ==========================================

st.subheader(
    "Channel Contribution"
)
st.info(
    "Current dataset is univariate, therefore only one channel is displayed."
)

channel_error = np.mean(
    np.abs(original - reconstructed)
)

contrib_fig = go.Figure()

contrib_fig.add_trace(
    go.Bar(
        x=["Channel 0"],
        y=[channel_error]
    )
)

st.plotly_chart(
    contrib_fig,
    use_container_width=True
)

# ==========================================
# DETECTED ANOMALIES TABLE
# ==========================================

st.subheader(
    "Detected Anomalies"
)

col1, col2 = st.columns(2)

with col1:

    st.write(
        "Percentile Method"
    )

    st.dataframe(
        percentile_df.head(20)
    )

with col2:

    st.write("POT Method")

    st.dataframe(
        pot_df.head(20)
    )
# ==========================================
# TRAINING LOSS CURVE
# ==========================================

st.subheader(
    "Training Loss Curve"
)

loss_fig = go.Figure()

loss_fig.add_trace(

    go.Scatter(

        x=loss_df["epoch"],

        y=loss_df["loss"],

        mode="lines+markers",

        name="Training Loss"
    )
)

loss_fig.update_layout(

    title="Model Training Convergence",

    xaxis_title="Epoch",

    yaxis_title="Loss"
)

st.plotly_chart(
    loss_fig,
    use_container_width=True
)

# ==========================================
# GENERATE REPORT
# ==========================================

st.subheader(
    "Generate Full Report"
)

if st.button(
    "Generate Full Report"
):

    report = {

        "signalData": {
            "original":
            original.tolist()
        },

        "reconstructionData": {
            "reconstructed":
            reconstructed.tolist()
        },

       "anomalyScores": [

    {
        "timestamp": int(row["timestamp"]),
        "score": float(row["smoothed_error"])
    }

    for _, row in scores_df.iterrows()
],

        "channelContributions": {
            "channel_0":
            float(channel_error)
        }
    }

    report_path = os.path.join(
        RESULTS_DIR,
        "streamlit_report.json"
    )

    with open(
        report_path,
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    st.success(
        f"Report saved to {report_path}"
    )