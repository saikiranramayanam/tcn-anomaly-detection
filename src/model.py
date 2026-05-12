import torch
import torch.nn as nn

# ==========================================
# CAUSAL CONVOLUTION
# ==========================================

class CausalConv1d(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1
    ):

        super().__init__()

        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation
        )

    def forward(self, x):

        out = self.conv(x)

        # remove future information
        return out[:, :, :-self.padding]
# ==========================================
# TCN RESIDUAL BLOCK
# ==========================================

class TCNBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation
    ):

        super().__init__()

        self.conv1 = CausalConv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation
        )

        self.relu1 = nn.ReLU()

        self.conv2 = CausalConv1d(
            out_channels,
            out_channels,
            kernel_size,
            dilation
        )

        self.relu2 = nn.ReLU()

        self.dropout = nn.Dropout(0.2)

        # residual connection
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x):

        residual = x

        out = self.conv1(x)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.relu2(out)

        out = self.dropout(out)

        if self.residual is not None:
            residual = self.residual(residual)

        return out + residual   
# ==========================================
# ENCODER
# ==========================================

class Encoder(nn.Module):

    def __init__(self, input_channels):

        super().__init__()

        self.network = nn.Sequential(

            TCNBlock(
                input_channels,
                32,
                kernel_size=3,
                dilation=1
            ),

            TCNBlock(
                32,
                64,
                kernel_size=3,
                dilation=2
            ),

            TCNBlock(
                64,
                128,
                kernel_size=3,
                dilation=4
            )
        )

    def forward(self, x):

        return self.network(x)
# ==========================================
# DECODER
# ==========================================

class Decoder(nn.Module):

    def __init__(self, output_channels):

        super().__init__()

        self.network = nn.Sequential(

            nn.ConvTranspose1d(
                128,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.ConvTranspose1d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.ConvTranspose1d(
                32,
                output_channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        return self.network(x)
# ==========================================
# FULL AUTOENCODER
# ==========================================

class TCNAutoencoder(nn.Module):

    def __init__(self, input_channels):

        super().__init__()

        self.encoder = Encoder(input_channels)

        self.decoder = Decoder(input_channels)

    def forward(self, x):

        latent = self.encoder(x)

        reconstruction = self.decoder(latent)

        return reconstruction
