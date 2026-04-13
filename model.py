import torch
import torch.nn as nn


class WeatherCNN(nn.Module):
    """
    CNN baseline for regional weather forecasting (India grid).

    Input:
        x shape = (B, T, C, H, W)
        B = batch size
        T = past timesteps (default: 4 → 24 hours)
        C = number of variables (7)
        H, W = spatial grid (240, 242)

    Output:
        y shape = (B, C, H, W)
        Predicts next timestep
    """

    def __init__(self, input_steps=4, num_vars=7):
        super().__init__()

        self.input_steps = input_steps
        self.num_vars = num_vars

        in_channels = input_steps * num_vars

        # -----------------------
        # Encoder
        # -----------------------
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # -----------------------
        # Decoder
        # -----------------------
        self.decoder = nn.Conv2d(
            in_channels=64,
            out_channels=num_vars,
            kernel_size=1
        )

    def forward(self, x):
        """
        Forward pass

        x: (B, T, C, H, W)
        """
        B, T, C, H, W = x.shape

        # Merge time and variable dimensions
        x = x.view(B, T * C, H, W)

        x = self.encoder(x)
        x = self.decoder(x)

        return x


# ==========================================================
# SANITY TEST (RUN THIS FILE DIRECTLY)
# ==========================================================
if __name__ == "__main__":

    print("Running model sanity check...")

    model = WeatherCNN(input_steps=4, num_vars=7)

    dummy_x = torch.randn(1, 4, 7, 240, 242)
    y = model(dummy_x)

    print("Model output shape:", y.shape)
