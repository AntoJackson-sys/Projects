import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
PRED_REAL_PATH = "prediction_real.npy"

VARS = ["APCP", "LAND", "PRMSL", "TMP", "UGRD", "VGRD", "RH"]
UNITS = {
    "APCP": "mm",
    "LAND": "fraction",
    "PRMSL": "Pa",
    "TMP": "K",
    "UGRD": "m/s",
    "VGRD": "m/s",
    "RH": "%"
}

# Load prediction
pred = np.load(PRED_REAL_PATH)  # shape [C, H, W]

# -----------------------------
# PLOTTING
# -----------------------------
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, var in enumerate(VARS):
    ax = axes[i]
    im = ax.imshow(pred[i], cmap="coolwarm")
    ax.set_title(f"{var} ({UNITS[var]})")
    ax.axis("off")
    plt.colorbar(im, ax=ax, shrink=0.7)

# Remove empty subplot
axes[-1].axis("off")

plt.suptitle("WeatherCNN — 1-Step Forecast (10-Year Trained)", fontsize=16)
plt.tight_layout()
plt.show()
