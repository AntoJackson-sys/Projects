import torch
import numpy as np
import xarray as xr

from dataset import WeatherDataset
from model import WeatherCNN

# -----------------------------
# CONFIG
# -----------------------------
DATA_ZARR  = "D:/FINALYR PROJECT/india_surface_10y_coarse.zarr"
MEAN_PATH  = "D:/FINALYR PROJECT/stats_mean.nc"
STD_PATH   = "D:/FINALYR PROJECT/stats_std.nc"
MODEL_PATH = "D:/FINALYR PROJECT/weather_cnn_final.pt"

INPUT_STEPS = 4
LEAD_STEPS  = 1

VARS = ["APCP", "LAND", "PRMSL", "TMP", "UGRD", "VGRD", "RH"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("Using device:", DEVICE)

    # -----------------------------
    # LOAD DATASET (single sample)
    # -----------------------------
    dataset = WeatherDataset(
        zarr_path=DATA_ZARR,
        mean_path=MEAN_PATH,
        std_path=STD_PATH,
        input_steps=INPUT_STEPS,
        lead_steps=LEAD_STEPS,
    )

    x, y_true = dataset[0]              # one sample
    x = x.unsqueeze(0).to(DEVICE)       # add batch dim

    # -----------------------------
    # LOAD MODEL
    # -----------------------------
    model = WeatherCNN(
        input_steps=INPUT_STEPS,
        num_vars=7
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )

    model.eval()

    # -----------------------------
    # INFERENCE
    # -----------------------------
    with torch.no_grad():
        y_pred = model(x)

    y_pred_np = y_pred.squeeze(0).cpu().numpy()   # (7, H, W)
    y_true_np = y_true.numpy()                    # (7, H, W)

    # -----------------------------
    # DENORMALIZATION (IMPORTANT)
    # -----------------------------
    mean = xr.open_dataset(MEAN_PATH).to_array().values[:, None, None]
    std  = xr.open_dataset(STD_PATH).to_array().values[:, None, None]

    y_pred_real = y_pred_np * std + mean
    y_true_real = y_true_np * std + mean

    # -----------------------------
    # METRICS
    # -----------------------------
    print("\n📊 ACCURACY RESULTS (1-Step Forecast)\n")

    for i, var in enumerate(VARS):
        mae  = np.mean(np.abs(y_pred_real[i] - y_true_real[i]))
        rmse = np.sqrt(np.mean((y_pred_real[i] - y_true_real[i]) ** 2))

        # Normalized accuracy (for regression, viva-friendly)
        data_range = np.max(y_true_real[i]) - np.min(y_true_real[i]) + 1e-6
        accuracy = max(0.0, (1 - rmse / data_range) * 100)

        print(f"{var}")
        print(f"  MAE      : {mae:.3f}")
        print(f"  RMSE     : {rmse:.3f}")
        print(f"  Accuracy : {accuracy:.2f}%")
        print("-" * 40)

    # -----------------------------
    # SAVE OUTPUTS (for GUI / report)
    # -----------------------------
    np.save("prediction_real.npy", y_pred_real)
    np.save("ground_truth.npy", y_true_real)

    print("✅ Evaluation complete")
    print("Saved: prediction_real.npy & ground_truth.npy")


if __name__ == "__main__":
    main()
