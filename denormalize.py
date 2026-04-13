import numpy as np
import xarray as xr

# -----------------------------
# CONFIG
# -----------------------------
PRED_PATH = "prediction_sample.npy"
MEAN_PATH = "D:/FINALYR PROJECT/stats_mean.nc"
STD_PATH  = "D:/FINALYR PROJECT/stats_std.nc"

OUT_PATH = "prediction_real.npy"

VARS = ["APCP", "LAND", "PRMSL", "TMP", "UGRD", "VGRD", "RH"]


def main():
    # Load normalized prediction
    pred = np.load(PRED_PATH)   # shape [C, H, W]

    # Load stats
    mean = xr.open_dataset(MEAN_PATH)
    std  = xr.open_dataset(STD_PATH)

    # Denormalize
    pred_real = np.zeros_like(pred)

    for i, var in enumerate(VARS):
        pred_real[i] = pred[i] * std[var].values + mean[var].values

    np.save(OUT_PATH, pred_real)

    print("✅ Denormalization complete")
    print("Saved real-valued prediction to:", OUT_PATH)


if __name__ == "__main__":
    main()
