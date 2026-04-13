import numpy as np

# -----------------------------
# CONFIG
# -----------------------------
PRED_PATH = "prediction_real.npy"   # model prediction
TRUE_PATH = "ground_truth.npy"      # true next-step data (you must save this once)

VARS = ["APCP", "LAND", "PRMSL", "TMP", "UGRD", "VGRD", "RH"]



# Typical physical ranges (used for normalization)
RANGES = {
    "APCP": 50,      # mm
    "LAND": 1,       # fraction
    "PRMSL": 5000,   # Pa
    "TMP": 60,       # Kelvin
    "UGRD": 40,      # m/s
    "VGRD": 40,      # m/s
    "RH": 100        # %
}

# -----------------------------
# LOAD DATA
# -----------------------------
pred = np.load(PRED_PATH)   # shape [7, H, W]
true = np.load(TRUE_PATH)   # shape [7, H, W]

print("\n MODEL PERFORMANCE METRICS\n")

for i, var in enumerate(VARS):
    mae = np.mean(np.abs(pred[i] - true[i]))
    rmse = np.sqrt(np.mean((pred[i] - true[i]) ** 2))

    accuracy = (1 - mae / RANGES[var]) * 100
    accuracy = max(0, accuracy)  # safety

    print(f"{var}")
    print(f"  MAE   : {mae:.3f}")
    print(f"  RMSE  : {rmse:.3f}")
    print(f"  Accuracy (normalized): {accuracy:.2f}%")
    print("-" * 40)

print(" Evaluation complete")

