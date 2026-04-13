import numpy as np
import xarray as xr
import torch

from dataset import WeatherDataset
from model import WeatherCNN

# -----------------------------
# CONFIG
# -----------------------------
DATA_ZARR = "D:/FINALYR PROJECT/india_surface_10y_coarse.zarr"
MEAN_PATH = "D:/FINALYR PROJECT/stats_mean.nc"
STD_PATH  = "D:/FINALYR PROJECT/stats_std.nc"
MODEL_PATH = "D:/FINALYR PROJECT/weather_cnn_final.pt"

INPUT_STEPS = 4
LEAD_STEPS = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VARS = ["APCP", "LAND", "PRMSL", "TMP", "UGRD", "VGRD", "RH"]

# -----------------------------
# LOAD DATASET
# -----------------------------
dataset = WeatherDataset(
    zarr_path=DATA_ZARR,
    mean_path=MEAN_PATH,
    std_path=STD_PATH,
    input_steps=INPUT_STEPS,
    lead_steps=LEAD_STEPS,
)

# Pick ONE sample (middle of dataset)
idx = len(dataset) // 2
x, y_true = dataset[idx]

x = x.unsqueeze(0).to(DEVICE)
y_true = y_true.numpy()  # normalized

# -----------------------------
# LOAD MODEL
# -----------------------------
model = WeatherCNN(input_steps=INPUT_STEPS, num_vars=7).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

with torch.no_grad():
    y_pred = model(x).squeeze(0).cpu().numpy()

# -----------------------------
# DENORMALIZE
# -----------------------------
mean = xr.open_dataset(MEAN_PATH)
std  = xr.open_dataset(STD_PATH)

rmse_results = {}

for i, var in enumerate(VARS):
    mu = mean[var].values
    sigma = std[var].values

    pred_real = y_pred[i] * sigma + mu
    true_real = y_true[i] * sigma + mu

    rmse = np.sqrt(np.mean((pred_real - true_real) ** 2))
    rmse_results[var] = rmse

# -----------------------------
# PRINT RESULTS
# -----------------------------
print("\n RMSE RESULTS (1-Step Forecast)\n")
for var, val in rmse_results.items():
    print(f"{var:6s} : {val:.4f}")

print("\n Evaluation complete")
